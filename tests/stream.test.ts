/**
 * Gates for the stream rewrite: Gemma 4 call syntax inside streamed text becomes real
 * tool-call events, and everything else passes through unchanged.
 */

import assert from "node:assert/strict";
import { test } from "node:test";
import type {
	AssistantMessage,
	AssistantMessageEvent,
	JsonObject,
} from "@earendil-works/pi-ai";
import { rewriteGemmaStream } from "../src/stream.ts";

const OPENROUTER_CALL =
	'<|tool_call>call:mcp__calculator.calculator({expression:<|"|>3 * sqrt(3)<|"|>})<tool_call|>';
const TOOLS = [
	"read",
	"bash",
	"mcp__calculator__calculate",
	"mcp__calculator__calculus",
	"mcp__calculator__solve",
];

function baseMessage(): AssistantMessage {
	return {
		role: "assistant",
		content: [],
		api: "openai-completions",
		provider: "openrouter",
		model: "google/gemma-4-26b-a4b-it",
		usage: {
			input: 10,
			output: 20,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 30,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: 1,
	};
}

type Part =
	| { kind: "text"; chunks: string[] }
	| { kind: "thinking"; chunks: string[] }
	| { kind: "tool"; id: string; name: string; args: JsonObject };

/** Builds the event sequence an OpenAI-compatible backend stream produces for these parts. */
function innerEvents(
	parts: Part[],
	reason: "stop" | "length" | "toolUse" | "error" | "aborted" = "stop",
): AssistantMessageEvent[] {
	const msg = baseMessage();
	const events: AssistantMessageEvent[] = [{ type: "start", partial: msg }];
	for (const part of parts) {
		const index = msg.content.length;
		if (part.kind === "text" || part.kind === "thinking") {
			const block =
				part.kind === "text"
					? { type: "text" as const, text: "" }
					: { type: "thinking" as const, thinking: "" };
			msg.content.push(block);
			events.push({
				type: `${part.kind}_start`,
				contentIndex: index,
				partial: msg,
			} as AssistantMessageEvent);
			for (const chunk of part.chunks) {
				if (block.type === "text") block.text += chunk;
				else block.thinking += chunk;
				events.push({
					type: `${part.kind}_delta`,
					contentIndex: index,
					delta: chunk,
					partial: msg,
				} as AssistantMessageEvent);
			}
			const content = block.type === "text" ? block.text : block.thinking;
			events.push({
				type: `${part.kind}_end`,
				contentIndex: index,
				content,
				partial: msg,
			} as AssistantMessageEvent);
		} else {
			const call = {
				type: "toolCall" as const,
				id: part.id,
				name: part.name,
				arguments: part.args,
			};
			msg.content.push(call);
			events.push({
				type: "toolcall_start",
				contentIndex: index,
				partial: msg,
			});
			events.push({
				type: "toolcall_delta",
				contentIndex: index,
				delta: JSON.stringify(part.args),
				partial: msg,
			});
			events.push({
				type: "toolcall_end",
				contentIndex: index,
				toolCall: call,
				partial: msg,
			});
		}
	}
	msg.stopReason = reason;
	if (reason === "error" || reason === "aborted") {
		msg.errorMessage = "backend failed";
		events.push({ type: "error", reason, error: msg });
	} else {
		events.push({ type: "done", reason, message: msg });
	}
	return events;
}

async function* replay(
	events: AssistantMessageEvent[],
): AsyncIterable<AssistantMessageEvent> {
	for (const event of events) yield event;
}

/** Runs the rewrite and returns every pushed event plus snapshots of their partial texts. */
async function run(
	events: AssistantMessageEvent[],
	tools: readonly string[] = TOOLS,
) {
	const pushed: AssistantMessageEvent[] = [];
	const partialTexts: string[] = [];
	let n = 0;
	await rewriteGemmaStream(
		replay(events),
		(event) => {
			pushed.push(event);
			const message =
				event.type === "done"
					? event.message
					: event.type === "error"
						? event.error
						: event.partial;
			for (const block of message.content)
				if (block.type === "text") partialTexts.push(block.text);
		},
		{ tools, newId: () => `gemma_${++n}` },
	);
	const last = pushed.at(-1);
	assert.ok(
		last && (last.type === "done" || last.type === "error"),
		"stream must end with done or error",
	);
	const final = last.type === "done" ? last.message : last.error;
	const deltas = pushed.flatMap((e) =>
		e.type === "text_delta" ? [e.delta] : [],
	);
	return {
		pushed,
		final,
		partialTexts,
		deltas,
		types: pushed.map((e) => e.type),
	};
}

test("G6 stream: the OpenRouter text call becomes one calculator call and stop reason toolUse", async () => {
	const { final, types, pushed } = await run(
		innerEvents([{ kind: "text", chunks: [OPENROUTER_CALL] }]),
	);
	assert.deepEqual(types, [
		"start",
		"toolcall_start",
		"toolcall_delta",
		"toolcall_end",
		"done",
	]);
	assert.equal(final.stopReason, "toolUse");
	assert.deepEqual(final.content, [
		{
			type: "toolCall",
			id: "gemma_1",
			name: "mcp__calculator__calculate",
			arguments: { expression: "3 * sqrt(3)" },
		},
	]);
	const done = pushed.at(-1);
	assert.ok(done?.type === "done" && done.reason === "toolUse");
	const end = pushed.find((e) => e.type === "toolcall_end");
	assert.ok(
		end?.type === "toolcall_end" &&
			end.toolCall.name === "mcp__calculator__calculate",
	);
	const delta = pushed.find((e) => e.type === "toolcall_delta");
	assert.ok(delta?.type === "toolcall_delta");
	assert.deepEqual(JSON.parse(delta.delta), { expression: "3 * sqrt(3)" });
});

test("G6 stream: thinking before the call is kept", async () => {
	const { final } = await run(
		innerEvents([
			{ kind: "thinking", chunks: ["Step 1: ", "evaluate 3*sqrt(3)."] },
			{ kind: "text", chunks: ["\n\n", OPENROUTER_CALL] },
		]),
	);
	assert.equal(final.stopReason, "toolUse");
	assert.deepEqual(
		final.content.map((b) => b.type),
		["thinking", "toolCall"],
	);
	const thinking = final.content[0];
	assert.ok(
		thinking?.type === "thinking" &&
			thinking.thinking === "Step 1: evaluate 3*sqrt(3).",
	);
});

test("G8 stream: text before two calls is kept, the calls follow in order", async () => {
	const text =
		'I will look first.\n<|tool_call>call:read{path:<|"|>a.md<|"|>}<tool_call|><|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>';
	const { final } = await run(innerEvents([{ kind: "text", chunks: [text] }]));
	assert.equal(final.stopReason, "toolUse");
	assert.deepEqual(final.content, [
		{ type: "text", text: "I will look first." },
		{
			type: "toolCall",
			id: "gemma_1",
			name: "read",
			arguments: { path: "a.md" },
		},
		{
			type: "toolCall",
			id: "gemma_2",
			name: "bash",
			arguments: { command: "ls" },
		},
	]);
});

test("G9: a call split across two chunks at every position gives the same single call", async () => {
	const text = `Let me check.\n${OPENROUTER_CALL}`;
	for (let cut = 0; cut <= text.length; cut++) {
		const { final, partialTexts, deltas } = await run(
			innerEvents([
				{ kind: "text", chunks: [text.slice(0, cut), text.slice(cut)] },
			]),
		);
		assert.equal(final.stopReason, "toolUse", `cut ${cut}`);
		assert.deepEqual(
			final.content.map((b) => b.type),
			["text", "toolCall"],
			`cut ${cut}`,
		);
		const first = final.content[0];
		assert.ok(
			first?.type === "text" && first.text === "Let me check.",
			`cut ${cut}`,
		);
		for (const t of [...partialTexts, ...deltas])
			assert.ok(!t.includes("<|"), `markup shown at cut ${cut}: ${t}`);
	}
});

test("G9: a call streamed one character at a time", async () => {
	const { final, deltas } = await run(
		innerEvents([{ kind: "text", chunks: [...`Ok. ${OPENROUTER_CALL}`] }]),
	);
	assert.equal(final.stopReason, "toolUse");
	assert.equal(final.content.length, 2);
	assert.ok(!deltas.join("").includes("<|"));
});

test("G10 stream: plain text passes through with the same events", async () => {
	const events = innerEvents([
		{
			kind: "text",
			chunks: ["The tool_call ", "worked; call:read ", "was fine."],
		},
	]);
	const expected = (
		events.at(-1) as Extract<AssistantMessageEvent, { type: "done" }>
	).message;
	const { final, types, deltas } = await run(events);
	assert.deepEqual(types, [
		"start",
		"text_start",
		"text_delta",
		"text_delta",
		"text_delta",
		"text_end",
		"done",
	]);
	assert.deepEqual(deltas, [
		"The tool_call ",
		"worked; call:read ",
		"was fine.",
	]);
	assert.deepEqual(final, expected);
});

test("G10 stream: text that ends in a partial marker is released at the end", async () => {
	const { final } = await run(
		innerEvents([{ kind: "text", chunks: ["Look: <|tool"] }]),
	);
	assert.deepEqual(final.content, [{ type: "text", text: "Look: <|tool" }]);
	assert.equal(final.stopReason, "stop");
});

test("G11 stream: an unclosed call at the output limit stays text, stop reason length", async () => {
	const cut = OPENROUTER_CALL.slice(0, 40);
	const { final } = await run(
		innerEvents([{ kind: "text", chunks: ["Now:\n", cut] }], "length"),
	);
	assert.equal(final.stopReason, "length");
	assert.deepEqual(final.content, [{ type: "text", text: `Now:\n${cut}` }]);
});

test("G13: a structured tool call from the backend passes through unchanged", async () => {
	const events = innerEvents(
		[
			{ kind: "thinking", chunks: ["Need the file."] },
			{ kind: "text", chunks: ["Reading it."] },
			{
				kind: "tool",
				id: "call_abc",
				name: "read",
				args: { path: "README.md" },
			},
		],
		"toolUse",
	);
	const expected = (
		events.at(-1) as Extract<AssistantMessageEvent, { type: "done" }>
	).message;
	const { final, types } = await run(events);
	assert.deepEqual(
		types,
		events.map((e) => e.type),
	);
	assert.deepEqual(final, expected);
});

test("G13: a backend error passes through unchanged", async () => {
	const events = innerEvents([{ kind: "text", chunks: ["partial"] }], "error");
	const expected = (
		events.at(-1) as Extract<AssistantMessageEvent, { type: "error" }>
	).error;
	const { final, types } = await run(events);
	assert.equal(types.at(-1), "error");
	assert.deepEqual(final, expected);
});

test("G12 stream: an unknown tool name is passed on as the model wrote it", async () => {
	const text = '<|tool_call>call:sandbox{code:<|"|>ls<|"|>}<tool_call|>';
	const { final } = await run(innerEvents([{ kind: "text", chunks: [text] }]));
	assert.deepEqual(final.content, [
		{
			type: "toolCall",
			id: "gemma_1",
			name: "sandbox",
			arguments: { code: "ls" },
		},
	]);
	assert.equal(final.stopReason, "toolUse");
});
