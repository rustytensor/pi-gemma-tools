/**
 * Rewrites an assistant message stream so that Gemma 4 tool calls written as text become
 * real tool calls.
 *
 * Text is passed on as it arrives, except from the first `<|` onwards: that part is held
 * back until the text block ends, because it may be the start of a call. At the end of
 * the block the held text is parsed; recognised calls are removed from the text and
 * emitted as tool-call events, and the stop reason becomes `toolUse` so Pi runs them.
 * Messages without call markup, thinking, structured tool calls and errors pass through
 * unchanged.
 */

import type {
	AssistantMessage,
	AssistantMessageEvent,
	TextContent,
	ToolCall,
} from "@earendil-works/pi-ai";
import { extractCalls, resolveToolName } from "./gemma-calls.ts";

export interface RewriteOptions {
	/** Names of the tools offered in this request, for name resolution. */
	tools: readonly string[];
	/** Makes an id for a tool call taken from text. */
	newId: () => string;
}

const HOLD_FROM = "<|";

interface TextState {
	/** Everything the backend sent for this block. */
	full: string;
	/** Characters of `full` already passed on. */
	released: number;
	/** True once `HOLD_FROM` was seen: the rest waits for the end of the block. */
	holding: boolean;
	/** The block shown in the rewritten message, once text was passed on. */
	block?: TextContent;
	outIndex?: number;
	/** Set at the end of the block when calls were taken out of it. */
	cleaned?: string;
}

/** One content block of the rewritten message, in order. */
type Slot =
	| { kind: "inner"; index: number }
	| { kind: "text"; index: number; state: TextState }
	| { kind: "call"; block: ToolCall };

/**
 * Reads `inner` to its end and pushes the rewritten events. The last pushed event is
 * always the terminal `done` or `error` event, if `inner` produced one.
 */
export async function rewriteGemmaStream(
	inner: AsyncIterable<AssistantMessageEvent>,
	push: (event: AssistantMessageEvent) => void,
	options: RewriteOptions,
): Promise<void> {
	let out: AssistantMessage | undefined;
	const slots: Slot[] = [];
	const outIndexOf = new Map<number, number>();
	const texts = new Map<number, TextState>();

	const addSlot = (
		slot: Slot,
		block: AssistantMessage["content"][number],
	): number => {
		slots.push(slot);
		(out as AssistantMessage).content.push(block);
		return (out as AssistantMessage).content.length - 1;
	};

	const startText = (index: number, state: TextState): TextContent => {
		if (state.block) return state.block;
		const block: TextContent = { type: "text", text: "" };
		state.block = block;
		state.outIndex = addSlot({ kind: "text", index, state }, block);
		push({
			type: "text_start",
			contentIndex: state.outIndex,
			partial: out as AssistantMessage,
		});
		return block;
	};

	const release = (index: number, state: TextState, upTo: number): void => {
		if (upTo <= state.released) return;
		const delta = state.full.slice(state.released, upTo);
		// Leading whitespace waits for real text, so a block that turns out to hold only
		// a call never shows up as an empty paragraph.
		if (!state.block && delta.trim() === "") return;
		const block = startText(index, state);
		block.text += delta;
		state.released = upTo;
		push({
			type: "text_delta",
			contentIndex: state.outIndex as number,
			delta,
			partial: out as AssistantMessage,
		});
	};

	const releaseSafe = (index: number, state: TextState): void => {
		if (state.holding) return;
		const from = Math.max(0, state.released - HOLD_FROM.length + 1);
		const hold = state.full.indexOf(HOLD_FROM, from);
		if (hold !== -1) {
			state.holding = true;
			release(index, state, hold);
			return;
		}
		const partial = state.full.endsWith(HOLD_FROM.slice(0, 1)) ? 1 : 0;
		release(index, state, state.full.length - partial);
	};

	const endText = (index: number, state: TextState): void => {
		const { text, calls } = extractCalls(state.full);
		if (calls.length === 0) {
			// Nothing to rewrite: show the rest, whitespace included, exactly as sent.
			if (!state.block) startText(index, state);
			release(index, state, state.full.length);
			push({
				type: "text_end",
				contentIndex: state.outIndex as number,
				content: state.full,
				partial: out as AssistantMessage,
			});
			return;
		}
		state.cleaned = text;
		if (state.block || text !== "") {
			const block = startText(index, state);
			if (text.startsWith(block.text) && text.length > block.text.length) {
				const delta = text.slice(block.text.length);
				block.text = text;
				push({
					type: "text_delta",
					contentIndex: state.outIndex as number,
					delta,
					partial: out as AssistantMessage,
				});
			}
			block.text = text;
			push({
				type: "text_end",
				contentIndex: state.outIndex as number,
				content: text,
				partial: out as AssistantMessage,
			});
		}
		for (const call of calls) {
			const block: ToolCall = {
				type: "toolCall",
				id: options.newId(),
				name: resolveToolName(call.name, options.tools),
				arguments: call.arguments,
			};
			const contentIndex = addSlot({ kind: "call", block }, block);
			const partial = out as AssistantMessage;
			push({ type: "toolcall_start", contentIndex, partial });
			push({
				type: "toolcall_delta",
				contentIndex,
				delta: JSON.stringify(block.arguments),
				partial,
			});
			push({ type: "toolcall_end", contentIndex, toolCall: block, partial });
		}
	};

	const finalMessage = (message: AssistantMessage): AssistantMessage => {
		let addedCalls = false;
		const content: AssistantMessage["content"] = [];
		for (const slot of slots) {
			if (slot.kind === "call") {
				content.push(slot.block);
				addedCalls = true;
				continue;
			}
			const original = message.content[slot.index];
			if (!original) continue;
			if (
				slot.kind === "text" &&
				slot.state.cleaned !== undefined &&
				original.type === "text"
			) {
				content.push({ ...original, text: slot.state.cleaned });
			} else {
				content.push(original);
			}
		}
		const rewritten: AssistantMessage = { ...message, content };
		if (addedCalls && message.stopReason === "stop")
			rewritten.stopReason = "toolUse";
		return rewritten;
	};

	for await (const event of inner) {
		if (event.type === "error") {
			push(event);
			continue;
		}
		if (event.type === "start") {
			out = { ...event.partial, content: [] };
			push({ type: "start", partial: out });
			continue;
		}
		if (!out) continue;
		switch (event.type) {
			case "text_start":
				texts.set(event.contentIndex, {
					full: "",
					released: 0,
					holding: false,
				});
				break;
			case "text_delta": {
				const state = texts.get(event.contentIndex);
				if (!state) break;
				state.full += event.delta;
				releaseSafe(event.contentIndex, state);
				break;
			}
			case "text_end": {
				const state = texts.get(event.contentIndex);
				if (!state) break;
				state.full = event.content;
				endText(event.contentIndex, state);
				break;
			}
			case "thinking_start":
			case "toolcall_start": {
				const block = event.partial.content[event.contentIndex];
				if (!block) break;
				const outIndex = addSlot(
					{ kind: "inner", index: event.contentIndex },
					block,
				);
				outIndexOf.set(event.contentIndex, outIndex);
				push({ ...event, contentIndex: outIndex, partial: out });
				break;
			}
			case "thinking_delta":
			case "thinking_end":
			case "toolcall_delta":
			case "toolcall_end": {
				const outIndex = outIndexOf.get(event.contentIndex);
				if (outIndex === undefined) break;
				push({ ...event, contentIndex: outIndex, partial: out });
				break;
			}
			case "done": {
				const message = finalMessage(event.message);
				const reason = message.stopReason as Extract<
					typeof event.reason,
					string
				>;
				push({ type: "done", reason, message });
				break;
			}
		}
	}
}
