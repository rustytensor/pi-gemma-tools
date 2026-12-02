/**
 * Gates for the parser of Gemma 4's native call syntax and for tool name resolution.
 *
 * Recorded model outputs live in tests/cases/gemma-calls.json; the other cases are
 * written here with the result they must give.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { extractCalls, LIMITS, resolveToolName } from "../src/gemma-calls.ts";

interface RecordedCase {
	gate: string;
	source: string;
	raw_output: string;
	expected_text: string;
	expected_tool_calls: { name: string; arguments: Record<string, unknown> }[];
}

const cases = JSON.parse(
	readFileSync(new URL("cases/gemma-calls.json", import.meta.url), "utf8"),
) as RecordedCase[];

for (const c of cases) {
	test(`${c.gate}: ${c.source}`, () => {
		const result = extractCalls(c.raw_output);
		assert.deepEqual(result.calls, c.expected_tool_calls);
		assert.equal(result.text, c.expected_text);
	});
}

const CALCULATOR_TOOLS = [
	"read",
	"bash",
	"mcp__calculator__calculate",
	"mcp__calculator__solve",
	"mcp__calculator__calculus",
	"mcp__calculator__matrix",
	"mcp__calculator__constant",
	"mcp__calculator__statistics",
	"mcp__calculator__convert_units",
];

test("G6: the OpenRouter call name resolves to the calculator tool Pi offers", () => {
	assert.equal(
		resolveToolName("mcp__calculator.calculator", CALCULATOR_TOOLS),
		"mcp__calculator__calculate",
	);
});

test("G7: numbers, booleans, null, lists, nested objects and an empty object", () => {
	const raw =
		'<|tool_call>call:t{a:1,b:-2.5,c:1e3,d:true,e:false,f:null,g:[1,<|"|>x<|"|>,[true]],h:{i:{j:<|"|>k<|"|>}},l:{},m:[]}<tool_call|>';
	assert.deepEqual(extractCalls(raw).calls, [
		{
			name: "t",
			arguments: {
				a: 1,
				b: -2.5,
				c: 1000,
				d: true,
				e: false,
				f: null,
				g: [1, "x", [true]],
				h: { i: { j: "k" } },
				l: {},
				m: [],
			},
		},
	]);
	assert.deepEqual(
		extractCalls("<|tool_call>call:list_projects{}<tool_call|>").calls,
		[{ name: "list_projects", arguments: {} }],
	);
	assert.deepEqual(
		extractCalls("<|tool_call>call:list_projects({})<tool_call|>").calls,
		[{ name: "list_projects", arguments: {} }],
	);
});

test("G7: strings keep newlines, quotes, braces and commas as they are", () => {
	const body = 'line 1\n  "quoted" {braces}, [brackets]: colon\\n';
	const raw = `<|tool_call>call:write{path:<|"|>a.txt<|"|>,content:<|"|>${body}<|"|>}<tool_call|>`;
	assert.deepEqual(extractCalls(raw).calls, [
		{ name: "write", arguments: { path: "a.txt", content: body } },
	]);
});

test("G7: whitespace around keys, values and the brackets is allowed", () => {
	const raw =
		'<|tool_call>call:bash ( { command : <|"|>ls -la<|"|> , timeout : 30 } ) <tool_call|>';
	assert.deepEqual(extractCalls(raw).calls, [
		{ name: "bash", arguments: { command: "ls -la", timeout: 30 } },
	]);
});

test("G8: two calls in order, text before a call kept word for word", () => {
	const raw =
		'I will look first.\n<|tool_call>call:read{path:<|"|>a.md<|"|>}<tool_call|><|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>';
	const result = extractCalls(raw);
	assert.equal(result.text, "I will look first.");
	assert.deepEqual(result.calls, [
		{ name: "read", arguments: { path: "a.md" } },
		{ name: "bash", arguments: { command: "ls" } },
	]);
});

test("G10: prose that mentions call: or tool_call gives no call", () => {
	for (const prose of [
		"The tool_call failed, so call:read was not made.",
		"Use the syntax call:name{...} inside the tool_call markers.",
		"A literal <tool_call|> on its own.",
		'call:read{path:<|"|>a<|"|>}',
	]) {
		const result = extractCalls(prose);
		assert.deepEqual(result.calls, [], prose);
		assert.equal(result.text, prose);
	}
});

test("G11: an unclosed call or broken arguments are kept as text", () => {
	for (const raw of [
		'<|tool_call>call:read{path:<|"|>a.md<|"|>}',
		'<|tool_call>call:read{path:<|"|>a.md}<tool_call|>',
		"<|tool_call>call:read{path a.md}<tool_call|>",
		"<|tool_call>call:{path:1}<tool_call|>",
		"<|tool_call>call:read{path:1,}<tool_call|>x",
		"<|tool_call>read{path:1}<tool_call|>",
	]) {
		const result = extractCalls(raw);
		assert.deepEqual(result.calls, [], raw);
		assert.equal(result.text, raw);
	}
});

test("G11: a broken call does not stop a good one after it", () => {
	const raw =
		'<|tool_call>call:read{path}<tool_call|><|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>';
	const result = extractCalls(raw);
	assert.deepEqual(result.calls, [
		{ name: "bash", arguments: { command: "ls" } },
	]);
	assert.equal(result.text, "<|tool_call>call:read{path}<tool_call|>");
});

test("G12: names are resolved only when exactly one offered tool fits", () => {
	const tools = [
		"read",
		"bash",
		"write",
		"mcp__web__web_search",
		"mcp__web__fetch_url",
		"noodle_memory_search",
	];
	assert.equal(resolveToolName("read", tools), "read");
	assert.equal(resolveToolName("functions.read", tools), "read");
	assert.equal(resolveToolName("default_api.bash", tools), "bash");
	assert.equal(
		resolveToolName("mcp__web.web_search", tools),
		"mcp__web__web_search",
	);
	assert.equal(resolveToolName("web.fetch_url", tools), "mcp__web__fetch_url");
	// Unknown or ambiguous names stay as the model wrote them, so Pi reports them.
	assert.equal(resolveToolName("calculator", tools), "calculator");
	assert.equal(resolveToolName("mcp__web.search", tools), "mcp__web.search");
	assert.equal(resolveToolName("search", tools), "search");
	assert.equal(resolveToolName("rea", tools), "rea");
});

test("G14: arguments over the size limit are refused and kept as text", () => {
	const big = "x".repeat(LIMITS.maxArgsChars + 1);
	const raw = `<|tool_call>call:write{content:<|"|>${big}<|"|>}<tool_call|>`;
	const started = performance.now();
	const result = extractCalls(raw);
	assert.ok(performance.now() - started < 1000);
	assert.deepEqual(result.calls, []);
	assert.equal(result.text, raw);
});

test("G14: nesting deeper than the limit is refused without a crash", () => {
	const depth = LIMITS.maxDepth + 1;
	const raw = `<|tool_call>call:t{a:${"[".repeat(depth)}${"]".repeat(depth)}}<tool_call|>`;
	const result = extractCalls(raw);
	assert.deepEqual(result.calls, []);
	assert.equal(result.text, raw);
	const ok = LIMITS.maxDepth - 1;
	assert.equal(
		extractCalls(
			`<|tool_call>call:t{a:${"[".repeat(ok)}${"]".repeat(ok)}}<tool_call|>`,
		).calls.length,
		1,
	);
});

test("G14: 10,000 markers in one message: the first calls only, within 1 s", () => {
	const one = '<|tool_call>call:bash{command:<|"|>ls<|"|>}<tool_call|>';
	const raw = one.repeat(10_000);
	const started = performance.now();
	const result = extractCalls(raw);
	assert.ok(performance.now() - started < 1000, "took too long");
	assert.equal(result.calls.length, LIMITS.maxCalls);
	assert.equal(result.text, one.repeat(10_000 - LIMITS.maxCalls));
});

test("G14: 10,000 unclosed markers finish within 1 s", () => {
	const raw = "<|tool_call>call:bash{command:".repeat(10_000);
	const started = performance.now();
	const result = extractCalls(raw);
	assert.ok(performance.now() - started < 1000, "took too long");
	assert.deepEqual(result.calls, []);
	assert.equal(result.text, raw);
});
