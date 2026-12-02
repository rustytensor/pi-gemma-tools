/**
 * Gates for the codemode fix: a script whose last statement is a value gets `return`, so
 * its result reaches the model; every other script stays exactly as written.
 */

import assert from "node:assert/strict";
import { test } from "node:test";
import { addImplicitReturn, isGemmaModel } from "../src/codemode.ts";

const changed: [string, string, string][] = [
	[
		"C1: a lone await expression",
		'await tools.mcp__calculator__calculate({expression: "3*sqrt(3)"})',
		'return (await tools.mcp__calculator__calculate({expression: "3*sqrt(3)"}));',
	],
	["C1: with a semicolon", "await x();", "return (await x());"],
	[
		"C2: only the last statement",
		"const a = 1;\nawait f(a);",
		"const a = 1;\nreturn (await f(a));",
	],
	[
		"C2: no semicolons",
		"const a = 1\nawait f(a)",
		"const a = 1\nreturn (await f(a));",
	],
	[
		"C4: a return inside a nested function does not count",
		"const g = () => { return 1 };\ng()",
		"const g = () => { return 1 };\nreturn (g());",
	],
	[
		"C5: a single declared name is returned",
		"const r = await tools.x({});",
		"const r = await tools.x({});\nreturn r;",
	],
	["C5: let works too", "let r = 2", "let r = 2\nreturn r;"],
	[
		"C8: the options header stays first",
		'// @options: {"timeout_ms": 1000}\nawait f()',
		'// @options: {"timeout_ms": 1000}\nreturn (await f());',
	],
	[
		"C8: a trailing comment stays",
		"await f() // done",
		"return (await f()); // done",
	],
	[
		"C1: a sequence expression keeps its value",
		"a(), b()",
		"return (a(), b());",
	],
];

for (const [name, input, output] of changed) {
	test(name, () => assert.equal(addImplicitReturn(input), output));
}

const unchanged: [string, string][] = [
	["C3: a top-level return", "const r = await f();\nreturn r;"],
	["C3: a return inside a top-level block", "if (x) { return 1 }\nawait f()"],
	[
		"C3: a return inside a loop",
		"for (const a of b) { if (a) return a; }\nawait f()",
	],
	["C5: two declared names", "const a = 1, b = 2;"],
	["C5: destructuring", "const { a } = await f();"],
	["C5: a declaration without a value", "let r;"],
	["C6: the last statement is an if", "if (x) { await f() }"],
	["C6: the last statement is a loop", "for (const a of b) await f(a);"],
	["C6: the last statement is a function", "function g() { return 1 }"],
	["C7: a syntax error", "await f(("],
	["C7: empty", ""],
	["C7: only a comment", "// nothing"],
	["C9: console.log last", "const r = await f();\nconsole.log(r)"],
	["C9: console.error last", "console.error('x')"],
	["C9: text() last", "text(await f())"],
	["C9: image() last", "image(await f())"],
	["C9: store() last", "store('k', 1)"],
];

for (const [name, input] of unchanged) {
	test(name, () => assert.equal(addImplicitReturn(input), input));
}

test("C10: only Gemma 4 models get the fix", () => {
	assert.equal(
		isGemmaModel({ provider: "gemma", id: "openrouter/gemma-4-26b-a4b-it" }),
		true,
	);
	assert.equal(
		isGemmaModel({ provider: "openrouter", id: "google/gemma-4-26b-a4b-it" }),
		true,
	);
	assert.equal(
		isGemmaModel({
			provider: "lmstudio-test",
			id: "google/gemma-4-e4b-it-qat-q4_0-gguf/gemma-4-e4b_q4_0-it.gguf",
		}),
		true,
	);
	assert.equal(
		isGemmaModel({ provider: "openrouter", id: "google/gemma-3-27b-it" }),
		false,
	);
	assert.equal(
		isGemmaModel({ provider: "rental", id: "qwen/qwen3.8-flash-next" }),
		false,
	);
	assert.equal(isGemmaModel(undefined), false);
});

test("C11: a script over 1 MiB is left as is, within 1 s", () => {
	const big = `const a = "${"x".repeat(1 << 20)}";\nawait f(a)`;
	const started = performance.now();
	assert.equal(addImplicitReturn(big), big);
	assert.ok(performance.now() - started < 1000);
});
