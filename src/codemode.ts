/**
 * Keeps the result of a codemode script that forgot to return it.
 *
 * Pi's codemode tool runs a script as the body of an async function, so only `return`,
 * `text()` and `console` output reach the model. Gemma 4 often writes a script such as
 * `await tools.mcp__calculator__calculate({...})` and then sees an empty result. When a
 * script has no top-level `return` and ends in a value, `addImplicitReturn` returns that
 * value. Any other script is left exactly as written.
 */

import { type Node, parse } from "acorn";

/** Scripts larger than this are left alone rather than parsed. */
const MAX_SCRIPT_CHARS = 1 << 20;
/** Calls that already produce output; returning their `undefined` would add nothing useful. */
const OUTPUT_CALLS = new Set(["text", "image", "store"]);

type AnyNode = Node & Record<string, unknown>;

/** True for Google Gemma 4 models, whichever provider serves them. */
export function isGemmaModel(
	model: { provider: string; id: string } | undefined,
): boolean {
	return model !== undefined && /gemma-4/i.test(model.id);
}

/** Returns `code` with its final value returned, or `code` unchanged. */
export function addImplicitReturn(code: string): string {
	if (code.length > MAX_SCRIPT_CHARS) return code;
	let program: AnyNode;
	try {
		program = parse(code, {
			ecmaVersion: "latest",
			sourceType: "script",
			allowAwaitOutsideFunction: true,
			allowReturnOutsideFunction: true,
		}) as unknown as AnyNode;
	} catch {
		return code;
	}
	const body = program.body as AnyNode[];
	const last = body.at(-1);
	if (!last || containsTopLevelReturn(program)) return code;

	if (last.type === "ExpressionStatement") {
		const expression = last.expression as AnyNode;
		if (producesOutput(expression)) return code;
		const value = code.slice(expression.start, expression.end);
		return `${code.slice(0, last.start)}return (${value});${code.slice(last.end)}`;
	}
	if (last.type === "VariableDeclaration") {
		const declarations = last.declarations as AnyNode[];
		const only = declarations[0];
		if (declarations.length !== 1 || !only?.init) return code;
		const id = only.id as AnyNode;
		if (id.type !== "Identifier") return code;
		return `${code}\nreturn ${id.name as string};`;
	}
	return code;
}

/** Whether a `return` exists outside any nested function. */
function containsTopLevelReturn(node: AnyNode): boolean {
	if (node.type === "ReturnStatement") return true;
	if (
		node.type === "FunctionDeclaration" ||
		node.type === "FunctionExpression" ||
		node.type === "ArrowFunctionExpression"
	) {
		return false;
	}
	for (const value of Object.values(node)) {
		if (Array.isArray(value)) {
			for (const child of value)
				if (isNode(child) && containsTopLevelReturn(child)) return true;
		} else if (isNode(value) && containsTopLevelReturn(value)) {
			return true;
		}
	}
	return false;
}

function isNode(value: unknown): value is AnyNode {
	return (
		typeof value === "object" &&
		value !== null &&
		typeof (value as { type?: unknown }).type === "string"
	);
}

/** `console.*(...)`, `text(...)`, `image(...)` and `store(...)`, awaited or not. */
function producesOutput(expression: AnyNode): boolean {
	const call =
		expression.type === "AwaitExpression"
			? (expression.argument as AnyNode)
			: expression;
	if (call.type !== "CallExpression") return false;
	const callee = call.callee as AnyNode;
	if (callee.type === "Identifier")
		return OUTPUT_CALLS.has(callee.name as string);
	if (callee.type === "MemberExpression") {
		const object = callee.object as AnyNode;
		return object.type === "Identifier" && object.name === "console";
	}
	return false;
}
