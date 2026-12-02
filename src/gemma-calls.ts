/**
 * Parser for Google Gemma 4's native tool-call syntax.
 *
 * Gemma 4 writes a tool call as
 *
 *     <|tool_call>call:NAME{key:<|"|>text<|"|>,count:3,flags:[true,false]}<tool_call|>
 *
 * where `<|"|>` is the string quote, keys are bare words, and the argument object is
 * sometimes wrapped in round brackets: `call:NAME({...})`. Backends that know the syntax
 * turn it into structured tool calls; some (OpenRouter, for one) occasionally pass it on
 * as plain text instead. `extractCalls` takes such text apart into the calls and the
 * text around them.
 *
 * The parser is strict: anything that does not match the syntax exactly is left in the
 * text unchanged, so prose about tool calls is never mistaken for one. Work is bounded
 * by `LIMITS` so that hostile or runaway output cannot stall the stream.
 */

export const CALL_OPEN = "<|tool_call>";
export const CALL_CLOSE = "<tool_call|>";
const QUOTE = '<|"|>';
const PREFIX = "call:";
/** An empty thinking channel Gemma sometimes leaves in its text when thinking is off. */
const EMPTY_THOUGHT = /<\|channel>thought\s*<channel\|>/g;

export const LIMITS = {
	/** Calls taken from one message; later markers stay in the text. */
	maxCalls: 64,
	/** Characters between the call's opening and closing bracket. */
	maxArgsChars: 1 << 20,
	/** Nesting of objects and lists inside the arguments. */
	maxDepth: 32,
} as const;

/** A JSON value, as the argument syntax can express it. */
export type JsonValue =
	| string
	| number
	| boolean
	| null
	| JsonValue[]
	| JsonObject;
export type JsonObject = { [key: string]: JsonValue };

export interface ParsedCall {
	name: string;
	arguments: JsonObject;
}

export interface ExtractResult {
	/** The text with every recognised call removed (trimmed when a call was found). */
	text: string;
	calls: ParsedCall[];
}

/** Raised inside the parser for any input that does not match the syntax. */
class SyntaxMismatch extends Error {}

const NAME = /[A-Za-z_][\w.-]*/y;
const KEY = /[A-Za-z_$][\w$.-]*/y;
const NUMBER = /-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?/y;
const LITERAL = /(?:true|false|null)(?![\w$])/y;
const JSON_STRING = /"(?:[^"\\\n]|\\.)*"/y;

/**
 * One pass over a text: positions of every string quote are found once, so that an
 * unclosed quote costs a binary search instead of a scan to the end of the text.
 */
class Parser {
	private pos = 0;
	private readonly quotes: number[] = [];
	private readonly src: string;

	constructor(src: string) {
		this.src = src;
		for (
			let i = src.indexOf(QUOTE);
			i !== -1;
			i = src.indexOf(QUOTE, i + QUOTE.length)
		) {
			this.quotes.push(i);
		}
	}

	/** Parses one call whose opening marker starts at `start`; returns its end and the call. */
	parseCall(start: number): { end: number; call: ParsedCall } {
		this.pos = start + CALL_OPEN.length;
		this.skipSpace();
		if (!this.src.startsWith(PREFIX, this.pos)) throw new SyntaxMismatch();
		this.pos += PREFIX.length;
		const name = this.match(NAME);
		this.skipSpace();
		const wrapped = this.src[this.pos] === "(";
		if (wrapped) {
			this.pos++;
			this.skipSpace();
		}
		if (this.src[this.pos] !== "{") throw new SyntaxMismatch();
		const bodyStart = this.pos;
		const args = this.parseObject(1, bodyStart);
		if (this.pos - bodyStart > LIMITS.maxArgsChars) throw new SyntaxMismatch();
		this.skipSpace();
		if (wrapped) {
			if (this.src[this.pos] !== ")") throw new SyntaxMismatch();
			this.pos++;
			this.skipSpace();
		}
		if (!this.src.startsWith(CALL_CLOSE, this.pos)) throw new SyntaxMismatch();
		return {
			end: this.pos + CALL_CLOSE.length,
			call: { name, arguments: args },
		};
	}

	private parseValue(depth: number, bodyStart: number): JsonValue {
		this.skipSpace();
		if (this.pos - bodyStart > LIMITS.maxArgsChars) throw new SyntaxMismatch();
		const ch = this.src[this.pos];
		if (this.src.startsWith(QUOTE, this.pos))
			return this.parseQuoted(bodyStart);
		if (ch === '"') return JSON.parse(this.match(JSON_STRING)) as string;
		if (ch === "{") return this.parseObject(depth + 1, bodyStart);
		if (ch === "[") return this.parseList(depth + 1, bodyStart);
		LITERAL.lastIndex = this.pos;
		if (LITERAL.test(this.src))
			return JSON.parse(this.match(LITERAL)) as boolean | null;
		return Number(this.match(NUMBER));
	}

	private parseQuoted(bodyStart: number): string {
		const open = this.pos;
		const close = this.nextQuote(open + QUOTE.length);
		if (close === -1 || close - bodyStart > LIMITS.maxArgsChars)
			throw new SyntaxMismatch();
		this.pos = close + QUOTE.length;
		return this.src.slice(open + QUOTE.length, close);
	}

	private parseObject(depth: number, bodyStart: number): JsonObject {
		if (depth > LIMITS.maxDepth) throw new SyntaxMismatch();
		this.expect("{");
		const result: JsonObject = {};
		this.skipSpace();
		if (this.src[this.pos] === "}") {
			this.pos++;
			return result;
		}
		for (;;) {
			this.skipSpace();
			const key = this.parseKey(bodyStart);
			this.skipSpace();
			this.expect(":");
			// Own property even for keys such as "__proto__".
			Object.defineProperty(result, key, {
				value: this.parseValue(depth, bodyStart),
				enumerable: true,
				writable: true,
				configurable: true,
			});
			this.skipSpace();
			if (this.src[this.pos] === ",") {
				this.pos++;
				continue;
			}
			this.expect("}");
			return result;
		}
	}

	private parseList(depth: number, bodyStart: number): JsonValue[] {
		if (depth > LIMITS.maxDepth) throw new SyntaxMismatch();
		this.expect("[");
		const result: JsonValue[] = [];
		this.skipSpace();
		if (this.src[this.pos] === "]") {
			this.pos++;
			return result;
		}
		for (;;) {
			result.push(this.parseValue(depth, bodyStart));
			this.skipSpace();
			if (this.src[this.pos] === ",") {
				this.pos++;
				continue;
			}
			this.expect("]");
			return result;
		}
	}

	private parseKey(bodyStart: number): string {
		if (this.src.startsWith(QUOTE, this.pos))
			return this.parseQuoted(bodyStart);
		if (this.src[this.pos] === '"')
			return JSON.parse(this.match(JSON_STRING)) as string;
		return this.match(KEY);
	}

	/** First quote at or after `from`, or -1. */
	private nextQuote(from: number): number {
		let lo = 0;
		let hi = this.quotes.length;
		while (lo < hi) {
			const mid = (lo + hi) >> 1;
			if ((this.quotes[mid] as number) < from) lo = mid + 1;
			else hi = mid;
		}
		return lo < this.quotes.length ? (this.quotes[lo] as number) : -1;
	}

	private match(re: RegExp): string {
		re.lastIndex = this.pos;
		const m = re.exec(this.src);
		if (!m) throw new SyntaxMismatch();
		this.pos += m[0].length;
		return m[0];
	}

	private expect(ch: string): void {
		if (this.src[this.pos] !== ch) throw new SyntaxMismatch();
		this.pos++;
	}

	private skipSpace(): void {
		while (
			this.pos < this.src.length &&
			/\s/.test(this.src[this.pos] as string)
		)
			this.pos++;
	}
}

/** Takes every well-formed Gemma 4 call out of `text`, in order, up to `LIMITS.maxCalls`. */
export function extractCalls(text: string): ExtractResult {
	if (!text.includes(CALL_OPEN))
		return { text: stripEmptyThought(text), calls: [] };
	const parser = new Parser(text);
	const calls: ParsedCall[] = [];
	const kept: string[] = [];
	let copied = 0;
	let at = text.indexOf(CALL_OPEN);
	while (at !== -1 && calls.length < LIMITS.maxCalls) {
		let next = at + CALL_OPEN.length;
		try {
			const { end, call } = parser.parseCall(at);
			kept.push(text.slice(copied, at));
			calls.push(call);
			copied = end;
			next = end;
		} catch (error) {
			if (!(error instanceof SyntaxMismatch || error instanceof SyntaxError))
				throw error;
		}
		at = text.indexOf(CALL_OPEN, next);
	}
	kept.push(text.slice(copied));
	const rest = stripEmptyThought(kept.join(""));
	return { text: calls.length > 0 ? rest.trim() : rest, calls };
}

function stripEmptyThought(text: string): string {
	return text.includes("<|channel>") ? text.replace(EMPTY_THOUGHT, "") : text;
}

/** Common prefixes shorter than this are not taken as the same tool name. */
const MIN_STEM = 6;
const NAMESPACE_PREFIXES = ["functions.", "default_api.", "tools.", "api."];

/**
 * Maps the tool name Gemma wrote to a tool Pi offers. An exact name wins; otherwise the
 * name is tried without a namespace prefix, with `.` as the MCP separator `__`, and by
 * its last segment. A name is changed only when exactly one offered tool fits, so an
 * unknown name reaches Pi as written and Pi tells the model it does not exist.
 */
export function resolveToolName(
	name: string,
	offered: readonly string[],
): string {
	const tools = new Set(offered);
	if (tools.has(name)) return name;

	const bare = NAMESPACE_PREFIXES.reduce(
		(n, p) => (n.startsWith(p) ? n.slice(p.length) : n),
		name,
	);
	const dot = bare.lastIndexOf(".");
	const segment = dot === -1 ? bare : bare.slice(dot + 1);
	for (const candidate of [bare, bare.replaceAll(".", "__"), segment]) {
		if (tools.has(candidate)) return candidate;
	}

	const bySuffix = offered.filter((tool) => tool.endsWith(`__${segment}`));
	if (bySuffix.length === 1) return bySuffix[0] as string;

	// "server.tool" with a tool name that is close but not exact, such as
	// mcp__calculator.calculator for mcp__calculator__calculate.
	if (dot === -1) return name;
	const server = bare.slice(0, dot).replaceAll(".", "__");
	for (const prefix of [`${server}__`, `mcp__${server}__`]) {
		const scored = offered
			.filter((tool) => tool.startsWith(prefix))
			.map((tool) => ({
				tool,
				score: commonPrefix(tool.slice(prefix.length), segment),
			}))
			.sort((a, b) => b.score - a.score);
		const [best, second] = scored;
		if (best && best.score >= MIN_STEM && best.score > (second?.score ?? 0))
			return best.tool;
	}
	return name;
}

function commonPrefix(a: string, b: string): number {
	let i = 0;
	while (i < a.length && i < b.length && a[i] === b[i]) i++;
	return i;
}
