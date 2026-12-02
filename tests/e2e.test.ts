/**
 * End-to-end gates: the package loaded into a real Pi process in RPC mode, talking to a
 * fake OpenAI-compatible server that stands in for LM Studio and replays recorded
 * Gemma 4 output. No model runs.
 *
 * G15: the OpenRouter text call reaches Pi as a real call, the calculator runs, and its
 *      result goes back to the model in the next request.
 * C12: a codemode script without `return` (as Gemma 4 E4B wrote it) gets its result
 *      back to the model.
 */

import assert from "node:assert/strict";
import { type ChildProcess, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import {
	createServer,
	type IncomingMessage,
	type Server,
	type ServerResponse,
} from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const PROBE = fileURLToPath(new URL("fixtures/probe.ts", import.meta.url));
const FAKE_ID = "google/gemma-4-e4b-it-fake";
const OPENROUTER_CALL =
	'<|tool_call>call:mcp__calculator.calculator({expression:<|"|>3 * sqrt(3)<|"|>})<tool_call|>';
const RUN_TIMEOUT_MS = 60_000;

interface ChatRequest {
	messages: {
		role: string;
		content?: unknown;
		tool_calls?: { function: { name: string; arguments: string } }[];
	}[];
}

/** What the fake server answers: chosen per test from the request it receives. */
type Responder = (
	request: ChatRequest,
	index: number,
) => { content?: string; toolCall?: { name: string; args: string } };

let server: Server;
let baseUrl: string;
let responder: Responder = () => ({ content: "" });
const requests: ChatRequest[] = [];
let workDir: string;

function sse(res: ServerResponse, chunks: unknown[]): void {
	res.writeHead(200, { "content-type": "text/event-stream" });
	for (const chunk of chunks) res.write(`data: ${JSON.stringify(chunk)}\n\n`);
	res.end("data: [DONE]\n\n");
}

function chunk(delta: unknown, finish: string | null): unknown {
	return {
		id: "chatcmpl-fake",
		object: "chat.completion.chunk",
		created: 0,
		model: FAKE_ID,
		choices: [{ index: 0, delta, finish_reason: finish }],
		...(finish
			? { usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 } }
			: {}),
	};
}

async function readBody(req: IncomingMessage): Promise<string> {
	let body = "";
	for await (const part of req) body += part;
	return body;
}

before(async () => {
	workDir = mkdtempSync(
		join(process.env.PI_GEMMA_TEST_TMP ?? tmpdir(), "pi-gemma-e2e-"),
	);
	server = createServer(async (req, res) => {
		if (req.method === "GET" && req.url === "/v1/models") {
			res.writeHead(200, { "content-type": "application/json" });
			res.end(
				JSON.stringify({
					object: "list",
					data: [{ id: FAKE_ID }, { id: "google/gemma-4-e4b-it-mmproj.gguf" }],
				}),
			);
			return;
		}
		if (req.method === "POST" && req.url === "/v1/chat/completions") {
			const request = JSON.parse(await readBody(req)) as ChatRequest;
			requests.push(request);
			const answer = responder(request, requests.length - 1);
			if (answer.toolCall) {
				sse(res, [
					chunk({ role: "assistant", content: null }, null),
					chunk(
						{
							tool_calls: [
								{
									index: 0,
									id: "call_fake_1",
									type: "function",
									function: {
										name: answer.toolCall.name,
										arguments: answer.toolCall.args,
									},
								},
							],
						},
						null,
					),
					chunk({}, "tool_calls"),
				]);
			} else {
				sse(res, [
					chunk({ role: "assistant", content: answer.content ?? "" }, null),
					chunk({}, "stop"),
				]);
			}
			return;
		}
		res.writeHead(404).end();
	});
	await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
	baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
});

after(() => {
	server.close();
	rmSync(workDir, { recursive: true, force: true });
});

/** Runs one prompt in a fresh Pi process and waits until Pi has settled. */
async function runPi(
	prompt: string,
	extraArgs: string[],
): Promise<{ log: { name: string; params: unknown }[] }> {
	const log = join(workDir, `probe-${Date.now()}.jsonl`);
	writeFileSync(log, "");
	const agentDir = mkdtempSync(join(workDir, "agent-"));
	const child: ChildProcess = spawn(
		"pi",
		[
			"--mode",
			"rpc",
			"--no-session",
			"--agent-dir",
			agentDir,
			"-ne",
			"-ns",
			"--no-mcp",
			"-e",
			ROOT,
			"-e",
			PROBE,
			...extraArgs,
			"--model",
			`gemma/lmstudio/${FAKE_ID}`,
		],
		{
			cwd: workDir,
			env: {
				...process.env,
				PI_GEMMA_LMSTUDIO_URL: baseUrl,
				PI_GEMMA_PROBE_LOG: log,
			},
			stdio: ["pipe", "pipe", "pipe"],
		},
	);
	let stderr = "";
	child.stderr?.on("data", (d) => {
		stderr += d;
	});
	const settled = new Promise<void>((resolve, reject) => {
		const timer = setTimeout(
			() => reject(new Error(`Pi did not settle in time. stderr: ${stderr}`)),
			RUN_TIMEOUT_MS,
		);
		const lines = createInterface({
			input: child.stdout as NodeJS.ReadableStream,
		});
		lines.on("line", (line) => {
			let event: { type?: string; success?: boolean; error?: unknown };
			try {
				event = JSON.parse(line);
			} catch {
				return;
			}
			if (event.type === "response" && event.success === false) {
				clearTimeout(timer);
				reject(
					new Error(`Pi refused the prompt: ${JSON.stringify(event.error)}`),
				);
			}
			if (event.type === "agent_settled") {
				clearTimeout(timer);
				resolve();
			}
		});
		child.on("exit", (code) => {
			clearTimeout(timer);
			reject(new Error(`Pi exited with ${code}. stderr: ${stderr}`));
		});
	});
	child.stdin?.write(
		`${JSON.stringify({ id: "p1", type: "prompt", message: prompt })}\n`,
	);
	try {
		await settled;
	} finally {
		child.removeAllListeners("exit");
		child.kill();
	}
	const entries = readFileSync(log, "utf8")
		.split("\n")
		.filter(Boolean)
		.map((l) => JSON.parse(l) as { name: string; params: unknown });
	return { log: entries };
}

function toolResultText(request: ChatRequest | undefined): string {
	const tool = request?.messages.find((m) => m.role === "tool");
	return typeof tool?.content === "string"
		? tool.content
		: JSON.stringify(tool?.content ?? "");
}

test("G15: the OpenRouter text call runs the calculator and its result goes back", async () => {
	requests.length = 0;
	responder = (request) =>
		request.messages.some((m) => m.role === "tool")
			? { content: "It is about 5.196." }
			: { content: OPENROUTER_CALL };
	const { log } = await runPi("Evaluate 3*sqrt(3) with the calculator.", []);
	assert.deepEqual(log, [
		{
			name: "mcp__calculator__calculate",
			params: { expression: "3 * sqrt(3)" },
		},
	]);
	assert.equal(requests.length, 2);
	const replayed = requests[1]?.messages.find((m) => m.role === "assistant");
	assert.equal(
		replayed?.tool_calls?.[0]?.function.name,
		"mcp__calculator__calculate",
	);
	assert.match(toolResultText(requests[1]), /5\.196/);
});

test("C12: a codemode script without return gets its result back to the model", async () => {
	requests.length = 0;
	const code =
		'await tools.mcp__calculator__calculate({expression: "3 * sqrt(3)"})';
	responder = (request) =>
		request.messages.some((m) => m.role === "tool")
			? { content: "Done." }
			: { toolCall: { name: "codemode", args: JSON.stringify({ code }) } };
	const { log } = await runPi("Use codemode to evaluate 3*sqrt(3).", [
		"-e",
		"builtin:codemode",
		"--tools",
		"+codemode",
	]);
	assert.deepEqual(log, [
		{
			name: "mcp__calculator__calculate",
			params: { expression: "3 * sqrt(3)" },
		},
	]);
	assert.equal(requests.length, 2);
	assert.match(toolResultText(requests[1]), /5\.196/);
});
