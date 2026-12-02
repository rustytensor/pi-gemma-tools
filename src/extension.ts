/**
 * pi-gemma-tools: working tool calls for Google Gemma 4 in Pi.
 *
 * Registers the provider `gemma` with Gemma 4 models served by OpenRouter and, when it
 * runs, by LM Studio. Each request goes to the real backend through Pi's own
 * OpenAI-compatible implementation; the response stream is then rewritten so that tool
 * calls Gemma wrote as text in its native syntax become real tool calls (see stream.ts).
 *
 * For every Gemma 4 model, whichever provider serves it, codemode scripts that end in a
 * value without returning it get that value returned (see codemode.ts).
 *
 * Environment:
 *   PI_GEMMA_LMSTUDIO_URL  LM Studio's OpenAI-compatible endpoint
 *                          (default http://127.0.0.1:1234/v1); "off" skips discovery.
 */

import { randomUUID } from "node:crypto";
import {
	type Api,
	type AssistantMessageEventStream,
	type Context,
	createAssistantMessageEventStream,
	getCurrentTools,
	type Model,
	openAICompletionsApi,
	type SimpleStreamOptions,
	type TranscriptContext,
} from "@earendil-works/pi-ai/compat";
import type {
	ExtensionAPI,
	ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { addImplicitReturn, isGemmaModel } from "./codemode.ts";
import { rewriteGemmaStream } from "./stream.ts";

const PROVIDER = "gemma";
const API = "gemma-tools";
const DEFAULT_LMSTUDIO_URL = "http://127.0.0.1:1234/v1";
const DISCOVERY_TIMEOUT_MS = 1500;
const LMSTUDIO_DEFAULT_CONTEXT = 32768;

type Backend =
	| { kind: "openrouter"; id: string }
	| { kind: "lmstudio"; id: string; baseUrl: string };

interface GemmaModel {
	id: string;
	name: string;
	backend: Backend;
	reasoning: boolean;
	input: ("text" | "image")[];
	cost: {
		input: number;
		output: number;
		cacheRead: number;
		cacheWrite: number;
	};
	contextWindow: number;
	maxTokens: number;
}

/** Gemma 4 models on OpenRouter; prices and limits as OpenRouter lists them. */
const OPENROUTER_MODELS: GemmaModel[] = [
	{
		id: "openrouter/gemma-4-26b-a4b-it",
		name: "Gemma 4 26B A4B via OpenRouter (tool fix)",
		backend: { kind: "openrouter", id: "google/gemma-4-26b-a4b-it" },
		reasoning: true,
		input: ["text", "image"],
		cost: { input: 0.04704, output: 0.16954, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 262144,
		maxTokens: 32768,
	},
	{
		id: "openrouter/gemma-4-31b-it",
		name: "Gemma 4 31B via OpenRouter (tool fix)",
		backend: { kind: "openrouter", id: "google/gemma-4-31b-it" },
		reasoning: true,
		input: ["text", "image"],
		cost: { input: 0.1, output: 0.34, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 65536,
		maxTokens: 32768,
	},
];

/** Set when a session starts; OpenRouter requests resolve their model and key through it. */
let registry: ExtensionContext["modelRegistry"] | undefined;

export default async function (pi: ExtensionAPI): Promise<void> {
	const models = [...OPENROUTER_MODELS, ...(await discoverLmStudio())];
	const byId = new Map(models.map((m) => [m.id, m]));

	pi.registerProvider(PROVIDER, {
		name: "Gemma 4 (tool fix)",
		baseUrl: DEFAULT_LMSTUDIO_URL,
		// Real credentials are resolved per backend in streamGemma.
		apiKey: "gemma-tools",
		api: API,
		models: models.map(
			({ id, name, reasoning, input, cost, contextWindow, maxTokens }) => ({
				id,
				name,
				reasoning,
				input,
				cost,
				contextWindow,
				maxTokens,
			}),
		),
		streamSimple: (model, context, options) =>
			streamGemma(byId.get(model.id), model, context, options),
	});

	pi.on("session_start", (_event, ctx) => {
		registry = ctx.modelRegistry;
	});

	pi.on("tool_call", (event, ctx) => {
		if (event.toolName !== "codemode" || !isGemmaModel(ctx.model)) return;
		const input = event.input as { code?: unknown };
		if (typeof input.code === "string")
			input.code = addImplicitReturn(input.code);
	});
}

/** Sends the request to the model's backend and rewrites the response stream. */
function streamGemma(
	entry: GemmaModel | undefined,
	model: Model<Api>,
	context: TranscriptContext,
	options?: SimpleStreamOptions,
): AssistantMessageEventStream {
	const stream = createAssistantMessageEventStream();
	(async () => {
		try {
			if (!entry) throw new Error(`Unknown Gemma model: ${model.id}`);
			const inner = openBackend(entry, model, context, options);
			const tools = getCurrentTools(context.messages).map((tool) => tool.name);
			await rewriteGemmaStream(inner, (event) => stream.push(event), {
				tools,
				newId: () => `call_${randomUUID().replaceAll("-", "").slice(0, 24)}`,
			});
			stream.end();
		} catch (error) {
			stream.push({
				type: "error",
				reason: "error",
				error: {
					role: "assistant",
					content: [],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 0,
						output: 0,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 0,
						cost: {
							input: 0,
							output: 0,
							cacheRead: 0,
							cacheWrite: 0,
							total: 0,
						},
					},
					stopReason: "error",
					errorMessage: error instanceof Error ? error.message : String(error),
					timestamp: Date.now(),
				},
			});
			stream.end();
		}
	})();
	return stream;
}

function openBackend(
	entry: GemmaModel,
	model: Model<Api>,
	context: TranscriptContext,
	options?: SimpleStreamOptions,
): AssistantMessageEventStream {
	const { apiKey: _placeholder, ...rest } = options ?? {};
	if (entry.backend.kind === "openrouter") {
		if (!registry)
			throw new Error(
				"pi-gemma-tools: no session yet, so the OpenRouter key is not available.",
			);
		const physical = registry.find("openrouter", entry.backend.id);
		if (!physical)
			throw new Error(
				`OpenRouter does not list ${entry.backend.id} in Pi's catalog.`,
			);
		// Pi's registry resolves the OpenRouter key and applies the provider's settings.
		return registry.streamSimple(physical, context as unknown as Context, rest);
	}
	const physical: Model<"openai-completions"> = {
		...(model as Model<Api>),
		id: entry.backend.id,
		api: "openai-completions",
		baseUrl: entry.backend.baseUrl,
	};
	return openAICompletionsApi().streamSimple(physical, context, {
		...rest,
		apiKey: "lm-studio",
	});
}

/** Lists the Gemma 4 chat models LM Studio offers; none when it is not running. */
async function discoverLmStudio(): Promise<GemmaModel[]> {
	const setting = process.env.PI_GEMMA_LMSTUDIO_URL ?? DEFAULT_LMSTUDIO_URL;
	if (setting === "off") return [];
	const baseUrl = setting.replace(/\/+$/, "");
	try {
		const listed = (await fetchJson(`${baseUrl}/models`)) as {
			data?: { id?: unknown }[];
		};
		const ids = (listed.data ?? [])
			.map((m) => m.id)
			.filter(
				(id): id is string =>
					typeof id === "string" && /gemma-4/i.test(id) && !/mmproj/i.test(id),
			);
		const contexts = await lmStudioContextLengths(baseUrl);
		return ids.map((id) => ({
			id: `lmstudio/${id}`,
			name: `${displayName(id)} via LM Studio (tool fix)`,
			backend: { kind: "lmstudio", id, baseUrl },
			reasoning: false,
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
			contextWindow: contexts.get(id) ?? LMSTUDIO_DEFAULT_CONTEXT,
			maxTokens: 8192,
		}));
	} catch {
		return [];
	}
}

/** Context lengths from LM Studio's own REST API, where it offers one. */
async function lmStudioContextLengths(
	baseUrl: string,
): Promise<Map<string, number>> {
	const lengths = new Map<string, number>();
	try {
		const root = baseUrl.replace(/\/v1$/, "");
		const listed = (await fetchJson(`${root}/api/v0/models`)) as {
			data?: {
				id?: unknown;
				loaded_context_length?: unknown;
				max_context_length?: unknown;
			}[];
		};
		for (const m of listed.data ?? []) {
			const length = m.loaded_context_length ?? m.max_context_length;
			if (typeof m.id === "string" && typeof length === "number" && length > 0)
				lengths.set(m.id, length);
		}
	} catch {
		// Older LM Studio versions and other servers have no such API; the default applies.
	}
	return lengths;
}

async function fetchJson(url: string): Promise<unknown> {
	const response = await fetch(url, {
		signal: AbortSignal.timeout(DISCOVERY_TIMEOUT_MS),
	});
	if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
	return response.json();
}

/** "google/gemma-4-e4b-it-qat-q4_0-gguf/gemma-4-e4b_q4_0-it.gguf" becomes "Gemma 4 E4B". */
function displayName(id: string): string {
	const size = /gemma-4-([a-z0-9]+(?:-a\d+b)?)/i.exec(id)?.[1];
	return size ? `Gemma 4 ${size.toUpperCase().replace("-", " ")}` : id;
}
