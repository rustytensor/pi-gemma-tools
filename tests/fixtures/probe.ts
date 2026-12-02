/**
 * Test extension: stand-ins for the loadout calculator tools. Each call is appended as
 * one JSON line to the file named by PI_GEMMA_PROBE_LOG, so the end-to-end test can see
 * exactly which tool Pi ran and with which arguments.
 */

import { appendFileSync } from "node:fs";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const EXPRESSION = {
	type: "object",
	properties: {
		expression: { type: "string", description: "Expression to evaluate." },
	},
	required: ["expression"],
	additionalProperties: false,
} as const;

export default function (pi: ExtensionAPI): void {
	for (const [name, answer] of [
		["mcp__calculator__calculate", "3*sqrt(3) ≈ 5.19615242270663"],
		["mcp__calculator__calculus", "calculus result"],
	] as const) {
		pi.registerTool({
			name,
			label: name,
			description: `Test stand-in for ${name}.`,
			parameters: EXPRESSION,
			async execute(_id: string, params: { expression: string }) {
				const log = process.env.PI_GEMMA_PROBE_LOG;
				if (log) appendFileSync(log, `${JSON.stringify({ name, params })}\n`);
				return {
					content: [{ type: "text" as const, text: answer }],
					details: {},
				};
			},
		});
	}
}
