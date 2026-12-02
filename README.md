# pi-gemma-tools

Working tool calls for Google Gemma 4 in [Pi](https://pi.dev).

Gemma 4 has its own tool-call syntax:

```
<|tool_call>call:read{path:<|"|>README.md<|"|>}<tool_call|>
```

Most backends turn this into a normal tool call. Some, OpenRouter among them, now and
then pass it on as plain text instead; Pi then sees an answer with no tool call, ends the
turn and shows the raw syntax. Gemma 4 also tends to write codemode scripts such as
`await tools.mcp__calculator__calculate({...})` without `return`, so the script's result
never reaches it.

This package fixes both:

- **Text calls become real calls.** The provider `gemma` sends each request through Pi's
  own OpenAI-compatible implementation and rewrites the response: calls written as text
  are taken out of the text, turned into tool calls, and the stop reason becomes
  `toolUse`, so Pi runs them as usual. Arguments in Gemma's syntax (`<|"|>` strings,
  bare keys, numbers, booleans, null, lists, nested objects) are parsed exactly; anything
  that does not match stays text. A tool name Gemma made up, such as
  `mcp__calculator.calculator`, is mapped to the one offered tool it clearly means
  (`mcp__calculator__calculate`); unknown names are passed on so Pi reports them.
- **Codemode results are kept.** For every Gemma 4 model, whichever provider serves it,
  a codemode script with no top-level `return` whose last statement is a value gets that
  value returned. Scripts that return, print or end in anything else are left alone.

Responses that already contain proper tool calls pass through unchanged.

## Models

Pick them with `/model` or `--model`:

| Model | Backend |
|---|---|
| `gemma/openrouter/gemma-4-26b-a4b-it` | OpenRouter `google/gemma-4-26b-a4b-it`, with your OpenRouter key from Pi |
| `gemma/openrouter/gemma-4-31b-it` | OpenRouter `google/gemma-4-31b-it` |
| `gemma/lmstudio/<id>` | every Gemma 4 chat model LM Studio lists when Pi starts |

LM Studio is looked up at `http://127.0.0.1:1234/v1`. Set `PI_GEMMA_LMSTUDIO_URL` to use
another address, or to `off` to skip it. When LM Studio is not running, its entries are
simply absent.

## Install

```
pi install ${REPO}
```

where `${REPO}` is this repository's folder. Pi loads it in place, so a `git pull` and a
`/reload` pick up changes. Run `npm install` in the folder once first: the codemode fix
uses `acorn`.

## Development

```
npm install
npm test           # unit gates plus end-to-end gates (needs `pi` on PATH, runs no model)
npm run typecheck
npm run lint
```

The end-to-end gates start Pi in RPC mode against a fake OpenAI-compatible server that
replays recorded Gemma 4 output. Recorded outputs used as gates are in
`tests/cases/gemma-calls.json`, each with its source. `PI_GEMMA_TEST_TMP` sets where the
end-to-end gates put their temporary files (default: the system temp folder).
