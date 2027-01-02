# pig-provider-litellm

Go port of the [LiteLLM provider extension](https://github.com/balcsida/pi-provider-litellm#readme) for [PiG](https://github.com/Pi-in-Go/PiG). It
registers the same `litellm` native provider (plus aliases from settings and from the `LITELLM_PROVIDERS`,
`LITELLM_PROVIDERS_JSON` and `LITELLM_PROVIDER_<NAME>_*` environment variables, as in the root README), discovers
models from your LiteLLM proxy, and adds LiteLLM MCP, Skill Hub, budget status and Google ADC support.

## Relation to the TypeScript extension

The TypeScript extension in `../src` is the specification; `extensions/litellm` ports its behavior (see
[PORTING.md](https://github.com/balcsida/pi-provider-litellm/blob/main/pig/PORTING.md)). Both use the same configuration, so one setup works for Pi and PiG:

- the `litellm` settings block (`providers`, `mcp`, `budget`, `skills`),
- every `LITELLM_*` environment variable,
- the `auth.json` entries (`oauth` and `api_key`).

PiG reads them from its own agent directory (`~/.pig/agent`, or `PIG_CODING_AGENT_DIR`) instead of Pi's. See the
[root README](https://github.com/balcsida/pi-provider-litellm#readme) for the settings reference.

## Install

Install from npm:

```bash
pig install npm:pig-provider-litellm
```

Or install from the repository:

```bash
pig install 'git:https://github.com/balcsida/pi-provider-litellm.git#subdirectory=pig'
```

Try it from a checkout without installing:

```bash
pig -e ./pig/extensions/litellm
```

### Fused binary

`litellm-example.yaml` is a Piglet that compiles the extension into a single PiG binary
(`build.extensionRealization: fused`):

```bash
pig piglet build pig/litellm-example.yaml --format binary --out ./pig-litellm
./pig-litellm --version
```

The first build downloads the PiG source and needs a Go toolchain (`pig setup go`).

## Configuration

Besides the `LITELLM_*` variables and the `litellm` block of `settings.json`, providers can be configured in
`models.json` in the PiG agent directory (`providers.litellm` for the default provider, `litellm.providers.<name>`
for aliases). It is read as JSONC like PiG's own reader (BOM, `//` comments, trailing commas) and wins per field
over `settings.json`; only providers are taken from it.

A `models.json` `providers.<providerId>.modelOverrides.<modelId>` entry with `contextWindow` / `maxTokens` sets the
limits of every route backed by that model, ahead of the proxy's figure and the catalog, and
`LITELLM_TRUST_PROXY_LIMITS=1` makes a deployment's explicit `max_input_tokens` / `max_output_tokens` win over the
catalog; both behave as in the root README. `<providerId>` is the Pi provider whose catalog entry identifies the
backend (`openai-codex` for a `chatgpt/` deployment), not the LiteLLM provider label.

## Security

The source imports only the Go standard library and PiG's `ai` and `extensions/sdk` packages, and the package is
published by GitHub Actions from a signed tag with npm provenance.
[SECURITY.md](https://github.com/balcsida/pi-provider-litellm/blob/main/SECURITY.md#pig-port) lists every host the
extension contacts, every file it reads or writes, the one process it can start, and how to verify a release; a test
fails when the source gains a network call, disk write, listener, process start or dependency.

Skills and MCP are off until `litellm.skills.enabled` / `litellm.mcp.enabled` is `true` (or `LITELLM_ENABLE_SKILLS=1` /
`LITELLM_ENABLE_MCP=1`), as in the TypeScript extension; before 6.0.0 both were on. See
[Optional LiteLLM features](https://github.com/balcsida/pi-provider-litellm#optional-litellm-features).

## Known PiG 0.9.5 issues

### Requires PiG 0.9.5 or later

PiG 0.9.5 moved its Go module from `github.com/MichaelKinsy/PiG` to `github.com/Pi-in-Go/PiG`, and this extension
imports the new path. PiG compiles a Go extension against the host's own SDK and ignores the SDK pin in the
extension's `go.mod`, so PiG 0.9.0 and earlier cannot load it (`has no func Extension() *sdk.Extension factory`);
keep `pig-provider-litellm` 4.10.0 on those. When the extension fails to build, `--list-models` exits 0 and prints
only `No models available`; `-p` and `pig install --validate-only --json` report the build error.

### Reasoning models without an effort carrier crash model selection

When discovery finds a reasoning model but no evidence of a transmissible effort level (for example a Claude route
served over Chat Completions without `reasoning_effort_levels`), it emits a thinking-level map that denies every
level, exactly as the TypeScript extension does. PiG 0.9.5 then panics while selecting that model
(`coding/model.go:252`, `thinkingMaxLevelForEntry` indexes the last element of an empty list), whether through
`--model` or `/model`. Pi tolerates the same model. Until PiG guards the empty list, pick a route that declares its
effort levels, or route the model through the Messages API.

## Development

```bash
cd pig/extensions/litellm
gofmt -l .            # must print nothing
go vet ./...
go test -race ./...

cd ../../tools/mockproxy && go test ./...
pig package validate ./pig --json   # from the repository root
```

`tools/mockproxy` is a fake LiteLLM proxy for end-to-end checks without network:

```bash
(cd pig/tools/mockproxy && go run . -key test-key -addr 127.0.0.1:48417) &
export PIG_CODING_AGENT_DIR=$(mktemp -d) LITELLM_BASE_URL=http://127.0.0.1:48417 LITELLM_API_KEY=test-key
pig -e ./pig/extensions/litellm --list-models
pig -e ./pig/extensions/litellm --model litellm/mock-chat -p "say hi"
```

Repeat the prompt with `mock-responses` and `mock-claude`; the mock logs `POST /v1/responses` and `POST /v1/messages`
when each model reaches its own protocol's endpoint.

The mock also plays the proxy's SSO endpoints (`-sso cli|pkce|paste`), and `pig/tools/login-smoke/login-smoke.mts`
drives `/login litellm` through a real terminal against them:

```bash
(cd pig/tools/mockproxy && go run . -key test-key -addr 127.0.0.1:48417 -sso cli) &
PIG_BIN=pig LITELLM_BASE_URL=http://127.0.0.1:48417 LOGIN_SMOKE_MODE=cli npx tsx pig/tools/login-smoke/login-smoke.mts
```

`LOGIN_SMOKE_MODE` is `cli`, `pkce`, `paste` or `apikey`. It needs a PiG with the login fixes described above.

The `PiG` GitHub workflow runs these checks on every push and pull request.
