# Security Policy

## Supported Versions

Security fixes are provided for the latest published npm package and the current
`main` branch. Older versions should be upgraded to the latest release.

## Reporting a Vulnerability

Please report suspected vulnerabilities privately through GitHub:

https://github.com/balcsida/pi-provider-litellm/security/advisories/new

Include enough detail to reproduce or understand the issue, such as affected
versions, configuration, impact, and a proof of concept if you have one. Do not
include real API keys, credentials, or other secrets.

Please do not disclose the issue publicly until it has been reviewed and a fix
or mitigation is available.

## What the extension touches

This is the map a security review needs: every host the extension contacts, every file it reads or writes, what it
listens on and the one process it can start. `tests/audit-map.test.ts` pins, for each source file, how many network
calls, disk writes, listeners and process starts it contains and which Node built-ins it imports, so a new one fails
the build until this section has been read against it. It does not check the URL inside an existing call.

The package has no runtime dependencies and no install scripts, and ships its TypeScript source unbundled (`src/`,
`README.md`, `LICENSE`). The source imports only Node built-ins and the packages Pi provides to extensions
(`@earendil-works/pi-ai`, `@earendil-works/pi-coding-agent`, `typebox`).

### Network

"The proxy" is the root stored with the active credential (`/login litellm`, `LITELLM_BASE_URL`, or a configured
alias). A request for a model is sent to the root of the credential in use, never to a URL taken from a stored model
or from the proxy's replies (see [Model host enforcement](README.md#model-host-enforcement)).

| Host | Requests | Source | When |
|---|---|---|---|
| The proxy | `GET /model/info`, `/v1/model/info`, `/v1/models`, `/model_group/info`, `/health` | `src/discover.ts` | Model discovery: startup, Pi's model refresh, `/login`, `/litellm-refresh` |
| The proxy | `GET /v1/responses/resp_version_probe` (only the version header of the reply is read) | `src/proxy-version.ts` | At most once per discovery, and only when a published model's behavior depends on the LiteLLM version |
| The proxy | `/v1/chat/completions`, `/v1/responses`, `/v1/messages` | Pi's built-in clients, set up in `src/provider.ts` | Each model request |
| The proxy | `POST /v1/images/generations`, `/v1/images/edits` | `src/images.ts` | An image request to an image route |
| The proxy | `POST /v1/systemone` | `src/classifiers.ts` | A classification request to a decision route |
| The proxy | `GET /key/info`, `/v2/user/info`, `/user/info`, `/team/info`, `/organization/list` | `src/budget.ts`, through `fetchJson` in `src/discover.ts` | Budget status (on by default): polls in a session with a UI, and `/litellm-budget` |
| The proxy | `GET /claude-code/marketplace.json`, `/v1/skills`; `POST` and `DELETE` under `/claude-code/plugins`, `DELETE /v1/skills/<id>` | `src/skills.ts` | Skills (off by default): the list before each agent turn, the rest only when the model calls a `litellm_skill_*` tool |
| The proxy | `POST /mcp` (one `initialize`) and `DELETE /mcp`; afterwards Pi's own MCP client talks to `/mcp` | `src/index.ts` | MCP (off by default): before each new registration |
| The proxy | `/.well-known/litellm-cli-auth` and the same-origin endpoints it names, `/sso/cli/start`, `/sso/cli/poll/<id>`, `/key/generate` | `src/index.ts` | `/login litellm`, and refreshing the token it issued |
| Your OIDC IdP | `<issuer>/.well-known/openid-configuration` and the https endpoints it names | `src/index.ts` | Only with [Direct OIDC login](README.md#direct-oidc-login) configured or an issuer entered at `/login`, and to refresh that login's token. Proxy headers and the proxy key are never sent to it |
| `oauth2.googleapis.com` | `POST /token` with the refresh token from your ADC file | `src/gcloud-token.ts` | Only with [Google ADC token auth](README.md#google-adc-token-auth) switched on |
| `models.dev` | `GET /api.json`, with no credential and no header of yours | `src/public-catalog.ts` | Only with `LITELLM_MODELS_DEV=1` |

The extension listens in one place: an HTTP server on `127.0.0.1` that receives the browser redirect of a login and is
closed when the login ends (`src/index.ts`).

Each model request carries Pi's session id as `x-litellm-session-id`, and a claim of your JWT as
`x-litellm-customer-id` only when `customerClaim` is configured. Nothing else about the session is added to a request.

`LITELLM_OFFLINE=1` or `LITELLM_DISCOVERY_TIMEOUT_MS=0` stops discovery, budget polls, the Skills fetch before each
turn and the MCP registration. Model requests still go to the proxy.

### Credentials

- Pi stores the credential in its `auth.json`. The extension reads it through Pi's `readStoredCredential`, hands a new
  login back to Pi to store, and writes no credential anywhere itself.
- The credential is sent as `Authorization: Bearer` to its own proxy root only. Custom headers (`LITELLM_HEADERS`, an
  alias's `headers`) go to the proxy only.
- Provider settings are read from the global agent directory, never from a project, so a cloned repository cannot point
  the provider at a proxy of its own.
- A plain `http://` root is refused unless it is a loopback host or you set `allowInsecureHttp`.

### Files

| Access | Path | Source | When |
|---|---|---|---|
| Read | `settings.json`, `models.json`, `models-store.json`, `auth.json` in Pi's agent directory | `src/index.ts`, `src/models-store.ts` | Startup and login |
| Read | `GOOGLE_APPLICATION_CREDENTIALS`, or gcloud's `application_default_credentials.json` | `src/gcloud-token.ts` | Only with Google ADC token auth switched on |
| Read | `config.yml` in omp's agent directory | `src/omp.ts` | Only under omp |
| Write | `litellm-models-dev.json` in Pi's agent directory | `src/public-catalog.ts` | Only with `LITELLM_MODELS_DEV=1` |

Nothing else is written. Discovered models are persisted by Pi (`models-store.json`), not by the extension.

### Processes

One call can start a process: the API key helper you configure (`LITELLM_API_KEY_HELPER`, or an `apiKey` that starts
with `!`). It runs through `execFileSync` without a shell, with a 10 second timeout, and `.cmd` / `.bat` files are
refused (`executeApiKeyCommand` in `src/index.ts`). Without a helper configured, the extension starts no process.

### What the proxy can do to your session

The proxy is trusted with more than model replies while these two features are on. Both are off until you set
`enabled: true` for them (`litellm.skills`, `litellm.mcp`) or `LITELLM_ENABLE_SKILLS=1` / `LITELLM_ENABLE_MCP=1`:

- Skills appends the names and descriptions of the proxy's skills to the system prompt before each turn, and
  gives the model tools that create and delete skills on the proxy.
- MCP registers the proxy's `/mcp` endpoint with Pi, so the proxy decides which tools exist, how they are described
  to the model and what they return.

### Minimal profile

Without any setting the extension does what a provider needs (login, model discovery and model requests) plus the
budget footer, which only reads spend and budget figures. To drop that too:

```bash
LITELLM_ENABLE_BUDGET=0 pi
```

or `"litellm": { "budget": { "enabled": false } }` in `~/.pi/agent/settings.json`.

Skills, MCP, a key helper, Google ADC, Direct OIDC and models.dev are each opt-in. Without them the extension contacts
only the proxy, starts no process and writes no file, and the proxy supplies model names, limits, prices and replies,
and nothing that reaches the system prompt or the tool list. Set `LITELLM_ENABLE_SKILLS=0 LITELLM_ENABLE_MCP=0` where a
settings file you do not control might turn them on: the variables override it.

### PiG port

The Go port in `pig/` (`pig-provider-litellm`) does the same things with the same settings, read from PiG's agent
directory (`~/.pig/agent`, or `PIG_CODING_AGENT_DIR`). Everything above applies to it, with these differences:

- It publishes no image or classifier models, so it never calls `/v1/images/*` or `/v1/systemone`.
- After each discovery it writes `litellm-model-policies.json` in the agent directory: per model, the request policy
  and backend family discovery derived, which PiG's model store cannot hold. It contains no credential.
- PiG builds it from source, so it has Go dependencies. The source imports only the Go standard library and two PiG
  packages, `github.com/Pi-in-Go/PiG/ai` and `github.com/Pi-in-Go/PiG/extensions/sdk`; the other entries in `go.mod`
  are PiG's own dependencies, pinned by `go.sum`. The npm package holds `extensions/`, `README.md` and `LICENSE`.

`pig/extensions/litellm/audit_map_test.go` pins those imports and, per source file, every call that sends a request,
listens, starts a process or writes to disk, the way `tests/audit-map.test.ts` does.

| What | Source | Covers |
|---|---|---|
| Requests to the proxy | `pig/extensions/litellm/internal/discover/fetch.go` | Discovery, the version probe and the budget endpoints |
| Requests to the proxy | PiG's built-in clients, through `pig/extensions/litellm/internal/bridge` | Each model request |
| Requests to the proxy | `pig/extensions/litellm/skills.go` | Skills |
| Requests to the proxy | `pig/extensions/litellm/mcp.go` | The MCP `initialize` check and the `DELETE` that ends its session |
| Requests to the proxy or your OIDC IdP | `pig/extensions/litellm/oauth.go` | `/login litellm` and token refresh |
| Requests to `oauth2.googleapis.com` | `pig/extensions/litellm/gcloud.go` | Google ADC token auth |
| Requests to `models.dev`, and the write of `litellm-models-dev.json` | `pig/extensions/litellm/internal/catalog/catalog.go` | Only with `LITELLM_MODELS_DEV=1` |
| Listener on `127.0.0.1` | `pig/extensions/litellm/oauth.go` | The browser redirect of a login |
| Process start | `pig/extensions/litellm/settings.go` (`executeAPIKeyCommand`) | The API key helper, without a shell, 10 second timeout |
| Write of `litellm-model-policies.json` | `pig/extensions/litellm/policies.go` | After each discovery |

### Verifying a release

Both packages are published by GitHub Actions from the same signed tag, with npm provenance:

```bash
# The provenance attestation npm holds for a version
npm view pi-provider-litellm@<version> dist.attestations --json
npm view pig-provider-litellm@<version> dist.attestations --json

# The tag signature, against the signers in this repository
git -c gpg.format=ssh -c gpg.ssh.allowedSignersFile=.github/release-allowed-signers verify-tag v<version>
```

`npm run supply-chain:guard` (part of `npm run check` and of every publish) rejects runtime dependencies, install
lifecycle scripts, non-registry dependency sources and any published file outside `src/`, `README.md` and `LICENSE`.
