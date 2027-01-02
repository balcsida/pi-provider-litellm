# Agent Notes

## Project Shape

- This package is a Pi extension that registers a `litellm` provider from `src/index.ts`.
- Source is TypeScript ESM under `src/`; tests are Vitest specs under `tests/`.
- Build output is `dist/`; do not edit generated output by hand or publish it.
- Git and npm installs load `./src/index.ts` through `package.json` `pi.extensions`.
- Node support starts at `>=22.19.0`; GitHub workflows currently run Node `26.5.0`, and CI's `minimum` job the oldest.
- Dev dependencies track Pi `1.12.0` and `peerDependencies` are `>=1.4.0`, the first Pi with image input for
  classifiers. Pi installs packages without resolving peers, so the `VERSION` check at the top of the extension factory
  enforces that floor (read through a namespace import, so a Pi without `VERSION` still reaches it); change both
  together. Use newer Pi APIs only in ways Pi 1.4.0 ignores or feature-detects, and do not import runtime symbols its
  `pi-ai` or `pi-coding-agent` lacks.
- Pi 0.99 persists models of every type in `models-store.json`; `refreshModels` narrows stored models to chat models
  before reading chat-only fields.

## PiG Port

- `pig/` holds the Go port for PiG (the Go reimplementation of Pi): the factory extension in `pig/extensions/litellm`,
  a mock LiteLLM proxy in `pig/tools/mockproxy`, the PiG package manifest and an example fused Piglet. Read
  `pig/PORTING.md` before touching it; it records the design decisions, the port map, the conventions and the PiG
  0.9.5 issues that remain (the empty thinking-level crash, the SDK pin PiG ignores, a silent build failure).
  `pig/README.md` is the user-facing documentation.
- The Go module depends on `github.com/Pi-in-Go/PiG` (`github.com/MichaelKinsy/PiG` up to 0.9.0) and its
  `extensions/sdk` at the same version as the `pig` binary in use; bump both together.
- Verify with `go test -race ./...` in `pig/extensions/litellm`, `pig package validate ./pig`, and the live smoke
  against the mock proxy described in `pig/PORTING.md` (`.github/workflows/pig.yml` runs the same steps).
- Behavior changes to the TypeScript extension need the same change in the Go port, and both test suites stay
  derived from the same Vitest cases and `tests/fixtures`.

## omp

- `src/omp.ts` is the entry point for omp (oh-my-pi), named by `omp.extensions` in `package.json`, which omp prefers over
  `pi.extensions`. Pi never loads it. It reuses the settings, login, refresh and discovery code of `src/index.ts`.
- omp resolves `@earendil-works/*` to its own packages, which lack some of Pi's exports, and one missing named import
  keeps the whole extension from loading. In every module `src/omp.ts` reaches, import such symbols through a namespace
  (`createProvider`, the protocol factories, the catalog functions) and leave them uncalled there.
- Read the built-in catalog only through `src/pi-catalog.ts`: under omp it converts omp's catalog to Pi's shape, without
  which Claude routes would lose native Messages.
- All per-request work belongs in the provider's `stream`: it picks the host from the credential, never from a model row
  (omp caches rows for hours), resolves a configured key each time (omp only ever sees `CONFIGURED_KEY`), and applies
  the headers, `prepareLiteLLMRequestPayload` and the billed cost.
- omp's packages are not a dependency, so its types are declared by hand and nothing checks them. Verify with a real omp:
  `.github/workflows/omp.yml` runs `scripts/chat-smoke.sh` with one; raise its `OMP_VERSION` with
  `OMP_FLOOR` in mind.

## Commands

- Use `npm ci` when reinstalling dependencies from the lockfile.
- Use `npm test` for the full test suite.
- Use `npm test -- tests/<file>.test.ts` for a focused Vitest run.
- Use `npm run probe:proxy -- --snapshot <fixture> [--src <worktree>]` for snapshot probing, or `npm run probe:proxy -- --live --base-url $LITELLM_DEV_BASE_URL --max-requests 100` for the bounded live matrix. Live Chat probes pass through the same discovered request policy as Pi.
- Use `npm run check` before committing code changes; it runs Biome, typecheck, tests, and the package-content guard.
- Use `npm run clean && npm run build` when changing exported/runtime code.
- Use `npm run supply-chain:guard` and `npm pack --dry-run` when package contents, dependency policy, or release packaging change.

## Discovery And Credentials

- Model discovery lives in `src/discover.ts`; pure deployment-group reduction lives in `src/model-groups.ts`.
- Shared thinking-level definitions and map intersection live in `src/thinking-levels.ts`.
- Prefer `/model/info` for rich metadata. LiteLLM serves the same list at `/v1/model/info`, which `fetchModelInfoRows`
  asks only when the first is not answered by LiteLLM or is refused, for a reverse proxy that forwards only `/v1/` (it
  may answer the rest with a 404, a 503 or a web page). Keep that order: a key's `allowed_routes` can name `/model/info`
  alone. Use `/v1/models` as the fallback only when neither path has the list (401, 403, 404, or a body that is not
  LiteLLM's), or it has no entries (some virtual keys see an empty list), never for a server error, which would store
  bare models over good ones; after a non-empty list, also query `/v1/models` only to expand wildcard routes. The Go
  port mirrors it.
- Drop a paused deployment (`model_info.blocked: true`, LiteLLM's own `is True` test, v1.87.0+) before grouping
  (`isPaused`): the router never serves it, `/v1/models` hides a route whose every deployment is paused, and
  `/model/info` still lists it. It is no evidence for chat, image or decision routes; the Go port mirrors it.
- LiteLLM routing groups (`group_name` plus the Router `models` list) are callable names listed by `/v1/models` and
  `/model_group/info`, but never by `/model/info`; `/model_group/info` also lists key and team aliases and team public
  model names. Request it alongside wildcard expansion and, once that is done, publish a row only when its id is not
  already an `/model/info` route, a paused route, a wildcard route, or matched by one, and `/v1/models` lists it for the
  same credential: LiteLLM answers a `proxy_admin` caller with every group on the proxy, whatever the key's team may
  call. Reuse the wildcard expansion's `/v1/models` reply; otherwise request it only when a row is left to check, and
  publish no row when it is denied, malformed or unreachable. Skip rows whose `providers` include `a2a`: they are the
  key's A2A agents, which `/model/info` never lists. The endpoint is best effort: a denial, a failed request or a
  malformed 200 body leaves discovery unchanged. A row is merged across deployments (max limits and top-level
  input/output rates, OR capabilities, union of endpoints, the last member's `supported_openai_params`) and names no
  member, so LiteLLM's values are applied as reported with a once-per-route, verbose-only diagnostic
  (`LITELLM_VERBOSE_DISCOVERY=1`) that they can be wider than an individual deployment. The max limits are a deliberate
  exception to the group minimum of the limit precedence below, which has no per-member figure to work from here. Chat
  Completions unless the endpoint union omits it and includes `/v1/responses` (or the row declares `mode: "responses"`
  with no endpoint list, which older LiteLLM releases omit); `max_input_tokens` / `max_output_tokens` with the default
  limits as fallback; image input from `supports_vision`; reasoning only with the `reasoning_effort` carrier. A
  `supported_reasoning_efforts` list answers every level like `reasoning_effort_levels`; without one, `off` and the
  standard levels stay implicit and `xhigh`/`max` are denied, as for a deployment with no level evidence. A GPT-5.5+
  member cannot be ruled out, so a Chat row with the carrier sets `litellmPolicy.dropToolReasoning` unless the proxy
  reports `TOOL_REASONING_BRIDGE_FLOOR` (v1.100.3) or later: from that release LiteLLM's Chat handler sends an `openai`
  or `azure` GPT-5.4+ or GPT-6 tool request that carries an effort through Responses itself (GPT-5.4 to 5.x from
  v1.82.2), recognizing the model by deployment name. Input and output prices come from the top-level field or every
  `deployment_pricing` entry (widest rate); cache prices come from every entry, one that omits a cache price taking its
  own input rate as `inputRateCachePrice` does (LiteLLM reports no top-level cache rate). The ` (incomplete metadata)`
  marker applies. A fully paused wildcard also suppresses ids it would match. The Go port mirrors it.
- Treat `model_name` as a public route group, not backend evidence. Resolve backend identity from
  `model_info.base_model` before `litellm_params.model`; treat `custom_llm_provider` as provider evidence. LiteLLM
  prepends a `custom_llm_provider` to a configured `litellm_params.model` whose first segment differs
  (`_get_llm_provider`), so that segment is model namespace (`openai/gpt-4o` on OpenRouter, `Qwen/Qwen3-32B` on
  `hosted_vllm`), equivalent to `<provider>/org/model`. A non-generic provider that conflicts with the
  `model_info.base_model` or public-route prefix still withholds identity, bar the `accounts` model-path segment; never
  reinterpret those as a namespace. Reduce every deployment before choosing
  transport, capabilities, limits, prices, or catalog authority; never shallow-merge duplicate route rows.
- `model_info.pricing_provider` (LiteLLM v1.109.0+) is the operator naming the catalog whose rows price a deployment,
  so `resolveCatalogProvider` returns it ahead of every inference, including the conflicts that otherwise withhold an
  identity (a deployment id equal to another provider's catalog key, such as `baseten/zai-org/GLM-5.2` routed through
  `custom_llm_provider: openai`). A conflict withholds the identity in `resolveBackendIdentity` before that helper is
  reached, so `resolveModelInfoCatalog` re-reads the row without its `custom_llm_provider` to get the bare model id the
  declared catalog is keyed by; without that the declared provider never prices the rows it exists for. It settles the
  catalog only, so the identity stays withheld for family and routing, and `routesOnlyThrough` must keep ignoring it.
  LiteLLM itself falls back to `custom_llm_provider` when it is unset. The Go port mirrors it.
- Keep catalog lookup provider-aware. Unqualified or conflicting identities must not scan every Pi provider catalog.
- `supported_endpoints` pins transport except for `azure_ai` deployments on a proxy older than LiteLLM v1.103.0 or of
  unknown version. Those releases bridge them to Chat Completions regardless of that cost-map list, so they take
  Responses only from an explicit `mode: "responses"`. Keep `scripts/probe-proxy.ts` `protocolPrediction` in step
  with `supportsResponses` in `src/discover.ts`.
- Claude routed through `azure_ai` (Azure AI Foundry: `model_info.litellm_provider: azure_ai`, or `isAzureAiDeployment`
  for a deployment LiteLLM reports as `anthropic` through `base_model`) takes native Messages only when
  `litellm_params.model` contains `claude` (LiteLLM picks its native config by that name alone) and the proxy reports
  v1.80.12 or later (`AZURE_AI_MESSAGES_FLOOR`; v1.80.10 and v1.80.11 send `api-key` where Azure wants `x-api-key`,
  earlier releases bridge to Chat). `publishesVersionGatedBehavior` probes for it only when the group would be
  published on Messages at that floor.
- When the version was asked for and could not be read, `reportUnreadProxyVersion` names the routes that keep the
  conservative fallback, once per route and process like the other route diagnostics. A readable version below a floor
  is not reported. Collect the routes where the probe is decided, so the warning and the probe cannot disagree.
- `toLiteLLMApi` (`protocols.ProxyAPI` in Go) maps a model's API to the protocol the proxy serves: the three LiteLLM APIs, plus Pi's `azure-openai-responses` as `openai-responses`. The stored-model restore, `filterModels` and the stream guard all go through it, so an Azure catalog API never selects Azure URLs or auth against the proxy; any other API stays rejected. The startup seed reader (`src/models-store.ts`, `models_store.go`) stays strict: a store holding such an entry is discovered again instead of seeded.
- Version-gated workarounds read the proxy version through `src/proxy-version.ts`. An unknown version satisfies no
  floor, so every gate fails toward the workaround, and a pre-release orders before the release it names. Probe only
  when a published deployment's outcome depends on the version (`publishesVersionGatedBehavior`), at most once per
  discovery: the probe draws an error reply, so an unconditional one would add a failed request to every operator's
  logs. A listed deployment is not yet a published one: a withheld group publishes nothing, and a wildcard route
  publishes nothing until `/v1/models` expands it, so its probe waits for the expansion. A `/model_group/info` row is
  mapped first, and only one that comes out dropping tool-request reasoning asks, so the probe and the unread-version
  warning follow the published model. `scripts/probe-proxy.ts`
  reuses `DiscoveryResult.proxyVersion` and never probes. The version is proxy-supplied; keep only the parsed numbers
  and never print the raw header.
- Image routes live in `src/images.ts`, outside the chat reducer: a `/model/info` group becomes a `litellm-images` image
  model only when every deployment reports the same image mode, `image_generation` or `image_edit` (never from
  `/v1/models`, `/health`, or a wildcard). Image input needs every deployment to list `/v1/images/edits` in
  `supported_endpoints` or be `image_edit`; a request with images then goes there as multipart, with `onPayload` seeing
  the text fields only and `fetch` writing the content type. Requests use the credential's root like chat, return base64 blocks only (backend image URLs are never
  fetched), and prefer the `x-litellm-response-cost` header over the token-rate estimate. The PiG bridge cannot map
  `GenerateImages`, so the Go port withholds these groups (see `pig/PORTING.md`).
- Decision routes live in `src/classifiers.ts`, outside the chat reducer too: a `/model/info` group becomes a
  `litellm-decisions` classifier model only when every deployment is a decision deployment by LiteLLM's own rule, with a
  declared `supported_endpoints` list deciding alone (it must list `/v1/systemone` or `/v1/decisions`) and the mode
  (`evaluation` or `decisions`) deciding only without one; never from `/v1/models`, `/health`, or a wildcard. A chat
  route that lists `/v1/decisions` is published as both. Requests post System One bodies (`bool` questions travel as
  `noul`) to the credential's root at `/v1/systemone` and prefer the `x-litellm-response-cost` header like images; the
  request helpers are shared with `src/images.ts`. Image input is published only when every deployment's declared
  routing (`routesOnlyThrough`) names an adapter in `IMAGE_ADAPTER_FLOORS` whose floor the proxy version meets: LiteLLM
  decides per decisions adapter (`supports_images` in `litellm/llms/<provider>/decisions/transformation.py`), never per
  model, `/model/info` reports nothing about it, and a proxy with `drop_params` set drops an image it cannot pass on and
  still answers from the state alone. So list an adapter only when it takes images for every model (not `nace`, which
  decides per model, `litellm_proxy`, which forwards to a proxy this one cannot see, or `openrouter`), and
  keep the table in step with LiteLLM releases. `typesafe` refuses an `images` list and takes named `assets` with the
  `typesafe-danger-zone-images` header, without which `drop_params` drops them, so it has its own table
  (`ASSET_ADAPTER_FLOORS`), its routes carry `litellmImageAssets`, and a group mixing the two forms stays text-only. `classifierImagesAwaitProxyVersion` makes such a group ask for the
  version when nothing has yet, and `reportUnreadClassifierVersion` names it when the version is unreadable. `classify`
  refuses, before any request, whatever LiteLLM could drop: an image for a text-only model, more than 4 images, a type
  other than PNG, JPEG or WebP (the tightest adapter limits, and Pi's own for System One data URLs), and data that is
  not base64. The PiG bridge cannot map `Classify`, so the Go port withholds these groups as well (see
  `pig/PORTING.md`).
- Evidence-free `/v1/models` and wholly health-only `/health` groups take protocol and presentation metadata from
  the bounded Pi catalog lookup. `openai-responses` selects Responses; other or missing catalog APIs select Chat.
  A health-only row mixed with deployment details grants no catalog authority to that group.
- ` (no metadata)` is the evidence-free fallback cache enrichment marker. Reduced `/model/info` groups and health
  groups with deployment details use ` (incomplete metadata)`, which remains ineligible for route-name enrichment.
- Per-deployment limit precedence: a Pi `models.json` `modelOverrides` entry for the catalog model (read from
  `catalogAuthority`, so only under unanimous authority) → the router's explicit figure versus the catalog figure
  (minimum by default, router-first under `LITELLM_TRUST_PROXY_LIMITS=1`) → default; the group minimum applies last.
  The Go port must mirror it.
- A deployment's missing router cache-write price is zero only with evidence the backend bills none: its own catalog
  entry's `cacheWrite` of `0` (read without catalog authority too; a nonzero one keeps the price unknown), otherwise
  DeepSeek family evidence. No other family qualifies: Claude, GPT-5.6+, MiniMax, Nova and Qwen bill cache writes.
- After that, a cache price the router omits is the deployment's explicit input price (`inputRateCachePrice`), the
  rate LiteLLM v1.103.0+ bills it at (zero before, so never an understatement): cache read unless the deployment's own
  catalog entry prices one, cache write only with no catalog write price and no family evidence, since Claude and
  GPT-5.6+ bill writes above input. The Go port mirrors it.
- Keep `LITELLM_OFFLINE` and `LITELLM_DISCOVERY_TIMEOUT_MS` behavior compatible with README docs.
- `/litellm-refresh` is the explicit refresh that Pi's `PI_OFFLINE` otherwise blocks. It passes `allowNetwork: true`
  but keeps the `LITELLM_OFFLINE=1` and zero-timeout gates, and models.dev stays off under `PI_OFFLINE`; do not widen it
  past the configured proxies.
- Skills and MCP are opt-in (`isFeatureEnabled`): they run only with `enabled: true` in their `settings.json` block or
  `LITELLM_ENABLE_SKILLS=1` / `LITELLM_ENABLE_MCP=1`, because they let the proxy add text to the system prompt and tools
  to the session. The budget footer stays on unless `enabled` is `false`. A new feature that gives the proxy a way into
  the prompt or the tool list starts off too, and `SECURITY.md` "What the extension touches" lists it; the Go port
  mirrors the defaults.
- Provider config is read from `models.json` and `settings.json`, merged per field with `models.json` winning. `models.json` takes the default provider from Pi's native `providers.litellm` slot and aliases from `litellm.providers.<name>`; `settings.json` keeps `litellm.providers.<name>` for both. Only `providers` is taken from `models.json`, so `skills`/`mcp`/`budget` stay settings.json-only (the `LITELLM_ENABLE_SKILLS`, `LITELLM_ENABLE_MCP` and `LITELLM_ENABLE_BUDGET` environment variables can override the block) and a provider block there cannot switch a feature off. Both files are read from the global agent dir only — never a project-level copy, which is what stops a cloned repository pointing this provider at a proxy of its own.
- Pi reads the native `providers.litellm` slot too and composes it over the registered provider: it rewrites every model's `baseUrl` to the bare value (the request guard and `filterModels` restore `/v1`), validates the fields it knows (`headers` must be an object), and rejects a `models.json` with no top-level `providers`. Only a real `ModelRuntime` exercises that layer; `createPi()` skips it.
- Stored Pi `/login litellm` credentials take precedence over `LITELLM_API_KEY` and over a configured `apiKey`; Google ADC likewise outranks a configured `apiKey` for the default provider, except the native slot's: Pi resolves that `apiKey` itself and passes it to `resolve` as the credential, so it reaches the stored-first branch and outranks ADC. Keep `resolveApiKeyAuth`'s stored-first branch ahead of the `definition.apiKeyConfig` fallback when touching either.
- Bump `LITELLM_DISCOVERY_VERSION` (and its pin in `tests/backend-identity.test.ts`) whenever discovery adds or changes persisted model metadata such as a `litellmPolicy` field. Pi keeps a same-version stored entry over what startup discovery just proved, so older caches would otherwise mask the change.
- Pi stores discovered models in `models-store.json`; models.dev enrichment is opt-in with `LITELLM_MODELS_DEV=1` and
  uses `litellm-models-dev.json` with a 28-day cache window under the Pi agent dir. When it is off, discovery must not
  read that cache either.
- Pi owns discovered-model persistence in `models-store.json`; this extension does not write a model cache. Legacy `litellm-models.json` model caches are ignored and never deleted. `litellm-models-dev.json` is the models.dev cache and is refreshed in place.
- Direct OIDC login (`litellm.providers.<name>.oidc`, for the default provider and aliases, from the global settings
  files only and never the environment, `LITELLM_PROVIDERS_JSON` included; without it, an issuer and client ID
  entered at `/login litellm` or offered again from the stored credential; persisted flow `oidc_pkce`) talks only to
  that IdP: it sends nothing to the proxy, never derives the IdP from proxy metadata, never sends
  `LITELLM_HEADERS` or provider headers to the IdP, uses `redirect: "manual"` with any 3xx a failure, and reports only
  an OAuth error code matching `^[a-z_]{1,64}$` or an HTTP status. Its refresh branch must stay ahead of the `!command`
  fallthrough so an IdP refresh token is never executed. The proxy, not Pi, verifies the id_token signature.
- `oidc.deviceCode: true` swaps the loopback redirect for the RFC 8628 device grant (same `oidc_pkce` credential and
  refresh). It stays settings-only and off by default because a device code can be phished: never offer it at the
  login prompt, never fall back to it, and never show `verification_uri_complete`. The IdP's `interval` is a minimum
  wait with no upper bound, so honor a larger one instead of polling faster, and every transient failure doubles the
  wait, which covers the connection timeout RFC 8628 requires to slow polling. The Go port mirrors both.
- `oidc.bearer: "access_token"` changes only which token is stored as the bearer. The id_token stays required and checked
  at login, and is checked on a refresh that returns one; only an access_token refresh may omit it (OIDC Core §12.2).
  The access token is opaque: never validate its claims beyond the `exp` fallback for a missing `expires_in`. The
  stored credential carries `bearer`, so refresh and the previous-login offer keep the token type it was issued with.
- `customerClaim` sends a claim of the JWT credential as `x-litellm-customer-id`. Keep it opt-in: LiteLLM always honors
  the header, budgets that customer, and can refuse one it does not know. `withCustomerHeader` adds it where a credential
  becomes request auth (`toAuth` and both API-key paths), so compaction, image and classifier requests carry it too; do
  not move it to `before_provider_headers`. A configured header of that name wins. The Go port mirrors both settings.
- Google ADC is resolved in process through `src/gcloud-token.ts`; there is no helper subprocess and no `src/gcloud-token-cli.ts`. Only `authorized_user` credentials are supported, and service accounts warn and fail closed.
- `apiKey.check` performs no network call, so it reports credential shape, not mintability. Its source label must mirror the precedence in `resolveCredentials`, so ADC is named whenever a complete ADC file exists; if the refresh token no longer mints, `resolve` falls back and reports the credential it actually used.

## LiteLLM Request Hooks

- `before_provider_request` is a global Pi hook. Only mutate provider payloads when `ctx.model?.provider` matches the default `litellm` provider or a registered alias from `litellm.providers`.
- Do not add user-facing flags or environment variables to hide provider-scoping bugs.
- `before_provider_headers` sends Pi's canonical session id as `x-litellm-session-id`, scoped to the configured LiteLLM provider names; no session field is added to request bodies.
- Kimi/Moonshot responses may include `<think>` text; Pi-visible normalization in `message_end` follows discovered response policy. Request-side visibility suppression additionally requires every deployment's routing provider to be Moonshot. Keep hosted Kimi paths covered by feature tests.

## LiteLLM MCP

- MCP goes through Pi's built-in client. Each provider registers `<root>/mcp` with
  `pi.registerMcpServer(name, { url, auth: { provider: name }, headers?, exposure?, toolExposure? })`. Do not
  reimplement tool discovery, naming, exposure, schema handling, or calls here.
- The registration never copies the provider's key. `auth.provider` makes Pi read the provider's current credential on
  every request, which is what keeps OAuth refresh, ADC, and key helpers working. Never put the key in `headers`; it
  would be frozen at registration. Custom headers are already resolved, so `piLiteral()` escapes `$` and a leading `!`
  before Pi's own `${VAR}`/`!cmd` resolution sees them.
- Because the token is read per request, a connection must never outlive its proxy root: `/login` drops the server when
  it starts, before the new credential is stored, and every replacement unregisters the old server first.
- Pass `exposure` and `toolExposure` through unparsed. Pi validates them, and the error `registerMcpServer` throws is
  the report; do not add defaults or a second validator.
- The remembered registration identity is an HMAC of the config, because custom headers can carry credentials. Register
  again only when it changes, unregister when no proxy root remains (logout), and register nothing under
  `LITELLM_OFFLINE`, a zero discovery timeout, or `PI_OFFLINE`.
- Before each new registration, `mcpAccessRefused` sends one `initialize`, with the credential and headers Pi will send,
  to that credential's own root, and a 403 registers the server with `enabled: false`: LiteLLM 1.102.0+ refuses a key
  with no MCP servers, and Pi warns about a failed server at every start and still turns on `codemode` for it. A
  non-2xx reply whose body `isBudgetExceeded` recognises, checked before the status because the proxy's operator sets
  it, registers it disabled too, with one `out of budget` notice, because every MCP call fails until the budget resets.
  Only a refusal's body is read, at most 64 KiB: a 2xx reply can be an open event stream. Any other answer or a failed
  check registers it enabled, and so does a configured key helper
  (`!command`) or ADC: like seeding, the check runs neither, and resolving without them falls through to another key.
  The check `DELETE`s the session it opened, and `syncMcpServer` claims the attempt before awaiting it, so a login that
  starts meanwhile drops the claim and the registration never lands.
- Never register `/mcp`, `codemode`, or `tool_search`: Pi unloads the built-in extension whose tool, command, or flag an
  extension re-registers.

## Budget Status

- `src/budget.ts` hooks fire only for the configured LiteLLM providers and are registered after `setupLiteLLMCostTracking`, because `tests/features.test.ts` calls `after_provider_response` handler `[0]` and expects the cost hook.
- Automatic polls run only with a UI and never under `LITELLM_OFFLINE=1`, a zero discovery timeout, or `PI_OFFLINE`; `/litellm-budget` ignores only `PI_OFFLINE`.
- The footer and command show no proxy-supplied text (aliases, messages), and responses are never logged. The credential
  and custom headers are kept only as an HMAC digest under a per-session random key, like the MCP registration identity;
  CodeQL's `js/insufficient-password-hash` flags it, a false positive for an in-memory change detector.
- A 4xx (not 429) or 500 endpoint is not retried until the credential digest (key or custom headers) changes or the
  command runs. LiteLLM's 500
  here repeats on every call (no database, a credential it cannot look up), while 429 and 502-504 stay retryable.
- Polls set the key level; headers only raise it, or set it alone while `/key/info` has not succeeded.
- `setupLiteLLMBudgetErrors` rewrites a configured provider's assistant error that `isBudgetExceeded` recognises
  (LiteLLM's `budget_exceeded` type or its refusal texts; the status is 422 since 1.104.0, 429 or 400 before) to
  `LiteLLM ("<name>"): out of budget. ...`. Keep `out of budget` in it: Pi's and PiG's retry policies treat it as final,
  and retry LiteLLM's own text when it holds a 5xx-like number. Only a level's own `max_budget` refusal names a level;
  budget windows, per-model budgets and untracked levels keep the proxy's text. Figures and the reset come from the
  budget state, polled for each refusal under the automatic-poll gates (joining a poll in flight), because only a poll
  notices a changed credential; with `budget.enabled: false` it still rewrites, without figures. The reset clock is local `YYYY-MM-DD HH:MM`, which the Go
  port prints the same way.
- A JWT credential (three dot-separated parts, LiteLLM's own `is_jwt` test), such as a Direct OIDC login's, has no key
  row (LiteLLM 1.102 answers `/key/info` with 500); its team, member, and org come from the user's only team in
  `/v2/user/info` (`/user/info`). A user in several teams gets the user level only: which team LiteLLM charges depends
  on the proxy's JWT settings. Never apply this to a virtual key whose `/key/info` is denied: its user's team need not
  be the one it is charged to (the master key's default user is added to every team the master key creates).

## Reasoning Policy

- Discovered `litellmPolicy` scopes request and response behavior to backend evidence; route text never authorizes generation controls or request-side visibility parameters.
- Share bounded backend identity parsing across catalog, family, and generation decisions. Generic adapter labels do not override an identified backend vendor; custom Azure authority wins over a generic OpenAI adapter.
- Every level in `THINKING_LEVEL_DEFINITIONS` has a LiteLLM support flag, including `medium` and `high`; LiteLLM 1.86 emits `supports_medium_reasoning_effort` and `supports_high_reasoning_effort`. Derive the flag table from that one definition rather than restating it, or a level goes unread.
- An absent `supported_openai_params` list plus explicit `supports_reasoning: true` is an operator opt-in to the `reasoning_effort` carrier (LiteLLM omits the list for deployments outside its model map). A declared list without the carrier still denies, and Kimi/DeepSeek families never take the opt-in.
- A declared `reasoning_effort_levels` list answers every level for its deployment, ahead of the per-level flags.
- Catalog level maps are tristate, not complete lists: an omitted standard level keeps Pi's default.
- Null/absent flags have no opinion; explicit denials win and extended effort levels need explicit support. A router flag is the more specific evidence, so an explicit `true` grants a level over a catalog map that denies it.
- `thinking_always_on` denies Pi's `off` level outright, and `thinking_on_by_default` denies it below LiteLLM v1.110.0
  (`THINKING_DISABLE_FLOOR`), which is the release that turns `reasoning_effort: "none"` into
  `thinking: {"type": "disabled"}`; earlier releases sent nothing, so the backend kept thinking and billing it. Both
  are read in `reportedLevel` ahead of the declared `reasoning_effort_levels` list, because an accepted `none` still
  does not stop the thinking, so they reach the Chat, Responses and native Messages level maps alike. A Chat route on
  the `thinking` carrier instead of `reasoning_effort` (hosted Kimi) sends the disable itself, so there only
  `thinking_always_on` denies `off`, whatever the proxy version. Pi's Anthropic
  catalog already denies `off` for always-on Claude, but its Bedrock and other hosted catalogs do not, which is where
  this evidence lands. A think-by-default route makes `publishesVersionGatedBehavior` probe on its own, with no
  transport gate, but only where the published `off` level actually differs across the floor: a sibling that always
  thinks denies it at every version, and probing for that would add a failed request and a warning explaining nothing.
  The Go port mirrors both.
- Close thinking levels against the protocol and accepted carrier actually used after wildcard expansion. Responses compatibility contains only Responses fields.
- GPT-5.5 and later reject `reasoning_effort` with function tools on Chat Completions. Discovery sets `litellmPolicy.dropToolReasoning` for Chat routes when any deployment's backend id (never the route name) is GPT-5.5+, and wildcard combinators take any parent's flag: dropping reasoning only degrades a request, keeping it fails one. A Chat routing group with the `reasoning_effort` carrier sets it too, since `/model_group/info` identifies no member, unless the proxy reports `TOOL_REASONING_BRIDGE_FLOOR` (v1.100.3) or later, whose Chat handler sends such requests through Responses itself. The request hook uses the route name only for a model without `litellmBackendFamily` evidence. It sends the model's declared `thinkingLevelMap.off` effort, and without one omits the field, except under `explicitToolReasoningOff` (GPT-6+ backend evidence, or the route name without evidence), which sends `none` because GPT-6 falls back to its default effort when the field is omitted. `off: null` from `NO_TRANSMISSIBLE_LEVELS` means no carrier evidence, not a model that cannot turn reasoning off.

## Compatibility Rules

- Provider-specific request compatibility belongs in discovered model `compat` metadata, not broad runtime mutation.
- `promptCache: { short: 300, long: 3600 }` (Pi's built-in Anthropic values) needs unanimous Claude backend evidence plus Messages, or Chat with `cacheControlFormat: "anthropic"`. Never Responses, route text, or the `/v1/models` fallback; wildcard children inherit it; the Go port mirrors it.
- Any deployment whose `supports_prompt_caching` is explicitly `false` withholds every `promptCache` block
  (`deniesPromptCache`), whatever its family documents: a relay can host a Claude or GPT generation that bills no
  cache (`kyma/claude-fable-5`). An absent flag is not a denial. The Go port mirrors it.
- `promptCache: { short: 1800 }` (OpenAI's and Azure's documented 30-minute default minimum for GPT-5.6 and later) needs every deployment's backend id, never the route name, to be OpenAI-family GPT-5.6+, routed (`routesOnlyThrough`) only through `openai`, `azure` or `azure_ai`, on Responses only. Relays such as OpenRouter or Copilot document no lifetime of their own. No `long`: the 12-hour lifetime needs `prompt_cache_options.ttl`, which Pi's long retention does not send. Same inheritance and Go mirror as the Claude rule.
- Native Messages requires unanimous compatible Claude deployment evidence; evidence-free fallback and health discovery never select it. Keep Messages compatibility separate from Chat and Responses fields.
- Native Messages routes declare `supportsMidConvoEffort: false` unless every deployment routes only through Anthropic (`routesOnlyThrough`, as for strict tools), or only through `azure_ai` on a proxy reporting LiteLLM v1.109.0 or later (`AZURE_AI_THINKING_BINDING_FLOOR`), the release that stopped dropping the `thinking-binding-controls-2026-08-01` beta header on the way to Foundry: managed effort sends `thinking.block_binding` with its betas, and a hosted Claude endpoint rejects it without that header. Read the azure_ai grant from declared routing, never `routesThroughAzureAi`, whose `model_info.litellm_provider` arm is a cost-map lookup: a Bedrock-routed deployment priced through an Azure row reaches Bedrock, where the beta means nothing. Those groups already probe for the Messages floor, so the gate adds no request. No release is evidence for Bedrock or Vertex, which stay denied. `closeSerializerPolicy` keeps that field so the offline cache does not drop the denial; the Go port mirrors both.
- Strict tools require every deployment's declared routing (`custom_llm_provider` and the `litellm_params.model` prefix) to name Anthropic. `model_info.litellm_provider` is a cost-map lookup of `base_model`, not routing, and `supports_response_schema` / `supports_native_structured_output` describe JSON output, not tool definitions; neither is strict-tool evidence.
- Chat Completions `strict` tool schemas: since Pi 0.87 the `openai-completions` default for unknown endpoints is
  `supportsStrictMode: false`, so LiteLLM Chat routes send no `strict` field. Pi only ever sent `strict: true` for tools
  that opt in through `constrainedSampling`, which nothing here uses, so this is left at Pi's fail-closed default;
  revisit only if such a tool needs strict enforcement on OpenAI/Azure-routed deployments.
- Kimi/Moonshot-style compatibility is split across `completionsCompat()` and `responsesCompat()`; `buildCompat()` is retained only as the completions alias. Keep regression tests with model discovery changes.
- Anthropic-backed aliases using `openai-completions` need `cacheControlFormat: "anthropic"` so Pi forwards prompt-cache markers through LiteLLM; `openai-responses` uses its native prompt cache fields instead.

## Smoke And CI

- CI runs `npm ci` and `npm run prepublishOnly`; release relies on `npm publish` invoking `prepublishOnly`.
- CI's `minimum` job runs the build, the tests and a chat over each protocol on the oldest supported Node and Pi, which
  it reads from `peerDependencies`. The build is what catches a newer Pi API: the tests mock Pi's. A test whose outcome
  depends on the Pi version must accept both ends of the range.
- `scripts/chat-smoke.sh <host command>` chats over each protocol against `pig/tools/mockproxy`; the `minimum` job runs
  it with Pi and `.github/workflows/omp.yml` with omp.
- `.github/workflows/litellm-smoke.yml` uses VidaiMock plus a real LiteLLM proxy; it should not require real provider API keys.
- Keep smoke readiness probes bounded with `curl --connect-timeout 1 --max-time 3`.
- `scripts/smoke-runner.ts` exercises discovery and all three selected protocol endpoints through the proxy; the Pi CLI smoke independently proves the extension's native Messages path.
- The non-interactive Pi CLI smoke loads the package root (`-e .`) so it exercises `pi.extensions` resolution; the interactive terminal smoke loads `src/index.ts` by path.
- `--list-models` alone does not prove an extension loaded, because Pi also reports models from its own store. Assert a load-specific side effect instead.

## Release And Packaging

- The release workflow is tag-driven for `v*.*.*`; it publishes with `npm publish --access public --provenance` and creates a GitHub release.
- Local release prep should keep `package.json`, `package-lock.json` and `pig/package.json` versions in sync, build `dist/`, run package checks, and create only local commits/tags unless the user explicitly overrides the no-push rule.
- Verify released state with `gh release view <tag>` and `npm view pi-provider-litellm version dist-tags --json` and `npm view pig-provider-litellm version dist-tags --json` after the user pushes the tag, then replace the generated release notes (see Release Notes).
- The npm package should stay limited to `src`, `README.md`, and `LICENSE`; builds are verification-only. `pig/` publishes separately as `pig-provider-litellm` from the same tag, limited by its `files` list to `extensions` (without its `_test.go` files), `README.md` and `LICENSE`; `scripts/supply-chain-guard.ts` covers only the root package.
- `scripts/supply-chain-guard.ts` rejects install lifecycle scripts, runtime dependencies, non-registry specs, non-registry lockfile URLs, and unexpected package files, and requires every allowlisted source file to ship; update tests before changing that policy.

## Release Notes

- `release.yml` creates each GitHub release with `--generate-notes`, which only seeds a placeholder: GitHub's "What's
  Changed" list repeats PR titles and says nothing about behavior. Every release gets hand-written notes instead, patch
  and minor included, not only major ones; never leave the generated list in place.
- Draft the notes during release prep and include them in the prep report. Once the user has given the go-ahead for the
  release and `gh release view <tag>` shows the release the workflow created, apply them with
  `gh release edit <tag> --notes-file <file>`, then check the result with `gh release view <tag>`.
- Release immutability is on for this repository: a published release's tag and assets are locked, and its notes stay
  editable with `gh release edit`. Editing an older release that predates the setting made it immutable too (v3.2.0 to
  v3.4.0), which cannot be undone, so ask the user before editing one that `gh release view <tag> --json isImmutable`
  still reports as false.
- Write for people who install the package, not from PR titles. Read each merged PR, the issues it closes, and the README
  and code at the tag; check every setting key, env var, command, default, error text, and version number against them.
  Describe the change against the previous tag, not against the PR's base.
- Use only the sections that apply, in this order: `## Breaking changes`, `## Behavior change`, `## Features`,
  `## Fixes` (or `## Fixes and hardening`), `## Maintenance`, `## Contributors`. No "What's Changed" list.
- One bullet per change: a bold sentence naming the user-visible effect, then what a user needs to act on it (defaults,
  setting keys, env vars, commands, and error text in backticks, affected Pi or LiteLLM versions, old versus new
  behavior). End it with `([#N](https://github.com/balcsida/pi-provider-litellm/pull/N))`, adding `fixes`, `closes`, or
  `refs` and the `.../issues/N` link for each issue. Use indented sub-bullets only for a large feature or a breaking
  change's migration details. Keep dollar amounts in backticks, or GitHub renders them as math.
- Say what upgrading costs. Give migration steps for breaking changes (for example pinning the last release for older
  Pi), and add `Stored models are rediscovered once after updating.` when `LITELLM_DISCOVERY_VERSION` differs from the
  previous tag (`git grep -h 'LITELLM_DISCOVERY_VERSION =' <tag> -- src/backend-identity.ts`).
- Leave out `chore: release` PRs. Fold dependency bumps, assets, CI, and docs-only work into one `## Maintenance`
  bullet each, or drop them when nothing else needs a section.
- Thank outside contributors and issue reporters under `## Contributors` by `@handle` with the PR or issue link, and
  mark first contributions. Do not thank the maintainer or bots.
- End with `**Full changelog:** https://github.com/balcsida/pi-provider-litellm/compare/<previous tag>...<tag>`.
- Follow v4.0.1 (fixes), v4.0.0 (breaking changes with migration steps) and v3.1.0 (behavior change) as models
  (`gh release view <tag>`).

## Package Metadata

- Keep the Pi gallery image URL in `package.json` exactly as declared unless the user asks to change it.
- Do not include gallery assets in the npm package unless explicitly requested; verify packaging with `npm pack --dry-run` when package contents change.
