# pi-provider-litellm

LiteLLM proxy native Provider extension for [Pi](https://pi.dev). Pi 1.4.0+ is required; on older Pi, install `npm:pi-provider-litellm@4.10.0` (Pi 0.99.2 to 1.3.0) or `npm:pi-provider-litellm@3.4.0`.

Discovers models from self-hosted LiteLLM proxies and registers them under Pi providers. The default provider is `litellm`; optional aliases can register additional LiteLLM providers with separate credentials. Supports `/login litellm`, LiteLLM MCP tools, LiteLLM Skills Gateway prompt injection, budget status, image generation and classifier routes, and Google ADC token auth. A [Go port](#pig) brings it to PiG, without image generation and classifier routes, and the package also runs in [omp](#omp) for chat models and logins. Tries `/model/info` first (admin endpoint with rich metadata), then the same list at `/v1/model/info` for a [reverse proxy that forwards only `/v1/`](#behind-a-reverse-proxy), falls back to `/v1/models` (OpenAI-compatible) on 401/403/404 or an empty list, then tries `/health` plus per-endpoint `/model/info` for older LiteLLM proxies.

<p align="center"><strong>Trusted* by engineers** at***</strong></p>

<p align="center">
  <a href="https://github.com/Netflix"><img src="https://github.com/Netflix.png?size=96" width="48" height="48" alt="Netflix" title="Netflix"></a>
  <a href="https://github.com/elastic"><img src="https://github.com/elastic.png?size=96" width="48" height="48" alt="Elastic" title="Elastic"></a>
  <a href="https://github.com/dbt-labs"><img src="https://github.com/dbt-labs.png?size=96" width="48" height="48" alt="dbt Labs" title="dbt Labs"></a>
  <a href="https://github.com/verily-src"><img src="https://github.com/verily-src.png?size=96" width="48" height="48" alt="Verily" title="Verily"></a>
  <a href="https://github.com/GoodNotes"><img src="https://github.com/GoodNotes.png?size=96" width="48" height="48" alt="Goodnotes" title="Goodnotes"></a>
  <a href="https://github.com/Rocket-Money"><img src="https://github.com/Rocket-Money.png?size=96" width="48" height="48" alt="Rocket Money" title="Rocket Money"></a>
  <a href="https://github.com/tata1mg"><img src="https://github.com/tata1mg.png?size=96" width="48" height="48" alt="Tata 1mg" title="Tata 1mg"></a>
  <a href="https://github.com/invitae"><img src="https://github.com/invitae.png?size=96" width="48" height="48" alt="Invitae" title="Invitae"></a>
  <a href="https://github.com/celonis"><img src="https://github.com/celonis.png?size=96" width="48" height="48" alt="Celonis" title="Celonis"></a>
  <a href="https://github.com/Consensys"><img src="https://github.com/Consensys.png?size=96" width="48" height="48" alt="Consensys" title="Consensys"></a>
  <a href="https://github.com/mercedes-benz"><img src="https://github.com/mercedes-benz.png?size=96" width="48" height="48" alt="Mercedes-Benz Tech Innovation" title="Mercedes-Benz Tech Innovation"></a>
  <a href="https://github.com/nodejs"><img src="https://github.com/nodejs.png?size=96" width="48" height="48" alt="Node.js" title="Node.js"></a>
  <a href="https://www.labcorp.com"><img src="https://www.google.com/s2/favicons?domain=labcorp.com&amp;sz=128" width="48" height="48" alt="Labcorp" title="Labcorp"></a>
  <a href="https://www.corteva.com"><img src="https://www.google.com/s2/favicons?domain=corteva.com&amp;sz=128" width="48" height="48" alt="Corteva Agriscience" title="Corteva Agriscience"></a>
  <a href="https://www.tsinghua.edu.cn/en/"><img src="https://upload.wikimedia.org/wikipedia/commons/e/ec/Tsinghua_University_Logo.svg" width="48" height="48" alt="Tsinghua University" title="Tsinghua University"></a>
  <a href="https://en.wikipedia.org/wiki/Sichuan_Agricultural_University"><img src="https://upload.wikimedia.org/wikipedia/en/9/9b/Logo_of_Sichuan_Agricultural_University.png" width="48" height="48" alt="Sichuan Agricultural University" title="Sichuan Agricultural University"></a>
  <a href="https://github.com/whatnot-inc"><img src="https://github.com/whatnot-inc.png?size=96" width="48" height="48" alt="Whatnot" title="Whatnot"></a>
  <a href="https://github.com/hopper"><img src="https://github.com/hopper.png?size=96" width="48" height="48" alt="Hopper" title="Hopper"></a>
  <a href="https://github.com/drata"><img src="https://github.com/drata.png?size=96" width="48" height="48" alt="Drata" title="Drata"></a>
  <a href="https://github.com/deriv-com"><img src="https://github.com/deriv-com.png?size=96" width="48" height="48" alt="Deriv" title="Deriv"></a>
  <a href="https://www.arcadyan.com"><img src="https://www.arcadyan.com/static/images/favicons/favicon.a944267a3e30.ico" width="48" height="48" alt="Arcadyan" title="Arcadyan"></a>
  <a href="https://github.com/karnov"><img src="https://github.com/karnov.png?size=96" width="48" height="48" alt="Karnov Group" title="Karnov Group"></a>
  <a href="https://ailoone.com"><img src="https://www.google.com/s2/favicons?domain=ailoone.com&amp;sz=128" width="48" height="48" alt="ailoone" title="ailoone"></a>
  <a href="https://github.com/AOEpeople"><img src="https://github.com/AOEpeople.png?size=96" width="48" height="48" alt="AOE" title="AOE"></a>
  <a href="https://github.com/anjaraeu"><img src="https://github.com/anjaraeu.png?size=96" width="48" height="48" alt="Anjara" title="Anjara"></a>
  <a href="https://github.com/poweredbyanons"><img src="https://github.com/poweredbyanons.png?size=96" width="48" height="48" alt="Anon Haüs" title="Anon Haüs"></a>
  <a href="https://github.com/automatearmy"><img src="https://github.com/automatearmy.png?size=96" width="48" height="48" alt="Automate Army" title="Automate Army"></a>
  <a href="https://github.com/Baur-Software"><img src="https://github.com/Baur-Software.png?size=96" width="48" height="48" alt="Baur Software" title="Baur Software"></a>
  <a href="https://github.com/braincompany"><img src="https://github.com/braincompany.png?size=96" width="48" height="48" alt="Brain Co." title="Brain Co."></a>
  <a href="https://github.com/carcinize-corp"><img src="https://github.com/carcinize-corp.png?size=96" width="48" height="48" alt="carcinize corp" title="carcinize corp"></a>
  <a href="https://github.com/CESARBR"><img src="https://github.com/CESARBR.png?size=96" width="48" height="48" alt="CESAR" title="CESAR"></a>
  <a href="https://github.com/cin-ufpe"><img src="https://github.com/cin-ufpe.png?size=96" width="48" height="48" alt="CIn-UFPE" title="CIn-UFPE"></a>
  <a href="https://dreher.in"><img src="https://www.google.com/s2/favicons?domain=dreher.in&amp;sz=128" width="48" height="48" alt="dreher.in" title="dreher.in"></a>
  <a href="https://github.com/envite-consulting"><img src="https://github.com/envite-consulting.png?size=96" width="48" height="48" alt="envite consulting" title="envite consulting"></a>
  <a href="https://getflex.com"><img src="https://www.google.com/s2/favicons?domain=getflex.com&amp;sz=128" width="48" height="48" alt="Flex" title="Flex"></a>
  <a href="https://github.com/FR-Webservices"><img src="https://github.com/FR-Webservices.png?size=96" width="48" height="48" alt="FR-Webservices" title="FR-Webservices"></a>
  <a href="https://github.com/Franken-Tech"><img src="https://github.com/Franken-Tech.png?size=96" width="48" height="48" alt="Franken.Tech" title="Franken.Tech"></a>
  <a href="https://www.fundment.com"><img src="https://www.google.com/s2/favicons?domain=fundment.com&amp;sz=128" width="48" height="48" alt="Fundment" title="Fundment"></a>
  <a href="https://gruuna.com"><img src="https://www.google.com/s2/favicons?domain=gruuna.com&amp;sz=128" width="48" height="48" alt="gruuna" title="gruuna"></a>
  <a href="https://github.com/hyperfiddle"><img src="https://github.com/hyperfiddle.png?size=96" width="48" height="48" alt="Hyperfiddle" title="Hyperfiddle"></a>
  <a href="https://github.com/itnav"><img src="https://github.com/itnav.png?size=96" width="48" height="48" alt="Itnav Ishinomaki" title="Itnav Ishinomaki"></a>
  <a href="https://mobilversichert.de"><img src="https://www.google.com/s2/favicons?domain=mobilversichert.de&amp;sz=128" width="48" height="48" alt="Munich General Insurance Services (mobilversichert)" title="Munich General Insurance Services (mobilversichert)"></a>
  <a href="https://github.com/penumbral-labs"><img src="https://github.com/penumbral-labs.png?size=96" width="48" height="48" alt="Penumbral Labs" title="Penumbral Labs"></a>
  <a href="https://github.com/Possehl-Digital-Services"><img src="https://github.com/Possehl-Digital-Services.png?size=96" width="48" height="48" alt="Possehl Digital Services" title="Possehl Digital Services"></a>
  <a href="https://github.com/Premian-Labs"><img src="https://github.com/Premian-Labs.png?size=96" width="48" height="48" alt="Premia" title="Premia"></a>
  <a href="https://github.com/prodyna"><img src="https://github.com/prodyna.png?size=96" width="48" height="48" alt="PRODYNA" title="PRODYNA"></a>
  <a href="https://github.com/Pronovix"><img src="https://github.com/Pronovix.png?size=96" width="48" height="48" alt="Pronovix" title="Pronovix"></a>
  <a href="https://github.com/pyxlr"><img src="https://github.com/pyxlr.png?size=96" width="48" height="48" alt="PYXLR" title="PYXLR"></a>
  <a href="https://huggingface.co/scenset"><img src="https://cdn-avatars.huggingface.co/v1/production/uploads/638d4a405e14c2f386786303/Qh_X4-MnapF7-RqRthrax.png" width="48" height="48" alt="Scenset" title="Scenset"></a>
  <a href="https://github.com/sipgate"><img src="https://github.com/sipgate.png?size=96" width="48" height="48" alt="sipgate" title="sipgate"></a>
  <a href="https://github.com/WikiTeq"><img src="https://github.com/WikiTeq.png?size=96" width="48" height="48" alt="WikiTeq" title="WikiTeq"></a>
</p>

<p align="center"><sub>
* "Trusted" means somebody starred or forked the repo, opened an issue or sent a PR. Yes, bug reports count as trust.<br>
** Could be managers, I didn't check.<br>
*** Going by whatever their GitHub profile, commit emails or LinkedIn say, which everybody updates right after changing jobs.<br>
None of these companies has endorsed this extension, paid for it, or most likely heard of it. There is no enterprise plan.<br>
Want your logo here? Star the repo and wait for me to notice. Want it gone? <a href="https://github.com/balcsida/pi-provider-litellm/issues/new">Open an issue</a>, which, sadly, counts as trust.
</sub></p>

## Install

```bash
pi install npm:pi-provider-litellm
```

Pi fetches the package from npm and registers it. Add `-l` to install into project settings (`.pi/settings.json`) instead of global.

To try it without installing (one-off, current run only):

```bash
pi -e npm:pi-provider-litellm
```

<details>
<summary>Alternative: install from source</summary>

```bash
git clone https://github.com/balcsida/pi-provider-litellm.git ~/.pi/agent/extensions/pi-provider-litellm
```

Pi loads the TypeScript source entrypoint declared in `package.json` `pi.extensions`, so a source install needs no
build step and no `node_modules`. Install dependencies only to run the test suite or the local checks.

The previously published 2.2.0 package was also importable as `pi-provider-litellm` from JavaScript or TypeScript. The source-only package no longer exposes that library import; it is supported only as a Pi extension.

</details>

## Security

The package has no runtime dependencies and no install scripts, ships its TypeScript source unbundled, and is published by GitHub Actions from a signed tag with npm provenance. [SECURITY.md](SECURITY.md#what-the-extension-touches) lists every host it contacts, every file it reads or writes, the one process it can start, and how to verify a release; a test fails when the source gains a network call, disk write, listener or process start.

Skills and MCP are off until you [turn them on](#optional-litellm-features), because they let the proxy add text to the system prompt and tools to the session. Out of the box the extension does login, model discovery, model requests and the budget footer; see [Minimal profile](SECURITY.md#minimal-profile) for what that reaches.

## Configure

### Option A — interactive login

Inside pi:

```
/login litellm
```

Or for a configured alias provider (e.g. `team-a`):

```
/login team-a
```

To configure an API key, run `/login`, choose `Sign in with an API key`, then choose `LiteLLM API key` (or `<Provider Name> API key`). With `/login litellm`, choose `Sign in with an API key` directly; similarly, run `/login <alias>` to sign in to any configured alias directly.

You'll be prompted for the base URL and API key. Credentials are persisted to `~/.pi/agent/auth.json`.

If a proxy URL is already known — from `providers.<name>.baseUrl`, `LITELLM_PROVIDER_<NAME>_BASE_URL`, `LITELLM_BASE_URL`, or a previous login — pi offers it as the first option instead of asking you to retype it. Pick `Enter a different URL…` to point at another proxy.

#### Enterprise SSO login

If your LiteLLM proxy supports SSO/OAuth authentication, Pi selects its supported browser login flow automatically:

1. Run `/login litellm` inside pi and select `Sign in with LiteLLM SSO`
2. Confirm the offered proxy URL, or enter one if this is the first login
3. Without an `oidc` setting, choose `LiteLLM SSO` or your own identity provider (see [Direct OIDC login](#direct-oidc-login))
4. Complete sign-in in the browser Pi opens, then return to Pi

With `LiteLLM SSO`, Pi first checks `/.well-known/litellm-cli-auth`. A proxy exposing the supported CLI-auth contract uses authorization code + PKCE (`S256`) with a temporary `127.0.0.1` callback; the browser must run on the same machine as Pi. Advertised endpoints must stay on the proxy's origin, and discovery, registration, and token requests do not follow HTTP redirects. Invalid discovery stops login.

Pi stores PKCE access and refresh tokens in `~/.pi/agent/auth.json` with file mode `0600`, refreshes automatically, and saves each rotated token pair. Temporary network failures or HTTP 429/5xx responses allow reuse of the existing access token only until its exact expiry. Rejected or revoked refresh credentials require `/login litellm` again.

If discovery returns 404, Pi uses `/sso/cli/start`: confirm the verification code in the browser, then select a team in Pi if prompted. Pi polls for the short-lived CLI token and uses its advertised lifetime, falling back to `LITELLM_CLI_JWT_EXPIRATION_HOURS` or LiteLLM's 24-hour default on older proxies. Only LiteLLM versions that gate this older CLI SSO flow need `EXPERIMENTAL_UI_LOGIN=True` on the proxy.

If `/sso/cli/start` returns 404 or 405, copy the token from the LiteLLM UI and paste it into Pi, with an optional virtual-key exchange. Pi reads JWT expiry claims and prompts for login when re-authentication is required.

Tokens are stored in Pi's local file, not an OS keychain. `/logout litellm` deletes the local credential only; logging out or signing in again does not revoke the previous session on the proxy because Pi has no provider revocation hook.

##### Direct OIDC login

For proxies running LiteLLM JWT auth (`enable_jwt_auth`) against your OpenID Connect identity provider (IdP), Pi can sign in with the IdP directly as a registered public client and present the IdP's `id_token` (or its [access token](#access-token-as-the-bearer)) to the proxy as the bearer token. The proxy mints nothing and no virtual key is created; the IdP stays the session authority.

Prerequisites:

- The proxy's JWT auth trusts the IdP's issuer and accepts the client ID as an audience.
- The IdP has a public client (no client secret) registered for authorization code + PKCE with the loopback redirect `http://127.0.0.1:<port>/callback`.
- The browser runs on the same machine as Pi, unless you turn on `deviceCode` (see [Device code login](#device-code-login)).

To sign in without configuring anything, choose `Your identity provider (OIDC client ID)…` after confirming the proxy URL, then enter the issuer URL, the client ID, and the scopes (blank for `openid`). Pi checks them like the settings below and stores them with the credential, so the next login to the same proxy offers the same identity provider first. The login prompt does not ask for `redirectPorts`; an IdP that only accepts exact pre-registered redirect URIs needs the setting.

To skip that prompt, add `oidc` to a provider in the global `~/.pi/agent/settings.json`: the default `litellm` provider, or any [alias](#multiple-litellm-provider-aliases), each with its own IdP. An alias with `oidc` offers the login without `enableOAuth`. Project settings and environment variables, including `LITELLM_PROVIDERS_JSON`, are never read for this, so a cloned repository cannot point login at its own IdP.

```json
{ "litellm": { "providers": { "litellm": {
  "baseUrl": "https://litellm.example.com",
  "oidc": {
    "issuer": "https://idp.example.com",
    "clientId": "example-client-id",
    "scope": "openid",
    "redirectPorts": [8400, 8401]
  }
} } } }
```

- `issuer` (required): absolute `https` URL with no credentials, query, or fragment.
- `clientId` (required): the public client's ID.
- `scope` (default `"openid"`): must include `openid`.
- `redirectPorts` (optional): ports tried in order, for IdPs that only accept exact pre-registered redirect URIs. Without it the OS assigns a free port.
- `deviceCode` (default `false`): sign in with a device code instead of the loopback redirect; see [Device code login](#device-code-login).
- `bearer` (default `"id_token"`): set `"access_token"` to present the access token instead; see [Access token as the bearer](#access-token-as-the-bearer).

With `oidc` set, `Sign in with LiteLLM SSO` confirms the proxy URL and then runs only this flow. Either way, Pi reads `<issuer>/.well-known/openid-configuration`, opens the IdP's authorization page, and exchanges the code for tokens. Login sends nothing to the proxy, and IdP requests never carry `LITELLM_HEADERS` or provider `headers`. An invalid `oidc` setting or entered value fails login with a message naming the field; it never falls back to the LiteLLM flows.

The `id_token` is the bearer token. Pi checks its issuer, audience, authorized party (when present), subject, expiry, and nonce but not its signature; the proxy verifies the signature against the IdP's keys. Pi refreshes it with the refresh token, so the IdP must return a new `id_token` from the refresh grant. Some IdPs only issue a refresh token when the scope includes `offline_access`; without one, run `/login litellm` again when the `id_token` expires.

###### Access token as the bearer

Some proxies authorize on claims the IdP puts only in the access token, such as Keycloak roles. Set `"bearer": "access_token"` in the `oidc` setting to present that token instead of the `id_token`. The proxy's JWT auth must then accept the access token's issuer and audience, and its audience is often not the client ID.

Pi still requires an `id_token` at login and runs the same checks on it, because it proves who signed in. A refresh may leave it out. Pi treats the access token itself as opaque: it must be a `Bearer` token, and it expires after the `expires_in` the IdP reports, or at its own `exp` claim without one. A changed `bearer` takes effect at the next `/login`.

###### Device code login

Over SSH, in a devcontainer, or on any machine without a browser, the loopback redirect cannot reach Pi. Set `"deviceCode": true` in the `oidc` setting to use the OAuth device authorization grant ([RFC 8628](https://www.rfc-editor.org/rfc/rfc8628)) instead: Pi shows a code and the IdP's verification URL, you approve the code in a browser on any device, and Pi polls the IdP for the tokens. The IdP must list a `device_authorization_endpoint` in its discovery document and allow the grant for the client (in Keycloak, the client's `OAuth 2.0 Device Authorization Grant` capability).

It is off by default, and the login prompt does not offer it, because a device code is easier to phish: anyone can start a login and send you its code, and approving it signs them in as you. Turn it on only where the loopback flow cannot work, and approve only a code that your own Pi is showing. Pi shows the IdP's plain verification URL, never the one with the code filled in, so you always compare the code yourself. The request carries a PKCE challenge, which Keycloak can require of public clients and other IdPs ignore. The `id_token` checks are the same, except the nonce, which this grant does not have.

Pi never derives the IdP from the proxy: LiteLLM's own `/.well-known/openid-configuration`, `oauth-authorization-server`, and `oauth-protected-resource` documents describe LiteLLM's authorization server, not the IdP that signs the JWTs it accepts. Zero-config IdP discovery from the proxy via RFC 9728 is out of scope until LiteLLM publishes it ([BerriAI/litellm#41135](https://github.com/BerriAI/litellm/issues/41135)).

### Option B — environment variables

#### Single provider

```bash
export LITELLM_BASE_URL="https://litellm.your-domain.com"
export LITELLM_API_KEY="sk-..."
```

Stored pi credentials for `litellm` take precedence over `LITELLM_API_KEY`; the environment key is used when no saved credential exists. `LITELLM_BASE_URL` is used when no saved login base URL exists. Chat Completions and Responses models use the proxy root plus `/v1`; native Messages uses the proxy root directly.

#### Multi-provider environment variables

You can configure additional LiteLLM provider aliases directly through environment variables without editing `settings.json`.

##### Per-provider environment variables (`LITELLM_PROVIDER_<NAME>_*`)

Use the prefix `LITELLM_PROVIDER_<NAME>_` where `<NAME>` is an uppercase identifier (e.g., `TEAM_A`, `CORP_EAST`). `<NAME>` `LITELLM` is reserved for the default `litellm` provider, which reads only `LITELLM_PROVIDER_LITELLM_ENABLE_MCP` / `_MCP_ENABLED` and otherwise uses the [single-provider variables](#single-provider):

| Variable | Effect |
|---|---|
| `LITELLM_PROVIDER_<NAME>_BASE_URL` | LiteLLM proxy base URL for this provider (e.g. `https://team-a.example.com`) |
| `LITELLM_PROVIDER_<NAME>_API_KEY` | API key / bearer token for this provider |
| `LITELLM_PROVIDER_<NAME>_API_KEY_HELPER` | Shell command that prints a fresh token for this provider |
| `LITELLM_PROVIDER_<NAME>_HEADERS` | JSON string of extra request headers for this provider. Unlike `LITELLM_HEADERS`, `$VAR` and `${VAR}` inside the value are expanded, so write a literal `$` as `$$`; a reference to an unset variable drops all of this provider's headers |
| `LITELLM_PROVIDER_<NAME>_DISPLAY_NAME` | Custom display name shown in Pi UI |
| `LITELLM_PROVIDER_<NAME>_NAME` | Explicit provider ID override (e.g. `custom-name`) |
| `LITELLM_PROVIDER_<NAME>_ALLOW_INSECURE_HTTP` | Set `"1"` or `"true"` to permit plaintext HTTP for non-loopback hosts |
| `LITELLM_PROVIDER_<NAME>_USE_GCLOUD_AUTH` | Set `"1"` or `"true"` to enable Google ADC token authentication for this provider |
| `LITELLM_PROVIDER_<NAME>_ENABLE_OAUTH` | Set `"1"` or `"true"` / `"0"` or `"false"` to enable or disable LiteLLM SSO/OAuth browser login |
| `LITELLM_PROVIDER_<NAME>_ENABLE_MCP` / `_MCP_ENABLED` | Set `"0"` or `"false"` to disable MCP tool integration for this specific provider (or `"1"` / `"true"` to enable) |

##### Bulk provider configuration

- **`LITELLM_PROVIDERS`**: Canonical comma- or whitespace-separated list of provider IDs to register (e.g., `export LITELLM_PROVIDERS="team-a, team-b, corp-east"`).
- **`LITELLM_PROVIDERS_JSON`**: Structured JSON string matching the `litellm.providers` schema in `settings.json` (e.g., `export LITELLM_PROVIDERS_JSON='{"team-a": {"baseUrl": "https://team-a.example.com", "apiKey": "sk-team-a"}}'`). `oidc` is ignored here; it is read from the global settings files only.

##### Provider ID naming rules

- **Default naming:** The uppercase token `<NAME>` in `LITELLM_PROVIDER_<NAME>_*` is automatically converted to lowercase kebab-case (e.g., `TEAM_A` becomes `team-a`, `CORP_EAST` becomes `corp-east`, and `DEV` becomes `dev`).
- **Explicit override:** Set `LITELLM_PROVIDER_<NAME>_NAME` to specify an explicit provider ID (e.g., `LITELLM_PROVIDER_TEAM_A_NAME="custom-team"`).
- **Canonical IDs:** Provider IDs specified in `LITELLM_PROVIDERS`, keys in `LITELLM_PROVIDERS_JSON`, and `settings.json` aliases that follow these naming rules preserve their declared IDs and read the `LITELLM_PROVIDER_<NAME>_*` variables whose `<NAME>` is the ID uppercased with `-` read as `_`, so `team_a` and `team-a` both read `TEAM_A`. When two declared IDs share a `<NAME>`, the one listed first in `LITELLM_PROVIDERS`, then `LITELLM_PROVIDERS_JSON`, then `settings.json`, reads those variables and the other reads none.
- **Validation:** Provider IDs must match `/^[a-z0-9][a-z0-9_-]{0,63}$/` (1–64 characters, lowercase alphanumeric with `-` or `_`, starting with an alphanumeric character).
- **Reserved names:** Tool and command names (`mcp`, `skills`, `codemode`, `tool_search`, and `litellm` as an alias) cannot be used as secondary provider IDs.

### Option C — `models.json`

For a long-lived API key, put the provider block in Pi's own `~/.pi/agent/models.json` instead of running `/login litellm`. No login is needed, and Pi injects the discovered models, so the block carries only `baseUrl` and `apiKey`:

```json
{
  "providers": {
    "litellm": {
      "baseUrl": "https://litellm.your-domain.com",
      "apiKey": "$LITELLM_API_KEY"
    }
  }
}
```

`apiKey` is a Pi config value, so `$ENV_VAR`, `${ENV_VAR}`, `!command`, and a literal key all work, with a literal `$` escaped as `$$`. Prefer `$ENV_VAR` over a literal key: a key written literally here is exactly as readable on disk as one in `auth.json`.

Only the global `~/.pi/agent/models.json` is read. A project-level file is never consulted, so a cloned repository cannot point this provider at a proxy of its own — the same rule [Direct OIDC login](#direct-oidc-login) states for `settings.json`.

This covers long-lived tokens. SSO and other short-lived OAuth credentials still need `/login litellm`, because they require a browser round trip and refresh.

#### Precedence

A provider block may live in `models.json` or `settings.json`. The two merge per field, with `models.json` winning, and `skills`, `mcp`, and `budget` are read from `settings.json` only. `models.json` also accepts the default provider as `litellm.providers.litellm`, the same shape `settings.json` uses.

A stored `/login` credential still takes precedence over a configured `apiKey`. Pi reads the top-level `providers.litellm` block itself, though, which changes three things:

- Pi applies its `baseUrl` to every model, so a stored `/login` credential for a different proxy hides them all. To move a provider that already has a stored credential over to `models.json`, run `/logout litellm` first.
- Pi hands its `apiKey` to the provider as a credential, so that key also outranks a Google ADC token. A key in `litellm.providers.litellm` or `settings.json` ranks below ADC.
- Pi validates the fields it knows there, so `headers` must be an object. A `$LITELLM_HEADERS` string belongs in `litellm.providers.litellm`.

### Multiple LiteLLM provider aliases

Add alias providers in `~/.pi/agent/settings.json` under `litellm.providers`, or in `~/.pi/agent/models.json` under the same shape. Pi rejects a `models.json` without a top-level `providers` object, so a file that holds only aliases needs `"providers": {}` as well. Each alias is registered as a separate Pi provider name, so models appear as `litellm/model-id` and `litellm-anthropic/model-id`. In `models.json`, the default provider is usually written as the top-level `providers.litellm` shown in Option C instead.

```json
{
  "litellm": {
    "providers": {
      "litellm-anthropic": {
        "baseUrl": "https://litellm.your-domain.com",
        "apiKey": "$LITELLM_CLAUDE_KEY",
        "headers": "$LITELLM_HEADERS"
      }
    }
  }
}
```

You can also override the default provider through the same shape:

```json
{
  "litellm": {
    "providers": {
      "litellm": {
        "baseUrl": "https://litellm.your-domain.com",
        "apiKey": "$LITELLM_API_KEY",
        "headers": "$LITELLM_HEADERS"
      },
      "litellm-anthropic": {
        "baseUrl": "https://litellm.your-domain.com",
        "apiKey": "$LITELLM_CLAUDE_KEY",
        "headers": "$LITELLM_HEADERS"
      }
    }
  }
}
```

Provider fields:

| Field | Default | Effect |
|---|---|---|
| `baseUrl` | `LITELLM_BASE_URL` for `litellm`; required for aliases | LiteLLM proxy URL, with or without `/v1`. Must be a full `http`/`https` URL; a provider with no resolvable base URL exposes no models (see [Model host enforcement](#model-host-enforcement)) |
| `apiKey` | `LITELLM_API_KEY_HELPER`/`LITELLM_API_KEY` for `litellm`; required for aliases | Pi config value for this provider's key. Use `$ENV_VAR`, `${ENV_VAR}`, `!command`, or a literal key. Escape a literal `$` as `$$`. |
| `headers` | `$LITELLM_HEADERS` for `litellm`; unset for aliases | JSON string env reference or inline object of request headers |
| `displayName` | `LITELLM_DISPLAY_NAME` / `"LiteLLM"` for `litellm`; alias name for aliases | Label shown in Pi UI |
| `enabled` | `true` | Set `false` to skip or disable an alias |
| `oidc` | unset | Global settings only. Sign in directly with an OpenID Connect identity provider instead of the LiteLLM-hosted flows; see [Direct OIDC login](#direct-oidc-login) |
| `customerClaim` | unset | JWT claim, or a list of claims to try in order, whose value is sent as `x-litellm-customer-id`; see [Customer attribution](#customer-attribution) |
| `allowInsecureHttp` | `false` | Set `true` to permit plaintext HTTP for this provider, for example `http://host.docker.internal`. Credentials and request data will not be encrypted. Loopback HTTP works without this setting. |
| `useGcloudTokenAuth` | `false` | Aliases only. Set `true` to use Google Application Default Credentials (ADC) as this alias's bearer token. `litellm` ignores this field and uses ADC only when `LITELLM_GCLOUD_TOKEN_AUTH` is enabled. |
| `enableOAuth` | `false`, or `true` with `oidc` | Aliases only. Set `true` to offer LiteLLM SSO browser login for this alias. `litellm` ignores this field and always offers it. |

#### Configuration & credential precedence

- **Provider definition merging precedence:**
  When discovering and configuring provider aliases from multiple sources, definitions are merged in the following order:
  1. Base provider definitions from `LITELLM_PROVIDERS_JSON`
  2. Discovered environment variables (`LITELLM_PROVIDER_<NAME>_*` and canonical list in `LITELLM_PROVIDERS`)
  3. Disk settings from `~/.pi/agent/settings.json` under `litellm.providers`, merged per field with the provider blocks in `~/.pi/agent/models.json`, which win (see Option C). Disk settings override environment definitions, and setting `"enabled": false` removes or skips the provider.

  Each later source overrides `displayName`, `allowInsecureHttp`, `useGcloudTokenAuth`, `enableOAuth`, and the MCP toggle. `baseUrl`, `apiKey`, and `headers` work differently: a value configured in `settings.json`, `models.json`, or `LITELLM_PROVIDERS_JSON` always wins, and `LITELLM_PROVIDER_<NAME>_BASE_URL`, `_API_KEY_HELPER`, `_API_KEY`, and `_HEADERS` apply only when neither sets that field.

- **Credential resolution precedence:**
  When authenticating requests for any provider:
  1. Saved interactive credentials in `~/.pi/agent/auth.json` (from `/login <provider>` or OAuth SSO), then the `apiKey` of `models.json`'s top-level `providers.litellm`, which Pi hands to the provider as a credential
  2. Google Application Default Credentials (for an alias with `useGcloudTokenAuth` or `_USE_GCLOUD_AUTH`; for `litellm` when `LITELLM_GCLOUD_TOKEN_AUTH` is enabled)
  3. Configured `apiKey` from settings (`settings.json`, `litellm.providers` in `models.json`, or `LITELLM_PROVIDERS_JSON`, including `$ENV_VAR` and `!command`)
  4. Provider-scoped API key helper (`LITELLM_PROVIDER_<NAME>_API_KEY_HELPER`)
  5. Provider-scoped API key (`LITELLM_PROVIDER_<NAME>_API_KEY`)
  6. For the default `litellm` provider only: fallback to global `LITELLM_API_KEY_HELPER` then `LITELLM_API_KEY`.

### Optional LiteLLM features

LiteLLM Skills and MCP integration are off by default and need `"enabled": true`; before 6.0.0 both were on. The budget footer is on by default. Turn them on or off, choose how MCP tools reach the model, or choose how budgets are shown, globally in `~/.pi/agent/settings.json`:

```json
{
  "litellm": {
    "skills": {
      "enabled": true
    },
    "mcp": {
      "enabled": true,
      "exposure": "deferred",
      "toolExposure": {
        "*delete*": "hidden",
        "github-search_code": "direct"
      }
    },
    "budget": {
      "enabled": true,
      "display": "all"
    }
  }
}
```

Setting `skills.enabled` to `true` adds the Skills Gateway management tools, skill fetching, and system-prompt injection. Setting `mcp.enabled` to `true` makes the extension register the proxy's MCP server; an `mcp` block without it, such as one that only sets `exposure`, registers nothing and says so at startup. Setting `budget.enabled` to `false` registers no budget footer, polls, or `/litellm-budget` command; `budget.display` is described under [Budget status](#budget-status). Restart Pi after changing these settings.

MCP can also be enabled or disabled per provider, though a provider setting cannot turn it on while MCP is off as a whole (`mcp.enabled` is not `true`, or `LITELLM_ENABLE_MCP` switches it off):
- In `~/.pi/agent/settings.json`: set `providers.<name>.mcp.enabled` (or `providers.<name>.enableMcp`) to `false` (or `true`).
- In environment variables: set `LITELLM_PROVIDER_<NAME>_ENABLE_MCP` or `LITELLM_PROVIDER_<NAME>_MCP_ENABLED` to `"0"` or `"false"` to disable MCP for a specific provider.

The three features also read global environment variables that override the `settings.json` block: `LITELLM_ENABLE_SKILLS`, `LITELLM_ENABLE_MCP`, and `LITELLM_ENABLE_BUDGET`. A set value replaces the block's `enabled`, read like every other boolean here: `1` or `true` (in any case) turns the feature on, and anything else, including `0` and `false`, turns it off. An unset, empty or blank value defers to the block. A provider with MCP disabled stays without it under `LITELLM_ENABLE_MCP=1`. They let one settings file serve hosts whose features differ, and a container or CI job can run with model sync only: `LITELLM_ENABLE_MCP=0 LITELLM_ENABLE_SKILLS=0 LITELLM_ENABLE_BUDGET=0 pi`. To keep what releases before 6.0.0 did without editing settings: `LITELLM_ENABLE_MCP=1 LITELLM_ENABLE_SKILLS=1 pi`.

Restart Pi after changing these settings.

`mcp.exposure` and `mcp.toolExposure` are passed to Pi unchanged and mean what they mean in a Pi `mcp.json` server entry: `codemode` (Pi's default when `exposure` is unset; callable from Pi's `codemode` scripts), `deferred` (declared to the model once Pi's `tool_search` loads it), `direct` (declared on every request), or `hidden`. `toolExposure` keys are tool names as LiteLLM's `/mcp` endpoint offers them, which LiteLLM prefixes with the server name, for example `github-search_code`; `*` matches any characters. Pi validates both settings, and an unusable value is reported once.

Treat the configured LiteLLM proxy as trusted: Skills can add instructions to the system prompt, and MCP can expose tools the agent may call. Disable these integrations when the proxy, its administrators, or its configured content are not fully trusted.

## Use

```
/model
```

To refresh catalogs on demand, run `/litellm-refresh` for every configured LiteLLM provider, or `/litellm-refresh <provider>` for one alias. It works with `PI_OFFLINE` set, which stops Pi's own `/model` refresh from contacting the network. It contacts only the configured proxies: `LITELLM_OFFLINE=1` and `LITELLM_DISCOVERY_TIMEOUT_MS=0` still disable it, and models.dev enrichment stays off under `PI_OFFLINE`. Each provider reports its model count, the failure, or missing credentials. MCP tools are not part of this refresh; run `/mcp reconnect <provider>` to reconnect a provider's MCP server.

Every request routed through a configured LiteLLM provider includes Pi's canonical session ID in the
`x-litellm-session-id` header. This groups Chat Completions, Responses, and native Messages requests in LiteLLM without
adding transport-specific fields to request bodies.

### Customer attribution

When the credential is a JWT, `customerClaim` sends one of its claims as `x-litellm-customer-id`, so LiteLLM tracks spend for that customer:

```json
{ "litellm": { "providers": { "litellm": { "customerClaim": ["email", "preferred_username"] } } } }
```

The first claim with a printable ASCII value is used, for chat, compaction, image and classifier requests. It is off by default because LiteLLM always honors this header: the customer's own budget then applies, and a proxy can refuse a customer it does not know. A credential without a usable claim, such as a virtual key, sends no header and is reported once. A `x-litellm-customer-id` in `headers` takes precedence. A client can send any value here, so to enforce attribution set `end_user_id_jwt_field` in the proxy's JWT auth instead.

## Budget status

Pi's footer shows the LiteLLM budgets set for your credential, its user, its team, and its organization, for the active model's provider:

```
LiteLLM key $3.10/$10 · user $40/$100 · team $412/$1k · member $20/$50 · org $9.2k/$50k
```

Each segment is spend and limit for one level: `key`, `user`, `team`, `member` (your own budget inside the team), and `org`, in that order. These are the limits set on each level, and LiteLLM may not enforce every one of them on this key: since LiteLLM 1.95, a user's personal budget applies to a team key only when the operator sets `apply_user_budget_to_team_keys`. A level whose limit is unset, `null`, or `0` is not shown, so with no budgets the footer is empty. A segment is dim, turns to the warning colour from 80 % used, and to the error colour from 100 %. Set `"display": "tightest"` to show only the level with the least money left, with its percentage and reset time; any other `display` value falls back to `"all"` with a warning:

```
LiteLLM team $412/$1k (41%) · resets 12d
```

The footer carries only the provider's display name, these labels, and numbers; team names, key aliases, and proxy messages never reach it.

The extension reads `/key/info` first, then `/v2/user/info` (`/user/info` on older proxies) and `/team/info`, then `/organization/list`, with the provider's own credential and custom headers, and only from that provider's proxy. LiteLLM's permissions decide what you can see:

- A team key without a user shows no `user`, `member`, or `org` level.
- A JWT credential, such as the one a [Direct OIDC login](#direct-oidc-login) presents, has no key row, so `/key/info` cannot be read. It shows the `user` level and, when that user belongs to exactly one team, that team's `team`, `member`, and `org` levels. With several teams, the one LiteLLM charges depends on the proxy's JWT settings, so only `user` shows. A virtual key whose `/key/info` cannot be read shows no team levels, because its user's team need not be the one the key is charged to.
- Organization budgets need LiteLLM Enterprise.
- A key whose `allowed_routes` exclude the info routes cannot be polled. It falls back to the `x-litellm-key-spend` and `x-litellm-key-max-budget` headers on every model response, which show only the `key` level, and only when the key has a limit.
- An endpoint that answers 4xx (other than 429) or 500 is not asked again until the credential or the custom headers change, or you run `/litellm-budget`. LiteLLM answers 500 for errors that repeat on every call, such as a proxy without a database. Other errors keep the last values and are retried at the next refresh. Nothing is reported while polling.

It refreshes when a session starts, when you select a LiteLLM model whose numbers are older than a minute, and after a turn: 15 seconds later, so LiteLLM can record the turn's spend, and never within 60 seconds of the previous poll. Idle sessions do not poll. Between polls the response headers can only raise the key's spend. LiteLLM writes spend to its database every 10 to 60 seconds, and spend resets are applied by a job that runs about every 10 minutes, so spend can lag by up to a minute and a reset by about ten minutes; a reset time already past is not shown.

`/litellm-budget` forgets remembered 4xx and 500 answers, polls every configured LiteLLM provider now (or `/litellm-budget <provider>` for one), and prints a breakdown with two-decimal amounts, percentages, reset times, and the levels this credential cannot read, with their HTTP status:

```
LiteLLM ("litellm") budget
  key     $3.10 of $10 (31%), resets in 12h
  team    $412.30 of $1,000 (41%), resets in 24d
  Not readable with this credential: org (401)
```

Automatic polls need Pi's interactive UI and do not run under `LITELLM_OFFLINE=1`, `LITELLM_DISCOVERY_TIMEOUT_MS=0`, or `PI_OFFLINE`; header updates still apply. `/litellm-budget` is stopped by the first two only. The credential and custom headers are kept in memory only as a keyed digest, and proxy responses are reduced to the numbers shown and never logged.

When LiteLLM refuses a request because a budget is used up, the error says which budget, its spend and limit, and when it resets, in local time, instead of the proxy's reply:

```
Error: LiteLLM ("litellm"): out of budget. The team budget is used up ($1,000.50 of $1,000) and resets in 2d (2026-11-01 01:00).
```

LiteLLM 1.104.0 and later answer such a request with 422, and earlier releases with 429 or 400; the extension recognises the refusal by its text, whatever the status. Pi does not retry it. It used to retry LiteLLM's own text whenever that held a number like `500`. The figures and the reset come from the budget status, polled again for each refusal under the conditions automatic polls need. Without them, with `budget.enabled` set to `false`, or when the level cannot be read, the error says only which budget is used up. Budgets the footer does not show (end user, tag, project, model access group, and the proxy's own budget), budget windows (`budget_limits`), and per-model budgets keep LiteLLM's text after `out of budget.`, because they reset on their own schedules.

## Model transport

A `/model/info` route group uses native Anthropic `/v1/messages` only when every deployment explicitly reports Chat mode, identifies a Claude backend through an Anthropic-, Bedrock-, Vertex-, or Azure AI-capable adapter (`anthropic`, `bedrock`, `bedrock_converse`, `vertex_ai`, `vertex_ai-anthropic_models`, `azure_ai`), and every declared backend identity resolves the same Anthropic compatibility policy. Claude routed through Azure AI Foundry (`litellm_provider: azure_ai`, an `azure_ai/` model prefix, or `custom_llm_provider: azure_ai`, which covers a deployment LiteLLM reports as `anthropic` through its `base_model`) has two more conditions, both taken from LiteLLM: the configured `litellm_params.model` must contain `claude`, because LiteLLM selects its native Azure AI Messages config by that name alone and bridges any other deployment name to Chat Completions, and the proxy must report LiteLLM v1.80.12 or later. Earlier releases either have no native Messages config for `azure_ai` (before v1.80.10) or send the key in a header Azure's Anthropic endpoint refuses (v1.80.10 and v1.80.11). The version is read with the same single `GET /v1/responses/resp_version_probe` request described under [Protocols and prompt caching](#protocols-and-prompt-caching), sent only when such a group would otherwise be published on Messages; a pre-release or a proxy that omits `x-litellm-version` keeps it on Chat Completions. When the version cannot be read (no header, an unparsable value, or no answer), discovery warns once per route: `LiteLLM discovery: the proxy reported no readable version (x-litellm-version header); <n> route(s) whose transport, off thinking level or tool-request reasoning depends on it keep the conservative fallback: <routes>`. A `claude-<name>-<major>-<minor>` backend id resolves through its `claude-<name>-<major>` entry when the exact id is absent; an unknown generation stays on Chat Completions. Since 1.8.0, Pi's Anthropic catalog no longer lists Claude Sonnet 4.5, so from that version a Sonnet 4.5 route stays on Chat Completions without catalog prices or thinking levels unless its deployment reports them. When `supported_endpoints` is a list, it must include `/v1/messages`; an explicit endpoint list without it keeps the group on Chat Completions. A `null` value, which LiteLLM v1.100 and later report for models absent from their model map, counts as absent. An unresolved routing or base-model identity denies native Messages rather than being discarded from the unanimity check. Mixed-generation Claude groups can use Messages when their serializer policies match, with reasoning levels restricted to their common supported set. Groups with incompatible policies, mixed families, or unknown backend evidence remain on Chat Completions; unanimous explicit Responses mode takes precedence. Routes discovered through `/health` never select native Messages: Messages candidates are downgraded to Chat Completions with reasoning controls closed, while correlated Responses detail remains on Responses. Evidence-free `/v1/models` and wholly health-only `/health` groups take transport and presentation metadata from the bounded Pi catalog lookup: `openai-responses` when the catalog says so, otherwise Chat Completions. They expose no speculative reasoning selector and never select native Messages. Catalog identity such as Amazon Bedrock remains separate from the selected wire protocol.

Native Messages authenticates with `x-api-key`; every transport carries the `x-litellm-session-id` header described above. Strict JSON-schema tools are enabled separately from Messages transport and thinking compatibility: every deployment must affirm support for the actual route/API. Generic `supports_response_schema` and `supports_native_structured_output` metadata does not grant strict tools. Only deployments that LiteLLM reports with the `anthropic` adapter carry that evidence today. Claude served through Bedrock, Vertex or Azure AI therefore uses ordinary tool serialization, and a tool that requires strict sampling fails before the request is sent. The same routing rule applies to managed effort, which adds `thinking.block_binding` and mid-conversation effort markers under their `anthropic-beta` flags: hosted Claude endpoints such as Azure reject that field, so a Messages route with any deployment not routed only through Anthropic declares `supportsMidConvoEffort: false`. Thinking is otherwise unchanged: an adaptive-thinking Claude model still sends `thinking.type: "adaptive"` with the selected level as `output_config.effort`.

## Image generation

Routes whose every deployment reports `mode: "image_generation"` in `/model/info` are published as Pi image models
(for example `litellm/gemini-nano-banana-2.1`). Like Pi's other image models they do not appear in `/model`; scripts
reach them through Pi's `codemode` tool:

```js
const painter = await models.getModelOfType("image", "litellm", "gemini-nano-banana-2.1");
const result = await models.generateImages(painter, {
  input: [{ type: "text", text: "A red fox in the snow, watercolor" }],
});
if (result.stopReason !== "stop") return result.errorMessage;
for (const block of result.output) if (block.type === "image") image(block);
```

Requests go to the proxy's OpenAI-compatible `/v1/images/generations` with the provider's own credential and
headers, so they work for any LiteLLM image deployment (`gpt-image-*`, `dall-e-*`, Gemini image models and others)
and are budgeted and logged by the proxy like chat requests. Usage cost comes from LiteLLM's `x-litellm-response-cost`
header when present; otherwise it is estimated from `input_cost_per_token` and `output_cost_per_image_token` (or
`output_cost_per_token`). Only routes found through `/model/info` qualify: `/v1/models` and `/health` carry no mode,
and groups that mix image and other modes, or wildcard routes, are withheld. Backends that answer with image URLs
instead of base64 data are reported as errors rather than fetched.

To edit or combine images, add them to the input next to the prompt:

```js
const result = await models.generateImages(painter, {
  input: [
    { type: "text", text: "Put this fox in a snowy forest" },
    { type: "image", data: foxBase64, mimeType: "image/png" },
  ],
});
```

A request with images goes to `/v1/images/edits` as multipart files. A model takes them when every deployment behind its
route lists `/v1/images/edits` in `supported_endpoints`, or has `mode: "image_edit"`; LiteLLM fills in that list for the
models it knows, and you can set it under `model_info` for others. For any other route an image returns an error without
a request. A route of `image_edit` deployments only edits, so the proxy rejects a prompt without an image.

## Classification

Decision routes are published as Pi classifier models (for example `litellm/decision-1`, backed by
`azure_ai/Microsoft-Decision-1`, or a `typesafe/jev-latest` route). A route qualifies when every deployment behind it
reports `mode: "evaluation"` or `"decisions"` in `/model/info`, or lists `/v1/systemone` or `/v1/decisions` in
`supported_endpoints`; a declared endpoint list without them withholds the route. Like Pi's other classifiers they do
not appear in `/model`; scripts reach them through Pi's `codemode` tool:

```js
const judge = await models.getModelOfType("classifier", "litellm", "decision-1");
const result = await models.classify(judge, {
  state: { text: "Please send me the report by Friday." },
  questions: {
    polite: {
      type: "bool",
      instructions: "Is the message polite?",
      criteria: { true: "The message is polite.", false: "The message is rude." },
    },
  },
});
if (result.stopReason !== "stop") return result.errorMessage;
return result.answers.polite.probability;
```

Question types are `bool`, `choice` and `score`. Requests go to the proxy's `/v1/systemone` (LiteLLM v1.104.2 and
later) with the provider's own credential and headers, and are budgeted and logged by the proxy like chat requests. A
`bool` question is sent as System One's `noul`. Usage cost comes from LiteLLM's `x-litellm-response-cost` header when
present; otherwise it is estimated from `input_cost_per_token` and `output_cost_per_token`. Only routes found through
`/model/info` qualify, and groups that mix decision and other deployments, or wildcard routes, are withheld. A chat
route that also lists `/v1/decisions`, such as OpenAI's GPT-6 Luna, is published as both a chat model and a classifier.

Whether a classifier takes images (`images: [{ type: "image", data, mimeType }]` next to `state`) depends on its route.
LiteLLM decides that per decisions adapter, not per model, and `/model/info` does not report it. A classifier is
published with `image` input only when every deployment's declared routing (`custom_llm_provider` and the
`litellm_params.model` prefix) names an adapter that takes images on the proxy's release:

| Adapter | From LiteLLM |
|---|---|
| `openai`, `cloudflare` | v1.108.0 |
| `azure`, `hosted_vllm`, `lm_studio` | v1.109.0 |
| `gemini`, `vercel_ai_gateway` | v1.111.0 |
| `typesafe` (only without other adapters in the route) | v1.108.0 |

Every other route stays text-only, including `litellm_proxy`, `nace` and `openrouter` deployments and deployments with
no declared routing. Discovery asks the proxy for its version only when a decision route could take
images; if the proxy reports none, those routes stay text-only and discovery says so once per route:

```text
LiteLLM discovery: the proxy reported no readable version (x-litellm-version header); 1 decision route(s) whose image input depends on it stay text-only: judge
```

Images are sent to `/v1/systemone` as data URLs, at most 4 per request, PNG, JPEG or WebP. More images, another type,
data that is not base64, or any image for a text-only route returns an error without a request. The checks are strict
because a proxy with `drop_params` set drops an image it cannot pass on and still answers, from the state alone.

TypeSafe routes take PNG and JPEG images in TypeSafe's own form instead: named `assets`, with their names placed before
your `state`, and the `TypeSafe-Danger-Zone-Images: true` header that opts in to its experimental image input. A route
that mixes TypeSafe with another adapter stays text-only, because no one form suits both.

## Optional environment variables

| Variable | Default | Effect |
|---|---|---|
| `LITELLM_API_KEY_HELPER` | unset | Command that prints a fresh LiteLLM bearer token. Takes precedence over `LITELLM_API_KEY`. The extension runs it while resolving request auth, and Pi's per-request auth path is uncached, so rotating/short-lived tokens stay fresh. |
| `LITELLM_DISPLAY_NAME` | `LiteLLM` | Custom display name for the default `litellm` provider in the Pi UI. |
| `LITELLM_ENABLE_BUDGET` | unset (feature on) | When set, overrides `litellm.budget.enabled` from `settings.json`: `1` or `true` keeps the budget footer, polls and `/litellm-budget`, anything else, including `0` and `false`, removes them; unset, empty or blank defers to the block. See [Optional LiteLLM features](#optional-litellm-features). |
| `LITELLM_ENABLE_MCP` | unset (feature off) | When set, overrides `litellm.mcp.enabled` from `settings.json`: `1` or `true` registers the proxy's MCP server, anything else, including `0` and `false`, registers none; unset, empty or blank defers to the block. See [Optional LiteLLM features](#optional-litellm-features). |
| `LITELLM_ENABLE_SKILLS` | unset (feature off) | When set, overrides `litellm.skills.enabled` from `settings.json`: `1` or `true` keeps the Skills tools and prompt injection, anything else, including `0` and `false`, removes them; unset, empty or blank defers to the block. See [Optional LiteLLM features](#optional-litellm-features). |
| `LITELLM_HEADERS` | unset | JSON object of extra headers sent to LiteLLM provider, discovery, MCP, and Skills Gateway requests. Provider aliases can use it with `"headers": "$LITELLM_HEADERS"`. |
| `LITELLM_PROVIDERS` | unset | Canonical comma- or whitespace-separated list of provider IDs to register. |
| `LITELLM_PROVIDERS_JSON` | unset | JSON string of provider configuration objects matching the `litellm.providers` settings schema. |
| `LITELLM_PROVIDER_<NAME>_*` | unset | Per-provider environment variables for base URL, API key, headers, display name, OAuth, Google auth, and MCP enable/disable toggle (`_ENABLE_MCP` / `_MCP_ENABLED`). See [Multi-provider environment variables](#multi-provider-environment-variables). |
| `LITELLM_STARTUP_KEY_HELPER` | unset | If set to `1`, activation runs `LITELLM_API_KEY_HELPER` (or the configured key helper) once to seed models at startup. Without it the helper is never run at activation, so a helper-only setup has no models in `pi -p` print mode until a refresh. |
| `LITELLM_GCLOUD_TOKEN_AUTH` | unset | If set to a non-empty value other than `0`, use Google Application Default Credentials as the LiteLLM bearer token source. This takes precedence over `LITELLM_API_KEY_HELPER` and `LITELLM_API_KEY` when no stored `/login litellm` credential exists. |
| `GOOGLE_APPLICATION_CREDENTIALS` | Google default ADC path | Optional path to an ADC JSON file used by `LITELLM_GCLOUD_TOKEN_AUTH`. If unset, the extension checks the default gcloud ADC locations. |
| `LITELLM_OFFLINE` | unset | If `1`, disable all model and MCP discovery, including post-login discovery; use cached models only when their stored canonical proxy root exactly matches the active credential root, including any path prefix. URL-standard host casing and default ports are canonicalized, but paths remain case-sensitive. |
| `PI_OFFLINE` | unset | Pi documents it as disabling automatic network activity, including model catalog refreshes. Any set value (including `0` or an empty string) disables startup model discovery and `/model` network refreshes. Run `/litellm-refresh`, or unset it, to discover; cached models can still be used offline. |
| `LITELLM_DISCOVERY_TIMEOUT_MS` | `5000` | Background and explicit discovery fetch timeout in ms; `0` disables automatic discovery |
| `LITELLM_CLI_JWT_EXPIRATION_HOURS` | `24` | CLI SSO token lifetime fallback for older proxies whose poll response omits `expires_in`; mirror a non-default proxy setting locally |
| `LITELLM_VERBOSE_DISCOVERY` | unset | If `1`, enable progress messages during model discovery (login, refresh, startup), including startup skip reasons, defaulted `/model/info` context windows, and merged `/model_group/info` group limits. Progress messages are off by default |
| `LITELLM_DEFAULT_CONTEXT_WINDOW` | `128000` | Context window assumed when neither LiteLLM's `/model/info` nor the catalog reports `max_input_tokens`. Set a positive integer for proxies whose custom aliases carry no metadata; an unset or unusable value keeps 128K |
| `LITELLM_TRUST_PROXY_LIMITS` | unset | If `1`, a deployment's explicit `model_info.max_input_tokens` / `max_output_tokens` win over Pi's catalog instead of taking the smaller of the two; the catalog still fills missing values and the group minimum still applies. A `models.json` `modelOverrides` entry still wins first |
| `LITELLM_MODELS_DEV` | unset | If `1`, enrich discovered metadata (limits, prices, effort lists) from models.dev, cached for 28 days in `litellm-models-dev.json`. Off by default because LiteLLM's `/model/info` is authoritative; use it when LiteLLM's model map lacks a model's metadata |

Only use a trusted `LITELLM_API_KEY_HELPER` or `!command`. Prefer an absolute executable path, keep secrets out of command arguments, and print only the token to stdout without logging it to stderr. With `LITELLM_STARTUP_KEY_HELPER=1` the helper also runs at startup, so set that flag only from a launcher you trust.

With `LITELLM_VERBOSE_DISCOVERY=1`, `/model/info` discovery reports published routes whose context window uses the fallback assumption (including wildcard expansions) on one line with the selected value, a count, and a sample of escaped route names. Each route is reported once per process. Explicit or authoritative catalog limits do not trigger it, even when numerically equal to the default. Set `model_info.max_input_tokens` on every deployment in the route to provide real limits; this diagnostic does not change discovery limits or routing.

`LITELLM_DISCOVERY_TIMEOUT_MS=0` disables automatic and explicit refresh model discovery. It does not replace the base URL or API key settings required to send requests when you are not using `/login litellm`.

### Google ADC token auth

When your LiteLLM proxy accepts Google OAuth access tokens, you can let the extension refresh tokens from Application Default Credentials:

```bash
gcloud auth application-default login
export LITELLM_BASE_URL="https://litellm.your-domain.com"
export LITELLM_GCLOUD_TOKEN_AUTH=1
```

Only `authorized_user` ADC files are supported. Service account JSON files are rejected with a warning. An `authorized_user` file with a missing, empty, or whitespace-only `client_id`, `client_secret`, or `refresh_token` is rejected before any token exchange. Tokens are refreshed in-process when Pi resolves request auth and cached in memory for 50 minutes.

## LiteLLM MCP tools

MCP is off until `litellm.mcp.enabled` is `true` or `LITELLM_ENABLE_MCP=1` (see [Optional LiteLLM features](#optional-litellm-features)).

LiteLLM serves the MCP servers it gateways over streamable HTTP at `/mcp`. For each configured provider, the extension then registers that endpoint as a Pi MCP server named after the provider (`litellm`, or the alias name), and Pi's built-in MCP client connects to it, lists its tools, and calls them. Tools are named `mcp__<provider>__<tool>` and appear in `/mcp`, where the server's connection state and errors are shown.

The registration does not copy the provider's API key or token. It uses Pi's `auth: { provider }` setting, so Pi sends the provider's current credential as `Authorization: Bearer` on every request, and token refreshes, Google ADC, and key helpers apply without registering again. Custom headers (`LITELLM_HEADERS`, or an alias's `headers`) are registered as configured, after `$` and a leading `!` are escaped so Pi does not expand them a second time. Pi sends provider credentials only over https or to a loopback host, so a proxy reached over plain http elsewhere (`allowInsecureHttp`) gets no MCP server, and the refusal is reported once.

The extension registers at startup and updates the registration before each agent turn. `/login litellm` disconnects the server as soon as it starts, before the new credential is stored, and the next turn connects again with the new credential and proxy root; a logout that leaves no root removes the server. `LITELLM_OFFLINE=1`, `LITELLM_DISCOVERY_TIMEOUT_MS=0`, and `PI_OFFLINE` register nothing. A server with the same name in your own `mcp.json` takes precedence over the extension's.

Before registering, the extension sends the proxy one MCP `initialize` with the credential and headers Pi will send, and ends the session it opened. LiteLLM 1.102.0 and later refuse it with 403 when no MCP servers are granted to the key, its team, or its organization, or none of them is allowed from your IP address. The extension then registers the server disabled: Pi does not connect to it, warn about it at startup, or turn on `codemode` for it, and `/mcp` lists it as disabled. Once servers are granted, enable it in `/mcp` for the session, or restart Pi, which checks again, as does a login. When a key helper (a `!command` key) or Google ADC is configured, the check is skipped and the server is registered enabled.

A proxy that checks budgets on `initialize` refuses it with its budget error once a budget is used up, and every MCP call then fails until the budget resets. The extension registers the server disabled in that case too, and says so once: `LiteLLM MCP ("litellm"): out of budget, so its MCP server is off for this session. Turn it on in /mcp once the budget resets.` After the reset, enable it in `/mcp` or restart Pi.

Pi reads the provider's credential when it sends each request, not when the server was registered. If another Pi process stores a login for a different proxy, this session's open connection can send that credential to the previous proxy until the next turn moves the server.

Earlier versions discovered tools through `/mcp-rest/tools/list` and registered them as `mcp_<server>_<tool>_<hash>`. Those names and the `<server>/<tool>` form of `toolExposure` keys no longer apply, and the `~/.pi/agent/litellm-mcp-pauses/` directory is no longer used.

Tools are only as trustworthy as the MCP servers behind your proxy: their descriptions and results are text the model reads.

## LiteLLM Skill Hub

Skills are off until `litellm.skills.enabled` is `true` or `LITELLM_ENABLE_SKILLS=1` (see [Optional LiteLLM features](#optional-litellm-features)).

With Skills on, if your LiteLLM proxy exposes `/claude-code/marketplace.json`, enabled skills are fetched before each agent turn and appended to the system prompt as a `litellm_skills` section. The extension falls back to the legacy `/v1/skills` Skills Gateway path when Skill Hub is unavailable. It also registers Pi tools for basic skill management:

- `litellm_skill_list`
- `litellm_skill_create`
- `litellm_skill_delete`

`litellm_skill_create` needs Skill Hub `sourceJson` metadata and a proxy that exposes `/claude-code/plugins`. It does not create skills from code: LiteLLM's `POST /v1/skills` is Anthropic's multipart Skills API.

## PiG

A Go port for [PiG](https://github.com/Pi-in-Go/PiG) lives in [`pig/`](pig/README.md). It reads the same
settings, environment variables and `auth.json` entries and needs PiG 0.9.5 or later; see [pig/README.md](pig/README.md)
to install it. A PiG native
provider cannot yet surface image or classifier models, so the port does not publish image generation or decision
routes.

## omp

The same package runs in [omp](https://github.com/can1357/oh-my-pi) (oh-my-pi) 19.8.11 or later:

```bash
omp plugin install pi-provider-litellm
```

omp has a LiteLLM provider of its own, which is enough for one proxy with an API key. This package replaces it under the
same name, `litellm`, and adds [Enterprise SSO](#enterprise-sso-login) and [Direct OIDC login](#direct-oidc-login)
(device code included), [aliases](#multiple-litellm-provider-aliases), key helpers and Google ADC,
[customer attribution](#customer-attribution), and this package's model discovery, which sends each model over Chat
Completions, Responses or native Messages.

The environment variables are the same. The `litellm` settings block goes into omp's own `~/.omp/agent/config.yml`; omp
moves an existing `settings.json` there itself on its first start. `models.json` is not read.

```yaml
litellm:
  providers:
    team-a:
      baseUrl: https://litellm.example.com
      oidc:
        issuer: https://idp.example.com
        clientId: example-client-id
```

Sign in with `/login <provider>`. omp's login has no menus, so choices are answered with a number. An API key entered
there is stored together with its proxy URL. Every request goes to the proxy its credential belongs to and carries the
`x-litellm-session-id` header, and usage cost comes from `x-litellm-response-cost` when the proxy sends it.

Not available in omp: image generation and classifier routes, LiteLLM MCP tools and Skill Hub, the budget footer, and
`/litellm-refresh`. omp caches a provider's models for two hours.

## Mocked LiteLLM smoke workflow

The `LiteLLM Smoke` GitHub Actions workflow starts VidaiMock and a real LiteLLM proxy on the runner. LiteLLM exposes route-distinct Chat, Responses, native Messages, and mixed-deployment models whose upstreams are served by VidaiMock. The smoke runner discovers those models through LiteLLM, asserts each model's expected API, exercises `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`, verifies the expected `x-litellm-response-cost` behavior, and proves endpoint coverage from captured LiteLLM request logs rather than response text.

This keeps the LiteLLM integration path under test but does not call real LLM APIs. No provider API keys or GitHub Models permission are required. The manual `LiteLLM Live Smoke` workflow (`.github/workflows/litellm-live-smoke.yml`) runs the same proxy and smoke runner against the real Claude API, publishing cheap Claude backends as native Messages, Chat Completions, and Responses routes; each run spends a few hundred tokens of real credits. It stores no API key: the proxy exchanges the run's GitHub OIDC token for a short-lived Claude API token through a Workload Identity Federation rule, whose IDs it reads from the repository variables named in that file. The smoke runner also asserts that discovery came from `/model/info` (`LITELLM_SMOKE_EXPECT_SOURCE`) so a silent fallback to `/v1/models` fails the run. The workflow also runs auth checks plus optional Postgres-backed auth checks when `LITELLM_LICENSE` is configured for virtual-key and admin-route behavior, then runs a non-interactive Pi CLI smoke with `--list-models` and `-p` against both the OpenAI-compatible and Anthropic-backed routes, so extension loading, model discovery, and real completion paths are covered without opening the TUI. It also runs an interactive Pi TUI smoke covering `/login litellm` and Pi's native `/model` refresh. VidaiMock returns fixed responses, so the real-proxy smoke does not exercise a model-originated tool call or thinking block; the native Messages compatibility suite covers thinking, tool use, tool results, and replay across turns.

## Development

This package requires Node.js `>=22.19.0`. CI currently uses Node `26.5.0`.

```bash
npm ci
npm run check
npm run clean && npm run build
```

`npm run check` runs Biome, type checking, the Vitest suite, and the supply-chain package-content guard. Pi installs and local smoke checks load the shipped `src/index.ts` entrypoint directly; `dist/` is verification output only.

Before changing package contents or dependency policy, also run:

```bash
npm run supply-chain:guard
npm pack --dry-run
```

Changes to the Go port in `pig/` are verified separately; see [pig/README.md](pig/README.md) for its `go test` and `pig package validate` steps.

The published npm package contains only `src`, `README.md`, `LICENSE`, and the `package.json` npm always includes. Pi loads the TypeScript source entrypoint for both npm and Git installs. The package does not expose a JavaScript or TypeScript library import; load it through Pi.

## Release

Releases are driven by semver tags named `v*.*.*`. The GitHub release workflow installs from the lockfile, then `npm publish` runs `prepublishOnly` to check the source, build `dist` for verification, verify the package contents, and publish to npm with provenance before the workflow creates a GitHub release. The same tag publishes the Go port from `pig/` as `pig-provider-litellm`.

Before tagging a release, keep the `package.json`, `package-lock.json` and `pig/package.json` versions in sync and verify the dry-run package contents.

## Model catalog

Dynamic catalogs are persisted by Pi in `~/.pi/agent/models-store.json`. Credentials remain in `~/.pi/agent/auth.json`. Legacy `litellm-models.json` model caches are ignored and never deleted. `litellm-models-dev.json` is the models.dev cache and is refreshed in place.

LiteLLM's `/model/info` is the metadata authority, so models.dev enrichment is an opt-in escape hatch. With `LITELLM_MODELS_DEV=1`, for every genuine `/model/info` row, including deployment details fetched through `/health`, the extension requests `https://models.dev/api.json` for enrichment and caches the result for 28 days in `~/.pi/agent/litellm-models-dev.json`. Without it, discovery neither requests models.dev nor reads that cache; Pi's own catalog still applies. Health-only entries without deployment details use the bounded Pi catalog lookup without models.dev enrichment. `PI_OFFLINE` suppresses activation-time discovery and the models.dev request. `LITELLM_OFFLINE=1` also disables LiteLLM discovery; direct discovery callers use only an existing models.dev cache and do not refresh it.

Opening `/model` refreshes configured provider catalogs in the background using Pi's native model lifecycle when network discovery is enabled.

Startup reuses that stored catalog instead of discovering again while the provider's entry is under 4 hours old and comes from the active proxy and the current discovery version. Interactive and RPC sessions still refresh it in the background; `pi -p` does not. For up to 4 hours after the last refresh, print mode can therefore miss a model added on the proxy or granted to your key, and after a key change on the same proxy it can list the previous key's models. Run `/litellm-refresh` or start an interactive session to update it sooner.

Pi documents `PI_OFFLINE` and `--offline` as disabling automatic network activity, including model catalog refreshes. Pi 0.87.1 adopted that wording to resolve [earendil-works/pi#8684](https://github.com/earendil-works/pi/issues/8684), without changing the behavior. Pi still checks only whether the variable is set, so `PI_OFFLINE=0` and an empty value also disable model refreshes. With `LITELLM_VERBOSE_DISCOVERY=1`, disabled startup discovery reports its reason, for example `startup discovery skipped (PI_OFFLINE)`. To discover models while keeping `PI_OFFLINE`, run `/litellm-refresh`. To allow all discovery for one invocation, use `env -u PI_OFFLINE pi` and do not pass `--offline`. If you only want to disable Pi's version check, use `PI_SKIP_VERSION_CHECK=1` instead; it does not apply offline mode's other network restrictions. See [#155](https://github.com/balcsida/pi-provider-litellm/issues/155).

### Behind a reverse proxy

A reverse proxy that forwards only `/v1/` to LiteLLM is enough for chat, image generation, classification and model
discovery, which reads the model details from `/v1/model/info` when `/model/info` does not reach LiteLLM.

LiteLLM serves the rest outside `/v1/`, whatever the base URL ends with: MCP tools (`/mcp`), routing groups
(`/model_group/info`), budget status (`/key/info`, `/user/info`, `/v2/user/info`, `/team/info` and
`/organization/list`), the Skill Hub (`/claude-code/`) and the `LiteLLM SSO` login. Forward those paths too if you use
them; the login needs several, so forwarding the whole proxy is simplest. [Direct OIDC login](#direct-oidc-login)
contacts only your identity provider and works either way.

With MCP turned on and no `/mcp`, Pi warns about the unreachable MCP server at every start.

### Model host enforcement

Models this provider dispatches are sent to the root resolved from the active credential. The extension hides a model from `/model` when its stored root, including any path prefix, does not match that credential, and its dispatch-time guard rejects stale, malformed, placeholder, and unsupported models before a request. For accepted models, the request URL is re-derived from the credential's proxy root instead of trusting a configured model URL. Explicit `allowInsecureHttp` settings continue to apply to this validation. Path prefixes are part of the root and remain case-sensitive.

Catalog filtering and dispatch are separate. Choosing a model by ID or restoring it from a session can skip filtering. Pi routes such a model to the provider when the provider's current catalog contains the same `api`, and since 1.11 also when the provider implements that `api`, which covers Chat Completions, Responses, and native Messages. For any other model Pi uses its global API implementation instead, bypassing this extension's dispatch-time host guard. The extension deliberately returns an ordinary model array rather than falsifying its contents through an overridden Array method.

To keep that fallback safe, resolved auth carries `baseUrl` set to the credential's proxy root. Pi applies it to every request path — the provider guard and the global fallback alike — so a stale, placeholder, or attacker-supplied model `baseUrl` is replaced with the credential root before the request leaves the process. The credential can only ever reach the host it was issued for. A model whose `api` is absent from the catalog may still fail to complete on the fallback path (the global implementation builds a slightly different URL), but it cannot exfiltrate the credential. When no usable root resolves, auth carries no `baseUrl` and the provider guard rejects the request outright.

Opening `/model` against the active proxy repopulates the protocols discovery actually selects, which is the supported way to use a model whose `api` is currently absent from the catalog.

A model is hidden when:

- no base URL resolves from settings or credentials
- the base URL is invalid or remains the `https://litellm.example.com` placeholder
- its stored root differs from the active credential root, such as after switching proxies or path-scoped tenants
- it declares an API this extension does not implement

Each distinct availability diagnostic is written once per session on stderr. `LITELLM_OFFLINE=1` does not recover a root mismatch: refresh online against the active proxy first, then return to offline use.

### Protocols and prompt caching

Discovery selects native Messages for proven Claude groups under the [Model transport](#model-transport) rules, Responses for OpenAI-family backends, and Chat Completions for other OpenAI-compatible backends. Azure deployments stay on Chat Completions unless an explicit Responses mode or a `supported_endpoints` list containing `/v1/responses` authorizes Responses; `api_version` alone does not prove support. Azure AI (`azure_ai/` prefix or `custom_llm_provider: azure_ai`) deployments additionally depend on the proxy version. On LiteLLM before v1.103.0, or when the version is unknown, they ignore a `supported_endpoints` list that contains `/v1/responses` and need an explicit `mode: "responses"`: those releases have no native Responses config for that provider, so they bridge `/v1/responses` through Chat Completions, and the bridge fails streaming with `list index out of range` on Azure's empty-choices chunks (BerriAI/litellm#34455) while the endpoint list, copied from the model cost map, still advertises `/v1/responses`. From v1.103.0 the list is honored again. Discovery reads the version from the `x-litellm-version` header of one extra request, `GET /v1/responses/resp_version_probe`, sent only when such a deployment (or an `azure_ai` Claude group awaiting native Messages, see [Model transport](#model-transport), or a Chat routing group whose tool-request reasoning depends on it, see [Routing groups](#routing-groups), or a decision route that could take images, see [Classification](#classification)) is published; LiteLLM answers it with an error and calls no model. A pre-release counts as older than the release it names, and a proxy that omits the header keeps these deployments on Chat Completions and draws the version warning described under [Model transport](#model-transport). Azure is detected from the adapter field, an `azure/` or `azure_ai/` model prefix, or the reported provider; other adapters follow the backend family because LiteLLM bridges `/v1/responses` to Chat Completions when the provider has no native Responses config (`litellm/responses/main.py`, `_bridges_to_chat_completions`). The family comes from the model id, not from LiteLLM's `openai/`, `openai_like/` or `custom_openai/` adapter prefix, so `openai/qwen3` stays on Chat Completions while `openai/gpt-5.5` uses Responses; a deployment opts into Responses with `mode: "responses"` or a `supported_endpoints` list containing `/v1/responses`. A route whose `model_info.base_model` prefix and `custom_llm_provider` name different providers is treated as unidentified and stays on Chat Completions, so it also does not get the local 128-tool preflight. When `/model/info` supplies `supported_endpoints`, that list takes precedence, and `mode: "responses"` remains an explicit Responses signal. An evidence-free fallback entry—a bare `/v1/models` id or a `/health` entry with no detail row—takes its protocol from the Pi catalog entry for its id; both evidence-free fallback paths also inherit presentation metadata from the bounded catalog lookup. An unknown id stays on Chat Completions. The route name alone authorizes nothing. A concrete id expanded from wildcard `/model/info` routes inherits the deployment evidence of the wildcard route LiteLLM would select for it, with the requested id substituted into the row's `model` the way LiteLLM serves it; the id is omitted when that selected route is not a published chat-style route. Chat Completions and Responses use `<root>/v1`; native Messages uses the proxy root directly. All three protocols pass through the provider's host guard. A model that reaches the provider with Pi's `azure-openai-responses` API, for example a stored entry taken from Pi's Azure catalog, is served as `openai-responses` at `<root>/v1` with the proxy credential, never with Azure URLs or `api-key` auth; any other API the proxy does not serve is still rejected before a request is sent. When an evidence-free cached `(no metadata)` entry can be enriched from the Pi catalog, it is restored on Responses only for a catalog Responses model and otherwise on Chat Completions, never Anthropic Messages. A model supplied only through `models.json` whose `api` this provider does not implement takes Pi's global API fallback rather than this provider's host guard; the credential-root pin (see [Model host enforcement](#model-host-enforcement)) still keeps the credential on the active proxy.

`cacheControlFormat: "anthropic"` applies only to Chat Completions, where Pi adds Anthropic `cache_control` markers. The Responses transport has a different compatibility type and uses native `prompt_cache_key` (plus supported retention fields), so Responses models must not receive `cacheControlFormat`. Freshly discovered OpenAI-family models forced onto Chat Completions are rejected locally when a request contains more than 128 tools; route them through Responses or reduce enabled extensions. Moonshot request-side reasoning suppression follows LiteLLM's routing provider, not `model_info.base_model`; response-side `<think>` normalization follows discovered Kimi-family evidence. Opaque aliases retain display normalization without sending Moonshot-only parameters to Azure- or Bedrock-hosted Kimi models. Strict tool-message repair requires every deployment to identify Kimi; Gemini effort normalization likewise requires consistent backend-family evidence. Claude-backed routes on native Messages or Chat Completions declare Pi's `promptCache` lifetimes (`short: 300`, `long: 3600` seconds, the values Pi's built-in Anthropic models use), so Pi's `cacheWarming` can keep their caches warm. Responses routes whose every deployment is GPT-5.6 or later and routes through LiteLLM's `openai`, `azure` or `azure_ai` provider declare `short: 1800`, the 30-minute default minimum lifetime OpenAI and Azure document for those models, and no `long` value. Claude routes on Responses, Chat routes to OpenAI models, earlier GPT models, GPT models served through a relay such as OpenRouter or GitHub Copilot, routes identified only by their name, and other backend families declare none, so Pi does not warm them. A `modelOverrides` entry for the route in the global `models.json` can change the values, and `cacheWarming: "off"` disables warming.

Discovery policy is versioned in Pi's persisted model catalog. After upgrading, an online refresh replaces legacy entries. Offline legacy entries remain usable without a diagnostic; the extension reports the discovery-version mismatch once only when an attempted online refresh fails. To force rediscovery or roll back across this policy change, delete the `litellm` entry from `~/.pi/agent/models-store.json` (or delete the file) and refresh once online.

### Deployment groups and metadata authority

LiteLLM may load-balance one public `model_name` across deployments with different backends or model versions. The extension reduces `/model/info` rows conservatively before publishing one Pi model. A deployment paused in LiteLLM's Model Management (`model_info.blocked: true`, LiteLLM v1.87.0 and later) is left out of the reduction because the router never serves it, and a route whose every deployment is paused is not published. A route group that mixes a chat-style deployment with an explicitly incompatible mode such as embedding is withheld entirely and reported with a bounded diagnostic.

- Responses is selected only when every deployment supports it under the protocol rules above; a deployment that requires Chat keeps the group on Chat.
- Vision and reasoning are advertised only when every routable deployment resolves them as supported. An explicit `supports_reasoning: false` suppresses all thinking controls, even when catalog or router effort metadata exists. Catalog thinking controls are intersected per level: a level is exposed only when every deployment maps it to the same value, while disagreement or absence becomes an explicit denial. Catalog maps are not complete effort lists, so absence has one exception: an omitted `minimal`, `low`, `medium` or `high` counts as Pi's default spelling of that level. An omitted `off`, `xhigh` or `max` still differs from an explicit mapping. Reasoning selectors additionally require an accepted wire carrier on every deployment. Public effort lists are intersected, explicit LiteLLM denials win, and `xhigh`/`max` need unanimous explicit support. Null or absent standard-effort flags have no opinion. A deployment that declares `model_info.reasoning_effort_levels` answers every level from that list, ahead of its per-level flags, as LiteLLM itself reads it.
- Context and output limits use the minimum resolved value across deployments. Per deployment, a Pi `models.json` `modelOverrides` entry for the identified backend model (Pi provider id plus model id, resolved from backend identity, never from the route name; the provider id is the one whose Pi catalog entry identifies the backend, such as `openai-codex` for a `chatgpt/` deployment, not the LiteLLM provider label) sets `contextWindow` / `maxTokens` ahead of both the router figure and the catalog; it applies only under unanimous catalog authority, and the group minimum still applies. Without an override, the smaller of the router's explicit figure and the catalog figure is used, or the router's figure first under `LITELLM_TRUST_PROXY_LIMITS=1`. Overrides are read from the global `models.json` only and take effect at the next discovery (`/litellm-refresh` or cache expiry). Pi applies `modelOverrides` only to that provider's own models, so one entry covers every LiteLLM route backed by the model:

  ```json
  {
    "providers": {
      "openai": {
        "modelOverrides": { "gpt-5.2": { "contextWindow": 500000 } }
      }
    }
  }
  ```

  Pi catalogue lookup prefers the deployment's provider-specific entry before falling back to the generic vendor entry; Azure and Azure AI therefore retain Azure-specific limits rather than being capped by a different OpenAI catalogue entry. When models.dev supplies a sparse vendor record, missing fields still use the provider-specific Pi catalogue.
- Each displayed base-price field uses the maximum only when every deployment resolves that field; unresolved fields remain zero and the model name is suffixed with ` (incomplete metadata)`. LiteLLM omits `cache_creation_input_token_cost` for backends that bill no cache write, so a deployment's missing cache-write price resolves to zero when its own catalog entry prices cache writes at zero (even when the group withholds catalog authority), or, when no catalog entry prices them, when its backend is DeepSeek. Otherwise a cache price the deployment omits takes its explicit `input_cost_per_token`, the rate LiteLLM bills it at (v1.103.0 and later; earlier releases bill it at zero, so the figure is an upper bound there): a cache-read price when the deployment's own catalog entry prices no cache read, and a cache-write price when that entry prices no cache write and the backend's family is unidentified. A self-hosted route priced with input and output only is therefore complete. A missing cache-write price for an identified family, Claude and GPT-5.6+ included, stays unresolved, because those backends can bill writes above the input rate.
- When complete base pricing comes from the catalog under unanimous catalog authority, tiered pricing is the conservative worst-case envelope. Its usable finite non-negative thresholds are the sorted union of every deployment's thresholds, and each price field at each interval is the maximum applicable rate across all deployments, floored by each deployment's base rate. Differing tier breakpoints are therefore preserved rather than treated as incompatible. An explicit `/model/info` base-price field replaces catalog pricing for that field at every threshold; catalog tiers remain for unaffected fields and are omitted only when every base-price field is explicit.
- Reduced route groups omit tier ladders when complete base-pricing or catalog authority is unavailable. Wildcard expansion retains every known tier from matching groups even when another match has incomplete metadata: suppressing a complete sibling's higher tier could understate the known worst-case rate. The ` (incomplete metadata)` marker remains because the resulting envelope is only as complete as the available ladders.
- Wildcard routes expand through `/v1/models`; dropped exact or wildcard groups suppress matching expanded ids.
- Expanded ids inherit conservative metadata bounds from every matching wildcard group, including the same union-threshold, maximum-applicable-rate tier envelope. Protocol and backend-family evidence follow the most-specific route LiteLLM selects, with every deployment of that selected route voting together.
- Catalog metadata is accepted only from unanimous deployment identities resolved from `model_info.base_model` first and `litellm_params.model` second; the public `model_name` route is never backend authority. `litellm_params.custom_llm_provider` is provider evidence for the selected backend model, while generic transport adapters are ignored. LiteLLM routes by it and prepends it to a configured model whose first segment differs, so without `model_info.base_model` a configured `org/model`, such as `openai/gpt-4o` with `custom_llm_provider: "openrouter"` or `Qwen/Qwen3-32B` with `custom_llm_provider: "hosted_vllm"`, is equivalent to `<provider>/org/model`: the full ID is preserved, routing and catalog authority stay with that provider, and family evidence comes from the model ID. This does not rewrite the public route or outgoing requests, or grant direct-provider-only features. A non-generic provider that conflicts with the prefix of `model_info.base_model`, or of the route name when nothing else identifies the backend, still withholds identity. Recognized provider prefixes remain identity evidence even when the named model is absent from that provider's catalog. Different concrete catalog models conflict even within one provider; an unresolved Azure deployment name may still use its resolved `base_model`. Conflicts across a group trigger the bounded ambiguous-authority diagnostic; ambiguous groups are not matched across all Pi provider catalogs. Cross-host Claude routes spanning providers such as Vertex and Bedrock may intentionally trigger this withholding: explicit router metadata remains usable, but the route does not borrow either host's catalog metadata.
- `/v1/models` and `/health` do not provide deployment-level backend identity. For `/v1/models`, an unqualified ID is resolved only within an explicitly recognized `owned_by` provider or through the bounded alias rules documented here (currently Anthropic aliases), and is never searched across every Pi provider catalog. Both `/v1/models` fallback entries and `/health` entries without deployment detail take their protocol from the matching Pi catalog model: `openai-responses` selects Responses, and every other or missing catalog API selects Chat. Wholly health-only groups also inherit presentation metadata from that bounded Pi catalog lookup; a bare row mixed with deployment details grants no catalog authority to the group. A route name substituted for an unreadable deployment `model_name` also denies router-reported thinking levels. Unresolved evidence-free entries retain the ` (no metadata)` marker; groups containing deployment details remain permanently incomplete when their evidence is insufficient.

The ` (no metadata)` suffix is reserved for unresolved, evidence-free entries mapped by the full `/v1/models` fallback or wholly health-only `/health` groups. During wildcard expansion after a successful `/model/info` response, IDs that match no surviving wildcard route are discarded. A matched wildcard expansion inherits its matching groups' authority and is either unmarked or marked ` (incomplete metadata)`, never ` (no metadata)`. A recognized `owned_by` provider that conflicts with a provider-qualified model ID instead receives ` (incomplete metadata)`, permanently withholding cache enrichment rather than falling through to the ID prefix. Only an unchanged evidence-free sentinel shape is eligible for bounded catalog enrichment on a later cache read, when it also refreshes provider compatibility metadata from the model ID, adopts Responses only for a catalog `openai-responses` model, and otherwise uses Chat.

The ` (incomplete metadata)` suffix marks reduced `/model/info` groups, incomplete matched wildcard expansions, or `/health` groups with deployment details and permanently prevents route-name cache enrichment. It means at least one metadata field is unknown, including cache pricing that the proxy omitted and neither the zero cache-write evidence nor the input-rate rule above resolves; known input/output prices may still be shown alongside the suffix.

### Routing groups

LiteLLM routing groups are a separate concept: a callable model name (`group_name`) that the router load-balances across one or more deployments (its `models` list) using a `routing_strategy`. The proxy lists such a group in `/v1/models` and `/model_group/info`, but never in `/model/info`, so a key whose `/model/info` lists other routes would not see it. Discovery requests `/model_group/info` alongside wildcard expansion and then publishes the names it lists that are not already a `/model/info` route, a paused route, a wildcard route, or an id matched by a wildcard expansion. A name is published only when `/v1/models` also lists it for the same key: LiteLLM answers a proxy admin's `/model_group/info` with every group on the proxy, including the ones the key's team may not call, and those requests fail with a 403. Discovery reuses the `/v1/models` reply from wildcard expansion and otherwise requests it only when a group name is left to check; when that list is denied, malformed, or unreachable, no group name is added. Besides routing groups, those names include the key and team aliases and the team public model names LiteLLM lists there; the A2A agents it lists as `a2a/<name>` (provider `a2a`) are not models Pi can drive and are skipped. It never overrides a route that `/model/info` or an expansion already published. The request is best effort: a 401, 403, 404, a malformed body, or a failed request leaves discovery exactly as it was, which is what a restricted virtual key sees on a proxy that does not expose the endpoint. Routing strategy, `routing_strategy_args`, and `model_priorities` do not change what the extension publishes; the proxy applies them when a request arrives.

`/model_group/info` reports metadata merged across the deployments behind a name and does not expose the member deployments to a restricted key. LiteLLM merges limits with the maximum (`max_input_tokens`, `max_output_tokens`), capabilities with OR (`supports_reasoning`, `supports_vision`), and endpoints as a union, and it keeps the last member's `supported_openai_params` instead of merging them, so a merged value can be wider than whatever member answers a request. Discovery applies the values as LiteLLM reports them and, when `LITELLM_VERBOSE_DISCOVERY=1`, warns once per group:

```
LiteLLM discovery: 1 model group(s) use merged /model_group/info limits and capabilities; they can be wider than an individual deployment supports: sonnet
```

- Chat Completions is used unless the merged endpoint list omits `/v1/chat/completions` and includes `/v1/responses`, or the row declares `mode: "responses"` without an endpoint list (older LiteLLM releases omit `supported_endpoints`), in which case it publishes Responses. A row with no usable endpoint, or an unsupported mode such as `embedding`, is withheld.
- `max_input_tokens` and `max_output_tokens` become the model's context window and output limit. They are the largest member's, so a request the router sends to a smaller member can still exceed that member's limits: the row has no per-member figure to take the minimum of, as discovery does for a `/model/info` route. A missing, non-positive, or non-integer value falls back to `LITELLM_DEFAULT_CONTEXT_WINDOW` (`128000` by default) and `16384` tokens.
- `supports_vision` adds image input; otherwise the model accepts text only.
- `supports_reasoning` exposes thinking controls only when the row also declares the `reasoning_effort` carrier (in `supported_openai_params`, or through a non-empty `supported_reasoning_efforts`). A `supported_reasoning_efforts` list answers every level, so `off` needs `none` in it. Without a list (LiteLLM reports none when any member is unknown), `off` and the standard `minimal`, `low`, `medium`, and `high` levels keep Pi's defaults, as for a deployment with no level evidence, and `xhigh` and `max` stay unavailable.
- On Chat Completions, a request that carries tools keeps its reasoning effort only on a proxy that reports LiteLLM v1.100.3 or later. The members are not identified, and GPT-5.5 and later reject `reasoning_effort` alongside function tools on Chat Completions; from v1.100.3, LiteLLM itself sends such a request to an `openai` or `azure` GPT-5.4+ or GPT-6 deployment through the Responses API (GPT-5.4 to 5.x from v1.82.2). On an older proxy, or one whose version cannot be read, the request is sent without its effort, and because Pi sends tools on most agent turns these groups then mostly answer without extended thinking. Discovery reads the version with the probe described under [Protocols and prompt caching](#protocols-and-prompt-caching), only when such a group would be published. LiteLLM recognizes the model by its deployment name, so an `azure` GPT-5.5+ deployment whose name hides the model can still reject the pair; selecting `off`, where the group offers it, avoids that. Requests without tools, and groups published on Responses, keep the effort on every version.
- Input and output prices come from the row's top-level field or else from every `deployment_pricing` entry, at the widest rate. Cache read and cache write prices come from every entry, and an entry that omits one is priced at its own input rate, which is what LiteLLM v1.103.0 and later bill. A price no entry can supply remains zero.
- The name carries the ` (incomplete metadata)` suffix, so route-name catalog enrichment stays disabled.

### Reasoning controls

Reasoning levels require deployment evidence for the parameter Pi sends: `reasoning_effort` for effort levels or `thinking` for a native thinking switch. Public route names never authorize these controls.

LiteLLM omits `supported_openai_params` for a deployment its model map does not describe. Such a deployment keeps the `reasoning_effort` carrier when its `model_info` explicitly sets `supports_reasoning: true`, which is the operator's opt-in. A `supported_openai_params` list that omits `reasoning_effort` still denies effort levels unless `litellm_params.allowed_openai_params` adds it. Kimi and DeepSeek generations are excluded because their contracts name their own carriers. Evidence-free fallback models retain catalog presentation metadata but expose no speculative selector.

GPT-5.5 and later reject `reasoning_effort` together with function tools on `/v1/chat/completions`. On a Chat route where any deployment's `model_info.base_model` or `litellm_params.model` names such a backend, tool requests turn reasoning off instead of failing or being answered by a router fallback: `reasoning_effort` is set to the model's declared off value, or removed when it declares none. GPT-6 and later fall back to their default effort when the field is omitted, so they get `none` either way. A model with no backend evidence falls back to its route name. Requests without tools keep their reasoning level. A model that cannot turn reasoning off, such as GPT-6 Astra, cannot call tools on Chat Completions at all. To keep reasoning on tool turns, serve the route through `/v1/responses` (see [Protocols and prompt caching](#protocols-and-prompt-caching)).

Kimi K2.5/K2.6 use an on/off thinking switch; K2.7 Code/Highspeed is always thinking. Kimi K3 and DeepSeek V4 use public effort evidence with LiteLLM overrides. Responses levels are translated to valid `reasoning.effort` values; Chat-only compatibility fields never reach Responses models. Legacy cached level maps remain usable while discovery refreshes, and stored Moonshot compatibility can restore safe display normalization.

The development probe runs against minimized snapshots with `npm run probe:proxy -- --snapshot tests/fixtures/proxy/prod-model-info-2026-09-04.json`. A bounded live matrix is available with `--live --base-url <proxy-url> --max-requests 100`; its request bodies use the discovered carrier and request policy.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| "no credentials" warning at startup | Env vars not set and no OAuth credential — run `/login litellm` |
| No models, or no new routes, while `PI_OFFLINE` is set | Pi skips every model network refresh, including the one `/model` starts. Run `/litellm-refresh`, or unset `PI_OFFLINE` (`PI_OFFLINE=0` is not enough) |
| `No models available` at startup, gone after a restart | A Pi startup race, not discovery — see [`No models available` at startup](#no-models-available-at-startup) |
| `/litellm-refresh` reports `refreshed 0 models` | Proxy returned an empty list — check pi's startup log and verify `/model/info`, `/v1/models`, or `/health` responds |
| `/model/info` returning 401/403/404 or an empty list | Expected behavior with virtual keys — extension falls back to `/v1/models`, after also trying `/v1/model/info` when `/model/info` is refused |
| `MCP servers need attention: litellm: failed` at every start, behind a reverse proxy | `/mcp` is not forwarded to LiteLLM — see [Behind a reverse proxy](#behind-a-reverse-proxy) |
| A LiteLLM routing group does not appear | The group is not in `/model/info`, and `/model_group/info` was denied (401/403/404) or unreachable for this key, so it could not be added; or `/v1/models` does not list the name for this key or could not be read, and a group is added only when the key can list it. `/v1/models` still lists the name when `/model/info` itself falls back, but the merged group metadata is only read from `/model_group/info` |
| Discovery times out | Increase `LITELLM_DISCOVERY_TIMEOUT_MS` or set `LITELLM_OFFLINE=1` to fall back on cached models. Offline mode does not recover a root mismatch, including a different path prefix — see [Model host enforcement](#model-host-enforcement) |
| A provider shows no models | The base URL is missing, invalid, still the placeholder, or its full root, including any path prefix, differs from the root in the cached catalog. Check stderr and see [Model host enforcement](#model-host-enforcement) |
| A configured or restored model fails to complete but never leaks the credential | Its `api` is absent from the current provider catalog, so Pi before 1.11 used global API fallback with the credential root pinned. Update Pi, or open `/model` against the active proxy to repopulate the protocol — see [Model host enforcement](#model-host-enforcement) |
| `LiteLLM discovery: ... route group(s) have missing or conflicting deployment provider evidence` | One or more deployments lack resolvable backend authority or resolve to different providers or concrete catalog models. Add consistent `litellm_params.model`, `model_info.base_model`, or adapter metadata; catalog-derived limits, pricing, and reasoning metadata are withheld meanwhile. This may be intentional for cross-host routes such as Vertex/Bedrock Claude. |
| `LiteLLM discovery: ... route group(s) mix chat-style and explicitly incompatible deployment modes` | A public route can select both a chat-style deployment and an incompatible deployment such as an embedding model. Give the embedding deployment its own `model_name`. |
| `LiteLLM (...): the request for "<route>" was answered by a fallback` | A successful HTTP response reports a LiteLLM router fallback (`x-litellm-attempted-fallbacks`). `/model/info` does not expose fallbacks, so protocol and model handling follow the requested route's own deployments. If the primary and fallback groups support Chat Completions, set `model_info.supported_endpoints: ["/v1/chat/completions"]` on the primary to avoid Responses-to-Chat bridging. This warning does not change routing or fix upstream bridging defects. It names only the requested route; LiteLLM reports the group and model that answered in the `x-litellm-model-group` and `x-litellm-model-name` response headers. Warned once per provider and route until the extension reloads; shown in the UI, or stderr without a UI. |
| A model is marked ` (incomplete metadata)` | `/model/info` or `/health` did not provide enough authoritative metadata. Explicit fields remain usable, but unknown cost fields are shown as zero and route-name cache enrichment stays disabled. |
| `the proxy reported no readable version (x-litellm-version header)` | The named `azure_ai` routes would use Responses or native Messages on a recent LiteLLM, and the named routing groups would keep their reasoning effort on tool requests, but the proxy (or something in front of it) did not return `x-litellm-version` on the probe request, so they keep the conservative fallback. Let the header through, or for Responses set `mode: "responses"` on the deployment. See [Model transport](#model-transport) and [Routing groups](#routing-groups). The same line naming `decision route(s)` means those classifiers stay text-only; see [Classification](#classification). |
| Cache miss notices after idle, no cache warming | The model declares no `promptCache`: only Claude-backed Messages and Chat routes and GPT-5.6+ Responses routes on OpenAI or Azure get one. Run `/litellm-refresh` after updating so stored models are rediscovered. |
| `401 Token expired` | Set `LITELLM_API_KEY_HELPER`. |
| No models with gcloud auth | Verify `gcloud auth application-default login` has been run or set `GOOGLE_APPLICATION_CREDENTIALS` to an `authorized_user` ADC file |
| Enterprise SSO waits for token insertion | The proxy returned 404/405 for `/sso/cli/start`, so Pi used the legacy flow — upgrade LiteLLM or paste the UI token |
| Enterprise CLI SSO start/poll fails | Check the proxy logs and verify `/sso/cli/start` and `/sso/cli/poll/{login_id}` are reachable; only 404/405 falls back to legacy login |
| Enterprise SSO login shows "virtual key generation failed" | The LiteLLM instance may lack a database (`/key/generate` requires one), your user account may lack key-generation permission, or the request timed out; the JWT is used directly as a fallback |
| Enterprise SSO token prompt fails with "SSO token is required" | The token field was left empty — paste the token copied from the LiteLLM UI |
| `LiteLLM (...): out of budget` | A LiteLLM budget is used up. The error names it and, when the budget status can read it, its reset time; `/litellm-budget` shows every level. Ask the proxy admin to raise the limit, or wait for the reset — see [Budget status](#budget-status) |
| MCP tools not showing | Run `/mcp` and check the provider's server: its state shows a connection or sign-in error. `disabled` means the proxy refused the key at startup, usually because no MCP servers are granted to it, its team, or its organization, or because a budget is used up, which is reported at startup; after a grant or the budget's reset, enable it in `/mcp` or restart Pi. Verify the proxy serves `/mcp` and that the key has MCP access |
| MCP tools listed but the model cannot call them | `codemode` and `deferred` tools are reached through Pi's `codemode` and `tool_search` tools. Check that neither is disabled; `--no-extensions` disables them and Pi's MCP client alike. Setting `litellm.mcp.exposure` to `direct` declares the tools on every request instead |
| Skills not affecting prompts | Verify the proxy exposes `/claude-code/marketplace.json` or `/v1/skills` and returns enabled skills |

### `No models available` at startup

Pi can finish startup before the provider availability snapshot is written, so the
initial model pick sees nothing even though discovery succeeded. The warning is intermittent and a
restart usually clears it. Nothing is wrong with the catalog: `/model` in the same session still
lists every discovered model, and picking one there fixes that session.

Scoping models keeps selection off that path, because Pi resolves the scope with its own awaited
availability pass before it picks a model. In `~/.pi/agent/settings.json`:

```json
{
  "enabledModels": ["litellm/*"]
}
```

Your `defaultProvider` and `defaultModel` still win as long as they match a pattern. `/model` then
opens on the scoped list, with a toggle inside the picker for the full catalog.

The extension cannot set this for you — Pi reads `enabledModels` before extensions activate.

## License

MIT — see [LICENSE](./LICENSE).
