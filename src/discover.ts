import { isIP } from "node:net";
import type { Api, Model } from "@earendil-works/pi-ai";
import type { BuiltinProvider } from "@earendil-works/pi-ai/providers/all";
import {
  LITELLM_DISCOVERY_VERSION,
  resolveBackendIdentity,
  resolveCatalogProvider,
  routesOnlyThrough,
} from "./backend-identity.js";
import {
  classifierImagesAwaitProxyVersion,
  type DiscoveredClassifierModel,
  mapFromClassifierModelInfoGroup,
} from "./classifiers.js";
import { type DiscoveredImageModel, mapFromImageModelInfoGroup, perMillion } from "./images.js";
import {
  type CatalogResolution,
  catalogResolution,
  closeSerializerPolicy,
  conservativeCostTiers,
  DEFAULT_MAX_TOKENS,
  defaultContextWindow,
  hasMixedIncompatibleDeploymentModes,
  isFallbackContextWindow,
  type MessagesBackendCompat,
  meetVendorCompat,
  normalizedMode,
  reduceModelGroup,
  type SemanticFamily,
  type SemanticModel,
  THINKING_DISABLE_FLOOR_VERSION,
  wireBoolean,
  wireString,
} from "./model-groups.js";
import { getModels, getProviders } from "./pi-catalog.js";
import { type ProxyVersion, type ProxyVersionFloor, probeProxyVersion, proxyVersionAtLeast } from "./proxy-version.js";
import { loadPublicCatalog, type PublicCatalog, type PublicCatalogRecord } from "./public-catalog.js";
import { intersectThinkingLevelMaps, THINKING_LEVEL_DEFINITIONS } from "./thinking-levels.js";
import type {
  DiscoveredModel,
  DiscoveredModelFor,
  DiscoveryOptions,
  DiscoveryResult,
  HealthResponse,
  LiteLLMApi,
  LiteLLMModel,
  LiteLLMModelPolicy,
  ModelGroupInfoEntry,
  ModelGroupInfoResponse,
  ModelInfoEntry,
  ModelInfoResponse,
  ModelProtocol,
  ModelsListEntry,
  ModelsListResponse,
} from "./types.js";

const DEFAULT_TIMEOUT_MS = 5000;
// Anthropic's documented 5-minute and 1-hour cache lifetimes; the values Pi's built-in Anthropic catalog uses.
// shortcut: `long` assumes the host offers the 1-hour TTL (Bedrock only does for Claude 4.5+), gate it on
// deployment routing if LiteLLM ever reports per-route TTL support.
const CLAUDE_PROMPT_CACHE = { short: 300, long: 3600 } as const;
// OpenAI's and Azure's documented 30-minute default minimum for GPT-5.6 and later. No `long`: the
// 12-hour lifetime needs `prompt_cache_options.ttl`, which Pi's long retention does not request.
const OPENAI_PROMPT_CACHE = { short: 1800 } as const;
// Relays (OpenRouter, Copilot, resellers) document no lifetime of their own and may bill or route differently.
const OPENAI_PROMPT_CACHE_ROUTES: ReadonlySet<string> = new Set(["openai", "azure", "azure_ai"]);
const HEALTH_DETAIL_CONCURRENCY = 8;
const reportedConflictingFamilyRoutes = new Set<string>();
const reportedWithheldRepairRoutes = new Set<string>();
const reportedDefaultedContextRoutes = new Set<string>();
interface HealthDeployment {
  entry: ModelInfoEntry;
  denyLevels: boolean;
  synthetic: boolean;
}
interface WildcardExpansionSource {
  model: DiscoveredModel;
  deploymentFamilies: readonly CatalogResolution["semanticFamily"][];
}
const GENERIC_TRANSPORT_ADAPTERS = new Set([
  "azure",
  "azure_ai",
  "custom_openai",
  "openai",
  "openai_like",
  "text-completion-openai",
]);
const PUBLIC_CATALOG_BUDGET_MS = 1000;
const PUBLIC_CATALOG_PROVIDER_BY_FAMILY = {
  claude: "anthropic",
  deepseek: "deepseek",
  gemini: "gemini",
  kimi: "moonshot",
  openai: "openai",
} as const;
const KNOWN_PROVIDER_SET = new Set<string>(getProviders());
export function normalizeBaseUrl(input: string, allowInsecureHttp = false): string {
  const url = new URL(input);
  const hostname = url.hostname.toLowerCase();
  const loopback =
    hostname === "localhost" || hostname === "[::1]" || (isIP(hostname) === 4 && hostname.startsWith("127."));
  if (url.protocol !== "https:" && !(url.protocol === "http:" && (loopback || allowInsecureHttp))) {
    throw new Error("LiteLLM base URL must use HTTPS except for loopback hosts");
  }
  return trimTrailingSlashes(input).replace(/\/v1\/?$/i, "");
}

// A loop, not /\/+$/: that regex backtracks quadratically on a long slash run followed by another character.
export function trimTrailingSlashes(value: string): string {
  let end = value.length;
  while (end > 0 && value[end - 1] === "/") end--;
  return value.slice(0, end);
}

// Matches both the conventional `anthropic/...` prefix and aliases that
// LiteLLM deployments commonly assign to Anthropic-backed routes (e.g.
// `google/claude-sonnet-4-6`, `opus-4.7`, `sonnet-4.6`, `haiku-4.5`). Without
// the `cacheControlFormat: "anthropic"` flag, pi never relays cache_control
// markers through the proxy, so prompt caching silently no-ops on Claude models.
const ANTHROPIC_MODEL_PATTERN = /(?:^|[-_/.:])(?:anthropic\/|(?:claude|fable|opus|sonnet|haiku)(?=$|[-_/.:]))/i;
const MOONSHOT_MODEL_PATTERN = /^(moonshotai\/|moonshot\/|kimi[-/])/i;
const FORCED_THINKING_MODEL_PATTERN = /(?:^|[-/])thinking(?:[-/]|$)/i;
// GPT ids appear bare, prefixed, or dated (`gpt-6-sol`, `llm-gateway/gpt-5.5`,
// `gpt-5.5-20260504143601`); match them all so the tool+reasoning workaround
// survives renames. `gpt-4o` and `gpt-oss` carry no generation number here.
const GPT_GENERATION_PATTERN = /(?:^|\/)gpt-(\d+)(?:\.(\d+))?(?=$|[-.])/i;

export function isMoonshotModel(modelId: string): boolean {
  return MOONSHOT_MODEL_PATTERN.test(modelId);
}

function gptGeneration(modelId: string): [major: number, minor: number] | undefined {
  const match = GPT_GENERATION_PATTERN.exec(modelId);
  return match ? [Number(match[1]), Number(match[2] ?? 0)] : undefined;
}

// GPT-5.5 and later reject `reasoning_effort` alongside function tools on
// /v1/chat/completions ("use /v1/responses").
export function isGpt55OrNewerModel(modelId: string): boolean {
  const generation = gptGeneration(modelId);
  return generation !== undefined && (generation[0] > 5 || (generation[0] === 5 && generation[1] >= 5));
}

// GPT-5.6 and later keep a cached prefix for at least 30 minutes by default.
function isGpt56OrNewerModel(modelId: string): boolean {
  const generation = gptGeneration(modelId);
  return generation !== undefined && (generation[0] > 5 || (generation[0] === 5 && generation[1] >= 6));
}

// GPT-6 also rejects an omitted effort there: it falls back to its default effort.
export function isGpt6OrNewerModel(modelId: string): boolean {
  const generation = gptGeneration(modelId);
  return generation !== undefined && generation[0] >= 6;
}

function shouldSuppressReasoningContent(modelId: string): boolean {
  return isMoonshotModel(modelId) && !FORCED_THINKING_MODEL_PATTERN.test(modelId);
}

export function emitsThinkTags(modelId: string): boolean {
  return shouldSuppressReasoningContent(modelId);
}

export function responsesCompat(modelId: string): DiscoveredModelFor<"openai-responses">["compat"] {
  // Pi's Responses transport has no cacheControlFormat setting and uses
  // Responses-native prompt-cache fields instead of Anthropic cache_control markers.
  return isMoonshotModel(modelId) ? { supportsDeveloperRole: false } : undefined;
}

export function completionsCompat(
  modelId: string,
  semanticFamily?: CatalogResolution["semanticFamily"],
): DiscoveredModelFor<"openai-completions">["compat"] {
  // Conflicting deployment evidence must not re-enable route-name inference.
  if (semanticFamily === "conflicting") return { supportsStore: false };
  if (semanticFamily === "kimi" || (semanticFamily === undefined && isMoonshotModel(modelId))) {
    return {
      supportsStore: false,
      supportsDeveloperRole: false,
      supportsReasoningEffort: false,
      supportsStrictMode: false,
      maxTokensField: "max_tokens",
    };
  }
  if (semanticFamily === "claude" || (semanticFamily === undefined && ANTHROPIC_MODEL_PATTERN.test(modelId))) {
    return { supportsStore: false, cacheControlFormat: "anthropic" };
  }
  return { supportsStore: false };
}

// Before v1.103.0 LiteLLM has no native Responses config for the `azure_ai`
// provider, so every azure_ai deployment reaches `/v1/responses` through the
// Chat Completions bridge. That bridge crashes on Azure's empty-`choices` stream
// chunks with "list index out of range" (BerriAI/litellm#34455), while the same
// deployment streams fine on `/v1/chat/completions`. v1.103.0 guards the bridge
// and serves azure_ai natively where the host allows it.
const AZURE_AI_RESPONSES_FLOOR: ProxyVersionFloor = [1, 103, 0];

function isAzureAiDeployment(entry: ModelInfoEntry): boolean {
  const adapter = wireString(entry.litellm_params?.custom_llm_provider)?.trim().toLowerCase();
  const configuredModel = wireString(entry.litellm_params?.model)?.trim().toLowerCase();
  return adapter === "azure_ai" || /^azure_ai\//.test(configuredModel ?? "");
}

function listsResponsesEndpoint(entry: ModelInfoEntry): boolean | undefined {
  const endpoints = entry.model_info?.supported_endpoints;
  return Array.isArray(endpoints) ? endpoints.some((endpoint) => endpoint === "/v1/responses") : undefined;
}

// An azure_ai `supported_endpoints` list is copied from the model cost map and
// describes the model, not the transport LiteLLM uses, so on its own it cannot
// authorize Responses. These are the only deployments whose transport the proxy
// version decides; discovery asks for the version only when one is published.
function transportAwaitsProxyVersion(entry: ModelInfoEntry): boolean {
  return (
    isAzureAiDeployment(entry) &&
    listsResponsesEndpoint(entry) === true &&
    normalizedMode(entry.model_info?.mode) !== "responses"
  );
}

function supportsResponses(entry: ModelInfoEntry, proxyVersion?: ProxyVersion): boolean {
  const listsResponses = listsResponsesEndpoint(entry);
  if (listsResponses === false) return false;
  if (normalizedMode(entry.model_info?.mode) === "responses") return true;
  if (transportAwaitsProxyVersion(entry) && !proxyVersionAtLeast(proxyVersion, AZURE_AI_RESPONSES_FLOOR)) return false;
  if (listsResponses === true) return true;

  const identity = resolveBackendIdentity(entry);
  if (identity?.family !== "openai") return false;
  const adapter = wireString(entry.litellm_params?.custom_llm_provider)?.trim().toLowerCase();
  const configuredModel = wireString(entry.litellm_params?.model)?.trim().toLowerCase();
  const reportedProvider = wireString(entry.model_info?.litellm_provider)?.trim().toLowerCase();
  const azureAdapter =
    adapter === "azure" ||
    adapter === "azure_ai" ||
    /^azure(?:_ai)?\//.test(configuredModel ?? "") ||
    reportedProvider === "azure" ||
    reportedProvider === "azure_ai";
  // An Azure API version describes the API surface, not whether this deployment
  // serves Responses. Require the explicit mode/endpoint evidence above instead
  // of promoting a working Chat route to an unavailable endpoint.
  // Generic adapters remain eligible for LiteLLM's Responses-to-Chat bridge.
  return !azureAdapter;
}

export function modelProtocol(
  modelId: string,
  modeOrEntry?: string | null | ModelInfoEntry,
  proxyVersion?: ProxyVersion,
): ModelProtocol {
  const selectedEntry =
    typeof modeOrEntry === "object" && modeOrEntry !== null
      ? { ...modeOrEntry, model_name: undefined }
      : { model_name: modelId, model_info: { mode: modeOrEntry } };
  return supportsResponses(selectedEntry, proxyVersion)
    ? { api: "openai-responses", compat: responsesCompat(modelId) }
    : { api: "openai-completions", compat: completionsCompat(modelId) };
}

export function buildCompat(modelId: string): DiscoveredModelFor<"openai-completions">["compat"] {
  return completionsCompat(modelId);
}

function toKnownProvider(provider: string | undefined): BuiltinProvider | undefined {
  if (!provider) return undefined;
  const normalized = provider.trim().toLowerCase();
  return KNOWN_PROVIDER_SET.has(normalized) ? (normalized as BuiltinProvider) : undefined;
}

// Anthropic recognition is derived from the single `catalogLookupIds` rule so a
// second alias pattern cannot drift away from it. Every Anthropic catalog id and
// every alias that maps onto one is canonicalized to a `claude-` lookup id,
// including single-number names and dated snapshots.
function catalogProviderCandidates(lookupIds: readonly string[], id: string, ownedBy?: string): BuiltinProvider[] {
  const candidates = [toKnownProvider(ownedBy), toKnownProvider(id.split("/")[0])];
  if (lookupIds.some((lookupId) => lookupId.startsWith("claude-"))) candidates.push("anthropic");
  return [...new Set(candidates.filter((provider): provider is BuiltinProvider => provider !== undefined))];
}

function resolveCatalogModel(
  id: string,
  ownedBy?: string,
): { provider: BuiltinProvider; model: Model<Api> } | undefined {
  const lookupIds = catalogLookupIds(id);
  for (const provider of catalogProviderCandidates(lookupIds, id, ownedBy)) {
    const model = findCatalogModelInProvider(provider, lookupIds);
    if (model) return { provider, model };
  }
  return undefined;
}

function findCatalogModel(id: string, ownedBy?: string): Model<Api> | undefined {
  return resolveCatalogModel(id, ownedBy)?.model;
}

export function enrichCachedModel(input: Model<Api>): Model<Api> {
  const restored = restoreCachedModelPolicy(input);
  // A model stored by a release that predates the transmissibility gate carries
  // whatever level map that release published, so the gate applies to the cached
  // map on the way in — not only to catalog metadata on the way out, which every
  // reasoning model skips via the guard below.
  const { thinkingLevelMap: cachedThinkingLevelMap, ...restoredWithoutLevels } = restored;
  const model = {
    ...restoredWithoutLevels,
    ...closeSerializerPolicy({
      api:
        restored.api === "anthropic-messages"
          ? "anthropic-messages"
          : restored.api === "openai-responses"
            ? "openai-responses"
            : "openai-completions",
      reasoning: restored.reasoning,
      vendorCompat: restored.compat,
      catalogLevels: cachedThinkingLevelMap,
      requireChatCarrier: true,
      allowInferredChatCarrier: false,
      acceptsResponsesReasoningControl: hasResponsesReasoningControl(restored),
    }),
  } as Model<Api>;
  // Reduced deployment groups use a distinct marker; this sentinel remains
  // exclusive to evidence-free fallback models that may be enriched safely. A window is
  // fallback evidence when it matches either default, so a cached entry still qualifies
  // after an operator configures LITELLM_DEFAULT_CONTEXT_WINDOW.
  if (
    !model.name.endsWith(" (no metadata)") ||
    model.reasoning ||
    model.thinkingLevelMap !== undefined ||
    model.input.length !== 1 ||
    model.input[0] !== "text" ||
    model.cost.input !== 0 ||
    model.cost.output !== 0 ||
    model.cost.cacheRead !== 0 ||
    model.cost.cacheWrite !== 0 ||
    model.cost.tiers !== undefined ||
    !isFallbackContextWindow(model.contextWindow) ||
    model.maxTokens !== DEFAULT_MAX_TOKENS
  ) {
    return model;
  }
  const catalogModel = findCatalogModel(model.id);
  // The gate above proved this window is an assumption, so it is re-derived rather than
  // restored: the cache is seeded offline, where discovery never re-reads the setting.
  if (!catalogModel) return { ...model, contextWindow: defaultContextWindow() };
  // Match evidence-free discovery: only an explicit Responses catalog transport
  // changes the protocol; all other catalog APIs continue through Chat.
  const api = catalogModel.api === "openai-responses" ? "openai-responses" : "openai-completions";
  return {
    ...model,
    name: catalogModel.name,
    // The cached compat stays as stored, so catalog levels are closed against it
    // rather than trusted because the catalog offered them.
    ...closeSerializerPolicy({
      api,
      reasoning: catalogModel.reasoning,
      vendorCompat: catalogProtocol(model.id, catalogModel).compat,
      catalogLevels: catalogModel.thinkingLevelMap,
      requireChatCarrier: true,
      allowInferredChatCarrier: false,
      acceptsResponsesReasoningControl: hasResponsesReasoningControl(model),
    }),
    input: catalogModel.input,
    cost: catalogModel.cost,
    contextWindow: catalogModel.contextWindow,
    maxTokens: catalogModel.maxTokens,
    api,
  };
}

function undecoratedBackendIds(id: string): string[] {
  const normalized = id.toLowerCase();
  const unprefixed = normalized.includes("/") ? normalized.slice(normalized.indexOf("/") + 1) : normalized;
  const routed = normalized.split("/").pop() ?? normalized;
  const variants = (candidate: string): string[] => {
    const undecorated = candidate.replace(/-v\d+(?::\d+)?$/, "").replace(/@[a-z0-9-]+$/, "");
    return [candidate, candidate.replace(/:\d+$/, ""), undecorated, undecorated.replace(/-\d{8}$/, "")];
  };
  return [...new Set([...variants(unprefixed), ...variants(routed)].filter(Boolean))];
}

function catalogLookupIds(id: string): string[] {
  const normalized = id.toLowerCase();
  const lookupIds = new Set([normalized]);
  const unprefixed = normalized.includes("/") ? normalized.slice(normalized.indexOf("/") + 1) : normalized;
  lookupIds.add(unprefixed);
  for (const candidate of undecoratedBackendIds(id)) lookupIds.add(candidate);

  const anthropicAlias = unprefixed.replaceAll(".", "-");
  const match = /^(?:claude-)?(opus|sonnet|haiku)-(\d+)-(\d+)$/.exec(anthropicAlias);
  if (match) lookupIds.add(`claude-${match[1]}-${match[2]}-${match[3]}`);
  if (anthropicAlias === "fable-5" || anthropicAlias === "opus-5") lookupIds.add(`claude-${anthropicAlias}`);

  return [...lookupIds];
}

function findCatalogModelInProvider(provider: BuiltinProvider, lookupIds: string[]): Model<Api> | undefined {
  const models = getModels(provider);
  for (const lookupId of lookupIds) {
    const normalized = lookupId.toLowerCase();
    const exact = models.find((model) => model.id.toLowerCase() === normalized);
    if (exact) return exact;
    const qualified = `${provider}/${normalized}`;
    const providerQualified = models.find((model) => model.id.toLowerCase() === qualified);
    if (providerQualified) return providerQualified;
  }
  return undefined;
}

function messagesCompatOf(model: Model<Api>): MessagesBackendCompat | undefined {
  // Native Messages is safe only when Pi's Anthropic catalog supplies the
  // serializer policy for that generation. Lookup tries the exact id first, then
  // that generation's entry; provider adapter metadata is not a wire contract.
  if (model.api !== "anthropic-messages") return undefined;
  const compat = (model as Model<"anthropic-messages">).compat;
  const carried: MessagesBackendCompat = {};
  if (compat?.forceAdaptiveThinking !== undefined) carried.forceAdaptiveThinking = compat.forceAdaptiveThinking;
  if (compat?.supportsTemperature !== undefined) carried.supportsTemperature = compat.supportsTemperature;
  return carried;
}

const ANTHROPIC_ROUTES: ReadonlySet<string> = new Set(["anthropic"]);
// Declared routing, not `model_info.litellm_provider`, which is a cost-map lookup of `base_model`:
// a Bedrock-routed deployment priced through an Azure row must not claim Foundry's beta handling.
const AZURE_AI_ROUTES: ReadonlySet<string> = new Set(["azure_ai"]);

// LiteLLM dropped the `thinking-binding-controls-2026-08-01` beta header on the way to Azure AI
// Foundry, so Foundry answered 400 for the `thinking.block_binding` that managed effort sends.
// v1.109.0 forwards it (and the client's `anthropic-version`) on native Messages.
const AZURE_AI_THINKING_BINDING_FLOOR: ProxyVersionFloor = [1, 109, 0];

// A deployment LiteLLM reports as billing no prompt cache cannot honor Pi's cache markers, whatever
// its backend family documents. Only an explicit denial counts; an absent flag says nothing.
function deniesPromptCache(entries: readonly ModelInfoEntry[]): boolean {
  return entries.some((entry) => wireBoolean(entry.model_info?.supports_prompt_caching) === false);
}

// Whether the proxy version decides this deployment's off thinking level: below the floor a
// think-by-default backend keeps thinking however the level is sent. `thinking_always_on` needs
// no version, since no release can disable that thinking.
function reasoningAwaitsProxyVersion(entry: ModelInfoEntry): boolean {
  return wireBoolean(entry.model_info?.thinking_on_by_default) === true;
}

function messagesStrictToolEvidence(entry: ModelInfoEntry, model: Model<Api>): boolean | undefined {
  // The Anthropic catalog describes the Anthropic API, so only deployments whose
  // declared routing names Anthropic keep its grant. A hosted route (Bedrock,
  // Vertex) can reject tools[].strict for the same model, and LiteLLM reports no
  // per-route strict-tool capability, so it stays unknown.
  if (!routesOnlyThrough(entry, ANTHROPIC_ROUTES) || model.api !== "anthropic-messages") return undefined;
  return (model as Model<"anthropic-messages">).compat?.supportsStrictTools;
}

function anthropicBackendLookupIds(id: string): string[] {
  const routed = (id.split("/").pop() ?? id).toLowerCase();
  const base = routed.replace(/^(?:[a-z0-9-]+\.)*anthropic[./]/, "");
  const lookupIds = new Set(undecoratedBackendIds(base));
  for (const candidate of lookupIds) {
    const generation = /^(claude-[a-z]+-\d+)-\d+$/.exec(candidate)?.[1];
    if (generation) lookupIds.add(generation);
  }
  return [...lookupIds];
}

// These are the LiteLLM adapters whose native request path can terminate at a
// Claude backend. Other adapters may expose Claude-like public aliases, but an
// alias alone is not evidence that LiteLLM accepts the Anthropic Messages schema.
// `azure_ai` (Azure AI Foundry) is a generic adapter that serves many vendors, so
// it qualifies only under `isAzureAiClaudeDeployment` and the proxy-version floor.
// Both also bind a deployment LiteLLM reports as `anthropic` (the cost-map provider
// of its `base_model`) while routing it through azure_ai.
const CLAUDE_CAPABLE_ADAPTERS = new Set([
  "anthropic",
  "azure_ai",
  "bedrock",
  "bedrock_converse",
  "vertex_ai",
  "vertex_ai-anthropic_models",
]);
const CLAUDE_MODEL_PATTERN = /(?:^|[./_-])(?:claude|opus|sonnet|haiku|fable)(?:$|[./_:-])/i;

// LiteLLM picks its native azure_ai Messages config by `"claude" in model.lower()`
// on the configured model alone and bridges a deployment named otherwise to Chat
// Completions, so a deployment routed through azure_ai stays on Chat here too.
function isAzureAiClaudeDeployment(entry: ModelInfoEntry): boolean {
  return wireString(entry.litellm_params?.model)?.toLowerCase().includes("claude") === true;
}

// LiteLLM registers that config in v1.80.10, but v1.80.10 and v1.80.11 send the
// key as `api-key`, which Azure's Anthropic endpoint refuses; v1.80.12 restores
// `x-api-key`. Earlier releases bridge `/v1/messages` to Chat Completions.
const AZURE_AI_MESSAGES_FLOOR: ProxyVersionFloor = [1, 80, 12];
const AZURE_AI_MESSAGES_FLOOR_VERSION: ProxyVersion = {
  major: AZURE_AI_MESSAGES_FLOOR[0],
  minor: AZURE_AI_MESSAGES_FLOOR[1],
  patch: AZURE_AI_MESSAGES_FLOOR[2],
  prerelease: false,
};

function routesThroughAzureAi(entry: ModelInfoEntry): boolean {
  return (
    wireString(entry.model_info?.litellm_provider)?.trim().toLowerCase() === "azure_ai" || isAzureAiDeployment(entry)
  );
}

// Whether the proxy version decides this deployment's Messages transport.
function messagesAwaitProxyVersion(entry: ModelInfoEntry): boolean {
  return routesThroughAzureAi(entry) && nativeMessagesCatalog(entry).messagesCompat !== undefined;
}

function nativeMessagesCatalog(
  entry: ModelInfoEntry,
): Pick<CatalogResolution, "messagesCompat" | "messagesStrictTools" | "messagesThinkingLevelMap"> {
  const adapter = wireString(entry.model_info?.litellm_provider)?.trim().toLowerCase();
  if (!adapter || !CLAUDE_CAPABLE_ADAPTERS.has(adapter) || deploymentFamily(entry) !== "claude") return {};
  if (routesThroughAzureAi(entry) && !isAzureAiClaudeDeployment(entry)) return {};
  const candidates = [entry.litellm_params?.model, entry.model_info?.base_model]
    .map((id) => wireString(id)?.trim())
    .filter((id): id is string => Boolean(id));
  if (candidates.length === 0 || !candidates.some((id) => CLAUDE_MODEL_PATTERN.test(id))) return {};
  const models = candidates.map((id) => findCatalogModelInProvider("anthropic", anthropicBackendLookupIds(id)));
  // Every declared backend must resolve to the same native serializer policy.
  // An unresolved identity cannot be discarded to make the remainder unanimous.
  if (models.some((model) => !model) || new Set(models.map((model) => model?.id)).size !== 1) return {};
  const model = models[0]!;
  const compat = messagesCompatOf(model);
  return compat
    ? {
        messagesCompat: compat,
        messagesStrictTools: messagesStrictToolEvidence(entry, model),
        messagesThinkingLevelMap: model.thinkingLevelMap,
      }
    : {};
}

const ADAPTER_CATALOG_PROVIDERS: Readonly<Record<string, BuiltinProvider | undefined>> = {
  anthropic: "anthropic",
  claude: "anthropic",
  azure: "azure",
  azure_ai: "azure",
  bedrock: "amazon-bedrock",
  bedrock_converse: "amazon-bedrock",
  chatgpt: "openai-codex",
  deepseek: "deepseek",
  "fireworks-ai": "fireworks",
  fireworks_ai: "fireworks",
  gemini: "google",
  kimi: "moonshotai",
  moonshot: "moonshotai",
  nvidia_nim: "nvidia",
  openai: "openai",
  together_ai: "together",
  vertex_ai: "google-vertex",
  "vertex_ai-anthropic_models": "google-vertex",
};

function adapterCatalogProvider(adapter: unknown): BuiltinProvider | undefined {
  const normalized = wireString(adapter)?.trim().toLowerCase();
  return normalized ? (ADAPTER_CATALOG_PROVIDERS[normalized] ?? toKnownProvider(normalized)) : undefined;
}

function adaptPublicCatalogRecord(
  provider: string,
  catalogModelId: string,
  record: PublicCatalogRecord | undefined,
): CatalogResolution {
  const piProvider = adapterCatalogProvider(record?.piProvider ?? record?.provider ?? provider);
  const resolved = piProvider
    ? (resolveCatalogModel(record?.modelId ?? catalogModelId, piProvider) ??
      resolveCatalogModel(catalogModelId, piProvider))
    : undefined;
  const piCatalog = resolved ? catalogResolution(resolved.provider, resolved.model) : undefined;
  const piCost = piCatalog?.cost;
  return {
    provider,
    ...(resolved ? { piProvider: resolved.provider } : {}),
    // A models.dev hit names the model canonically even when Pi's catalog does not know it yet,
    // so two spellings of one backend model reduce to one identity instead of a conflict.
    catalogModelId: resolved?.model.id ?? record?.modelId ?? catalogModelId,
    ...(piCatalog?.reasoning !== undefined ? { reasoning: piCatalog.reasoning } : {}),
    ...(record?.effortLevels ? { reasoning: true, effortLevels: record.effortLevels } : {}),
    ...((record?.thinkingLevelMap ?? piCatalog?.thinkingLevelMap)
      ? { thinkingLevelMap: record?.thinkingLevelMap ?? piCatalog?.thinkingLevelMap }
      : {}),
    ...(record?.modalities
      ? { vision: record.modalities.includes("image") }
      : piCatalog?.vision !== undefined
        ? { vision: piCatalog.vision }
        : {}),
    ...(record?.limits?.context !== undefined
      ? { contextWindow: record.limits.context }
      : piCatalog?.contextWindow !== undefined
        ? { contextWindow: piCatalog.contextWindow }
        : {}),
    ...(record?.limits?.output !== undefined
      ? { maxTokens: record.limits.output }
      : piCatalog?.maxTokens !== undefined
        ? { maxTokens: piCatalog.maxTokens }
        : {}),
    ...(record?.cost || piCost
      ? {
          cost: {
            ...((record?.cost?.input ?? piCost?.input) !== undefined
              ? { input: record?.cost?.input ?? piCost?.input }
              : {}),
            ...((record?.cost?.output ?? piCost?.output) !== undefined
              ? { output: record?.cost?.output ?? piCost?.output }
              : {}),
            ...((record?.cost?.cacheRead ?? piCost?.cacheRead) !== undefined
              ? { cacheRead: record?.cost?.cacheRead ?? piCost?.cacheRead }
              : {}),
            ...((record?.cost?.cacheWrite ?? piCost?.cacheWrite) !== undefined
              ? { cacheWrite: record?.cost?.cacheWrite ?? piCost?.cacheWrite }
              : {}),
            ...(piCost?.tiers ? { tiers: piCost.tiers } : {}),
          },
        }
      : {}),
  };
}

export function resolveModelInfoCatalog(
  entry: ModelInfoEntry,
  publicCatalog?: PublicCatalog,
): CatalogResolution | undefined {
  const hasBackendIdentity = Boolean(
    wireString(entry.model_info?.base_model)?.trim() || wireString(entry.litellm_params?.model)?.trim(),
  );
  if (!hasBackendIdentity) return undefined;
  const identity = resolveBackendIdentity(entry);
  // A declared pricing_provider settles which catalog prices the row, so the provider conflict that
  // withheld the identity no longer decides this lookup. Re-read the row without its routing claim,
  // which is the half the conflict was about, to get the bare model id the declared catalog is keyed
  // by. Only the catalog is settled: the identity stays withheld for family and routing decisions.
  const priced = wireString(entry.model_info?.pricing_provider)?.trim().toLowerCase();
  if (!identity && priced) {
    const unrouted = resolveBackendIdentity({
      ...entry,
      litellm_params: { ...entry.litellm_params, custom_llm_provider: undefined },
    });
    if (!unrouted) return undefined;
    const record = publicCatalog?.lookup(priced, unrouted.modelId);
    return {
      ...adaptPublicCatalogRecord(priced, `${priced}/${unrouted.modelId}`, record),
      ...nativeMessagesCatalog(entry),
    };
  }
  if (!identity) return undefined;
  const provider = resolveCatalogProvider(entry, identity);
  if (provider) {
    const record = publicCatalog?.lookup(provider, identity.modelId);
    return { ...adaptPublicCatalogRecord(provider, identity.qualifiedId, record), ...nativeMessagesCatalog(entry) };
  }
  if (!identity.family) return undefined;

  const publicProvider = PUBLIC_CATALOG_PROVIDER_BY_FAMILY[identity.family];
  const record = publicCatalog?.lookup(publicProvider, identity.modelId);
  return { ...adaptPublicCatalogRecord(publicProvider, identity.qualifiedId, record), ...nativeMessagesCatalog(entry) };
}

function awaitWithSignal<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(signal.reason);
  return new Promise<T>((resolve, reject) => {
    const cleanup = () => signal.removeEventListener("abort", onAbort);
    const onAbort = () => {
      cleanup();
      reject(signal.reason);
    };
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        cleanup();
        resolve(value);
      },
      (error) => {
        cleanup();
        reject(error);
      },
    );
  });
}

async function awaitEnrichmentWithinBudget<T>(
  promise: Promise<T>,
  signal: AbortSignal | undefined,
  timeoutMs: number,
): Promise<T | undefined> {
  let timeout: ReturnType<typeof setTimeout> | undefined;
  const budget = new Promise<undefined>((resolve) => {
    timeout = setTimeout(() => resolve(undefined), timeoutMs);
  });
  try {
    return await Promise.race([signal ? awaitWithSignal(promise, signal) : promise, budget]);
  } finally {
    if (timeout) clearTimeout(timeout);
  }
}

function loadDiscoveryPublicCatalog(options: DiscoveryOptions): Promise<PublicCatalog | undefined> {
  const publicCatalogPromise = loadPublicCatalog({
    cachePath: options.modelsDevCachePath,
    offline: options.modelsDev === false ? true : undefined,
    timeoutMs: DEFAULT_TIMEOUT_MS,
  });
  return awaitEnrichmentWithinBudget(
    publicCatalogPromise,
    options.signal,
    Math.min(options.timeoutMs ?? DEFAULT_TIMEOUT_MS, PUBLIC_CATALOG_BUDGET_MS),
  );
}

export async function fetchJson<T>(
  url: string,
  apiKey: string,
  options: DiscoveryOptions,
): Promise<{ ok: true; data: T } | { ok: false; status: number }> {
  const timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const response = await fetch(url, {
    headers: { ...options.headers, Authorization: `Bearer ${apiKey}`, Accept: "application/json" },
    signal: options.signal
      ? AbortSignal.any([options.signal, AbortSignal.timeout(timeoutMs)])
      : AbortSignal.timeout(timeoutMs),
  });
  if (!response.ok) return { ok: false, status: response.status };
  const data = (await response.json()) as T;
  return { ok: true, data };
}

const DIAGNOSTIC_ROUTE_SAMPLE = 3;

type Report = (message: string) => void;

const writeStderr: Report = (message) => process.stderr.write(`${message}\n`);

function reportBoundedRoutes(
  report: Report,
  reported: Set<string>,
  routes: readonly string[],
  describe: (count: number) => string,
): void {
  const unreported = [...new Set(routes)].filter((route) => !reported.has(route));
  if (unreported.length === 0) return;
  for (const route of unreported) reported.add(route);
  const hidden = unreported.length - DIAGNOSTIC_ROUTE_SAMPLE;
  const sample = unreported.slice(0, DIAGNOSTIC_ROUTE_SAMPLE).join(", ");
  report(`${describe(unreported.length)}: ${sample}${hidden > 0 ? ` (+${hidden} more)` : ""}`);
}

// Reported routes, so a persistent misconfiguration is announced once rather than on
// every background refresh and every `/model` open. Keyed by route rather than a
// single flag so a newly ambiguous route is still reported. Mirrors the once-per-
// process diagnostic set in src/index.ts.
const reportedAmbiguousRoutes = new Set<string>();

// Withholding catalog authority can be invisible in the model name when the router
// supplies complete prices; limits and other catalog-derived metadata may still use
// conservative defaults. Report that degradation regardless of
// LITELLM_VERBOSE_DISCOVERY, carrying only a count and bounded public route ids.
function reportAmbiguousCatalogAuthority(report: Report, routes: readonly string[]): void {
  reportBoundedRoutes(
    report,
    reportedAmbiguousRoutes,
    routes,
    (count) =>
      `LiteLLM discovery: ${count} route group(s) have missing or conflicting deployment provider evidence; ` +
      "catalog limits, pricing, and reasoning metadata are withheld",
  );
}

const reportedUnreadVersionRoutes = new Set<string>();

// The version decides these routes' transport, off thinking level or reasoning on tool requests, and
// nothing else tells an operator why they stay on the workaround when the proxy does not say which
// release it is.
function reportUnreadProxyVersion(report: Report, routes: readonly string[]): void {
  reportBoundedRoutes(
    report,
    reportedUnreadVersionRoutes,
    routes,
    (count) =>
      `LiteLLM discovery: the proxy reported no readable version (x-litellm-version header); ${count} ` +
      "route(s) whose transport, off thinking level or tool-request reasoning depends on it keep the conservative fallback",
  );
}

const reportedUnreadVersionClassifiers = new Set<string>();

// A decision route takes images only from the LiteLLM release whose adapter accepts them. Without a
// version it stays text-only, and nothing else tells an operator why.
function reportUnreadClassifierVersion(report: Report, routes: readonly string[]): void {
  reportBoundedRoutes(
    report,
    reportedUnreadVersionClassifiers,
    routes,
    (count) =>
      `LiteLLM discovery: the proxy reported no readable version (x-litellm-version header); ${count} ` +
      "decision route(s) whose image input depends on it stay text-only",
  );
}

const reportedIncompatibleModeRoutes = new Set<string>();

const reportedRoutingGroupMetadataRoutes = new Set<string>();

// `/model_group/info` merges limits with max and capabilities with OR. Apply them, but tell the
// operator that a chosen member may be narrower than the published group.
function reportRoutingGroupMergedMetadata(report: Report, routes: readonly string[]): void {
  reportBoundedRoutes(
    report,
    reportedRoutingGroupMetadataRoutes,
    routes,
    (count) =>
      `LiteLLM discovery: ${count} model group(s) use merged /model_group/info limits and capabilities; ` +
      "they can be wider than an individual deployment supports",
  );
}

function reportIncompatibleDeploymentModes(report: Report, routes: readonly string[]): void {
  reportBoundedRoutes(
    report,
    reportedIncompatibleModeRoutes,
    routes,
    (count) =>
      `LiteLLM discovery: ${count} route group(s) mix chat-style and explicitly incompatible deployment modes; ` +
      "the routes are withheld because not every deployment can accept chat requests",
  );
}

function mapFromModelInfoGroup(
  entries: readonly ModelInfoEntry[],
  publicCatalog: PublicCatalog | undefined,
  options: {
    ambiguousRoutes?: string[];
    conflictingFamilyRoutes?: string[];
    withheldRepairRoutes?: string[];
    defaultedContextRoutes?: Set<string>;
    denyLevels?: boolean;
    allowMessages?: boolean;
    proxyVersion?: ProxyVersion;
    modelOverrides?: DiscoveryOptions["modelOverrides"];
  } = {},
): DiscoveredModel | undefined {
  const reduced = reduceModelGroup(
    entries,
    (entry) => {
      const resolved = resolveModelInfoCatalog(entry, publicCatalog);
      const limitOverrides =
        resolved?.piProvider && resolved.catalogModelId
          ? options.modelOverrides?.[resolved.piProvider]?.[resolved.catalogModelId]
          : undefined;
      const catalog = limitOverrides ? { ...resolved, limitOverrides } : resolved;
      const family = deploymentFamily(entry);
      const generations = [entry.litellm_params?.model, entry.model_info?.base_model]
        .map((id) => wireString(id)?.trim())
        .filter((id): id is string => Boolean(id))
        .map(semanticModel)
        .filter((model): model is SemanticModel => model !== undefined);
      const model = new Set(generations).size === 1 && family !== "conflicting" ? generations[0] : undefined;
      return {
        ...catalog,
        ...(options.allowMessages === false ||
        (messagesAwaitProxyVersion(entry) && !proxyVersionAtLeast(options.proxyVersion, AZURE_AI_MESSAGES_FLOOR))
          ? { messagesCompat: undefined, messagesStrictTools: undefined }
          : {}),
        ...(family ? { semanticFamily: family } : {}),
        ...(model ? { semanticModel: model } : {}),
      };
    },
    options.proxyVersion,
  );
  if (!reduced) return undefined;
  if (reduced.contextWindowDefaulted) options.defaultedContextRoutes?.add(reduced.id);
  if (reduced.catalogAuthorityAmbiguous) options.ambiguousRoutes?.push(reduced.id);
  if (reduced.deploymentFamilies.includes("conflicting")) options.conflictingFamilyRoutes?.push(reduced.id);
  const protocols = entries.map((entry) => modelProtocol(reduced.id, entry, options.proxyVersion));
  const protocol = protocols.find((candidate) => candidate.api === "openai-completions") ?? protocols[0]!;
  const api = reduced.api === "anthropic-messages" ? reduced.api : protocol.api;
  const identities = entries.map((entry) => resolveBackendIdentity({ ...entry, model_name: undefined }));
  const families = new Set(identities.map((identity) => identity?.family));
  const [family] = families;
  const hasBackendEvidence = entries.some(hasReadableBackendEvidence);
  const reasoningPolicy =
    api !== "anthropic-messages" && reduced.semanticModel && hasBackendEvidence ? reduced.reasoningPolicy : undefined;
  const reasoning = reasoningPolicy?.reasoning ?? reduced.reasoning;
  // The semantic policy's compat only applies on Chat, so its level map must be
  // gated the same way. Vendor compatibility is reduced from deployment
  // evidence; route text is consulted only when no deployment identifies a
  // family. This gives vanity Kimi routes the complete strict-schema block while
  // withholding shape-changing fields from mixed or unidentified groups.
  const unlabeled = reduced.deploymentFamilies.every((family) => family === undefined);
  const vendorCompat = unlabeled
    ? buildCompat(reduced.id)
    : meetVendorCompat(
        reduced.deploymentFamilies.map((family) =>
          family === undefined ? undefined : completionsCompat(reduced.id, family),
        ),
      );
  const messagesCompat =
    api === "anthropic-messages"
      ? {
          ...reduced.messagesCompat,
          ...(reduced.messagesStrictTools !== undefined ? { supportsStrictTools: reduced.messagesStrictTools } : {}),
          // Managed effort adds thinking.block_binding, which hosted Claude endpoints reject unless the proxy
          // forwards its beta header. LiteLLM reports no per-route support, so a group keeps it only where every
          // deployment routes solely through Anthropic, or through azure_ai on a proxy that forwards the beta.
          ...(entries.every(
            (entry) =>
              routesOnlyThrough(entry, ANTHROPIC_ROUTES) ||
              (routesOnlyThrough(entry, AZURE_AI_ROUTES) &&
                proxyVersionAtLeast(options.proxyVersion, AZURE_AI_THINKING_BINDING_FLOOR)),
          )
            ? {}
            : { supportsMidConvoEffort: false }),
        }
      : undefined;
  const policy = closeSerializerPolicy({
    api,
    reasoning,
    vendorCompat: api === "anthropic-messages" ? messagesCompat : vendorCompat,
    semanticCompat: reduced.acceptsResponsesReasoningControl
      ? { ...reasoningPolicy?.compat, supportsReasoningEffort: true }
      : reasoningPolicy?.compat,
    semanticLevels: reasoningPolicy?.thinkingLevelMap,
    catalogLevels: reduced.thinkingLevelMap,
    requireChatCarrier: true,
    // Effort levels require a declared reasoning_effort carrier; public or LiteLLM
    // level evidence alone does not authorize adding an unsupported request field.
    allowInferredChatCarrier: false,
    acceptsResponsesReasoningControl: reduced.acceptsResponsesReasoningControl,
    denyLevels: options.denyLevels,
  });
  const relaysAnthropicCacheMarkers =
    api === "anthropic-messages" ||
    (api === "openai-completions" &&
      (policy.compat as Model<"openai-completions">["compat"])?.cacheControlFormat === "anthropic");
  const hasConflictingFamily = reduced.deploymentFamilies.includes("conflicting");
  const unanimousMoonshot =
    reduced.deploymentFamilies.length > 0 && reduced.deploymentFamilies.every((family) => family === "kimi");
  const moonshotEvidence =
    !hasConflictingFamily &&
    (reduced.deploymentFamilies.includes("kimi") || (unlabeled && isMoonshotModel(reduced.id)));
  if (moonshotEvidence && !unanimousMoonshot) options.withheldRepairRoutes?.push(reduced.id);
  const familyPolicy = requestPolicy(
    reduced.id,
    reduced.deploymentFamilies,
    reduced.normalizeThinkTags,
    reduced.suppressReasoningVisibility,
    unanimousMoonshot,
  );
  // One GPT-5.5+ deployment is enough: a tool request routed to it fails with
  // reasoning attached, while dropping reasoning elsewhere only loses effort.
  const chatBackendIds = api === "openai-completions" ? identities.flatMap((identity) => identity?.modelId ?? []) : [];
  const modelPolicy: LiteLLMModelPolicy | undefined = chatBackendIds.some(isGpt55OrNewerModel)
    ? {
        normalizeStrictToolMessages: false,
        normalizeThinkTags: false,
        suppressReasoningVisibility: false,
        ...familyPolicy,
        dropToolReasoning: true,
        ...(chatBackendIds.some(isGpt6OrNewerModel) ? { explicitToolReasoningOff: true } : {}),
      }
    : familyPolicy;
  return {
    id: reduced.id,
    // Reduced groups never borrow the ` (no metadata)` sentinel, which authorizes
    // catalog re-derivation from the model id during offline cache reads.
    name: reduced.hasCompleteMetadata ? reduced.id : `${reduced.id} (incomplete metadata)`,
    ...policy,
    input: reduced.vision ? ["text", "image"] : ["text"],
    cost: reduced.cost,
    contextWindow: reduced.contextWindow,
    maxTokens: reduced.maxTokens,
    api,
    litellmDiscoveryVersion: LITELLM_DISCOVERY_VERSION,
    ...(api === "openai-responses" && reduced.acceptsResponsesReasoningControl
      ? { litellmResponsesReasoningControl: true as const }
      : {}),
    ...(families.size === 1 && family ? { litellmBackendFamily: family } : {}),
    ...(families.size === 1 && family === "claude" && relaysAnthropicCacheMarkers && !deniesPromptCache(entries)
      ? { promptCache: { ...CLAUDE_PROMPT_CACHE } }
      : {}),
    ...(api === "openai-responses" &&
    identities.every(
      (identity, index) =>
        identity?.family === "openai" &&
        isGpt56OrNewerModel(identity.modelId) &&
        routesOnlyThrough(entries[index]!, OPENAI_PROMPT_CACHE_ROUTES),
    ) &&
    !deniesPromptCache(entries)
      ? { promptCache: { ...OPENAI_PROMPT_CACHE } }
      : {}),
    ...(modelPolicy ? { litellmPolicy: modelPolicy } : {}),
    // closeSerializerPolicy derives compat from `api`, a correlation its return type cannot carry.
  } as DiscoveredModel;
}

// An evidence-free fallback entry has no deployment or adapter evidence. Its route name
// authorizes nothing; the Pi catalog entry for its id supplies its protocol and presentation
// metadata, while an unknown id stays on Chat Completions until /model/info can be read.
// Whether a group that will be published has its transport or its off thinking level decided by
// the proxy version. Mapping without collectors leaves no diagnostic behind, and whether a group
// is published does not depend on the version.
function publishesVersionGatedBehavior(
  group: readonly ModelInfoEntry[],
  publicCatalog: PublicCatalog | undefined,
  allowMessages = true,
): boolean {
  if (group.some(transportAwaitsProxyVersion)) return mapFromModelInfoGroup(group, publicCatalog) !== undefined;
  // A think-by-default route awaits the version only where the off level actually differs across the
  // floor. A sibling that always thinks, or a declared effort list without `none`, denies the level at
  // every version, and probing for it would add a failed request and a warning that explains nothing.
  if (group.some(reasoningAwaitsProxyVersion)) {
    const below = mapFromModelInfoGroup(group, publicCatalog);
    if (
      below !== undefined &&
      below.thinkingLevelMap?.off !==
        mapFromModelInfoGroup(group, publicCatalog, { proxyVersion: THINKING_DISABLE_FLOOR_VERSION })?.thinkingLevelMap
          ?.off
    ) {
      return true;
    }
  }
  // Messages awaits the version only where a proxy at the floor would get it: an
  // endpoint list or a sibling deployment can keep the group on Chat regardless.
  return (
    allowMessages &&
    group.some(messagesAwaitProxyVersion) &&
    mapFromModelInfoGroup(group, publicCatalog, { proxyVersion: AZURE_AI_MESSAGES_FLOOR_VERSION })?.api ===
      "anthropic-messages"
  );
}

function catalogProtocol(modelId: string, catalogModel: Model<Api> | undefined): ModelProtocol {
  return catalogModel?.api === "openai-responses"
    ? { api: "openai-responses", compat: responsesCompat(modelId) }
    : { api: "openai-completions", compat: completionsCompat(modelId) };
}

function mapFromModelsList(entry: ModelsListEntry): DiscoveredModel | undefined {
  const id = wireString(entry.id);
  if (!id) return undefined;
  const ownedBy = wireString(entry.owned_by);
  const catalogModel = findCatalogModel(id, ownedBy);
  const api = catalogModel?.api === "openai-responses" ? "openai-responses" : "openai-completions";
  return {
    id,
    name: catalogModel?.name ?? `${id} (no metadata)`,
    ...closeSerializerPolicy({
      api,
      reasoning: catalogModel?.reasoning ?? false,
      vendorCompat: catalogProtocol(id, catalogModel).compat,
      catalogLevels: catalogModel?.thinkingLevelMap,
      requireChatCarrier: true,
      allowInferredChatCarrier: false,
    }),
    input: catalogModel?.input ?? ["text"],
    cost: catalogModel?.cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: catalogModel?.contextWindow ?? defaultContextWindow(),
    maxTokens: catalogModel?.maxTokens ?? DEFAULT_MAX_TOKENS,
    api,
    litellmDiscoveryVersion: LITELLM_DISCOVERY_VERSION,
    ...(isMoonshotModel(id) ? { litellmPolicy: moonshotPolicy(id) } : {}),
  };
}

// A deployment paused in LiteLLM's Model Management (v1.87.0+) keeps its `/model/info` row with
// `model_info.blocked: true`, but the router never serves it and `/v1/models` hides a route whose
// every deployment is paused. It is no evidence for its route and publishes nothing.
function isPaused(entry: ModelInfoEntry | undefined): boolean {
  return entry?.model_info?.blocked === true;
}

// `/model_group/info` lists callable names that `/model/info` omits: routing groups, key and team
// aliases, and team public model names. Each row merges the deployments behind the name, so its
// endpoint list is the union of what any member supports; Chat Completions, which LiteLLM serves
// for every chat deployment, stays the transport unless no member offers it.
function routingGroupApi(info: ModelGroupInfoEntry): LiteLLMApi | undefined {
  const mode = normalizedMode(info.mode);
  if (mode === "unsupported") return undefined;
  const endpoints = Array.isArray(info.supported_endpoints) ? info.supported_endpoints : undefined;
  if (endpoints === undefined) return mode === "responses" ? "openai-responses" : "openai-completions";
  if (endpoints.includes("/v1/chat/completions")) return "openai-completions";
  return endpoints.includes("/v1/responses") ? "openai-responses" : undefined;
}

function routingGroupCost(info: ModelGroupInfoEntry, field: string): number {
  // The top-level input and output rates are the group's widest; LiteLLM reports no top-level cache rate.
  const cache = field.startsWith("cache_");
  const direct = cache ? undefined : perMillion((info as Record<string, unknown>)[field]);
  if (direct !== undefined) return direct;
  const pricing = Array.isArray(info.deployment_pricing) ? info.deployment_pricing : [];
  // LiteLLM bills a cache rate an entry omits at that entry's input rate (v1.103.0 and later; zero
  // before, so never an understatement), as `inputRateCachePrice` prices a `/model/info` deployment.
  // A group carries no catalog or family evidence that would keep the rate unknown.
  const rates = pricing.map(
    (entry) =>
      perMillion(entry?.costs?.[field]) ?? (cache ? perMillion(entry?.costs?.input_cost_per_token) : undefined),
  );
  return pricing.length > 0 && rates.every((rate): rate is number => rate !== undefined) ? Math.max(...rates) : 0;
}

// `/model_group/info` merges limits with max and capabilities with OR, so these values describe
// the group as a whole, not whichever member answers a request. They are applied as LiteLLM
// reports them, and discovery warns about the difference.
function routingGroupLimit(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0 ? value : fallback;
}

// A declared list answers every level, like a deployment's `reasoning_effort_levels`. Without one
// (LiteLLM reports none when any member is unknown), `off` and the standard levels keep Pi's
// defaults, as for a deployment with no level evidence, and `xhigh`/`max` need explicit support.
function routingGroupReasoningLevels(info: ModelGroupInfoEntry): NonNullable<DiscoveredModel["thinkingLevelMap"]> {
  if (!Array.isArray(info.supported_reasoning_efforts)) return { xhigh: null, max: null };
  const declared = new Set(
    info.supported_reasoning_efforts.filter((effort): effort is string => typeof effort === "string"),
  );
  const levels: NonNullable<DiscoveredModel["thinkingLevelMap"]> = {};
  for (const [level, effort] of THINKING_LEVEL_DEFINITIONS) {
    levels[level] = declared.has(effort) ? effort : null;
  }
  return levels;
}

// LiteLLM does not merge `supported_openai_params`: the row keeps the last member's list, so this
// carrier evidence speaks for one deployment.
function routingGroupCarrier(info: ModelGroupInfoEntry): boolean {
  const params = Array.isArray(info.supported_openai_params) ? info.supported_openai_params : [];
  const efforts = Array.isArray(info.supported_reasoning_efforts) ? info.supported_reasoning_efforts : [];
  return params.includes("reasoning_effort") || efforts.length > 0;
}

// LiteLLM's Chat handler sends an `openai` or `azure` GPT-5.4+ request that carries function tools and
// a reasoning effort through the Responses API, which accepts the pair: GPT-5.4 to 5.x since v1.82.2,
// GPT-6 since v1.100.3. It recognizes the model by its deployment name.
const TOOL_REASONING_BRIDGE_FLOOR: ProxyVersionFloor = [1, 100, 3];

function mapFromRoutingGroupInfo(info: ModelGroupInfoEntry, proxyVersion?: ProxyVersion): DiscoveredModel | undefined {
  const id = wireString(info.model_group)?.trim();
  // A wildcard route is not addressable, and `/model_group/info` may list expanded ids.
  if (!id || id.includes("*")) return undefined;
  // LiteLLM lists the A2A agents a key may call as `a2a/<name>` groups; `/model/info` lists none,
  // and an agent is not a model Pi can drive.
  if (Array.isArray(info.providers) && info.providers.includes("a2a")) return undefined;
  const api = routingGroupApi(info);
  if (!api) return undefined;
  const reasoning = info.supports_reasoning === true;
  const carrier = reasoning && routingGroupCarrier(info);
  return {
    id,
    // Group metadata is merged, not deployment evidence, so it stays ineligible for route-name
    // catalog enrichment.
    name: `${id} (incomplete metadata)`,
    ...closeSerializerPolicy({
      api,
      reasoning,
      vendorCompat: api === "openai-completions" ? { supportsStore: false } : undefined,
      semanticCompat: carrier ? { supportsReasoningEffort: true } : undefined,
      semanticLevels: reasoning ? routingGroupReasoningLevels(info) : undefined,
      requireChatCarrier: true,
      allowInferredChatCarrier: false,
      acceptsResponsesReasoningControl: carrier,
    }),
    input: info.supports_vision === true ? ["text", "image"] : ["text"],
    cost: {
      input: routingGroupCost(info, "input_cost_per_token"),
      output: routingGroupCost(info, "output_cost_per_token"),
      cacheRead: routingGroupCost(info, "cache_read_input_token_cost"),
      cacheWrite: routingGroupCost(info, "cache_creation_input_token_cost"),
    },
    contextWindow: routingGroupLimit(info.max_input_tokens, defaultContextWindow()),
    maxTokens: routingGroupLimit(info.max_output_tokens, DEFAULT_MAX_TOKENS),
    api,
    litellmDiscoveryVersion: LITELLM_DISCOVERY_VERSION,
    // Cache restore rebuilds the level map from this flag; without it every Responses
    // thinking level would come back denied.
    ...(api === "openai-responses" && carrier ? { litellmResponsesReasoningControl: true as const } : {}),
    // No member is identified, so a GPT-5.5+ member cannot be ruled out. Below the bridge floor, or
    // with no readable version, dropping reasoning from a Chat tool request only degrades it, while
    // keeping it fails the request on GPT-5.5+.
    ...(api === "openai-completions" && carrier && !proxyVersionAtLeast(proxyVersion, TOOL_REASONING_BRIDGE_FLOOR)
      ? {
          litellmPolicy: {
            normalizeStrictToolMessages: false,
            normalizeThinkTags: false,
            suppressReasoningVisibility: false,
            dropToolReasoning: true,
          },
        }
      : {}),
  } as DiscoveredModel;
}

interface RoutingGroupDiscovery {
  routes: ReadonlySet<string>;
  pausedRoutes: ReadonlySet<string>;
  wildcardRoutes: readonly string[];
  existingIds: ReadonlySet<string>;
}

// The ids `/v1/models` lists are the names this credential can call.
function listedModelIds(result: { ok: true; data: ModelsListResponse } | { ok: false; status: number }): Set<string> {
  const rows = result.ok && Array.isArray(result.data?.data) ? result.data.data : [];
  return new Set(rows.flatMap((entry) => wireString(entry?.id) ?? []));
}

/**
 * LiteLLM serves this list at both paths. `/model/info` goes first, because a key or gateway limited to named routes
 * may have only that one; `/v1/model/info` is for a reverse proxy that forwards only `/v1/`, which answers the other
 * with whatever it has: a 404, a 503 or its own web page. No rows means LiteLLM lists none or neither path can be read.
 * A server error may be a passing one, so it fails the discovery, unless the other path has the list or refuses the key.
 */
export async function fetchModelInfoRows(
  base: string,
  apiKey: string,
  options: DiscoveryOptions,
): Promise<ModelInfoEntry[]> {
  let failure: Error | undefined;
  for (const path of ["/model/info", "/v1/model/info"]) {
    try {
      const result = await fetchJson<ModelInfoResponse>(`${base}${path}`, apiKey, options);
      if (result.ok) {
        if (Array.isArray(result.data?.data)) return result.data.data;
      } else if (result.status === 401 || result.status === 403) {
        failure = undefined;
      } else if (result.status !== 404) {
        failure ??= new Error(`${path} returned ${result.status}`);
      }
    } catch (error) {
      // Not JSON is not LiteLLM's answer. Anything else, such as a timeout, would repeat on the other path.
      if (!(error instanceof SyntaxError)) throw error;
    }
  }
  if (failure) throw failure;
  return [];
}

// The endpoint is best effort: a denial, a failed request, or an ingress or error middleware
// answering 200 with a body that is not the documented envelope yields no rows. Only a cancelled
// discovery fails.
async function fetchModelGroupRows(base: string, apiKey: string, options: DiscoveryOptions): Promise<unknown[]> {
  let result: { ok: true; data: ModelGroupInfoResponse } | { ok: false; status: number };
  try {
    result = await fetchJson<ModelGroupInfoResponse>(`${base}/model_group/info`, apiKey, options);
  } catch (error) {
    if (options.signal?.aborted) throw error;
    return [];
  }
  if (!result.ok) return [];
  return Array.isArray(result.data?.data) ? result.data.data : [];
}

// LiteLLM routing groups are callable model names, listed by `/v1/models` and
// `/model_group/info` but never by `/model/info`. A virtual key usually cannot read
// `/router/settings`, so member deployments are unavailable; the merged group row is the
// authority.
function discoverRoutingGroups(
  rows: readonly unknown[],
  known: RoutingGroupDiscovery,
  proxyVersion: ProxyVersion | undefined,
): DiscoveredModel[] {
  const models: DiscoveredModel[] = [];
  for (const row of rows) {
    if (!row || typeof row !== "object") continue;
    const info = row as ModelGroupInfoEntry;
    const id = wireString(info.model_group)?.trim();
    if (
      !id ||
      known.routes.has(id) ||
      known.pausedRoutes.has(id) ||
      known.existingIds.has(id) ||
      known.wildcardRoutes.some((route) => wildcardMatches(route, id))
    ) {
      continue;
    }
    const model = mapFromRoutingGroupInfo(info, proxyVersion);
    if (model) models.push(model);
  }
  return models;
}

async function discoverFromHealth(
  base: string,
  apiKey: string,
  options: DiscoveryOptions & { onProgress?: (message: string) => void; report?: Report; silent?: boolean },
): Promise<DiscoveredModel[]> {
  const progress = options.silent ? undefined : options.onProgress;
  const report = options.report ?? writeStderr;
  progress?.("Querying /health endpoint...");
  const healthResult = await fetchJson<HealthResponse>(`${base}/health`, apiKey, options).catch((error) => {
    // A reverse proxy's own web page: no answer from LiteLLM, and it must not hide why `/v1/models` failed.
    if (error instanceof SyntaxError) return undefined;
    throw error;
  });
  if (!healthResult?.ok) return [];
  const endpoints = (healthResult.data.healthy_endpoints ?? []).filter((entry) =>
    Boolean(wireString(entry.model)?.trim() || wireString(entry.model_id)?.trim()),
  );
  progress?.(`Discovered ${endpoints.length} model endpoints, fetching details...`);
  let completed = 0;
  let next = 0;
  const deployments: (HealthDeployment | undefined)[] = new Array(endpoints.length);
  const worker = async (): Promise<void> => {
    while (next < endpoints.length) {
      const index = next++;
      const endpoint = endpoints[index];
      const route = wireString(endpoint.model)?.trim() || undefined;
      const deploymentId = wireString(endpoint.model_id)?.trim() || undefined;
      let detail: ModelInfoEntry | undefined;
      if (deploymentId) {
        const infoResult = await fetchJson<ModelInfoResponse>(
          `${base}/model/info?litellm_model_id=${encodeURIComponent(deploymentId)}`,
          apiKey,
          options,
        );
        detail = infoResult.ok ? infoResult.data.data?.[0] : undefined;
      }
      completed++;
      if (completed % 10 === 0 || completed === endpoints.length) {
        progress?.(`Fetched ${completed}/${endpoints.length} models...`);
      }
      if (!isPaused(detail)) deployments[index] = healthDeployment(detail, route, deploymentId);
    }
  };
  await Promise.all(Array.from({ length: Math.min(HEALTH_DETAIL_CONCURRENCY, endpoints.length) }, () => worker()));
  const groups = new Map<string, HealthDeployment[]>();
  for (const deployment of deployments) {
    const route = wireString(deployment?.entry.model_name);
    if (!deployment || !route) continue;
    const group = groups.get(route) ?? [];
    group.push(deployment);
    groups.set(route, group);
  }
  const publicCatalog = deployments.some((deployment) => deployment && !deployment.synthetic)
    ? await loadDiscoveryPublicCatalog(options)
    : undefined;
  const versionGatedRoutes = [...groups]
    .filter(([, group]) =>
      // Health discovery never selects Messages, so only Responses can await the version.
      publishesVersionGatedBehavior(
        group.map(({ entry }) => entry),
        publicCatalog,
        false,
      ),
    )
    .map(([route]) => route);
  const proxyVersion = versionGatedRoutes.length > 0 ? await probeProxyVersion(base, apiKey, options) : undefined;
  if (!proxyVersion) reportUnreadProxyVersion(report, versionGatedRoutes);
  const incompatibleModeRoutes: string[] = [];
  const ambiguousRoutes: string[] = [];
  const conflictingFamilyRoutes: string[] = [];
  const withheldRepairRoutes: string[] = [];
  const discovered = [...groups.values()]
    .map((group) => {
      const entries = group.map(({ entry }) => entry);
      if (hasMixedIncompatibleDeploymentModes(entries)) {
        const route = wireString(entries[0]?.model_name);
        if (route) incompatibleModeRoutes.push(route);
      }
      if (group.every((deployment) => deployment.synthetic)) return mapFromModelsList({ id: entries[0]!.model_name! });
      return mapFromModelInfoGroup(entries, publicCatalog, {
        ambiguousRoutes,
        conflictingFamilyRoutes,
        withheldRepairRoutes,
        denyLevels: group.some(({ denyLevels }) => denyLevels),
        allowMessages: false,
        proxyVersion,
        modelOverrides: options.modelOverrides,
      });
    })
    .filter((model): model is DiscoveredModel => model !== undefined);
  reportIncompatibleDeploymentModes(report, incompatibleModeRoutes);
  reportAmbiguousCatalogAuthority(report, ambiguousRoutes);
  reportConflictingFamilyEvidence(report, conflictingFamilyRoutes);
  reportWithheldToolRepair(report, withheldRepairRoutes);
  reportWithheldToolRepairForModels(report, discovered);
  return discovered;
}

function deduplicateModels(models: DiscoveredModel[]): DiscoveredModel[] {
  const entries = new Map<string, { model: DiscoveredModel; suppressions: boolean[] }>();
  for (const model of models) {
    const existing = entries.get(model.id);
    if (existing) {
      existing.suppressions.push(model.suppressReasoningContent === true);
    } else {
      entries.set(model.id, { model, suppressions: [model.suppressReasoningContent === true] });
    }
  }
  return [...entries.values()].map(({ model, suppressions }) => {
    const deduplicated = { ...model };
    if (aggregateSuppressionEvidence(suppressions)) deduplicated.suppressReasoningContent = true;
    else delete deduplicated.suppressReasoningContent;
    return deduplicated;
  });
}

export function wildcardMatches(route: string, modelId: string): boolean {
  const segments = route.split("*");
  let offset = 0;
  for (const [index, segment] of segments.entries()) {
    if (segment === "") continue;
    const found = modelId.indexOf(segment, offset);
    if (found < 0 || (index === 0 && found !== 0)) return false;
    offset = found + segment.length;
  }
  const suffix = segments.at(-1);
  return suffix === "" || modelId.endsWith(suffix ?? "");
}

// LiteLLM serves a wildcard route by substituting the requested id's wildcard portion into
// the deployment's own `model` (`azure/*` + `azure/gpt-5.5` → `azure/gpt-5.5`), so the row a
// child actually runs on names that concrete backend model.
function resolveWildcardRow(row: ModelInfoEntry, modelId: string): ModelInfoEntry {
  const route = wireString(row.model_name) ?? "";
  const backend = wireString(row.litellm_params?.model);
  if (!route.includes("*") || !backend?.includes("*")) return { ...row, model_name: modelId };
  // Capture each `*` segment of the route against modelId, then substitute those captures
  // positionally into the backend's own wildcards, so a route with 2+ stars (e.g. "team/*-*")
  // resolves every star instead of only the first.
  const escaped = route.split("*").map((segment) => segment.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const match = modelId.match(new RegExp(`^${escaped.join("(.*)")}$`));
  if (!match) return { ...row, model_name: modelId };
  const captures = match.slice(1);
  let index = 0;
  return {
    ...row,
    model_name: modelId,
    litellm_params: { ...row.litellm_params, model: backend.replace(/\*/g, () => captures[index++] ?? "") },
  };
}

function wildcardPatternSpecificity(pattern: string): readonly [number, number] {
  const escaped = [...pattern]
    .map((character) => {
      if (character === "*") return "(.*)";
      return /[()[\]{}?+\-|^$\\.&~#\s]/.test(character) ? `\\${character}` : character;
    })
    .join("");
  const complexity = [...escaped].filter((character) => "*+?\\^$|()".includes(character)).length;
  return [escaped.length, complexity];
}

// The rows of the most-specific published wildcard route LiteLLM would select for a
// concrete id, using its pattern order, with the id substituted into each row.
function selectedWildcardRows(
  modelId: string,
  wildcardRows: readonly ModelInfoEntry[],
  publishedWildcardIds: ReadonlySet<string>,
): ModelInfoEntry[] | undefined {
  const matchingRows = wildcardRows.filter((row) => row.model_name && wildcardMatches(row.model_name, modelId));
  const selectedPattern = matchingRows
    .map((row) => row.model_name!)
    .sort((left, right) => {
      const [leftLength, leftComplexity] = wildcardPatternSpecificity(left);
      const [rightLength, rightComplexity] = wildcardPatternSpecificity(right);
      // Fewer wildcards (lower complexity) is more specific when escaped length ties.
      return rightLength - leftLength || leftComplexity - rightComplexity || left.localeCompare(right);
    })[0];
  if (!selectedPattern || !publishedWildcardIds.has(selectedPattern)) return undefined;
  return matchingRows
    .filter((row) => row.model_name === selectedPattern)
    .map((row) => resolveWildcardRow(row, modelId));
}

// A concrete id expanded from a wildcard route inherits the deployment evidence from the
// most-specific matching route, using LiteLLM's pattern order. Rows sharing that route still
// vote together, so any deployment needing Chat keeps the child on Chat.
function applyWildcardEvidence(
  model: DiscoveredModel,
  wildcardRows: readonly ModelInfoEntry[],
  publishedWildcardIds: ReadonlySet<string>,
  publicCatalog: PublicCatalog | undefined,
  proxyVersion: ProxyVersion | undefined,
  modelOverrides: DiscoveryOptions["modelOverrides"],
): DiscoveredModel | undefined {
  const parents = selectedWildcardRows(model.id, wildcardRows, publishedWildcardIds);
  if (!parents) return undefined;
  const selected = mapFromModelInfoGroup(parents, publicCatalog, { proxyVersion, modelOverrides });
  if (!selected) return undefined;
  const policies = [model.litellmPolicy, selected.litellmPolicy].filter((policy) => policy !== undefined);
  const combinedPolicy =
    policies.length > 0
      ? {
          normalizeStrictToolMessages: policies.every((policy) => policy.normalizeStrictToolMessages),
          normalizeThinkTags: policies.every((policy) => policy.normalizeThinkTags),
          suppressReasoningVisibility: policies.every((policy) => policy.suppressReasoningVisibility),
          ...(policies.every((policy) => policy.normalizeGeminiReasoningEffort)
            ? { normalizeGeminiReasoningEffort: true as const }
            : {}),
          ...(policies.some((policy) => policy.dropToolReasoning) ? { dropToolReasoning: true as const } : {}),
          ...(policies.some((policy) => policy.explicitToolReasoningOff)
            ? { explicitToolReasoningOff: true as const }
            : {}),
        }
      : undefined;
  const {
    litellmBackendFamily: _family,
    litellmResponsesReasoningControl: _control,
    litellmPolicy: _policy,
    promptCache: _promptCache,
    thinkingLevelMap: _levels,
    ...rest
  } = model;
  return {
    ...rest,
    api: selected.api,
    reasoning: selected.reasoning,
    compat: selected.compat,
    ...(selected.thinkingLevelMap ? { thinkingLevelMap: selected.thinkingLevelMap } : {}),
    ...(selected.litellmBackendFamily ? { litellmBackendFamily: selected.litellmBackendFamily } : {}),
    ...(selected.promptCache ? { promptCache: selected.promptCache } : {}),
    ...(combinedPolicy ? { litellmPolicy: combinedPolicy } : {}),
    ...(selected.litellmResponsesReasoningControl ? { litellmResponsesReasoningControl: true as const } : {}),
  } as DiscoveredModel;
}

function mapFromWildcardExpansion(
  entry: ModelsListEntry,
  wildcards: readonly WildcardExpansionSource[],
  withheldRepairRoutes?: string[],
): DiscoveredModel | undefined {
  const id = wireString(entry.id);
  if (!id || id.includes("*")) return undefined;
  const matchingSources = wildcards.filter(({ model }) => wildcardMatches(model.id, id));
  if (matchingSources.length === 0) return undefined;
  const matches = matchingSources.map(({ model }) => model);
  const api = matches.every((model) => model.api === "openai-responses") ? "openai-responses" : "openai-completions";
  const reasoning = matches.every((model) => model.reasoning);
  const thinkingLevelMap = reasoning
    ? intersectThinkingLevelMaps(matches.map((model) => model.thinkingLevelMap))
    : undefined;
  const hasFamilyEvidence = matchingSources.some(({ deploymentFamilies }) =>
    deploymentFamilies.some((family) => family !== undefined),
  );
  const vendorCompat = hasFamilyEvidence ? meetVendorCompat(matches.map((model) => model.compat)) : buildCompat(id);
  const modelPolicies = matches.map((model) => model.litellmPolicy);
  const hasModelPolicy = modelPolicies.some((policy) => policy !== undefined);
  const modelPolicy = hasModelPolicy
    ? {
        normalizeStrictToolMessages: modelPolicies.every((policy) => policy?.normalizeStrictToolMessages === true),
        normalizeThinkTags:
          !FORCED_THINKING_MODEL_PATTERN.test(id) &&
          modelPolicies.every((policy) => policy?.normalizeThinkTags === true),
        suppressReasoningVisibility:
          !FORCED_THINKING_MODEL_PATTERN.test(id) &&
          modelPolicies.every((policy) => policy?.suppressReasoningVisibility === true),
        ...(modelPolicies.every((policy) => policy?.normalizeGeminiReasoningEffort === true)
          ? { normalizeGeminiReasoningEffort: true as const }
          : {}),
        ...(api === "openai-completions" && modelPolicies.some((policy) => policy?.dropToolReasoning === true)
          ? { dropToolReasoning: true as const }
          : {}),
        ...(api === "openai-completions" && modelPolicies.some((policy) => policy?.explicitToolReasoningOff === true)
          ? { explicitToolReasoningOff: true as const }
          : {}),
      }
    : !hasFamilyEvidence && isMoonshotModel(id)
      ? moonshotPolicy(id)
      : undefined;
  const policy = closeSerializerPolicy({
    api,
    reasoning,
    vendorCompat,
    catalogLevels: thinkingLevelMap,
    requireChatCarrier: true,
    allowInferredChatCarrier: false,
    acceptsResponsesReasoningControl:
      api === "openai-responses" && matches.every((model) => model.litellmResponsesReasoningControl === true),
  });
  const hasKimiEvidence = matchingSources.some(({ deploymentFamilies }) => deploymentFamilies.includes("kimi"));
  const routeOnlyMoonshot = !hasFamilyEvidence && isMoonshotModel(id);
  if (modelPolicy?.normalizeStrictToolMessages === false && (hasKimiEvidence || routeOnlyMoonshot)) {
    withheldRepairRoutes?.push(id);
  }
  // A concrete /v1/models id may enrich presentation only. It never contributes
  // reasoning levels, compatibility carriers, or request policy to the child.
  const catalogModel = findCatalogModel(id, wireString(entry.owned_by));
  const parentIncomplete = matches.some((model) => model.name.endsWith(" (incomplete metadata)"));
  const base = catalogModel?.name ?? id;
  // Preserve every known tier even when a sibling has incomplete metadata. Omitting
  // a complete sibling's higher tier would understate the known worst-case rate;
  // the incomplete marker continues to signal that the resulting envelope is partial.
  const tiers = conservativeCostTiers(matches.map((model) => model.cost));
  return {
    id,
    name: parentIncomplete ? `${base} (incomplete metadata)` : base,
    ...policy,
    input: matches.every((model) => model.input.includes("image")) ? ["text", "image"] : ["text"],
    cost: {
      input: Math.max(...matches.map((model) => model.cost.input)),
      output: Math.max(...matches.map((model) => model.cost.output)),
      cacheRead: Math.max(...matches.map((model) => model.cost.cacheRead)),
      cacheWrite: Math.max(...matches.map((model) => model.cost.cacheWrite)),
      ...(tiers ? { tiers } : {}),
    },
    contextWindow: Math.min(...matches.map((model) => model.contextWindow)),
    maxTokens: Math.min(...matches.map((model) => model.maxTokens)),
    api,
    litellmDiscoveryVersion: LITELLM_DISCOVERY_VERSION,
    ...(api === "openai-responses" && matches.every((model) => model.litellmResponsesReasoningControl === true)
      ? { litellmResponsesReasoningControl: true as const }
      : {}),
    ...(modelPolicy ? { litellmPolicy: modelPolicy } : {}),
  };
}

export async function discoverModels(
  baseUrl: string,
  apiKey: string,
  options: DiscoveryOptions & { onProgress?: (message: string) => void; report?: Report; silent?: boolean } = {},
): Promise<DiscoveryResult> {
  const base = normalizeBaseUrl(baseUrl, options.allowInsecureHttp);
  const progress = options.silent ? undefined : options.onProgress;
  const report = options.report ?? writeStderr;
  progress?.("Querying /model/info endpoint...");
  // An empty `/model/info` list is treated like an unavailable endpoint: some proxies
  // answer 200 with no rows for keys that can still list models through `/v1/models`.
  const rawInfoEntries = await fetchModelInfoRows(base, apiKey, options);
  // A route whose every deployment is paused publishes nothing, including when
  // `/model_group/info` still lists its name.
  const pausedRoutes = new Set<string>();
  for (const entry of rawInfoEntries) {
    const route = wireString(entry.model_name);
    if (route && isPaused(entry)) pausedRoutes.add(route);
  }
  const infoEntries = rawInfoEntries.filter((entry) => !isPaused(entry));
  if (infoEntries.length > 0) {
    // Requested now and read after wildcard expansion, so it overlaps the catalog load, the version
    // probe and `/v1/models` instead of adding a round trip. The empty handler stops a discovery that
    // fails before reading it from leaving an unhandled rejection behind.
    const modelGroupRows = fetchModelGroupRows(base, apiKey, options);
    modelGroupRows.catch(() => {});
    const groups = new Map<string, ModelInfoEntry[]>();
    for (const entry of infoEntries) {
      // A route without a readable public name cannot be grouped or addressed.
      const route = wireString(entry.model_name);
      if (!route) continue;
      const group = groups.get(route) ?? [];
      group.push(entry);
      groups.set(route, group);
    }
    const publicCatalog = await loadDiscoveryPublicCatalog(options);
    // A wildcard route publishes nothing until `/v1/models` expands it, so only
    // exact routes can call for the proxy version this early.
    let proxyVersionRead = false;
    const readProxyVersion = (): Promise<ProxyVersion | undefined> => {
      proxyVersionRead = true;
      return probeProxyVersion(base, apiKey, options);
    };
    const versionGatedRoutes = [...groups]
      .filter(([route, group]) => !route.includes("*") && publishesVersionGatedBehavior(group, publicCatalog))
      .map(([route]) => route);
    let proxyVersion = versionGatedRoutes.length > 0 ? await readProxyVersion() : undefined;
    const ambiguousRoutes: string[] = [];
    const incompatibleModeRoutes: string[] = [];
    const conflictingFamilyRoutes: string[] = [];
    const withheldRepairRoutes: string[] = [];
    const defaultedContextRoutes = new Set<string>();
    const reducedGroups = [...groups.entries()].map(([route, group]) => {
      if (hasMixedIncompatibleDeploymentModes(group)) incompatibleModeRoutes.push(route);
      return {
        route,
        model: mapFromModelInfoGroup(group, publicCatalog, {
          ambiguousRoutes,
          conflictingFamilyRoutes,
          withheldRepairRoutes,
          defaultedContextRoutes,
          proxyVersion,
          modelOverrides: options.modelOverrides,
        }),
        deploymentFamilies: group.map(deploymentFamily),
      };
    });
    let models = reducedGroups
      .map(({ model }) => model)
      .filter((model): model is DiscoveredModel => model !== undefined);
    reportIncompatibleDeploymentModes(report, incompatibleModeRoutes);
    reportAmbiguousCatalogAuthority(report, ambiguousRoutes);
    reportConflictingFamilyEvidence(report, conflictingFamilyRoutes);
    reportWithheldToolRepair(report, withheldRepairRoutes);
    // LiteLLM's /model/info does NOT expand wildcard model_name entries (e.g.
    // "lemonade/*" backed by model: openai/* + check_provider_endpoint: true)
    // — it returns the literal wildcard only. The discovered ids live in
    // /v1/models instead. When /model/info contains any wildcard id, also query
    // /v1/models and merge the expanded (non-wildcard) entries in, dropping the
    // raw wildcard row so it doesn't surface as a phantom model choice.
    // Ref: docs.litellm.ai/docs/proxy/model_discovery
    const wildcardRoutes = reducedGroups.filter(({ route }) => route.includes("*"));
    let listedIds: ReadonlySet<string> | undefined;
    if (wildcardRoutes.length > 0) {
      const wildcards = wildcardRoutes
        .filter((source): source is typeof source & { model: DiscoveredModel } => source.model !== undefined)
        .map(({ model, deploymentFamilies }) => ({ model, deploymentFamilies }));
      const droppedRoutes = reducedGroups.filter(({ model }) => model === undefined).map(({ route }) => route);
      const wildcardRows = wildcardRoutes.flatMap(({ route }) => groups.get(route)!);
      const publishedWildcardIds = new Set(wildcards.map(({ model }) => model.id));
      // Exact exclusions are bounded to the same public id: `/v1/models` lacks
      // deployment identity, so a differently named id for that deployment is unknowable.
      const droppedExactIds = new Set(droppedRoutes.filter((route) => !route.includes("*")));
      const droppedWildcards = droppedRoutes.filter((route) => route.includes("*"));
      // A wildcard row is not addressable. Remove it before expansion so a failed
      // `/v1/models` request cannot leak the literal wildcard into the selector.
      models = models.filter((model) => !model.id.includes("*"));
      progress?.("/model/info has wildcard entries, expanding via /v1/models...");
      const listResult = await fetchJson<ModelsListResponse>(`${base}/v1/models`, apiKey, options);
      listedIds = listedModelIds(listResult);
      if (listResult.ok && wildcards.length > 0) {
        const seen = new Set(models.map((model) => model.id));
        const candidates = (listResult.data.data ?? []).filter((entry) => {
          const id = wireString(entry.id);
          return (
            id === undefined ||
            (!seen.has(id) && !droppedExactIds.has(id) && !droppedWildcards.some((route) => wildcardMatches(route, id)))
          );
        });
        let sources = wildcards;
        const versionGatedExpansions = candidates.flatMap((entry) => {
          const id = wireString(entry.id);
          if (!id || id.includes("*")) return [];
          const parents = selectedWildcardRows(id, wildcardRows, publishedWildcardIds);
          return parents !== undefined && publishesVersionGatedBehavior(parents, publicCatalog) ? [id] : [];
        });
        versionGatedRoutes.push(...versionGatedExpansions);
        if (!proxyVersionRead && versionGatedExpansions.length > 0) {
          proxyVersion = await readProxyVersion();
          // The parents were reduced before the version was known; an expansion
          // must inherit from parents reduced under the version it is published with.
          sources = wildcardRoutes.flatMap(({ route, deploymentFamilies }) => {
            const model = mapFromModelInfoGroup(groups.get(route)!, publicCatalog, {
              proxyVersion,
              modelOverrides: options.modelOverrides,
            });
            return model ? [{ model, deploymentFamilies }] : [];
          });
        }
        const expanded = candidates
          .map((entry) => mapFromWildcardExpansion(entry, sources, withheldRepairRoutes))
          .filter((model): model is DiscoveredModel => model !== undefined)
          .map((model) =>
            applyWildcardEvidence(
              model,
              wildcardRows,
              publishedWildcardIds,
              publicCatalog,
              proxyVersion,
              options.modelOverrides,
            ),
          )
          .filter((model): model is DiscoveredModel => model !== undefined);
        models = [...models, ...expanded];
      }
    }
    // Routing groups are callable model names that `/model/info` omits. Their merged rows are
    // read last so wildcard ids and exact routes already published keep their own models.
    const groupRows = await modelGroupRows;
    const knownRoutes: RoutingGroupDiscovery = {
      routes: new Set(groups.keys()),
      pausedRoutes,
      // A fully paused wildcard publishes nothing, so ids from it stay out even when
      // `/model_group/info` lists them.
      wildcardRoutes: [...new Set([...groups.keys(), ...pausedRoutes])].filter((route) => route.includes("*")),
      existingIds: new Set(models.map((model) => model.id)),
    };
    let routingGroupModels = discoverRoutingGroups(groupRows, knownRoutes, proxyVersion);
    // `/model_group/info` answers a proxy admin with every group on the proxy, whatever the key's
    // team may call, so a row is published only when `/v1/models` lists it for the same credential.
    // That list is asked for only when a row is left to check, and an unreadable one publishes none.
    if (routingGroupModels.length > 0 && !listedIds) {
      try {
        listedIds = listedModelIds(await fetchJson<ModelsListResponse>(`${base}/v1/models`, apiKey, options));
      } catch (error) {
        if (options.signal?.aborted) throw error;
      }
    }
    const listed = (groups: DiscoveredModel[]) => groups.filter((model) => listedIds?.has(model.id));
    routingGroupModels = listed(routingGroupModels);
    // A group that drops tool-request reasoning only for want of a proxy that bridges it depends on
    // the version like the routes above, and asks for it only when nothing has yet.
    const bridgeGatedGroups = routingGroupModels
      .filter((model) => model.litellmPolicy?.dropToolReasoning)
      .map((model) => model.id);
    versionGatedRoutes.push(...bridgeGatedGroups);
    if (!proxyVersionRead && bridgeGatedGroups.length > 0) {
      proxyVersion = await readProxyVersion();
      routingGroupModels = listed(discoverRoutingGroups(groupRows, knownRoutes, proxyVersion));
    }
    models = [...models, ...routingGroupModels];
    if (process.env.LITELLM_VERBOSE_DISCOVERY === "1") {
      reportRoutingGroupMergedMetadata(
        report,
        routingGroupModels.map((model) => model.id),
      );
    }
    reportWithheldToolRepair(report, withheldRepairRoutes);
    if (!proxyVersion) reportUnreadProxyVersion(report, versionGatedRoutes);
    models = deduplicateModels(models);
    if (process.env.LITELLM_VERBOSE_DISCOVERY === "1") {
      const defaultedWildcards = wildcardRoutes.filter(({ route }) => defaultedContextRoutes.has(route));
      // Exact routes override wildcard templates; a tighter measured parent can also win.
      const defaulted = models.filter((model) =>
        groups.has(model.id)
          ? defaultedContextRoutes.has(model.id)
          : defaultedWildcards.some(
              ({ route, model: parent }) =>
                parent?.contextWindow === model.contextWindow && wildcardMatches(route, model.id),
            ),
      );
      reportBoundedRoutes(
        report,
        reportedDefaultedContextRoutes,
        defaulted.map((model) => JSON.stringify(model.id)),
        (count) =>
          `LiteLLM discovery: ${count} route(s) default contextWindow to ${defaultContextWindow()}; ` +
          "set model_info.max_input_tokens on every deployment in each route",
      );
    }
    // Image routes are a separate operation in Pi; the chat reducer above withholds them.
    const imageModels = [...groups.entries()]
      .map(([route, group]) => mapFromImageModelInfoGroup(route, group))
      .filter((model): model is DiscoveredImageModel => model !== undefined);
    // Decision routes are a separate operation in Pi; the chat reducer withholds their modes. Whether
    // one takes images depends on the proxy release, so such a route asks for the version when
    // nothing has yet. No chat route above depended on it then, so they stay as reduced.
    const imageGatedClassifiers = [...groups.entries()]
      .filter(([route, group]) => classifierImagesAwaitProxyVersion(route, group))
      .map(([route]) => route);
    if (!proxyVersionRead && imageGatedClassifiers.length > 0) proxyVersion = await readProxyVersion();
    if (!proxyVersion) reportUnreadClassifierVersion(report, imageGatedClassifiers);
    const classifierModels = [...groups.entries()]
      .map(([route, group]) => mapFromClassifierModelInfoGroup(route, group, proxyVersion))
      .filter((model): model is DiscoveredClassifierModel => model !== undefined);
    return {
      source: "model_info",
      models,
      ...(imageModels.length > 0 ? { imageModels } : {}),
      ...(classifierModels.length > 0 ? { classifierModels } : {}),
      ...(proxyVersion ? { proxyVersion } : {}),
    };
  }
  progress?.("/model/info unavailable or empty, trying /v1/models...");
  const listResult = await fetchJson<ModelsListResponse>(`${base}/v1/models`, apiKey, options);
  if (!listResult.ok) {
    if ([401, 403, 404].includes(listResult.status)) {
      progress?.("/v1/models unavailable, falling back to /health endpoint...");
      const models = await discoverFromHealth(base, apiKey, options);
      if (models.length > 0) return { source: "health", models: deduplicateModels(models) };
    }
    throw new Error(`/v1/models returned ${listResult.status}`);
  }
  const models = (listResult.data.data ?? [])
    .map(mapFromModelsList)
    .filter((m): m is DiscoveredModel => m !== undefined);
  return { source: "models_list", models: deduplicateModels(models) };
}

export function moonshotPolicy(modelId: string, strictToolRepair = false): LiteLLMModelPolicy {
  return {
    normalizeStrictToolMessages: strictToolRepair,
    normalizeThinkTags: !FORCED_THINKING_MODEL_PATTERN.test(modelId),
    // Route-only fallback cannot authorize request-side reasoning suppression.
    suppressReasoningVisibility: false,
  };
}

function requestPolicy(
  modelId: string,
  deploymentFamilies: readonly CatalogResolution["semanticFamily"][],
  normalizeThinkTags: boolean,
  suppressReasoningVisibility: boolean,
  strictToolRepair: boolean,
): LiteLLMModelPolicy | undefined {
  // A contradiction within one deployment is evidence against applying any
  // family-specific request policy; do not discard it like a missing label.
  if (deploymentFamilies.includes("conflicting")) return undefined;
  const evidenced = deploymentFamilies.filter((family) => family !== undefined);
  if (evidenced.length === deploymentFamilies.length && evidenced.every((family) => family === "gemini")) {
    return {
      normalizeStrictToolMessages: false,
      normalizeThinkTags: false,
      suppressReasoningVisibility: false,
      normalizeGeminiReasoningEffort: true,
    };
  }
  if (evidenced.includes("kimi")) {
    return {
      normalizeStrictToolMessages: strictToolRepair,
      normalizeThinkTags,
      suppressReasoningVisibility,
    };
  }
  if (evidenced.length === 0 && isMoonshotModel(modelId)) return moonshotPolicy(modelId);
  return undefined;
}

function hasMoonshotCompatEvidence(compat: Model<Api>["compat"]): boolean {
  const openAICompat = compat as Model<"openai-completions">["compat"];
  return openAICompat?.maxTokensField === "max_tokens" && openAICompat.supportsStrictMode === false;
}

export function restoreCachedModelPolicy(model: Model<Api>): Model<Api> {
  const cached = model as LiteLLMModel;
  let restored: LiteLLMModel = cached;
  const messagesCompat = cached.compat as Model<"anthropic-messages">["compat"];
  if (
    cached.api === "anthropic-messages" &&
    cached.litellmDiscoveryVersion !== LITELLM_DISCOVERY_VERSION &&
    messagesCompat?.supportsStrictTools !== undefined
  ) {
    const { supportsStrictTools: _staleStrictTools, ...compat } = messagesCompat;
    // Older discovery copied this value from the direct Anthropic catalog even
    // for hosted routes. Without the original deployment rows it cannot be
    // re-proven offline, so fail closed until the forced network refresh below.
    restored = { ...cached, compat: Object.keys(compat).length > 0 ? compat : undefined };
  }
  if (restored.litellmPolicy) return restored;
  // The cache no longer holds the deployment rows that prove a GPT-5.5+ backend, so an
  // OpenAI-family Chat entry fails toward the tool-reasoning workaround until refreshed.
  if (
    restored.api === "openai-completions" &&
    restored.litellmBackendFamily === "openai" &&
    isGpt55OrNewerModel(restored.id)
  ) {
    return {
      ...restored,
      litellmPolicy: {
        normalizeStrictToolMessages: false,
        normalizeThinkTags: false,
        suppressReasoningVisibility: false,
        dropToolReasoning: true,
        ...(isGpt6OrNewerModel(restored.id) ? { explicitToolReasoningOff: true } : {}),
      },
    } as LiteLLMModel;
  }
  if (!hasMoonshotCompatEvidence(restored.compat)) return restored;
  return { ...restored, litellmPolicy: moonshotPolicy(restored.id) } as LiteLLMModel;
}

function hasResponsesReasoningControl(model: Model<Api>): boolean {
  return (
    (model as Model<Api> & Pick<DiscoveredModel, "litellmResponsesReasoningControl">)
      .litellmResponsesReasoningControl === true
  );
}

function semanticModel(id: string): SemanticModel | undefined {
  const value = resolveBackendIdentity({ litellm_params: { model: id } })?.modelId.toLowerCase() ?? "";
  if (/(?:^|[./_-])kimi[-_/]?k?2[._-]?[56](?:$|[./_:-])/.test(value)) return "kimi-k2.5-k2.6";
  if (/(?:^|[./_-])kimi[-_/]?k?2[._-]?7[./_-]?(?:code|highspeed)(?:$|[./_:-])/.test(value)) {
    return "kimi-k2.7-code";
  }
  if (/(?:^|[./_-])kimi[-_/]?k?3(?:$|[./_:-])/.test(value)) return "kimi-k3";
  if (/(?:^|[./_-])deepseek[-_/]?v?4(?:$|[./_:-])/.test(value)) return "deepseek-v4";
  return undefined;
}

function semanticFamily(id: string): SemanticFamily | undefined {
  return resolveBackendIdentity({ litellm_params: { model: id } })?.family;
}

function deploymentFamily(entry: ModelInfoEntry): CatalogResolution["semanticFamily"] {
  if (
    (wireString(entry.litellm_params?.model) || wireString(entry.model_info?.base_model)) &&
    !resolveBackendIdentity({ ...entry, model_name: undefined })
  )
    return "conflicting";
  const customProvider = wireString(entry.litellm_params?.custom_llm_provider)?.trim().toLowerCase();
  const identityFamilies = [
    entry.litellm_params?.model,
    // A generic adapter (`openai`, `azure`, ...) names transport, not a backend family;
    // counting it as identity contradicts a model id such as `openai/kimi-k3`.
    customProvider && GENERIC_TRANSPORT_ADAPTERS.has(customProvider)
      ? undefined
      : entry.litellm_params?.custom_llm_provider,
    entry.model_info?.base_model,
  ]
    .map((candidate) => wireString(candidate)?.trim())
    .filter((candidate): candidate is string => Boolean(candidate))
    .map(semanticFamily)
    .filter((family): family is SemanticFamily => family !== undefined);
  const distinctIdentityFamilies = new Set(identityFamilies);
  if (distinctIdentityFamilies.size > 1) return "conflicting";

  const identityFamily = identityFamilies[0];
  const adapter = wireString(entry.model_info?.litellm_provider)?.trim().toLowerCase();
  const adapterFamily = adapter
    ? GENERIC_TRANSPORT_ADAPTERS.has(adapter)
      ? "openai"
      : semanticFamily(adapter)
    : undefined;
  if (!identityFamily) return adapterFamily;
  // OpenAI-compatible and Azure adapters describe transport, not the backend
  // vendor. They remain useful fallback evidence for opaque identities, but must
  // not contradict a model/base identity such as `openai/kimi-k2.5`.
  if (!adapterFamily || (adapter && GENERIC_TRANSPORT_ADAPTERS.has(adapter))) return identityFamily;
  return adapterFamily === identityFamily ? identityFamily : "conflicting";
}

function reportConflictingFamilyEvidence(report: Report, routes: readonly string[]): void {
  reportBoundedRoutes(
    report,
    reportedConflictingFamilyRoutes,
    routes,
    (count) =>
      `LiteLLM discovery: ${count} route group(s) have conflicting deployment family evidence; ` +
      "family-specific compatibility and request policy are withheld",
  );
}

function reportWithheldToolRepair(report: Report, routes: readonly string[]): void {
  reportBoundedRoutes(
    report,
    reportedWithheldRepairRoutes,
    routes,
    (count) =>
      `LiteLLM discovery: ${count} route group(s) look Moonshot-backed but not every deployment evidences it; ` +
      "strict tool-message repair is withheld because it rewrites outbound messages and is unproven for a " +
      "deployment that has not identified its backend. Moonshot tool calls on these routes may fail until every " +
      "deployment declares its backend",
  );
}

function reportWithheldToolRepairForModels(report: Report, models: readonly DiscoveredModel[]): void {
  reportWithheldToolRepair(
    report,
    models
      .filter(
        (model) =>
          model.litellmPolicy?.normalizeStrictToolMessages === false &&
          model.litellmPolicy.normalizeGeminiReasoningEffort !== true,
      )
      .map((model) => model.id),
  );
}

function hasReadableBackendEvidence(entry: ModelInfoEntry): boolean {
  return [
    entry.litellm_params?.model,
    entry.litellm_params?.custom_llm_provider,
    entry.model_info?.base_model,
    entry.model_info?.litellm_provider,
  ].some((candidate) => Boolean(wireString(candidate)?.trim()));
}

function healthDeployment(
  detail: ModelInfoEntry | undefined,
  fallbackRoute: string | undefined,
  deploymentId: string | undefined,
): HealthDeployment | undefined {
  const detailRoute = wireString(detail?.model_name)?.trim() || undefined;
  // /health exposes backend litellm_params.model values. Correlated detail owns
  // the public model_name; the health value is only a fallback when detail lacks it.
  const route = detailRoute || fallbackRoute?.trim();
  if (!route) return undefined;
  if (!detail) {
    return {
      entry: {
        model_name: route,
        model_info: {
          ...(deploymentId ? { id: deploymentId } : {}),
          mode: findCatalogModel(route)?.api === "openai-responses" ? "responses" : "chat",
        },
      },
      // The route name authorizes nothing but transport, which the Pi catalog
      // supplies for this evidence-free entry. Levels stay denied and no catalog
      // metadata is granted.
      denyLevels: true,
      synthetic: true,
    };
  }
  return {
    entry: {
      ...detail,
      model_name: route,
      model_info: {
        ...detail.model_info,
        ...(wireString(detail.model_info?.id)?.trim() ? {} : deploymentId ? { id: deploymentId } : {}),
      },
    },
    // Detail without a public route cannot authorize selectable levels.
    denyLevels: detailRoute === undefined,
    synthetic: false,
  };
}

function aggregateSuppressionEvidence(evidence: Iterable<boolean>): boolean {
  let hasEvidence = false;
  for (const suppress of evidence) {
    hasEvidence = true;
    if (!suppress) return false;
  }
  return hasEvidence;
}
