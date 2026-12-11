import type { Model } from "@earendil-works/pi-ai";
import type { BackendFamily, LITELLM_DISCOVERY_VERSION } from "./backend-identity.js";
import type { DiscoveredClassifierModel } from "./classifiers.js";
import type { DiscoveredImageModel } from "./images.js";
import type { ProxyVersion } from "./proxy-version.js";

export type DiscoverySource = "model_info" | "models_list" | "health";

export type LiteLLMApi = "anthropic-messages" | "openai-completions" | "openai-responses";

export type LiteLLMRuntimeAuth = {
  baseUrl: string;
  apiKey: string;
  headers?: Record<string, string>;
  allowInsecureHttp?: boolean;
};

export interface LiteLLMModelPolicy {
  // Moonshot/Kimi's strict schema requires assistant tool calls to carry string
  // content. Discovery enables this outbound rewrite only from deployment evidence.
  normalizeStrictToolMessages: boolean;
  // Moonshot routes can inline reasoning as `<think>` text in the visible
  // answer. Whether to unwrap it is a per-model conclusion discovery reaches
  // from deployment evidence, carried here so the `message_end` hook does not
  // re-derive it from the route name.
  normalizeThinkTags: boolean;
  // Hide duplicate visible reasoning only for deployment-evidenced Kimi routes
  // that do not use an always-thinking generation.
  suppressReasoningVisibility: boolean;
  // Gemini-backed deployments require lowercase effort values. Discovery carries
  // this evidence so the request hook does not infer a backend from the route name.
  normalizeGeminiReasoningEffort?: boolean;
  // GPT-5.5 and later reject `reasoning_effort` alongside function tools on
  // /v1/chat/completions. Discovery sets this for Chat routes from deployment
  // evidence so tool requests drop reasoning instead of failing over.
  dropToolReasoning?: boolean;
  // GPT-6 falls back to its default effort when `reasoning_effort` is omitted, and
  // that is rejected alongside tools too, so these tool requests send `none` unless
  // the model declares its own off effort.
  explicitToolReasoningOff?: boolean;
}

export type DiscoveredModelFor<TApi extends LiteLLMApi> = Omit<Model<TApi>, "provider" | "baseUrl"> & {
  suppressReasoningContent?: boolean;
  litellmPolicy?: LiteLLMModelPolicy;
  litellmResponsesReasoningControl?: true;
  litellmBackendFamily?: BackendFamily;
  litellmDiscoveryVersion?: typeof LITELLM_DISCOVERY_VERSION;
};

export type DiscoveredModel = {
  [TApi in LiteLLMApi]: DiscoveredModelFor<TApi>;
}[LiteLLMApi];

export type ModelProtocol = {
  [TApi in LiteLLMApi]: Pick<DiscoveredModelFor<TApi>, "api" | "compat">;
}[LiteLLMApi];

export type LiteLLMModel = Model<LiteLLMApi> & {
  suppressReasoningContent?: boolean;
  litellmPolicy?: LiteLLMModelPolicy;
  litellmResponsesReasoningControl?: true;
  litellmBackendFamily?: BackendFamily;
  litellmDiscoveryVersion?: typeof LITELLM_DISCOVERY_VERSION;
};

export interface DiscoveryResult {
  models: DiscoveredModel[];
  /** `mode: "image_generation"` routes from `/model/info`; absent when there are none. */
  imageModels?: DiscoveredImageModel[];
  /**
   * Decision routes from `/model/info` (`mode: "evaluation"`/`"decisions"`, or a decision endpoint in
   * `supported_endpoints`); absent when there are none.
   */
  classifierModels?: DiscoveredClassifierModel[];
  source: DiscoverySource;
  // Present only when a `/model/info` discovery had to read it and the proxy
  // answered. Absent means unknown, not old: discovery asks only when it must.
  proxyVersion?: ProxyVersion;
}

export interface DiscoveryOptions {
  timeoutMs?: number;
  signal?: AbortSignal;
  headers?: Record<string, string>;
  allowInsecureHttp?: boolean;
  // `false` reads only an existing cache at `modelsDevCachePath`; with no cache
  // path, models.dev is not consulted at all.
  modelsDev?: boolean;
  modelsDevCachePath?: string;
  // Pi `models.json` `providers.<providerId>.modelOverrides.<modelId>` limits. Pi applies them to that
  // provider's own models only, so discovery applies them to routes backed by the same catalog model.
  modelOverrides?: Readonly<Record<string, Readonly<Record<string, { contextWindow?: number; maxTokens?: number }>>>>;
}

export interface ModelInfoEntry {
  model_name?: string;
  litellm_params?: {
    model?: string;
    custom_llm_provider?: string;
    api_version?: string;
    allowed_openai_params?: string[];
  };
  model_info?: {
    id?: string;
    blocked?: boolean;
    mode?: string | null;
    base_model?: string;
    litellm_provider?: string;
    // The provider whose cost-map rows price this deployment (LiteLLM 1.109.0+).
    // Operator-declared, and LiteLLM itself falls back to `custom_llm_provider`.
    pricing_provider?: string;
    supported_endpoints?: string[] | null;
    supported_openai_params?: string[];
    input_cost_per_token?: number;
    output_cost_per_token?: number;
    output_cost_per_image_token?: number;
    cache_read_input_token_cost?: number;
    cache_creation_input_token_cost?: number;
    max_input_tokens?: number;
    max_output_tokens?: number;
    supports_reasoning?: boolean;
    reasoning_effort_levels?: string[];
    supports_none_reasoning_effort?: boolean;
    supports_minimal_reasoning_effort?: boolean;
    supports_low_reasoning_effort?: boolean;
    supports_medium_reasoning_effort?: boolean;
    supports_high_reasoning_effort?: boolean;
    supports_xhigh_reasoning_effort?: boolean;
    supports_max_reasoning_effort?: boolean;
    // Thinking this backend cannot turn off at all, whatever carrier the route accepts.
    thinking_always_on?: boolean;
    // Thinking left on unless a request disables it explicitly (Claude 5 rows).
    thinking_on_by_default?: boolean;
    supports_prompt_caching?: boolean;
    supports_vision?: boolean;
  };
}

export interface ModelInfoResponse {
  data?: ModelInfoEntry[];
}

export interface HealthModelEntry {
  model?: string;
  model_id?: string;
  api_base?: string;
}

export interface HealthResponse {
  healthy_endpoints?: HealthModelEntry[];
}

export interface ModelsListEntry {
  id?: string;
  owned_by?: string;
}

export interface ModelsListResponse {
  data?: ModelsListEntry[];
}

export interface RoutingGroupPricing {
  provider?: string;
  costs?: Record<string, number | null>;
}

// A `/model_group/info` row merges the deployments behind one callable name: the widest limits
// and top-level input/output rates, any member's capability flag, the union of endpoints and
// providers, and the last member's `supported_openai_params`. It names no member model, so it
// is no backend evidence; LiteLLM reports cache rates only per `deployment_pricing` entry.
export interface ModelGroupInfoEntry {
  model_group?: string;
  providers?: string[] | null;
  mode?: string | null;
  supported_endpoints?: string[] | null;
  max_input_tokens?: number | null;
  max_output_tokens?: number | null;
  supports_reasoning?: boolean | null;
  supports_vision?: boolean | null;
  supported_openai_params?: string[] | null;
  supported_reasoning_efforts?: string[] | null;
  input_cost_per_token?: number | null;
  output_cost_per_token?: number | null;
  deployment_pricing?: RoutingGroupPricing[] | null;
}

export interface ModelGroupInfoResponse {
  data?: ModelGroupInfoEntry[];
}

export type AuthFileEntry =
  | { type: "oauth"; access: string; refresh: string; expires: number; baseUrl?: string }
  | { type: "api_key"; key: string };

export interface ResolvedCredentials {
  baseUrl?: string;
  apiKey?: string;
  apiKeyConfig?: string;
  // `apiKey` was minted from Google ADC rather than config, helper, or env.
  apiKeyFromGcloudAdc?: boolean;
}

export interface LiteLLMSkill {
  id?: string;
  name: string;
  description?: string;
  enabled?: boolean;
  source?: Record<string, unknown>;
  version?: string;
  keywords?: string[];
  domain?: string;
  namespace?: string;
  category?: string;
  author?: string;
  homepage?: string;
  input_schema?: Record<string, unknown>;
  code?: string;
}
