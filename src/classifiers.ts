import type {
  ClassifierAnswer,
  ClassifierModel,
  ClassifierResult,
  ImageContent,
  ProviderClassifier,
} from "@earendil-works/pi-ai";
import { LITELLM_DISCOVERY_VERSION, routesOnlyThrough } from "./backend-identity.js";
import { errorDetail, parseUsage, perMillion, requestHeaders, requestSignal, responseCost } from "./images.js";
import { defaultContextWindow, wireString } from "./model-groups.js";
import { type ProxyVersion, type ProxyVersionFloor, proxyVersionAtLeast } from "./proxy-version.js";
import type { ModelInfoEntry } from "./types.js";

/** Decision models through the proxy's System One `/v1/systemone` endpoint. */
export const LITELLM_DECISIONS_API = "litellm-decisions" as const;
export type LiteLLMDecisionsApi = typeof LITELLM_DECISIONS_API;

type ClassifierMetadata = {
  litellmDiscoveryVersion?: typeof LITELLM_DISCOVERY_VERSION;
  /** Set when the route takes images as TypeSafe's named `assets` instead of an `images` list. */
  litellmImageAssets?: true;
};

export type DiscoveredClassifierModel = Omit<ClassifierModel<LiteLLMDecisionsApi>, "provider" | "baseUrl"> &
  ClassifierMetadata;

export type LiteLLMClassifierModel = ClassifierModel<LiteLLMDecisionsApi> & ClassifierMetadata;

const DECISION_MODES = new Set(["evaluation", "decisions"]);
const DECISION_ENDPOINTS = new Set(["/v1/systemone", "/v1/decisions"]);

/**
 * LiteLLM's own rule: a declared `supported_endpoints` list decides alone, so a list without a
 * decision endpoint denies even with an evaluation mode; without a list, the mode decides.
 */
export function isDecisionDeployment(entry: ModelInfoEntry): boolean {
  const info = entry.model_info;
  const endpoints: unknown = info?.supported_endpoints;
  if (Array.isArray(endpoints)) {
    return endpoints.some((endpoint) => typeof endpoint === "string" && DECISION_ENDPOINTS.has(endpoint.trim()));
  }
  const mode = wireString(info?.mode);
  return mode !== undefined && DECISION_MODES.has(mode.trim().toLowerCase());
}

/**
 * The first LiteLLM release whose decisions adapter takes images. LiteLLM decides per adapter
 * (`supports_images` in `litellm/llms/<provider>/decisions/transformation.py`), never per model,
 * and `/model/info` reports nothing about it. With `drop_params` set, the proxy drops the images an
 * adapter cannot take and answers from the state alone, so an adapter is listed only when it takes
 * them for every model. `nace` decides per model, `litellm_proxy` forwards to a proxy this one
 * cannot see and `openrouter` takes none.
 */
const IMAGE_ADAPTER_FLOORS: Readonly<Record<string, ProxyVersionFloor>> = {
  openai: [1, 108, 0],
  cloudflare: [1, 108, 0],
  azure: [1, 109, 0],
  hosted_vllm: [1, 109, 0],
  lm_studio: [1, 109, 0],
  gemini: [1, 111, 0],
  vercel_ai_gateway: [1, 111, 0],
};

/** Adapters that refuse an `images` list and take named `assets` with an opt-in header, for every model. */
const ASSET_ADAPTER_FLOORS: Readonly<Record<string, ProxyVersionFloor>> = { typesafe: [1, 108, 0] };

// A version past every floor, for asking whether any release would grant a group image input.
const EVERY_FLOOR: ProxyVersion = { major: Number.MAX_SAFE_INTEGER, minor: 0, patch: 0, prerelease: false };

/** Whether the proxy version decides this group's image input, so discovery has to ask for it. */
export function classifierImagesAwaitProxyVersion(route: string, entries: readonly ModelInfoEntry[]): boolean {
  return mapFromClassifierModelInfoGroup(route, entries, EVERY_FLOOR)?.input.includes("image") === true;
}

/**
 * Reduce one `/model/info` route group to a classifier model. Every deployment behind the route
 * must be a decision deployment: LiteLLM load-balances across them, so a mixed group could answer
 * from a non-decision deployment.
 */
export function mapFromClassifierModelInfoGroup(
  route: string,
  entries: readonly ModelInfoEntry[],
  proxyVersion?: ProxyVersion,
): DiscoveredClassifierModel | undefined {
  // A wildcard row is not addressable, and `/v1/models` expansion carries no mode evidence.
  if (route.includes("*")) return undefined;
  const deployments = entries.filter((entry) => wireString(entry.model_name) === route);
  if (deployments.length === 0) return undefined;
  if (!deployments.every(isDecisionDeployment)) return undefined;
  // Prices are estimates for Pi's usage display; the `x-litellm-response-cost` header replaces them.
  const rate = (read: (entry: ModelInfoEntry) => number | undefined): number => {
    const values = deployments.map(read);
    return values.every((value) => value !== undefined) ? Math.max(...(values as number[])) : 0;
  };
  // The smallest declared window; an undeclared one counts as the default so it never raises the result.
  const windows = deployments.map((entry) => entry.model_info?.max_input_tokens);
  const declared = windows.filter(
    (value): value is number => typeof value === "number" && Number.isFinite(value) && value > 0,
  );
  const contextWindow = Math.min(...declared, ...(declared.length < windows.length ? [defaultContextWindow()] : []));
  // Any deployment can answer, so every one's declared routing must name an adapter that takes
  // images, in the same form, on this release. An unknown version meets no floor and keeps the
  // route text-only.
  const routesOnlyToAdapters = (floors: Readonly<Record<string, ProxyVersionFloor>>): boolean => {
    const adapters = new Set(
      Object.entries(floors)
        .filter(([, floor]) => proxyVersionAtLeast(proxyVersion, floor))
        .map(([adapter]) => adapter),
    );
    return deployments.every((entry) => routesOnlyThrough(entry, adapters));
  };
  const takesAssets = routesOnlyToAdapters(ASSET_ADAPTER_FLOORS);
  const takesImages = takesAssets || routesOnlyToAdapters(IMAGE_ADAPTER_FLOORS);
  return {
    type: "classifier",
    id: route,
    name: route,
    api: LITELLM_DECISIONS_API,
    input: takesImages ? ["text", "image"] : ["text"],
    cost: {
      input: rate((entry) => perMillion(entry.model_info?.input_cost_per_token)),
      output: rate((entry) => perMillion(entry.model_info?.output_cost_per_token)),
      cacheRead: 0,
      cacheWrite: 0,
    },
    contextWindow,
    ...(takesAssets ? { litellmImageAssets: true as const } : {}),
    litellmDiscoveryVersion: LITELLM_DISCOVERY_VERSION,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const isFiniteNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);

function parseAnswer(model: string, id: string, type: "choice" | "score" | "bool", raw: unknown): ClassifierAnswer {
  const wireType = type === "bool" ? "noul" : type;
  if (!isRecord(raw) || raw.type !== wireType) {
    throw new Error(`LiteLLM classifier ${model} did not return a ${type} answer for ${id}`);
  }
  const invalid = (field: string): Error =>
    new Error(`LiteLLM classifier ${model} returned an invalid ${field} for ${id}`);
  if (type === "bool") {
    if (!isFiniteNumber(raw.noul)) throw invalid("noul");
    return { type: "bool", probability: raw.noul };
  }
  if (!isFiniteNumber(raw.confidence)) throw invalid("confidence");
  if (type === "score") {
    if (!isFiniteNumber(raw.score)) throw invalid("score");
    return { type: "score", score: raw.score, confidence: raw.confidence };
  }
  if (typeof raw.choice !== "string") throw invalid("choice");
  if (!isRecord(raw.probabilities) || !Object.values(raw.probabilities).every(isFiniteNumber)) {
    throw invalid("probabilities");
  }
  return {
    type: "choice",
    choice: raw.choice,
    probabilities: raw.probabilities as Record<string, number>,
    confidence: raw.confidence,
  };
}

const MAX_IMAGES = 4;
const IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
const ASSET_FORMATS: Readonly<Record<string, string>> = { "image/png": "png", "image/jpeg": "jpeg" };
/** Without it LiteLLM refuses the assets, or drops them and answers anyway under `drop_params`. */
const ASSET_HEADERS = { "typesafe-danger-zone-images": "true" };
const BASE64 = /^[A-Za-z0-9+/]+={0,2}$/;

// With `drop_params` set, LiteLLM drops an image it cannot pass on (an adapter without image
// support, a media type the adapter refuses, a malformed data URL) and still answers, from the
// state alone. Whatever it could drop is refused here instead. The count and the media types are
// the tightest any listed adapter has (Cloudflare's), and Pi's own for System One data URLs. TypeSafe
// takes PNG and JPEG assets, and each must be named in the state, where Pi puts the names first too.
function imageParams(
  model: Pick<LiteLLMClassifierModel, "id" | "input" | "litellmImageAssets">,
  images: readonly ImageContent[],
  state: unknown,
): Record<string, unknown> {
  const refuse = (reason: string): Error => new Error(`LiteLLM classifier ${model.id} ${reason}`);
  if (!model.input.includes("image")) {
    throw refuse("takes text state only; images are not sent to /v1/systemone");
  }
  if (images.length > MAX_IMAGES) throw refuse(`accepts at most ${MAX_IMAGES} images, got ${images.length}`);
  // Padded base64 comes in groups of four characters.
  if (!images.every(({ data }) => BASE64.test(data) && data.length % 4 === 0)) {
    throw refuse("was given an image that is not base64 data");
  }
  if (model.litellmImageAssets) {
    const assets = Object.fromEntries(
      images.map(({ data, mimeType }, index) => {
        const format = ASSET_FORMATS[mimeType];
        if (!format) throw refuse(`accepts PNG and JPEG images, got ${mimeType}`);
        return [`<image-${index + 1}>`, { type: "image", format, data_base64: data }];
      }),
    );
    return { state: [...Object.keys(assets), state], assets };
  }
  return {
    images: images.map(({ data, mimeType }) => {
      if (!IMAGE_TYPES.has(mimeType)) throw refuse(`accepts PNG, JPEG and WebP images, got ${mimeType}`);
      return `data:${mimeType};base64,${data}`;
    }),
  };
}

/** Classify through LiteLLM's `/v1/systemone`. Never rejects. */
export const classify: ProviderClassifier["classify"] = async (model, context, options) => {
  const result: ClassifierResult = {
    api: model.api,
    provider: model.provider,
    model: model.id,
    answers: {},
    stopReason: "stop",
    timestamp: Date.now(),
  };
  try {
    const apiKey = options?.apiKey;
    if (!apiKey) throw new Error(`No API key for provider: ${model.provider}`);
    const images = context.images?.length
      ? imageParams(model as LiteLLMClassifierModel, context.images, context.state)
      : undefined;
    // System One calls Pi's `bool` question `noul`; the fields are otherwise the same.
    const questions = Object.fromEntries(
      Object.entries(context.questions).map(([id, question]) => [
        id,
        question.type === "bool" ? { ...question, type: "noul" } : question,
      ]),
    );
    let params: Record<string, unknown> = {
      model: model.id,
      state: context.state,
      questions,
      ...images,
    };
    const nextParams = await options?.onPayload?.(params, model);
    if (nextParams !== undefined) params = nextParams as Record<string, unknown>;
    const response = await (options?.fetch ?? fetch)(`${model.baseUrl}/systemone`, {
      method: "POST",
      headers: requestHeaders(apiKey, model.headers, options?.headers, images?.assets ? ASSET_HEADERS : undefined),
      body: JSON.stringify(params),
      signal: requestSignal(options),
    });
    const responseHeaders = Object.fromEntries(response.headers.entries());
    await options?.onResponse?.({ status: response.status, headers: responseHeaders }, model);
    const body = await response.text();
    if (!response.ok) throw new Error(`LiteLLM decisions request failed (${response.status}): ${errorDetail(body)}`);
    // The proxy billed the request whatever the body holds; token counts are added once it parses.
    const cost = responseCost(responseHeaders);
    const billed = parseUsage(undefined, model.cost, cost);
    if (billed) result.usage = billed;
    const parsed: unknown = JSON.parse(body);
    if (!isRecord(parsed)) throw new Error(`LiteLLM classifier ${model.id} returned an unexpected response`);
    // A malformed answer set was still billed.
    const usage = parseUsage(isRecord(parsed.usage) ? parsed.usage : undefined, model.cost, cost);
    if (usage) result.usage = usage;
    const answers = isRecord(parsed.answers) ? parsed.answers : {};
    const parsedAnswers: Record<string, ClassifierAnswer> = {};
    for (const [id, question] of Object.entries(context.questions)) {
      parsedAnswers[id] = parseAnswer(model.id, id, question.type, answers[id]);
    }
    result.answers = parsedAnswers;
    return result;
  } catch (error) {
    result.answers = {};
    result.stopReason = options?.signal?.aborted ? "aborted" : "error";
    result.errorMessage = error instanceof Error ? error.message : String(error);
    return result;
  }
};

export function createLiteLLMClassifierApis(): Record<LiteLLMDecisionsApi, ProviderClassifier> {
  return { [LITELLM_DECISIONS_API]: { classify } };
}
