// A namespace import: omp has no `createProvider`, and never calls it, but it does load this module.
import * as piAi from "@earendil-works/pi-ai";
import {
  type AnyModel,
  type Api,
  type ApiStreamOptions,
  type AssistantImages,
  type ClassifierContext,
  type ClassifierModel,
  type ClassifierOptions,
  type ClassifierResult,
  type Credential,
  getCurrentTools,
  type ImageApi,
  type ImageModel,
  type ImagesContext,
  type ImagesOptions,
  type Model,
  type Provider,
  type ProviderAuth,
  type SimpleStreamOptions,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import { LITELLM_DISCOVERY_VERSION } from "./backend-identity.js";
import {
  createLiteLLMClassifierApis,
  type DiscoveredClassifierModel,
  LITELLM_DECISIONS_API,
  type LiteLLMClassifierModel,
} from "./classifiers.js";
import { enrichCachedModel, normalizeBaseUrl, restoreCachedModelPolicy } from "./discover.js";
import {
  createLiteLLMImageApis,
  type DiscoveredImageModel,
  LITELLM_IMAGES_API,
  type LiteLLMImageModel,
} from "./images.js";
import { createLiteLLMProtocolApis, LITELLM_API_NAMES, resolveModelBaseUrl, toLiteLLMApi } from "./protocols.js";
import type { DiscoveredModel, DiscoveryResult, LiteLLMApi, LiteLLMModel } from "./types.js";

export type LiteLLMProviderOptions = {
  id: string;
  name: string;
  baseUrl: string;
  auth: ProviderAuth;
  /** Catalog discovered during activation. Pi's startup refresh never allows network access, so
   * without a seed the provider stays empty until the user opens /model. */
  models?: readonly (LiteLLMModel | LiteLLMImageModel | LiteLLMClassifierModel)[];
  allowInsecureHttp?: boolean;
  resolveCredentialRoot: (credential?: Credential, requestBaseUrl?: string, apiKey?: string) => string | undefined;
  discover(credential: Credential, signal?: AbortSignal): Promise<DiscoveryResult & { baseUrl?: string }>;
  /** Shows a diagnostic line. Defaults to stderr, which paints over Pi's TUI once it is running. */
  report?: (message: string) => void;
};

// Chat models may omit `type`.
function isChatModel(model: AnyModel): model is Model<Api> {
  return (model.type ?? "chat") === "chat";
}

function isLiteLLMImageModel(model: AnyModel): model is LiteLLMImageModel {
  return model.type === "image" && model.api === LITELLM_IMAGES_API;
}

function isLiteLLMClassifierModel(model: AnyModel): model is LiteLLMClassifierModel {
  return model.type === "classifier" && model.api === LITELLM_DECISIONS_API;
}

/** Where image and classifier requests go: `<root>/v1`. */
export function proxyV1BaseUrl(root: string, allowInsecureHttp = false): string {
  return `${normalizeBaseUrl(root, allowInsecureHttp)}/v1`;
}

export function toNativeClassifierModels(
  provider: string,
  baseUrl: string,
  models: readonly DiscoveredClassifierModel[],
  allowInsecureHttp = false,
): LiteLLMClassifierModel[] {
  return models.map((model) => ({ ...model, provider, baseUrl: proxyV1BaseUrl(baseUrl, allowInsecureHttp) }));
}

export function toNativeImageModels(
  provider: string,
  baseUrl: string,
  models: readonly DiscoveredImageModel[],
  allowInsecureHttp = false,
): LiteLLMImageModel[] {
  return models.map((model) => ({ ...model, provider, baseUrl: proxyV1BaseUrl(baseUrl, allowInsecureHttp) }));
}

export function toNativeModels(
  provider: string,
  baseUrl: string,
  models: readonly DiscoveredModel[],
  allowInsecureHttp = false,
): LiteLLMModel[] {
  return models.map((model) => ({
    ...model,
    provider,
    baseUrl: resolveModelBaseUrl(baseUrl, model.api, allowInsecureHttp),
  }));
}

export const DEFAULT_LITELLM_BASE_URL = "https://litellm.example.com";
const CHAT_TOOL_CAP = 128;
const PLACEHOLDER_HOSTNAMES = new Set([canonicalHostname(new URL(DEFAULT_LITELLM_BASE_URL).hostname)]);

function canonicalHostname(hostname: string): string {
  return hostname.replace(/\.$/, "");
}

function refreshRequired(message: string): Error {
  return new Error(`${message}; a network refresh with a valid LiteLLM base URL is required`);
}

function proxyRoot(
  baseUrl: string,
  subject: string,
  allowInsecureHttp = false,
  verb = "has",
): { root: string; canonical: string; hostname: string } {
  try {
    const root = normalizeBaseUrl(baseUrl, allowInsecureHttp);
    const url = new URL(root);
    if (url.protocol !== "http:" && url.protocol !== "https:") throw new Error("unsupported protocol");
    return { root, canonical: url.href, hostname: url.hostname };
  } catch {
    throw refreshRequired(`${subject} ${verb} an invalid LiteLLM model URL`);
  }
}

function activeCredentialRoot(
  root: string,
  allowInsecureHttp = false,
): { root: string; canonical: string; hostname: string } {
  const active = proxyRoot(root, "Active credentials", allowInsecureHttp, "have");
  if (isPlaceholderHost(active.hostname)) {
    throw refreshRequired("Active credentials use a placeholder LiteLLM model host");
  }
  return active;
}

export function isPlaceholderHost(hostname: string): boolean {
  return PLACEHOLDER_HOSTNAMES.has(canonicalHostname(hostname));
}

function modelRootError(
  model: Model<LiteLLMApi>,
  active: { root: string; canonical: string; hostname: string },
  allowInsecureHttp = false,
): Error | undefined {
  if (!toLiteLLMApi(model.api)) {
    return new Error(
      `LiteLLM model ${model.id} declares unsupported protocol "${String(model.api)}"; ` +
        `set "api" to one of ${LITELLM_API_NAMES.join(", ")} in models.json`,
    );
  }
  let stored: { root: string; canonical: string; hostname: string };
  try {
    stored = proxyRoot(model.baseUrl, "Cached model", allowInsecureHttp);
  } catch (error) {
    return error instanceof Error ? error : refreshRequired("Cached model has an invalid LiteLLM model URL");
  }
  if (isPlaceholderHost(stored.hostname)) {
    return refreshRequired("Cached model uses a placeholder LiteLLM model host");
  }
  if (stored.canonical !== active.canonical) {
    return refreshRequired(
      `Cached model has stale LiteLLM model root ${stored.root}; active credentials use ${active.root}`,
    );
  }
}

function operationRootError(
  model: { baseUrl: string },
  subject: string,
  active: { root: string; canonical: string; hostname: string },
  allowInsecureHttp = false,
): Error | undefined {
  let stored: { root: string; canonical: string; hostname: string };
  try {
    stored = proxyRoot(model.baseUrl, subject, allowInsecureHttp);
  } catch (error) {
    return error instanceof Error ? error : refreshRequired(`${subject} has an invalid LiteLLM model URL`);
  }
  if (isPlaceholderHost(stored.hostname)) {
    return refreshRequired(`${subject} uses a placeholder LiteLLM model host`);
  }
  if (stored.canonical !== active.canonical) {
    return refreshRequired(
      `${subject} has stale LiteLLM model root ${stored.root}; active credentials use ${active.root}`,
    );
  }
}

function requestModel(
  provider: string,
  model: Model<LiteLLMApi>,
  context: TranscriptContext,
  credentialRoot: string | undefined,
  allowInsecureHttp = false,
): Model<LiteLLMApi> {
  if (!credentialRoot) throw refreshRequired("Active credentials do not identify a LiteLLM model host");
  const active = activeCredentialRoot(credentialRoot, allowInsecureHttp);
  const error = modelRootError(model, active, allowInsecureHttp);
  if (error) throw error;
  const api = toLiteLLMApi(model.api)!;
  const toolCount =
    api === "openai-completions" && (model as LiteLLMModel).litellmBackendFamily === "openai"
      ? getCurrentTools(context.messages).length
      : 0;
  if (toolCount > CHAT_TOOL_CAP) {
    throw new Error(
      `LiteLLM model ${model.id} uses Chat Completions with ${toolCount} tools, exceeding the ` +
        `${CHAT_TOOL_CAP}-tool cap; route this model via Responses or reduce enabled extensions`,
    );
  }
  return { ...model, api, provider, baseUrl: resolveModelBaseUrl(active.root, api, allowInsecureHttp) };
}

export function createLiteLLMProvider(options: LiteLLMProviderOptions): Provider<LiteLLMApi> {
  const reportedAvailabilityDiagnostics = new Set<string>();
  const reportUnavailable = (message: string): void => {
    if (reportedAvailabilityDiagnostics.has(message)) return;
    reportedAvailabilityDiagnostics.add(message);
    const line = `LiteLLM (${options.id}): ${message}`;
    if (options.report) options.report(line);
    else process.stderr.write(`${line}\n`);
  };
  type ActiveRoot = { root: string; canonical: string; hostname: string };
  const resolveActiveRoot = (credential: Credential | undefined, hiddenCount: number): ActiveRoot | undefined => {
    try {
      const root = options.resolveCredentialRoot(credential);
      if (!root) {
        if (hiddenCount > 0) {
          reportUnavailable(
            `${hiddenCount} model(s) hidden because no LiteLLM base URL is configured; ` +
              "set LITELLM_BASE_URL or run /login litellm",
          );
        }
        return undefined;
      }
      return activeCredentialRoot(root, options.allowInsecureHttp);
    } catch (error) {
      reportUnavailable(error instanceof Error ? error.message : String(error));
      return undefined;
    }
  };
  const availableChat = (models: readonly Model<LiteLLMApi>[], active: ActiveRoot): Model<LiteLLMApi>[] => {
    const available: Model<LiteLLMApi>[] = [];
    for (const model of models) {
      const error = modelRootError(model, active, options.allowInsecureHttp);
      if (error) {
        reportUnavailable(error.message);
        continue;
      }
      const api = toLiteLLMApi(model.api)!;
      available.push({ ...model, api, baseUrl: resolveModelBaseUrl(active.root, api, options.allowInsecureHttp) });
    }
    return available;
  };
  const provider = piAi.createProvider<LiteLLMApi>({
    id: options.id,
    name: options.name,
    baseUrl: options.baseUrl,
    auth: options.auth,
    models: options.models ?? [],
    async fetchModels(context) {
      if (!context.credential) throw new Error("LiteLLM model discovery requires a credential");
      const result = await options.discover(context.credential, context.signal);
      const root = result.baseUrl ?? options.baseUrl;
      return [
        ...toNativeModels(options.id, root, result.models, options.allowInsecureHttp),
        ...toNativeImageModels(options.id, root, result.imageModels ?? [], options.allowInsecureHttp),
        ...toNativeClassifierModels(options.id, root, result.classifierModels ?? [], options.allowInsecureHttp),
      ];
    },
    filterModels(models, credential) {
      const active = resolveActiveRoot(credential, models.length);
      return active ? availableChat(models, active) : [];
    },
    filterAllModels(models, credential) {
      const active = resolveActiveRoot(credential, models.length);
      if (!active) return [];
      const chat = availableChat(models.filter(isChatModel) as Model<LiteLLMApi>[], active);
      // Image models follow the same rule as chat: a cached root that no longer matches the
      // active credential is hidden until a network refresh proves the new proxy's catalog.
      const images = models.filter(isLiteLLMImageModel).flatMap((model) => {
        const error = operationRootError(model, "Cached image model", active, options.allowInsecureHttp);
        if (error) {
          reportUnavailable(error.message);
          return [];
        }
        return [{ ...model, baseUrl: proxyV1BaseUrl(active.root, options.allowInsecureHttp) }];
      });
      const classifiers = models.filter(isLiteLLMClassifierModel).flatMap((model) => {
        const error = operationRootError(model, "Cached classifier model", active, options.allowInsecureHttp);
        if (error) {
          reportUnavailable(error.message);
          return [];
        }
        return [{ ...model, baseUrl: proxyV1BaseUrl(active.root, options.allowInsecureHttp) }];
      });
      return [...chat, ...images, ...classifiers];
    },
    api: createLiteLLMProtocolApis(),
    images: createLiteLLMImageApis(),
    classifiers: createLiteLLMClassifierApis(),
  });
  const refreshModels = provider.refreshModels;
  const guardedProvider: Provider<LiteLLMApi> = {
    ...provider,
    stream: <T extends LiteLLMApi>(model: Model<T>, context: TranscriptContext, requestOptions?: ApiStreamOptions<T>) =>
      provider.stream(
        requestModel(
          options.id,
          model,
          context,
          options.resolveCredentialRoot(undefined, requestOptions?.env?.LITELLM_BASE_URL, requestOptions?.apiKey),
          options.allowInsecureHttp,
        ),
        context,
        requestOptions,
      ),
    streamSimple: (model: Model<LiteLLMApi>, context: TranscriptContext, requestOptions?: SimpleStreamOptions) =>
      provider.streamSimple(
        requestModel(
          options.id,
          model,
          context,
          options.resolveCredentialRoot(undefined, requestOptions?.env?.LITELLM_BASE_URL, requestOptions?.apiKey),
          options.allowInsecureHttp,
        ),
        context,
        requestOptions,
      ),
    // Same request-time guard as chat: the credential's root, never a cached model URL, picks the
    // host, so an off-catalog or stale entry cannot send this credential to another proxy.
    generateImages: async (model: ImageModel<ImageApi>, context: ImagesContext, requestOptions?: ImagesOptions) => {
      try {
        const root = options.resolveCredentialRoot(
          undefined,
          requestOptions?.env?.LITELLM_BASE_URL,
          requestOptions?.apiKey,
        );
        if (!root) throw refreshRequired("Active credentials do not identify a LiteLLM model host");
        const active = activeCredentialRoot(root, options.allowInsecureHttp);
        const error = operationRootError(model, "Cached image model", active, options.allowInsecureHttp);
        if (error) throw error;
        return await provider.generateImages!(
          { ...model, provider: options.id, baseUrl: proxyV1BaseUrl(active.root, options.allowInsecureHttp) },
          context,
          requestOptions,
        );
      } catch (error) {
        // `Provider.generateImages` never rejects.
        const failed: AssistantImages = {
          api: model.api,
          provider: model.provider,
          model: model.id,
          output: [],
          stopReason: requestOptions?.signal?.aborted ? "aborted" : "error",
          errorMessage: error instanceof Error ? error.message : String(error),
          timestamp: Date.now(),
        };
        return failed;
      }
    },
    classify: async (
      model: ClassifierModel<string>,
      context: ClassifierContext,
      requestOptions?: ClassifierOptions,
    ) => {
      try {
        const root = options.resolveCredentialRoot(
          undefined,
          requestOptions?.env?.LITELLM_BASE_URL,
          requestOptions?.apiKey,
        );
        if (!root) throw refreshRequired("Active credentials do not identify a LiteLLM model host");
        const active = activeCredentialRoot(root, options.allowInsecureHttp);
        const error = operationRootError(model, "Cached classifier model", active, options.allowInsecureHttp);
        if (error) throw error;
        return await provider.classify!(
          { ...model, provider: options.id, baseUrl: proxyV1BaseUrl(active.root, options.allowInsecureHttp) },
          context,
          requestOptions,
        );
      } catch (error) {
        // `Provider.classify` never rejects.
        const failed: ClassifierResult = {
          api: model.api,
          provider: model.provider,
          model: model.id,
          answers: {},
          stopReason: requestOptions?.signal?.aborted ? "aborted" : "error",
          errorMessage: error instanceof Error ? error.message : String(error),
          timestamp: Date.now(),
        };
        return failed;
      }
    },
  };
  if (!refreshModels) return guardedProvider;
  // A route can be published as both a chat model and a classifier (GPT-6 Luna lists `/v1/decisions`
  // next to its chat endpoints), so the type keeps those seeds apart.
  const seedKey = (model: { type?: string; id: string; baseUrl: string }) =>
    `${model.type ?? "chat"}\0${model.id}\0${model.baseUrl}`;
  const seeded = new Map((options.models ?? []).map((model) => [seedKey(model), model]));
  return {
    ...guardedProvider,
    refreshModels: async (context) => {
      // Pi 0.99 persists models of every type; the policy helpers below read chat-only fields, so
      // chat, image and classifier entries are restored separately. Other types are not this provider's.
      // A stored entry can carry Pi's Azure Responses API; its policy is restored for the protocol the proxy serves.
      const storedModels = (context.stored?.models ?? []).filter(isChatModel).map((model) => {
        const api = toLiteLLMApi(model.api);
        return api && api !== model.api ? { ...model, api } : model;
      });
      // Image and classifier entries carry no request policy to restore; a stale one is only kept
      // when startup discovery proved the same route, otherwise the network refresh replaces it.
      const restoreOperationModels = <T extends AnyModel>(is: (model: AnyModel) => model is T): T[] =>
        (context.stored?.models ?? []).filter(is).flatMap((model) => {
          if ((model as { litellmDiscoveryVersion?: number }).litellmDiscoveryVersion === LITELLM_DISCOVERY_VERSION) {
            return [model];
          }
          const fresh = seeded.get(seedKey(model));
          return fresh && is(fresh) ? [fresh] : [];
        });
      const storedOperationModels = [
        ...restoreOperationModels(isLiteLLMImageModel),
        ...restoreOperationModels(isLiteLLMClassifierModel),
      ];
      let legacyCount = 0;
      const models = storedModels.map((model) => {
        if ((model as LiteLLMModel).litellmDiscoveryVersion !== LITELLM_DISCOVERY_VERSION) {
          // Pi applies stored models over the seed, so a stale entry would otherwise mask what
          // startup discovery just proved for the same route.
          const fresh = seeded.get(seedKey(model));
          if (fresh && isChatModel(fresh)) return fresh;
          legacyCount++;
          return restoreCachedModelPolicy(model);
        }
        return enrichCachedModel(model);
      });
      try {
        await refreshModels({
          ...context,
          // The current pi-ai provider has no freshness gate, but force is the documented refresh contract field.
          force: context.force || (context.allowNetwork && legacyCount > 0),
          stored: context.stored && { ...context.stored, models: [...models, ...storedOperationModels] },
        });
      } catch (error) {
        if (context.allowNetwork && legacyCount > 0) {
          reportUnavailable(
            `keeping cached models whose discovery metadata version does not match ` +
              `${LITELLM_DISCOVERY_VERSION} because the required network refresh failed`,
          );
        }
        throw error;
      }
    },
  };
}
