/**
 * The entry point for omp (oh-my-pi), named by `omp.extensions` in package.json; Pi loads `index.ts`. omp has neither
 * Pi's native providers nor its header hook, so this registers its own provider form with the same settings, logins
 * and discovery. Every request goes through the provider's `stream`, which is where the credential picks the host and
 * the headers, request policy and billed cost are applied.
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type {
  AssistantMessage,
  AssistantMessageEvent,
  AssistantMessageEventStream,
  AuthInteraction,
  Credential,
  OAuthCredentials,
} from "@earendil-works/pi-ai";
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import * as piCodingAgent from "@earendil-works/pi-coding-agent";
import { withResponseCost } from "./cost.js";
import { discoverModels } from "./discover.js";
import { hasGcloudAdcCredentials, isGcloudTokenAuthEnabled } from "./gcloud-token.js";
import { responseCost } from "./images.js";
import {
  getDiscoveryTimeoutMs,
  getProviderDefinitions,
  isOffline,
  isPlainObject,
  isVerboseDiscovery,
  loginApiKey,
  loginOAuth,
  modelsDevDiscoveryOptions,
  type ProviderDefinition,
  prepareLiteLLMRequestPayload,
  refreshLiteLLM,
  requireCredentialRoot,
  resolveCredentialRoot,
  resolveCredentials,
  resolveHeaders,
  withCustomerHeader,
} from "./index.js";
import { type OmpThinking, THINKING_EFFORTS } from "./pi-catalog.js";
import { resolveModelBaseUrl } from "./protocols.js";
import { parseProxyVersion, proxyVersionAtLeast } from "./proxy-version.js";
import type { DiscoveredModel, LiteLLMApi, LiteLLMModel } from "./types.js";

// The parts of omp's extension API used here. omp's packages are not a dependency, and Pi's types do not describe them.
type OmpModel = { id: string; api: LiteLLMApi; provider: string; baseUrl: string };
type OmpStreamOptions = {
  apiKey?: string;
  headers?: Record<string, string>;
  sessionId?: string;
  onPayload?: (payload: unknown, ...rest: unknown[]) => unknown;
  onResponse?: (response: { status: number; headers: Record<string, string> }, ...rest: unknown[]) => unknown;
};
type OmpStream = (model: OmpModel, context: unknown, options: OmpStreamOptions) => AssistantMessageEventStream;
type OmpLoginCallbacks = {
  onAuth(info: { url: string; instructions?: string }): void;
  onPrompt(prompt: { message: string; placeholder?: string; allowEmpty?: boolean; secret?: boolean }): Promise<string>;
  onProgress?(message: string): void;
  signal?: AbortSignal;
};
export type OmpProviderConfig = {
  apiKey?: string;
  oauth: {
    name: string;
    login(callbacks: OmpLoginCallbacks): Promise<OAuthCredentials>;
    refreshToken(credentials: OAuthCredentials, signal?: AbortSignal): Promise<OAuthCredentials>;
    getApiKey(credentials: OAuthCredentials): string;
  };
  fetchDynamicModels(apiKey: string | undefined): Promise<ReturnType<typeof toOmpModel>[]>;
  stream: OmpStream;
};
export type OmpExtensionApi = {
  registerProvider(name: string, config: OmpProviderConfig): void;
  logger?: { warn(message: string): void };
};

/** Stands in for a configured key, which is resolved per request instead so helpers and ADC tokens stay fresh. */
export const CONFIGURED_KEY = "litellm-configured-key";
const OMP_FLOOR = [19, 8, 11] as const;

/** omp moves a `settings.json` into `config.yml` on its first start, so the `litellm` block is read from there. */
async function readOmpSettings(): Promise<Record<string, unknown> | undefined> {
  try {
    const { Bun } = globalThis as unknown as { Bun: { YAML: { parse(text: string): unknown } } };
    const config = Bun.YAML.parse(await readFile(join(piCodingAgent.getAgentDir(), "config.yml"), "utf8"));
    return isPlainObject(config) && isPlainObject(config.litellm) ? config.litellm : undefined;
  } catch {
    return undefined;
  }
}

function toOmpThinking(model: DiscoveredModel): OmpThinking | undefined {
  if (!model.reasoning) return undefined;
  const map = model.thinkingLevelMap ?? {};
  // Pi's rule: a standard level is on unless denied, and `xhigh` and `max` only when named.
  const efforts = THINKING_EFFORTS.filter((level) =>
    level === "xhigh" || level === "max" ? typeof map[level] === "string" : map[level] !== null,
  );
  if (efforts.length === 0) return undefined;
  const adaptive =
    model.api === "anthropic-messages" &&
    (model.compat as { forceAdaptiveThinking?: boolean } | undefined)?.forceAdaptiveThinking === true;
  return {
    mode: adaptive ? "anthropic-adaptive" : model.api === "anthropic-messages" ? "budget" : "effort",
    efforts,
    effortMap: Object.fromEntries(efforts.map((level) => [level, map[level] ?? level])),
    ...(map.off === null ? { requiresEffort: true } : {}),
  };
}

export function toOmpModel(model: DiscoveredModel, root: string, allowInsecureHttp: boolean) {
  const messages = model.api === "anthropic-messages" ? model.compat : undefined;
  return {
    id: model.id,
    name: model.name,
    api: model.api,
    baseUrl: resolveModelBaseUrl(root, model.api, allowInsecureHttp),
    reasoning: model.reasoning,
    thinking: toOmpThinking(model),
    input: model.input,
    cost: model.cost,
    contextWindow: model.contextWindow,
    maxTokens: model.maxTokens,
    promptCache: model.promptCache,
    // The OpenAI fields have the same names in omp. For Messages, what a hosted Claude rejects is switched off.
    compat:
      model.api === "anthropic-messages"
        ? {
            disableStrictTools: messages?.supportsStrictTools !== true,
            ...(messages?.supportsMidConvoEffort === false
              ? { supportsPerMessageEffort: false, supportsThinkingBindingControls: false }
              : {}),
          }
        : model.compat,
  };
}

/** Pi's login interaction over omp's callbacks, which have no selection: a choice is asked for by its number. */
export function toAuthInteraction(callbacks: OmpLoginCallbacks): AuthInteraction {
  return {
    signal: callbacks.signal,
    async prompt(prompt) {
      if (prompt.type !== "select") {
        const { message } = prompt;
        const placeholder = "placeholder" in prompt ? prompt.placeholder : undefined;
        return callbacks.onPrompt({ message, placeholder, allowEmpty: true, secret: prompt.type === "secret" });
      }
      const choices = prompt.options.map(({ label }, index) => `${index + 1}. ${label}`).join("\n");
      const answer = await callbacks.onPrompt({
        message: `${prompt.message}\n${choices}\nEnter a number (blank for 1):`,
        allowEmpty: true,
      });
      const choice = prompt.options[answer.trim() === "" ? 0 : Number(answer) - 1];
      if (!choice) throw new Error(`Expected a number from 1 to ${prompt.options.length}`);
      return choice.id;
    },
    notify(event) {
      if (event.type === "auth_url") callbacks.onAuth({ url: event.url, instructions: event.instructions });
      else if (event.type === "device_code")
        callbacks.onAuth({ url: event.verificationUri, instructions: `Enter code: ${event.userCode}` });
      else if ("message" in event) callbacks.onProgress?.(event.message);
    },
  };
}

/** Whether settings or the environment provide a key, without running a key helper to find out. */
async function hasConfiguredKey(definition: ProviderDefinition): Promise<boolean> {
  const { apiKey, apiKeyConfig } = await resolveCredentials(definition, { executeHelpers: false });
  if (apiKey || apiKeyConfig) return true;
  const useAdc = definition.useGcloudTokenAuth && (!definition.useDefaultEnv || isGcloudTokenAuthEnabled());
  return useAdc && (await hasGcloudAdcCredentials());
}

function failedMessage(model: OmpModel, error: unknown): AssistantMessage {
  return {
    role: "assistant",
    content: [],
    api: model.api,
    provider: model.provider,
    model: model.id,
    usage: {
      input: 0,
      output: 0,
      cacheRead: 0,
      cacheWrite: 0,
      totalTokens: 0,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
    },
    stopReason: "error",
    errorMessage: error instanceof Error ? error.message : String(error),
    timestamp: Date.now(),
  };
}

export async function createOmpProvider(
  definition: ProviderDefinition,
  loadAdapters: () => Promise<Record<LiteLLMApi, OmpStream>>,
  report: (message: string) => void = () => {},
): Promise<OmpProviderConfig> {
  // The proxy each signed-in token belongs to: omp hands a request the token alone.
  const loginRoots = new Map<string, unknown>();
  // What omp's model rows cannot carry, by proxy and route name. Not by token, which a refresh replaces every few minutes.
  const discovered = new Map<string, Promise<Map<string, DiscoveredModel>>>();

  async function authFor(apiKey: string | undefined): Promise<{ apiKey: string; root: string }> {
    if (apiKey && apiKey !== CONFIGURED_KEY) {
      const login = { type: "oauth", baseUrl: loginRoots.get(apiKey) } as unknown as Credential;
      return { apiKey, root: requireCredentialRoot(resolveCredentialRoot(definition, login), definition.name) };
    }
    const configured = await resolveCredentials(definition);
    if (!configured.apiKey) {
      throw new Error(`no credentials for ${definition.name}. Run /login ${definition.name} or set env vars.`);
    }
    return { apiKey: configured.apiKey, root: requireCredentialRoot(configured.baseUrl, definition.name) };
  }

  async function discover(auth: { apiKey: string; root: string }): Promise<DiscoveredModel[]> {
    if (isOffline() || getDiscoveryTimeoutMs() === 0) throw new Error("LiteLLM discovery is disabled");
    const { models } = await discoverModels(auth.root, auth.apiKey, {
      timeoutMs: getDiscoveryTimeoutMs(),
      headers: resolveHeaders(definition),
      allowInsecureHttp: definition.allowInsecureHttp,
      ...modelsDevDiscoveryOptions(),
      silent: !isVerboseDiscovery(),
      report,
    });
    discovered.set(auth.root, Promise.resolve(new Map(models.map((model) => [model.id, model]))));
    return models;
  }

  /** omp serves its own cached rows for hours, so the first OpenAI request after a start may have to discover again. */
  async function discoveredModel(id: string, auth: { apiKey: string; root: string }) {
    let models = discovered.get(auth.root);
    if (!models) {
      models = discover(auth).then(
        (found) => new Map(found.map((model) => [model.id, model])),
        () => {
          // Without the policy this request may still work; the next one asks again.
          discovered.delete(auth.root);
          return new Map();
        },
      );
      discovered.set(auth.root, models);
    }
    return (await models).get(id);
  }

  const stream: OmpStream = (model, context, options) => {
    const output = createAssistantMessageEventStream();
    void (async () => {
      const auth = await authFor(options.apiKey);
      const adapters = await loadAdapters();
      const headers: Record<string, string> = {
        ...withCustomerHeader(definition, auth.apiKey, { ...resolveHeaders(definition), ...options.headers }),
        ...(options.sessionId ? { "x-litellm-session-id": options.sessionId } : {}),
      };
      let cost: number | undefined;
      const events = adapters[model.api](
        // The credential's own proxy, never the URL a cached model row carries.
        { ...model, baseUrl: resolveModelBaseUrl(auth.root, model.api, definition.allowInsecureHttp) },
        context,
        {
          ...options,
          apiKey: auth.apiKey,
          headers,
          onPayload: async (payload, ...rest) => {
            const next = (await options.onPayload?.(payload, ...rest)) ?? payload;
            // The policy covers both OpenAI protocols and leaves native Messages alone.
            if (model.api === "anthropic-messages" || !isPlainObject(next)) return next;
            const known = (await discoveredModel(model.id, auth)) as LiteLLMModel | undefined;
            // This request's own protocol: a route can have changed it since omp cached the row.
            const route = { ...known, id: model.id, api: model.api } as LiteLLMModel;
            return prepareLiteLLMRequestPayload(next, route, known?.litellmPolicy) ?? next;
          },
          onResponse: (response, ...rest) => {
            cost = responseCost(response.headers);
            return options.onResponse?.(response, ...rest);
          },
        },
      );
      for await (const event of events as AsyncIterable<AssistantMessageEvent>) {
        const message = event.type === "done" ? event.message : event.type === "error" ? event.error : undefined;
        if (message && cost !== undefined) message.usage = withResponseCost(message.usage, cost);
        output.push(event);
      }
    })().catch((error) => output.push({ type: "error", reason: "error", error: failedMessage(model, error) }));
    return output;
  };

  return {
    ...((await hasConfiguredKey(definition)) ? { apiKey: CONFIGURED_KEY } : {}),
    oauth: {
      name: definition.displayName,
      async login(callbacks) {
        const interaction = toAuthInteraction(callbacks);
        const useKey =
          !definition.enableOAuth ||
          (await interaction.prompt({
            type: "select",
            message: `Sign in to ${definition.displayName} with:`,
            options: [
              { id: "sso", label: "LiteLLM SSO or your identity provider" },
              { id: "key", label: "API key" },
            ],
          })) === "key";
        if (!useKey) return loginOAuth(interaction, definition);
        // omp stores an API key without a proxy URL, so it is kept as a login that never expires.
        const { key, env } = await loginApiKey(interaction, definition);
        return { access: key!, refresh: "", expires: Number.MAX_SAFE_INTEGER, baseUrl: env?.LITELLM_BASE_URL };
      },
      refreshToken: (credentials, signal) => refreshLiteLLM(credentials, definition, signal),
      getApiKey(credentials) {
        loginRoots.set(credentials.access, credentials.baseUrl);
        return credentials.access;
      },
    },
    async fetchDynamicModels(apiKey) {
      if (!apiKey) return [];
      const auth = await authFor(apiKey);
      return (await discover(auth)).map((model) => toOmpModel(model, auth.root, definition.allowInsecureHttp));
    },
    stream,
  };
}

/** omp's own protocol adapters. */
async function loadOmpAdapters(): Promise<Record<LiteLLMApi, OmpStream>> {
  // @ts-expect-error omp's loader provides this path; Pi, whose types these are, has none like it.
  const adapters = (await import("@earendil-works/pi-ai/providers/register-builtins")) as Record<string, OmpStream>;
  return {
    "anthropic-messages": adapters.streamAnthropic!,
    "openai-completions": adapters.streamOpenAICompletions!,
    "openai-responses": adapters.streamOpenAIResponses!,
  };
}

export default async function (pi: OmpExtensionApi): Promise<void> {
  if (!proxyVersionAtLeast(parseProxyVersion(piCodingAgent.VERSION), OMP_FLOOR)) {
    throw new Error(`pi-provider-litellm needs omp ${OMP_FLOOR.join(".")} or newer; this is ${piCodingAgent.VERSION}.`);
  }
  for (const definition of getProviderDefinitions(await readOmpSettings())) {
    const report = (message: string) => pi.logger?.warn(message.trimEnd());
    pi.registerProvider(definition.name, await createOmpProvider(definition, loadOmpAdapters, report));
  }
}
