import { mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type AssistantMessage, createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const host = vi.hoisted(() => ({ agentDir: "", version: "19.8.16" }));
vi.mock("@earendil-works/pi-coding-agent", async (original) => ({
  ...(await original<typeof import("@earendil-works/pi-coding-agent")>()),
  getAgentDir: () => host.agentDir,
  get VERSION() {
    return host.version;
  },
}));

import { getProviderDefinitions } from "../src/index.js";
import registerOmp, {
  CONFIGURED_KEY,
  createOmpProvider,
  type OmpProviderConfig,
  toAuthInteraction,
  toOmpModel,
} from "../src/omp.js";
import { fromOmpModel } from "../src/pi-catalog.js";
import type { DiscoveredModel } from "../src/types.js";
import { useHermeticEnv } from "./test-helpers.js";

useHermeticEnv();

beforeEach(async () => {
  host.agentDir = await mkdtemp(join(tmpdir(), "pi-litellm-omp-"));
  host.version = "19.8.16";
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const cost = { input: 1, output: 2, cacheRead: 0, cacheWrite: 0 };
const base = { name: "m", reasoning: true, input: ["text"], cost, contextWindow: 1000, maxTokens: 100 };
const discovered = (model: Record<string, unknown>) => ({ id: "m", ...base, ...model }) as unknown as DiscoveredModel;

describe("omp model rows", () => {
  it("lists the levels Pi would offer, with their wire values", () => {
    const row = toOmpModel(
      discovered({ api: "openai-completions", thinkingLevelMap: { minimal: null, xhigh: "xhigh", off: null } }),
      "https://proxy.example",
      false,
    );
    expect(row.baseUrl).toBe("https://proxy.example/v1");
    // `max` is off until a map names it; `off: null` means the model always thinks.
    expect(row.thinking).toEqual({
      mode: "effort",
      efforts: ["low", "medium", "high", "xhigh"],
      effortMap: { low: "low", medium: "medium", high: "high", xhigh: "xhigh" },
      requiresEffort: true,
    });
    expect(toOmpModel(discovered({ api: "openai-responses", reasoning: false }), "https://p.example", false)).toEqual(
      expect.objectContaining({ reasoning: false, thinking: undefined }),
    );
  });

  it("switches off what a hosted Claude rejects on native Messages", () => {
    const compat = { forceAdaptiveThinking: true, supportsMidConvoEffort: false };
    const row = toOmpModel(discovered({ api: "anthropic-messages", compat }), "https://proxy.example", false);
    expect(row.baseUrl).toBe("https://proxy.example");
    expect(row.thinking?.mode).toBe("anthropic-adaptive");
    expect(row.compat).toEqual({
      disableStrictTools: true,
      supportsPerMessageEffort: false,
      supportsThinkingBindingControls: false,
    });
  });

  it("reads omp's catalog in Pi's shape", () => {
    const model = fromOmpModel({
      id: "claude-opus-5",
      ...base,
      api: "anthropic-messages",
      provider: "anthropic",
      baseUrl: "https://api.anthropic.com",
      thinking: {
        mode: "anthropic-adaptive",
        efforts: ["low", "max"],
        effortMap: { max: "xhigh" },
        requiresEffort: true,
      },
      compat: { disableStrictTools: false },
    } as unknown as Parameters<typeof fromOmpModel>[0]);
    expect(model).not.toHaveProperty("thinking");
    expect(model.thinkingLevelMap).toEqual({
      off: null,
      minimal: null,
      low: "low",
      medium: null,
      high: null,
      xhigh: null,
      max: "xhigh",
    });
    expect(model.compat).toEqual({ forceAdaptiveThinking: true, supportsStrictTools: true });
  });
});

describe("omp login", () => {
  it("asks for a choice by number and passes prompts and codes on", async () => {
    const answers = ["2", "", "9", "sk-1"];
    const onPrompt = vi.fn(async (_prompt: { message: string; secret?: boolean }) => answers.shift()!);
    const onAuth = vi.fn();
    const interaction = toAuthInteraction({ onPrompt, onAuth });
    const select = {
      type: "select" as const,
      message: "Pick:",
      options: [
        { id: "a", label: "First" },
        { id: "b", label: "Second" },
      ],
    };
    await expect(interaction.prompt(select)).resolves.toBe("b");
    expect(onPrompt.mock.calls[0]![0].message).toBe("Pick:\n1. First\n2. Second\nEnter a number (blank for 1):");
    await expect(interaction.prompt(select)).resolves.toBe("a");
    await expect(interaction.prompt(select)).rejects.toThrow("Expected a number from 1 to 2");
    await expect(interaction.prompt({ type: "secret", message: "Key:" })).resolves.toBe("sk-1");
    expect(onPrompt.mock.lastCall![0].secret).toBe(true);
    interaction.notify({ type: "device_code", userCode: "WDJB-MJHT", verificationUri: "https://idp.example/activate" });
    expect(onAuth).toHaveBeenCalledWith({
      url: "https://idp.example/activate",
      instructions: "Enter code: WDJB-MJHT",
    });
  });

  it("keeps an API key together with its proxy URL", async () => {
    const { oauth } = await provider({ "team-a": { baseUrl: "https://a.example" } });
    const answers = ["", "sk-team"];
    const credentials = await oauth.login({ onAuth: () => {}, onPrompt: async () => answers.shift()! });
    expect(credentials).toMatchObject({ access: "sk-team", refresh: "", baseUrl: "https://a.example" });
    // A key never expires, so omp's refresh hands it back unchanged.
    await expect(oauth.refreshToken(credentials)).resolves.toEqual(credentials);
  });
});

type Call = { model: Record<string, unknown>; options: Record<string, any> };
let calls: Call[] = [];

/** The provider of the last definition in `providers`, over an adapter that answers with one message. */
async function provider(providers: Record<string, unknown>): Promise<OmpProviderConfig> {
  calls = [];
  const adapter = (model: any, _context: unknown, options: any) => {
    calls.push({ model, options });
    const stream = createAssistantMessageEventStream();
    void (async () => {
      await options.onResponse?.({ status: 200, headers: { "x-litellm-response-cost": "0.5" } }, model);
      const message = {
        role: "assistant",
        content: [],
        stopReason: "stop",
        usage: { input: 30, output: 10, cacheRead: 0, cacheWrite: 0, totalTokens: 40, cost: { ...cost, total: 3 } },
      } as unknown as AssistantMessage;
      stream.push({ type: "done", reason: "stop", message });
    })();
    return stream;
  };
  return createOmpProvider(getProviderDefinitions({ providers }).at(-1)!, async () => ({
    "anthropic-messages": adapter,
    "openai-completions": adapter,
    "openai-responses": adapter,
  }));
}

const row = { id: "gpt", api: "anthropic-messages" as const, provider: "team-a", baseUrl: "https://stale.example" };

describe("omp requests", () => {
  const jwt = `e30.${Buffer.from('{"email":"dev@example.com"}').toString("base64url")}.sig`;

  it("sends a login to its own proxy with the session, customer and configured headers, at the billed cost", async () => {
    const { oauth, stream } = await provider({
      "team-a": { baseUrl: "https://configured.example", customerClaim: "email", headers: { "x-tenant": "a" } },
    });
    const apiKey = oauth.getApiKey({ access: jwt, refresh: "", expires: 1, baseUrl: "https://login.example" });
    const message = await stream(row, {}, { apiKey, sessionId: "s1", headers: { "x-omp": "1" } }).result();

    // Neither the cached row's URL nor the configured one: the token belongs to the proxy it was issued for.
    expect(calls[0]!.model.baseUrl).toBe("https://login.example");
    expect(calls[0]!.options).toMatchObject({
      apiKey: jwt,
      headers: {
        "x-omp": "1",
        "x-tenant": "a",
        "x-litellm-customer-id": "dev@example.com",
        "x-litellm-session-id": "s1",
      },
    });
    expect(message.usage.cost).toMatchObject({ input: 0.375, output: 0.125, total: 0.5 });
  });

  it("resolves a configured key for every request and never hands it to omp", async () => {
    process.env.TEAM_KEY = "sk-first";
    const { apiKey, stream } = await provider({ "team-a": { baseUrl: "https://a.example", apiKey: "$TEAM_KEY" } });
    expect(apiKey).toBe(CONFIGURED_KEY);
    await stream(row, {}, { apiKey }).result();
    process.env.TEAM_KEY = "sk-rotated";
    await stream(row, {}, { apiKey }).result();
    expect(calls.map(({ options }) => options.apiKey)).toEqual(["sk-first", "sk-rotated"]);
  });

  it("ends the stream with an error when there is no credential", async () => {
    const { apiKey, stream } = await provider({ "team-a": { baseUrl: "https://a.example" } });
    expect(apiKey).toBeUndefined();
    const message = await stream(row, {}, {}).result();
    expect(message).toMatchObject({
      stopReason: "error",
      errorMessage: "no credentials for team-a. Run /login team-a or set env vars.",
    });
    expect(calls).toEqual([]);
  });

  it("applies the discovered request policy to a model omp restored from its cache", async () => {
    const entry = {
      model_name: "gpt",
      litellm_params: { model: "openai/gpt-5.5", custom_llm_provider: "openai" },
      model_info: { mode: "chat", supported_openai_params: ["reasoning_effort"], supported_endpoints: [] },
    };
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) =>
        String(input).endsWith("/model/info")
          ? new Response(JSON.stringify({ data: [entry] }), { headers: { "content-type": "application/json" } })
          : new Response("{}", { status: 404 }),
      );
    const { stream } = await provider({ "team-a": { baseUrl: "https://a.example", apiKey: "sk" } });
    await stream({ ...row, api: "openai-completions" }, {}, { apiKey: CONFIGURED_KEY }).result();
    const payload = { model: "gpt", reasoning_effort: "high", tools: [{}] };
    // GPT-5.5 rejects an effort next to tools on Chat Completions.
    expect(await calls[0]!.options.onPayload(payload)).not.toMatchObject({ reasoning_effort: "high" });
    expect(await calls[0]!.options.onPayload({ model: "gpt", reasoning_effort: "high" })).toMatchObject({
      reasoning_effort: "high",
    });
    expect(fetchSpy.mock.calls.filter(([url]) => String(url).endsWith("/model/info"))).toHaveLength(1);
    // A row omp cached as Responses keeps its shape although the route is served over Chat by now.
    await stream({ ...row, api: "openai-responses" }, {}, { apiKey: CONFIGURED_KEY }).result();
    const responses = { model: "gpt", reasoning: { effort: "high" }, tools: [{}] };
    expect(await calls[1]!.options.onPayload(responses)).toEqual(responses);
  });

  it("keeps each proxy's policy apart, and a refreshed token on the policy its proxy has", async () => {
    const entry = (backend: string) => ({
      model_name: "gpt",
      litellm_params: { model: `openai/${backend}`, custom_llm_provider: "openai" },
      model_info: { mode: "chat", supported_openai_params: ["reasoning_effort"], supported_endpoints: [] },
    });
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (!url.endsWith("/model/info")) return new Response("{}", { status: 404 });
      const data = [entry(new URL(url).hostname === "old.example" ? "gpt-4o" : "gpt-5.5")];
      return new Response(JSON.stringify({ data }), { headers: { "content-type": "application/json" } });
    });
    const { oauth, stream } = await provider({ "team-a": { baseUrl: "https://old.example" } });
    const payload = { model: "gpt", reasoning_effort: "high", tools: [{}] };
    const sendAs = async (access: string, baseUrl: string) => {
      const apiKey = oauth.getApiKey({ access, refresh: "", expires: 1, baseUrl });
      await stream({ ...row, api: "openai-completions" }, {}, { apiKey }).result();
      return calls.at(-1)!.options.onPayload(payload);
    };
    expect(await sendAs("token-1", "https://old.example")).toMatchObject({ reasoning_effort: "high" });
    // Only the new proxy's route is a GPT-5.5, which rejects an effort next to tools.
    expect(await sendAs("token-2", "https://new.example")).not.toMatchObject({ reasoning_effort: "high" });
    expect(await sendAs("token-3", "https://new.example")).not.toMatchObject({ reasoning_effort: "high" });
    expect(fetchSpy.mock.calls.filter(([url]) => String(url).endsWith("/model/info"))).toHaveLength(2);
  });

  it("asks for the policy again after a failed discovery, for Responses too", async () => {
    const entry = {
      model_name: "gem",
      litellm_params: { model: "gemini/gemini-3-pro-preview", custom_llm_provider: "gemini" },
      model_info: {
        mode: "responses",
        supported_endpoints: ["/v1/responses"],
        supports_reasoning: true,
        supported_openai_params: ["reasoning_effort"],
      },
    };
    let down = true;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) =>
      !down && String(input).endsWith("/model/info")
        ? new Response(JSON.stringify({ data: [entry] }), { headers: { "content-type": "application/json" } })
        : new Response("{}", { status: down ? 503 : 404 }),
    );
    const { stream } = await provider({ "team-a": { baseUrl: "https://a.example", apiKey: "sk" } });
    await stream({ ...row, id: "gem", api: "openai-responses" }, {}, { apiKey: CONFIGURED_KEY }).result();
    const payload = { model: "gem", reasoning: { effort: "HIGH" } };
    // While the proxy is down the request goes out as it is.
    expect(await calls[0]!.options.onPayload(payload)).toEqual(payload);
    down = false;
    expect(await calls[0]!.options.onPayload(payload)).toEqual({ model: "gem", reasoning: { effort: "high" } });
  });
});

describe("omp entry point", () => {
  it("registers each provider in config.yml's litellm block", async () => {
    // omp runs on Bun, whose YAML parser reads the file; JSON is YAML, so the test can stand in for it.
    vi.stubGlobal("Bun", { YAML: { parse: JSON.parse } });
    const config = { litellm: { providers: { "team-a": { oidc: { issuer: "https://idp.example", clientId: "c" } } } } };
    await writeFile(join(host.agentDir, "config.yml"), JSON.stringify(config));
    const registerProvider = vi.fn();
    await registerOmp({ registerProvider });
    expect(registerProvider.mock.calls.map(([name]) => name)).toEqual(["litellm", "team-a"]);
  });

  it("refuses an omp without provider stream hooks", async () => {
    host.version = "19.8.9";
    await expect(registerOmp({ registerProvider: vi.fn() })).rejects.toThrow("needs omp 19.8.11 or newer");
  });
});
