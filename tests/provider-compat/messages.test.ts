import { readFile } from "node:fs/promises";
import {
  type Context,
  getSupportedThinkingLevels,
  InMemoryModelsStore,
  type ThinkingLevel,
} from "@earendil-works/pi-ai";
import { describe, expect, it, vi } from "vitest";
import { parseProxyVersion, proxyVersionAtLeast } from "../../src/proxy-version.js";
import { anthropicSseChunk, anthropicTextResponse, claudeRoute, createCompatibilityHarness, user } from "./helpers.js";

vi.mock("@earendil-works/pi-ai/compat", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@earendil-works/pi-ai/compat")>();
  const getModels = ((provider: Parameters<typeof actual.getModels>[0]) => {
    const models = actual.getModels(provider);
    if (provider !== "anthropic") return models;
    const template = models.find((model) => model.id === "claude-fable-5");
    if (!template) return models;
    return [
      ...models,
      {
        ...template,
        id: "claude-fable-6",
        compat: { forceAdaptiveThinking: true, supportsStrictTools: true },
      },
      {
        ...template,
        id: "claude-fable-6-1",
        compat: {
          forceAdaptiveThinking: true,
          supportsTemperature: false,
          supportsStrictTools: true,
        },
      },
    ];
  }) as typeof actual.getModels;
  return { ...actual, getModels };
});

const anthropicRoute = {
  model_name: "claude-opus-5",
  model_info: {
    mode: "chat",
    litellm_provider: "bedrock_converse",
    base_model: "bedrock/us.anthropic.claude-opus-5",
    supports_reasoning: true,
    supports_vision: true,
  },
  litellm_params: { model: "bedrock/us.anthropic.claude-opus-5" },
};

const budgetThinkingRoute = {
  model_name: "claude-opus-4-5",
  model_info: {
    mode: "chat",
    litellm_provider: "anthropic",
    supports_reasoning: true,
  },
  litellm_params: { model: "anthropic/claude-opus-4-5" },
};

// Decorated backend ids the Anthropic catalog does not list verbatim: a dated release,
// a Bedrock cross-region inference profile, and a Vertex serving suffix. All three are
// Opus 4.7, which requires adaptive thinking and rejects temperature.
const decoratedAdaptiveRoutes = [
  ["dated release", "anthropic", "anthropic/claude-opus-4-7-20260415"],
  ["bedrock inference profile", "bedrock", "bedrock/us.anthropic.claude-opus-4-7-v1:0"],
  ["bedrock converse path", "bedrock_converse", "bedrock/converse/us.anthropic.claude-opus-4-7-v1:0"],
  ["vertex serving suffix", "vertex_ai-anthropic_models", "vertex_ai/claude-opus-4-7@20260101"],
] as const;

// One public alias load-balanced across two Claude generations, as happens mid-migration.
// Opus 4.7 requires adaptive thinking and rejects temperature; Opus 4.5 requires budget
// thinking and accepts it. No single Messages request satisfies both.
const mixedGenerationRoutes = [
  claudeRoute("anthropic", "anthropic/claude-opus-4-7", "a"),
  claudeRoute("anthropic", "anthropic/claude-opus-4-5", "b"),
];

const unknownBackendRoute = claudeRoute("bedrock", "bedrock/us.anthropic.claude-invented-9-9-v1:0");

// Synthetic routes to one Claude generation: directly through Anthropic, and hosted elsewhere. LiteLLM reports
// the cost-map provider of base_model, so the hosted deployment still reads as `anthropic` in model_info.
const directOpusRoute = {
  model_name: "team-claude",
  litellm_params: { model: "anthropic/claude-opus-5-5", custom_llm_provider: "anthropic" },
  model_info: { mode: "chat", litellm_provider: "anthropic", supports_reasoning: true },
};
const hostedOpusRoute = {
  model_name: "team-claude",
  litellm_params: { model: "azure_ai/claude-opus-5-5", custom_llm_provider: "azure_ai" },
  model_info: { mode: "chat", litellm_provider: "anthropic", base_model: "claude-opus-5-5", supports_reasoning: true },
};
// Managed effort sends thinking.block_binding and mid-conversation effort markers under these betas.
const BINDING_BETAS = ["mid-conversation-output-config-2026-07-01", "thinking-binding-controls-2026-08-01"];

const probedBackendModels = {
  "claude-opus-5": "bedrock/us.anthropic.claude-opus-5",
  "claude-fable-5-1": "bedrock/us.anthropic.claude-fable-5-1",
  "claude-sonnet-4-6": "bedrock/us.anthropic.claude-sonnet-4-6",
  "claude-opus-4-6": "bedrock/us.anthropic.claude-opus-4-6-v1",
} as const;

interface AcceptanceOutcome {
  path: "messages";
  model: keyof typeof probedBackendModels;
  level: ThinkingLevel;
  status: number;
  accepted: boolean;
}

const expectedMessagesAcceptance = JSON.parse(
  await readFile(new URL("../fixtures/proxy/expected-messages-acceptance-2026-09-04.json", import.meta.url), "utf8"),
) as AcceptanceOutcome[];

function probedRoute(modelName: string, backend: string) {
  return {
    model_name: modelName,
    model_info: {
      mode: "chat",
      litellm_provider: "bedrock_converse",
      base_model: backend,
      supports_reasoning: true,
      supports_max_reasoning_effort: true,
      supports_vision: true,
    },
    litellm_params: { model: backend },
  };
}

describe("Anthropic Messages wire compatibility", () => {
  it("streams Anthropic SSE text from the exact Messages endpoint", async () => {
    const { models, model, requestHeaders, requestUrls, requests, respond } = await createCompatibilityHarness(
      anthropicRoute,
      { customHeaders: { "x-tenant": "team-a" }, sessionFile: "/tmp/pi-compat-session-wire.jsonl" },
    );
    respond(...anthropicTextResponse("Hello from Messages"));

    const message = await models.streamSimple(model, { messages: [user("Hello")] }).result();

    expect(model.api).toBe("anthropic-messages");
    expect(requestUrls).toEqual(["https://proxy.example.com/v1/messages?beta=true"]);
    expect(requestUrls[0]).not.toContain("/v1/v1/messages");
    expect(message.content).toEqual([{ type: "text", text: "Hello from Messages" }]);
    expect(message.usage).toMatchObject({ input: 2, output: 1 });
    expect(requests[0]).toMatchObject({
      model: "claude-opus-5",
      messages: [{ role: "user", content: expect.anything() }],
      stream: true,
      max_tokens: expect.any(Number),
    });
    expect(requests[0]?.max_tokens).toBeGreaterThan(0);
    expect(requests[0]).not.toHaveProperty("max_completion_tokens");
    expect(requests[0]).not.toHaveProperty("litellm_session_id");
    expect(requestHeaders[0]?.get("x-api-key")).toBe("sk-test");
    expect(requestHeaders[0]?.get("authorization")).toBeNull();
    expect(requestHeaders[0]?.get("anthropic-version")).toBe("2023-06-01");
    expect(requestHeaders[0]?.get("anthropic-beta")).toBeNull();
    expect(requestHeaders[0]?.get("x-tenant")).toBe("team-a");
  });

  it("preserves explicitly allowed non-loopback HTTP through discovery and Messages dispatch", async () => {
    const { models, model, requestUrls, respond } = await createCompatibilityHarness(anthropicRoute, {
      baseUrl: "http://host.docker.internal",
      allowInsecureHttp: true,
    });
    respond(...anthropicTextResponse("insecure but explicit"));

    await models.streamSimple(model, { messages: [user("Hello")] }).result();

    expect(model).toMatchObject({
      api: "anthropic-messages",
      baseUrl: "http://host.docker.internal",
    });
    expect(requestUrls).toEqual(["http://host.docker.internal/v1/messages?beta=true"]);
  });

  it("rejects non-loopback HTTP when the provider does not opt in", async () => {
    await expect(
      createCompatibilityHarness(anthropicRoute, { baseUrl: "http://host.docker.internal" }),
    ).rejects.toThrow(/HTTPS/);
  });

  it("serializes images, tools, and cache controls with Anthropic-native fields", async () => {
    const { models, model, requests, respond } = await createCompatibilityHarness(anthropicRoute, {
      sessionFile: "/tmp/pi-compat-session-serialize.jsonl",
    });
    expect(getSupportedThinkingLevels(model)).toContain("high");
    respond(...anthropicTextResponse("ready"));

    await models
      .streamSimple(
        model,
        {
          systemPrompt: "Keep answers short.",
          messages: [
            {
              role: "user",
              content: [
                { type: "text", text: "Inspect this" },
                { type: "image", data: "aGVsbG8=", mimeType: "image/png" },
              ],
              timestamp: 1,
            },
          ],
          tools: [
            {
              name: "lookup",
              description: "Look up a value",
              parameters: {
                type: "object",
                properties: { key: { type: "string" } },
                required: ["key"],
              },
            },
          ],
        },
        { reasoning: "high" },
      )
      .result();

    expect(requests[0]).toMatchObject({
      system: [expect.objectContaining({ type: "text", cache_control: { type: "ephemeral" } })],
      thinking: { type: "adaptive" },
      output_config: { effort: "high" },
      tools: [
        expect.objectContaining({
          name: "lookup",
          input_schema: expect.objectContaining({ type: "object" }),
          cache_control: { type: "ephemeral" },
        }),
      ],
    });
    expect(requests[0]?.messages?.[0]?.content).toContainEqual(
      expect.objectContaining({ type: "image", source: expect.objectContaining({ media_type: "image/png" }) }),
    );
    expect(requests[0]).not.toHaveProperty("reasoning_effort");
    expect(requests[0]).not.toHaveProperty("include");
    expect(requests[0]).not.toHaveProperty("litellm_session_id");
  });

  describe("2026-09-04 Messages acceptance oracle", () => {
    const outcomesByModel = new Map<AcceptanceOutcome["model"], AcceptanceOutcome[]>();
    for (const outcome of expectedMessagesAcceptance) {
      const modelOutcomes = outcomesByModel.get(outcome.model) ?? [];
      modelOutcomes.push(outcome);
      outcomesByModel.set(outcome.model, modelOutcomes);
    }

    it.each(Object.entries(probedBackendModels))(
      "selects and serializes every accepted %s effort",
      async (modelName, backend) => {
        const outcomes = outcomesByModel.get(modelName as AcceptanceOutcome["model"]) ?? [];
        const { models, model, requests, respond } = await createCompatibilityHarness(probedRoute(modelName, backend));

        expect(model.api).toBe("anthropic-messages");
        expect(outcomes).toHaveLength(4);
        for (const outcome of outcomes) {
          expect(outcome).toMatchObject({ path: "messages", accepted: true, status: 200 });
          expect(getSupportedThinkingLevels(model)).toContain(outcome.level);
          respond(...anthropicTextResponse(outcome.level));
          await models.streamSimple(model, { messages: [user("Think")] }, { reasoning: outcome.level }).result();
          expect(requests.at(-1)).toMatchObject({ output_config: { effort: outcome.level } });
        }
      },
    );
  });

  it("keeps Fable Messages and thinking on a Bedrock route while omitting strict tools", async () => {
    const baseRoute = probedRoute("claude-fable-5-1", "bedrock/us.anthropic.claude-fable-5-1");
    const route = {
      ...baseRoute,
      model_info: {
        ...baseRoute.model_info,
        supports_native_structured_output: false,
        supports_response_schema: true,
      },
    };
    const { models, model, requests, respond } = await createCompatibilityHarness(route);
    respond(...anthropicTextResponse("ready"));

    await models
      .streamSimple(
        model,
        {
          messages: [user("Use a tool if needed")],
          tools: [
            {
              name: "lookup",
              description: "Look up a value",
              parameters: {
                type: "object",
                properties: { key: { type: "string" } },
                required: ["key"],
                additionalProperties: false,
              },
              constrainedSampling: { type: "json_schema", strict: "prefer" },
            },
          ],
        },
        { reasoning: "high" },
      )
      .result();

    expect(model).toMatchObject({ api: "anthropic-messages", compat: { forceAdaptiveThinking: true } });
    expect(model.compat).not.toHaveProperty("supportsStrictTools");
    expect(requests[0]).toMatchObject({
      thinking: { type: "adaptive" },
      output_config: { effort: "high" },
      tools: [
        {
          name: "lookup",
          input_schema: {
            type: "object",
            properties: { key: { type: "string" } },
            required: ["key"],
          },
          eager_input_streaming: true,
          cache_control: { type: "ephemeral" },
        },
      ],
    });
    const serializedTools = requests[0]?.tools as Array<Record<string, unknown>>;
    expect(serializedTools[0]).not.toHaveProperty("strict");
    // Without strict, pi-ai's ordinary tool serialization forwards type/properties/required and,
    // since pi-ai 1.6.0, the root additionalProperties.
    const piAiManifest = new URL("../../node_modules/@earendil-works/pi-ai/package.json", import.meta.url);
    const { version } = JSON.parse(await readFile(piAiManifest, "utf8")) as { version: string };
    const forwardsRoot = proxyVersionAtLeast(parseProxyVersion(version), [1, 6, 0]);
    expect(serializedTools[0]?.input_schema).toEqual({
      type: "object",
      ...(forwardsRoot && { additionalProperties: false }),
      properties: { key: { type: "string" } },
      required: ["key"],
    });
  });

  it("serializes strict tools for an affirmatively supported direct Anthropic route", async () => {
    const route = {
      ...probedRoute("claude-fable-5-1", "anthropic/claude-fable-5-1"),
      model_info: {
        ...probedRoute("claude-fable-5-1", "anthropic/claude-fable-5-1").model_info,
        litellm_provider: "anthropic",
        supports_native_structured_output: false,
        supports_response_schema: false,
      },
    };
    const { models, model, requests, respond } = await createCompatibilityHarness(route);
    respond(...anthropicTextResponse("ready"));

    await models
      .streamSimple(model, {
        messages: [user("Use a tool if needed")],
        tools: [
          {
            name: "lookup",
            description: "Look up a value",
            parameters: {
              type: "object",
              properties: { key: { type: "string" } },
              required: ["key"],
              additionalProperties: false,
            },
            constrainedSampling: { type: "json_schema", strict: "prefer" },
          },
        ],
      })
      .result();

    expect(model.compat).toMatchObject({ supportsStrictTools: true });
    expect(requests[0]?.tools).toEqual([
      expect.objectContaining({
        name: "lookup",
        strict: true,
        input_schema: expect.objectContaining({ type: "object" }),
      }),
    ]);
  });

  it("rejects required strict tools before HTTP on a route without strict-tool evidence", async () => {
    const { models, model, requests } = await createCompatibilityHarness(
      probedRoute("claude-fable-5-1", "bedrock/us.anthropic.claude-fable-5-1"),
    );

    const message = await models
      .streamSimple(model, {
        messages: [user("Use the tool")],
        tools: [
          {
            name: "lookup",
            description: "Look up a value",
            parameters: { type: "object", properties: { key: { type: "string" } }, required: ["key"] },
            constrainedSampling: { type: "json_schema", strict: "require" },
          },
        ],
      })
      .result();

    expect(requests).toHaveLength(0);
    expect(message).toMatchObject({
      stopReason: "error",
      errorMessage: expect.stringContaining("strict tools are unsupported"),
    });
  });

  it("ignores router OpenAI effort additions on native Messages", async () => {
    const route = {
      ...anthropicRoute,
      model_info: {
        ...anthropicRoute.model_info,
        supports_minimal_reasoning_effort: true,
        supports_xhigh_reasoning_effort: false,
      },
    };
    const { models, model, requests, respond } = await createCompatibilityHarness(route);
    respond(...anthropicTextResponse("ready"));

    expect(model.thinkingLevelMap).not.toHaveProperty("minimal");
    expect(getSupportedThinkingLevels(model)).not.toContain("xhigh");
    expect(getSupportedThinkingLevels(model)).toContain("max");

    await models.streamSimple(model, { messages: [user("Think carefully")] }, { reasoning: "max" }).result();

    expect(model.thinkingLevelMap).toEqual({ xhigh: null, max: "max" });
    expect(requests[0]).toMatchObject({ thinking: { type: "adaptive" }, output_config: { effort: "max" } });
  });

  it("preserves budget-based thinking for older native Claude models", async () => {
    const { models, model, requests, respond } = await createCompatibilityHarness(budgetThinkingRoute);
    respond(...anthropicTextResponse("ready"));

    await models.streamSimple(model, { messages: [user("Think carefully")] }, { reasoning: "high" }).result();

    expect(model).toMatchObject({ api: "anthropic-messages" });
    expect(model.compat).toEqual({ supportsStrictTools: true });
    expect(requests[0]).toMatchObject({ thinking: { type: "enabled", budget_tokens: expect.any(Number) } });
    expect(requests[0]).not.toHaveProperty("output_config");
  });

  it.each(decoratedAdaptiveRoutes)(
    "sends adaptive thinking for a %s backend the catalog does not list verbatim",
    async (_label, adapter, backend) => {
      const { models, model, requests, respond } = await createCompatibilityHarness(claudeRoute(adapter, backend));
      respond(...anthropicTextResponse("ready"));

      await models.streamSimple(model, { messages: [user("Think")] }, { reasoning: "high" }).result();

      expect(model.api).toBe("anthropic-messages");
      expect(model.compat).toEqual({
        forceAdaptiveThinking: true,
        supportsTemperature: false,
        ...(adapter === "anthropic" ? { supportsStrictTools: true } : { supportsMidConvoEffort: false }),
      });
      expect(requests[0]).toMatchObject({ thinking: { type: "adaptive" }, output_config: { effort: "high" } });
      expect(requests[0]?.thinking).not.toHaveProperty("budget_tokens");
    },
  );

  it("reduces a mixed-generation Claude alias to Chat instead of a wrong Messages shape", async () => {
    const { models, model, requestUrls, requests, respondRaw } =
      await createCompatibilityHarness(mixedGenerationRoutes);
    respondRaw(
      'data: {"choices":[{"delta":{"content":"chat"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n' +
        "data: [DONE]\n\n",
    );

    await models.streamSimple(model, { messages: [user("Hello")] }, { reasoning: "high", temperature: 0.7 }).result();

    expect(model.api).toBe("openai-completions");
    // Prompt caching still reaches Claude through LiteLLM's translation on this path.
    expect(model.compat).toMatchObject({ cacheControlFormat: "anthropic" });
    expect(requestUrls).toEqual(["https://proxy.example.com/v1/chat/completions"]);
    expect(requests[0]).not.toHaveProperty("thinking");
    expect(requests[0]).not.toHaveProperty("output_config");
  });

  it("keeps a same-generation Claude alias on native Messages", async () => {
    const { model } = await createCompatibilityHarness([
      claudeRoute("anthropic", "anthropic/claude-opus-4-7", "a"),
      claudeRoute("anthropic", "anthropic/claude-opus-4-8", "b"),
    ]);

    expect(model.api).toBe("anthropic-messages");
    expect(model.compat).toEqual({
      forceAdaptiveThinking: true,
      supportsTemperature: false,
      supportsStrictTools: true,
    });
  });

  it("does not infer strict tools from generic JSON-output flags on an unproven hosted route", async () => {
    const baseRoute = claudeRoute("bedrock", "bedrock/us.anthropic.claude-opus-4-7-v1:0");
    const route = {
      ...baseRoute,
      model_info: {
        ...baseRoute.model_info,
        supports_native_structured_output: true,
        supports_response_schema: true,
      },
    };

    const { model } = await createCompatibilityHarness(route);

    expect(model.api).toBe("anthropic-messages");
    expect(model.compat).not.toHaveProperty("supportsStrictTools");
  });

  // `/model/info` fills litellm_provider from a cost-map lookup of base_model, so a hosted
  // deployment can report "anthropic" while LiteLLM routes it elsewhere.
  it.each([
    [
      "Bedrock model with unprefixed base_model",
      "bedrock/us.anthropic.claude-fable-5-1",
      undefined,
      "claude-fable-5-1",
    ],
    ["Bedrock model", "bedrock/us.anthropic.claude-fable-5-1", undefined, undefined],
    ["Vertex model", "vertex_ai/claude-fable-5-1", undefined, undefined],
    ["Bedrock custom_llm_provider", "claude-fable-5-1", "bedrock", undefined],
    ["unprefixed Bedrock id", "us.anthropic.claude-fable-5-1", undefined, "claude-fable-5-1"],
    ["unprefixed id without a routing signal", "claude-fable-5-1", undefined, undefined],
  ])("withholds strict tools from a %s reported as anthropic", async (_label, backend, customProvider, baseModel) => {
    const { model } = await createCompatibilityHarness({
      model_name: "claude-fable-5-1",
      model_info: {
        mode: "chat",
        litellm_provider: "anthropic",
        supports_reasoning: true,
        ...(baseModel ? { base_model: baseModel } : {}),
      },
      litellm_params: { model: backend, ...(customProvider ? { custom_llm_provider: customProvider } : {}) },
    });

    expect(model.api).toBe("anthropic-messages");
    expect(model.compat).not.toHaveProperty("supportsStrictTools");
  });

  it.each([
    ["anthropic/ prefix with unprefixed base_model", "anthropic/claude-fable-5-1", undefined],
    ["anthropic custom_llm_provider", "claude-fable-5-1", "anthropic"],
  ])("grants strict tools when routing names Anthropic: %s", async (_label, backend, customProvider) => {
    const { model } = await createCompatibilityHarness({
      model_name: "claude-fable-5-1",
      model_info: {
        mode: "chat",
        litellm_provider: "anthropic",
        supports_reasoning: true,
        base_model: "claude-fable-5-1",
      },
      litellm_params: { model: backend, ...(customProvider ? { custom_llm_provider: customProvider } : {}) },
    });

    expect(model.api).toBe("anthropic-messages");
    expect(model.compat).toMatchObject({ supportsStrictTools: true });
  });

  it("omits temperature for a decorated Opus backend that rejects it", async () => {
    const [, adapter, backend] = decoratedAdaptiveRoutes[1];
    const { models, model, requests, respond } = await createCompatibilityHarness(claudeRoute(adapter, backend));
    respond(...anthropicTextResponse("ready"));

    await models.streamSimple(model, { messages: [user("Hello")] }, { temperature: 0.7 }).result();

    expect(requests[0]).not.toHaveProperty("temperature");
  });

  it("keeps temperature for a native Claude backend that accepts it", async () => {
    const { models, model, requests, respond } = await createCompatibilityHarness(budgetThinkingRoute);
    respond(...anthropicTextResponse("ready"));

    await models.streamSimple(model, { messages: [user("Hello")] }, { temperature: 0.7 }).result();

    expect(requests[0]).toMatchObject({ temperature: 0.7 });
  });

  it("prefers an exact Messages policy over its generation fallback", async () => {
    const { model } = await createCompatibilityHarness(
      probedRoute("claude-fable-6-1", "bedrock/us.anthropic.claude-fable-6-1"),
    );

    expect(model.api).toBe("anthropic-messages");
    expect(model.compat).toEqual({
      forceAdaptiveThinking: true,
      supportsTemperature: false,
      supportsMidConvoEffort: false,
    });
  });

  it.each([
    ["claude-fable-7", "bedrock/us.anthropic.claude-fable-7"],
    ["claude-fable-7-1", "bedrock/us.anthropic.claude-fable-7-1"],
  ])("keeps unknown Claude generation %s on Chat rather than borrowing another generation", async (name, backend) => {
    const { model } = await createCompatibilityHarness(probedRoute(name, backend));

    expect(model.api).toBe("openai-completions");
  });

  it("routes an unrecognized Claude backend through Chat rather than guessing", async () => {
    const { models, model, requestUrls, respondRaw } = await createCompatibilityHarness(unknownBackendRoute);
    respondRaw(
      'data: {"choices":[{"delta":{"content":"chat"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n' +
        "data: [DONE]\n\n",
    );

    await models.streamSimple(model, { messages: [user("Think")] }, { reasoning: "high" }).result();

    expect(model.api).toBe("openai-completions");
    expect(requestUrls).toEqual(["https://proxy.example.com/v1/chat/completions"]);
  });

  it("rehydrates Fable's non-strict tool request from the offline model store", async () => {
    const modelsStore = new InMemoryModelsStore();
    const route = probedRoute("claude-fable-5-1", "bedrock/us.anthropic.claude-fable-5-1");
    const context = {
      messages: [user("Hello")],
      tools: [
        {
          name: "lookup",
          description: "Look up a value",
          parameters: { type: "object" as const, properties: { key: { type: "string" as const } } },
          constrainedSampling: { type: "json_schema" as const, strict: "prefer" as const },
        },
      ],
    };
    const online = await createCompatibilityHarness(route, { modelsStore });
    online.respond(...anthropicTextResponse("online"));
    await online.models.streamSimple(online.model, context, { reasoning: "high" }).result();

    vi.restoreAllMocks();
    vi.resetModules();
    const offline = await createCompatibilityHarness(route, { modelsStore, allowNetwork: false });
    offline.respond(...anthropicTextResponse("offline"));
    await offline.models.streamSimple(offline.model, context, { reasoning: "high" }).result();

    expect(offline.model.api).toBe("anthropic-messages");
    expect(offline.model).toEqual(online.model);
    expect(offline.requestUrls).toEqual(["https://proxy.example.com/v1/messages?beta=true"]);
    expect(offline.requests[0]).toEqual(online.requests[0]);
    expect(offline.requests[0]).toMatchObject({
      thinking: { type: "adaptive" },
      output_config: { effort: "high" },
      tools: [
        expect.objectContaining({
          name: "lookup",
          input_schema: expect.objectContaining({
            type: "object",
            properties: { key: { type: "string" } },
          }),
        }),
      ],
    });
    expect(offline.requests[0]?.tools).toEqual([expect.not.objectContaining({ strict: true })]);
  });

  it("sends adaptive thinking without binding controls to a Claude route hosted outside Anthropic", async () => {
    const { models, model, requests, requestHeaders, respond } = await createCompatibilityHarness(hostedOpusRoute);
    respond(...anthropicTextResponse("hosted"));

    const message = await models.streamSimple(model, { messages: [user("Think")] }, { reasoning: "high" }).result();

    expect(model).toMatchObject({ api: "anthropic-messages", compat: { supportsMidConvoEffort: false } });
    expect(message).toMatchObject({ api: "anthropic-messages", stopReason: "stop" });
    expect(requests[0]).toMatchObject({ thinking: { type: "adaptive" }, output_config: { effort: "high" } });
    expect(requests[0]?.thinking).not.toHaveProperty("block_binding");
    expect(JSON.stringify(requests[0]?.messages)).not.toContain("output_config");
    for (const beta of BINDING_BETAS) expect(requestHeaders[0]?.get("anthropic-beta") ?? "").not.toContain(beta);
  });

  it("keeps the hosted route's effort policy through the offline model store", async () => {
    const modelsStore = new InMemoryModelsStore();
    const online = await createCompatibilityHarness(hostedOpusRoute, { modelsStore });
    online.respond(...anthropicTextResponse("online"));
    await online.models.streamSimple(online.model, { messages: [user("Think")] }, { reasoning: "high" }).result();

    vi.restoreAllMocks();
    vi.resetModules();
    const offline = await createCompatibilityHarness(hostedOpusRoute, { modelsStore, allowNetwork: false });
    offline.respond(...anthropicTextResponse("offline"));
    await offline.models.streamSimple(offline.model, { messages: [user("Think")] }, { reasoning: "high" }).result();

    expect(offline.model.compat).toMatchObject({ supportsMidConvoEffort: false });
    expect(offline.model).toEqual(online.model);
    expect(offline.requests[0]).toEqual(online.requests[0]);
  });

  it("leaves a route only through Anthropic unchanged and its binding betas consistent with the body", async () => {
    const { models, model, requests, requestHeaders, respond } = await createCompatibilityHarness(directOpusRoute);
    respond(...anthropicTextResponse("default"));
    respond(...anthropicTextResponse("managed"));

    await models.streamSimple(model, { messages: [user("Think")] }, { reasoning: "high" }).result();
    // A models.json override can still opt the route into managed effort.
    const managed = { ...model, compat: { ...model.compat, supportsMidConvoEffort: true } } as typeof model;
    await models.streamSimple(managed, { messages: [user("Think")] }, { reasoning: "high" }).result();

    expect(model.compat).not.toHaveProperty("supportsMidConvoEffort");
    expect(requests[0]?.thinking).toMatchObject({ type: "adaptive" });
    expect(requests[0]?.thinking).not.toHaveProperty("block_binding");
    expect(requestHeaders[0]?.get("anthropic-beta")).toBeNull();
    expect(requests[1]?.thinking).toMatchObject({
      type: "adaptive",
      block_binding: { prefix_mismatch_behavior: "drop_block" },
    });
    for (const beta of BINDING_BETAS) expect(requestHeaders[1]?.get("anthropic-beta")).toContain(beta);
  });

  it("reports a non-overflow Anthropic error envelope", async () => {
    const { models, model } = await createCompatibilityHarness(anthropicRoute);
    // Replace only the completion response after discovery with a realistic LiteLLM native envelope.
    vi.mocked(globalThis.fetch).mockImplementationOnce(async () =>
      Response.json(
        { type: "error", error: { type: "overloaded_error", message: "upstream overloaded" } },
        { status: 529 },
      ),
    );
    const message = await models.streamSimple(model, { messages: [user("Hello")] }).result();
    expect(message.stopReason).toBe("error");
    expect(message.errorMessage).toContain("upstream overloaded");
  });

  it("returns an error for malformed Anthropic SSE", async () => {
    const { models, model, respondRaw } = await createCompatibilityHarness(anthropicRoute);
    respondRaw('event: message_start\ndata: {"type":"message_start"\n\n');
    const message = await models.streamSimple(model, { messages: [user("Hello")] }).result();
    expect(message.stopReason).toBe("error");
    expect(message.errorMessage).toBeTruthy();
  });

  it("replays native thinking, tool use, and tool results on the next turn", async () => {
    const { models, model, requests, respond } = await createCompatibilityHarness(anthropicRoute);
    const context: Context = {
      messages: [user("Look up the answer")],
      tools: [
        {
          name: "lookup",
          description: "Look up a value",
          parameters: { type: "object", properties: { key: { type: "string" } } },
        },
      ],
    };
    respond(
      anthropicSseChunk({
        type: "message_start",
        message: {
          id: "msg_tool",
          type: "message",
          role: "assistant",
          content: [],
          model: "claude-opus-5",
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: 5, output_tokens: 0 },
        },
      }),
      anthropicSseChunk({
        type: "content_block_start",
        index: 0,
        content_block: { type: "thinking", thinking: "", signature: "" },
      }),
      anthropicSseChunk({
        type: "content_block_delta",
        index: 0,
        delta: { type: "thinking_delta", thinking: "I should use the tool." },
      }),
      anthropicSseChunk({
        type: "content_block_delta",
        index: 0,
        delta: { type: "signature_delta", signature: "signed-thinking" },
      }),
      anthropicSseChunk({ type: "content_block_stop", index: 0 }),
      anthropicSseChunk({
        type: "content_block_start",
        index: 1,
        content_block: { type: "tool_use", id: "tool_1", name: "lookup", input: {} },
      }),
      anthropicSseChunk({
        type: "content_block_delta",
        index: 1,
        delta: { type: "input_json_delta", partial_json: '{"key":"answer"}' },
      }),
      anthropicSseChunk({ type: "content_block_stop", index: 1 }),
      anthropicSseChunk({
        type: "message_delta",
        delta: { stop_reason: "tool_use", stop_sequence: null },
        usage: { output_tokens: 8, output_tokens_details: { thinking_tokens: 3 } },
      }),
      anthropicSseChunk({ type: "message_stop" }),
    );

    const first = await models.streamSimple(model, context, { reasoning: "high" }).result();
    expect(first.content).toEqual([
      { type: "thinking", thinking: "I should use the tool.", thinkingSignature: "signed-thinking" },
      { type: "toolCall", id: "tool_1", name: "lookup", arguments: { key: "answer" } },
    ]);
    expect(first.stopReason).toBe("toolUse");

    context.messages.push(first, {
      role: "toolResult",
      toolCallId: "tool_1",
      toolName: "lookup",
      content: [{ type: "text", text: "42" }],
      isError: false,
      timestamp: 3,
    });
    respond(...anthropicTextResponse("The answer is 42."));

    const second = await models.streamSimple(model, context, { reasoning: "high" }).result();

    expect(second.content).toEqual([{ type: "text", text: "The answer is 42." }]);
    expect(requests[1]?.messages).toEqual([
      expect.objectContaining({ role: "user" }),
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "I should use the tool.", signature: "signed-thinking" },
          { type: "tool_use", id: "tool_1", name: "lookup", input: { key: "answer" } },
        ],
      },
      {
        role: "user",
        content: [
          expect.objectContaining({
            type: "tool_result",
            tool_use_id: "tool_1",
            content: "42",
            is_error: false,
          }),
        ],
      },
    ]);
    expect(requests[1]).not.toHaveProperty("reasoning_effort");
  });
});
