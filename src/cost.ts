import type { Usage } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** `usage` with the cost LiteLLM billed, split over the token kinds by their share of the tokens. */
export function withResponseCost<T extends Pick<Usage, "input" | "output" | "cacheRead" | "cacheWrite">>(
  usage: T,
  totalCost: number,
): T & Pick<Usage, "cost"> {
  const totalTokens = usage.input + usage.output + (usage.cacheRead ?? 0) + (usage.cacheWrite ?? 0);
  const fraction = (tokens: number): number => (totalTokens > 0 ? tokens / totalTokens : 0);
  return {
    ...usage,
    cost: {
      input: totalCost * fraction(usage.input),
      output: totalCost * fraction(usage.output),
      cacheRead: totalCost * fraction(usage.cacheRead ?? 0),
      cacheWrite: totalCost * fraction(usage.cacheWrite ?? 0),
      total: totalCost,
    },
  };
}

export function setupLiteLLMCostTracking(pi: ExtensionAPI, providerNames: string[]): void {
  const knownProviders = new Set(providerNames);
  // Keyed by provider: with multiple LiteLLM providers active, overlapping
  // requests interleave, so a single shared slot lets one provider's response
  // (or a headerless one clearing it) clobber another's pending cost.
  const pendingResponseCosts = new Map<string, number>();

  pi.on("after_provider_response", (event, ctx) => {
    // Global Pi hook: responses from other providers must not feed LiteLLM cost state.
    if (!ctx.model?.provider || !knownProviders.has(ctx.model.provider)) return;
    const costHeader = event.headers?.["x-litellm-response-cost"] ?? event.headers?.["X-Litellm-Response-Cost"];
    if (costHeader) {
      const cost = Number.parseFloat(String(costHeader));
      if (!Number.isNaN(cost)) {
        pendingResponseCosts.set(ctx.model.provider, cost);
        return;
      }
    }
    pendingResponseCosts.delete(ctx.model.provider);
  });

  pi.on("message_end", async (event) => {
    if (event.message.role !== "assistant" || !knownProviders.has(event.message.provider)) return;

    const usage = event.message.usage;
    if (!usage) return;

    const totalCost = pendingResponseCosts.get(event.message.provider);
    if (totalCost === undefined) return;
    pendingResponseCosts.delete(event.message.provider);

    return { message: { ...event.message, usage: withResponseCost(usage, totalCost) } };
  });
}
