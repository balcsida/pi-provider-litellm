import type { Api, Model } from "@earendil-works/pi-ai";
// A namespace import: omp exports its own catalog functions here instead of Pi's, and a missing named import would
// keep the whole extension from loading there.
import * as piAiCompat from "@earendil-works/pi-ai/compat";
import type { BuiltinProvider } from "@earendil-works/pi-ai/providers/all";

type OmpCatalog = { getBundledProviders?: () => string[]; getBundledModels?: (provider: string) => OmpModel[] };

export type OmpThinking = {
  mode: string;
  efforts: readonly string[];
  effortMap?: Record<string, string>;
  /** The model cannot turn thinking off. */
  requiresEffort?: boolean;
};

type OmpModel = Omit<Model<Api>, "compat" | "thinkingLevelMap"> & {
  thinking?: OmpThinking;
  compat?: { disableStrictTools?: boolean };
};

export const THINKING_EFFORTS = ["minimal", "low", "medium", "high", "xhigh", "max"] as const;

/** An omp catalog entry in Pi's shape, which is what discovery reads levels and Messages support from. */
export function fromOmpModel({ thinking, compat, ...model }: OmpModel): Model<Api> {
  const levels = THINKING_EFFORTS.map((level) => [
    level,
    thinking?.efforts.includes(level) ? (thinking.effortMap?.[level] ?? level) : null,
  ]);
  return {
    ...model,
    ...(thinking
      ? { thinkingLevelMap: { ...(thinking.requiresEffort ? { off: null } : {}), ...Object.fromEntries(levels) } }
      : {}),
    ...(model.api === "anthropic-messages"
      ? {
          compat: {
            forceAdaptiveThinking: thinking?.mode === "anthropic-adaptive",
            supportsStrictTools: compat?.disableStrictTools === false,
          },
        }
      : {}),
  } as Model<Api>;
}

const omp = piAiCompat as unknown as OmpCatalog;
const ompModels = new Map<string, Model<Api>[]>();

function getOmpModels(provider: string): Model<Api>[] {
  let models = ompModels.get(provider);
  if (!models) {
    models = (omp.getBundledModels?.(provider) ?? []).map(fromOmpModel);
    ompModels.set(provider, models);
  }
  return models;
}

const isPi = "getProviders" in piAiCompat;

export function getProviders(): BuiltinProvider[] {
  return isPi ? piAiCompat.getProviders() : ((omp.getBundledProviders?.() ?? []) as BuiltinProvider[]);
}

export function getModels(provider: BuiltinProvider): Model<Api>[] {
  return isPi ? (piAiCompat.getModels(provider) as Model<Api>[]) : getOmpModels(provider);
}
