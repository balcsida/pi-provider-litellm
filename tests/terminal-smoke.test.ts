import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { type Session, TerminalControl } from "@kitlangton/terminal-control";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const piPath = resolve(repoRoot, "node_modules/.bin/pi");
const extensionPath = resolve(repoRoot, "src/index.ts");
const enabled = process.env.LITELLM_TERMINAL_SMOKE === "1";
const smokeBaseUrl = process.env.LITELLM_BASE_URL ?? "http://127.0.0.1:4000";
const waitTimeoutMs = 90_000;
const testTimeoutMs = 6 * waitTimeoutMs;
let terminal: TerminalControl | undefined;

// Pi 1.9's one-time Radius intro loops until a key is pressed, so the terminal would never settle.
async function skipRadiusIntro(agentDir: string): Promise<void> {
  const path = join(agentDir, "settings.json");
  const settings = await readFile(path, "utf8").then(JSON.parse, () => ({}));
  await writeFile(path, `${JSON.stringify({ ...settings, radiusIntroShown: true }, null, 2)}\n`);
}

async function withPi(run: (session: Session) => Promise<void>): Promise<void> {
  const configuredAgentDir = process.env.PI_CODING_AGENT_DIR?.trim();
  const agentDir = configuredAgentDir || (await mkdtemp(join(tmpdir(), "pi-litellm-terminal-")));
  try {
    await skipRadiusIntro(agentDir);
    // Pinned so login always reaches the "reuse the known URL" branch, whatever the shell exports.
    const env = { ...process.env, PI_CODING_AGENT_DIR: agentDir, LITELLM_BASE_URL: smokeBaseUrl };
    await using session = await terminal?.launch({
      command: [piPath, "-e", extensionPath, "--no-tools", "--no-session"],
      cwd: repoRoot,
      env,
      inheritEnv: true,
      viewport: { cols: 100, rows: 30 },
    });
    if (!session) throw new Error("Terminal control is not initialized");
    await run(session);
  } finally {
    if (!configuredAgentDir) await rm(agentDir, { force: true, recursive: true });
  }
}

async function submit(session: Session, text: string, autocompleteText?: string): Promise<void> {
  await session.keyboard.type(text);
  if (text.startsWith("/")) {
    await session.screen.waitForText(text, { timeoutMs: waitTimeoutMs });
  }
  if (autocompleteText) {
    await session.screen.waitForText(autocompleteText, { timeoutMs: waitTimeoutMs });
    await session.keyboard.press("Escape");
    await session.screen.waitForIdle({ timeoutMs: waitTimeoutMs });
  }
  await session.keyboard.press("Enter");
}

async function selectApiKeyAuthMethod(session: Session): Promise<void> {
  await session.screen.waitForText("Select authentication method for LiteLLM", { timeoutMs: waitTimeoutMs });
  await session.screen.waitForText("Sign in with an API key", { timeoutMs: waitTimeoutMs });
  await session.keyboard.press("ArrowDown");
  await session.keyboard.press("Enter");
}

it("dismisses command autocomplete without inspecting form values", async () => {
  const calls: unknown[] = [];
  const session = {
    keyboard: {
      press: async (key: string) => void calls.push(key),
      type: async () => void calls.push("type"),
    },
    screen: {
      waitForIdle: async (options?: { timeoutMs?: number }) => void calls.push(["waitForIdle", options]),
      waitForText: async (text: string | RegExp, options?: { timeoutMs?: number }) =>
        void calls.push(["waitForText", text, options]),
    },
  } as unknown as Session;

  await submit(session, "/login litellm", "LiteLLM · account/API key");
  await submit(session, "sk-ci-litellm-smoke");

  expect(calls).toEqual([
    "type",
    ["waitForText", "/login litellm", { timeoutMs: 90_000 }],
    ["waitForText", "LiteLLM · account/API key", { timeoutMs: 90_000 }],
    "Escape",
    ["waitForIdle", { timeoutMs: 90_000 }],
    "Enter",
    "type",
    "Enter",
  ]);
});

it("selects Pi's native API-key authentication method", async () => {
  const calls: unknown[] = [];
  const session = {
    keyboard: {
      press: async (key: string) => void calls.push(key),
    },
    screen: {
      waitForText: async (text: string | RegExp, options?: { timeoutMs?: number }) =>
        void calls.push(["waitForText", text, options]),
    },
  } as unknown as Session;

  await selectApiKeyAuthMethod(session);

  expect(calls).toEqual([
    ["waitForText", "Select authentication method for LiteLLM", { timeoutMs: 90_000 }],
    ["waitForText", "Sign in with an API key", { timeoutMs: 90_000 }],
    "ArrowDown",
    "Enter",
  ]);
});

describe.skipIf(!enabled)("interactive Pi terminal smoke", () => {
  beforeAll(async () => {
    terminal = await TerminalControl.make();
  });

  afterAll(async () => {
    await terminal?.close();
  });

  it(
    "logs in and selects LiteLLM models",
    async () => {
      await withPi(async (session) => {
        // Wait for Pi to paint its startup resource block. This replaces the old wait for
        // "Warning: No models available", which activation-time discovery now prevents (#137).
        await session.screen.waitForText("[Extensions]", { timeoutMs: waitTimeoutMs });
        await session.screen.waitForIdle({ timeoutMs: waitTimeoutMs });
        await submit(session, "/login litellm", "LiteLLM · account/API key");
        await selectApiKeyAuthMethod(session);
        // The proxy URL is offered from LITELLM_BASE_URL, so signing in costs one keypress (#147).
        await session.screen.waitForText("LiteLLM proxy URL", { timeoutMs: waitTimeoutMs });
        await session.screen.waitForText(`${smokeBaseUrl} ($LITELLM_BASE_URL)`, { timeoutMs: waitTimeoutMs });
        await session.keyboard.press("Enter");
        await session.screen.waitForText("Enter API key", { timeoutMs: waitTimeoutMs });
        await submit(session, process.env.LITELLM_API_KEY ?? "sk-ci-litellm-smoke");

        await session.screen.waitUntil((snapshot) => !snapshot.text.includes("Enter API key"), {
          timeoutMs: waitTimeoutMs,
        });

        await submit(session, "/model");
        await session.screen.waitForText("Only showing models from configured providers", { timeoutMs: waitTimeoutMs });
        await session.screen.waitForText("vidaimock-openai", { timeoutMs: waitTimeoutMs });
        await session.screen.waitForText("anthropic/vidaimock-claude", { timeoutMs: waitTimeoutMs });
      });
    },
    testTimeoutMs,
  );
});
