import { readdir, readFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";

import { importSpecifiers, initImportSpecifiers } from "./import-specifiers.js";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

// What SECURITY.md "What the extension touches" describes. A change here means that section needs
// the same change: a new module here is a new place a reviewer has to read.
const BUILTINS: Record<string, string[]> = {
  "node:child_process": ["index"],
  "node:crypto": ["budget", "index"],
  "node:fs": ["gcloud-token"],
  "node:fs/promises": ["gcloud-token", "index", "models-store", "omp", "public-catalog"],
  "node:http": ["index"],
  "node:net": ["discover"],
  "node:os": ["gcloud-token"],
  "node:path": ["gcloud-token", "index", "models-store", "omp", "public-catalog"],
  "node:timers/promises": ["index"],
};
const FETCH = [
  "classifiers",
  "discover",
  "gcloud-token",
  "images",
  "index",
  "proxy-version",
  "public-catalog",
  "skills",
];
const WRITES = ["public-catalog"];

describe("SECURITY.md audit map", () => {
  const sources = new Map<string, string>();
  let security = "";

  beforeAll(async () => {
    await initImportSpecifiers();
    const sourceDir = join(repoRoot, "src");
    for (const file of (await readdir(sourceDir)).filter((name) => name.endsWith(".ts")).sort()) {
      sources.set(file.slice(0, -".ts".length), await readFile(join(sourceDir, file), "utf8"));
    }
    security = await readFile(join(repoRoot, "SECURITY.md"), "utf8");
  });

  const modulesMatching = (pattern: RegExp) =>
    [...sources].filter(([, source]) => pattern.test(source)).map(([name]) => name);

  it("pins every Node built-in the source imports", () => {
    const actual: Record<string, string[]> = {};
    for (const [name, source] of sources) {
      for (const specifier of new Set(importSpecifiers(source, `${name}.ts`))) {
        if (specifier.startsWith("node:")) actual[specifier] = [...(actual[specifier] ?? []), name];
      }
    }
    expect(Object.fromEntries(Object.entries(actual).sort())).toEqual(BUILTINS);
  });

  it("pins the modules that make a network request", () => {
    // A direct call, `(options?.fetch ?? fetch)(...)`, or `globalThis.fetch` as a default.
    expect(modulesMatching(/\bfetch\)?\(|globalThis\.fetch/)).toEqual(FETCH);
  });

  it("pins the modules that write to disk", () => {
    expect(modulesMatching(/\b(?:writeFile|appendFile|rename|rm|unlink|mkdir|createWriteStream)(?:Sync)?\(/)).toEqual(
      WRITES,
    );
  });

  it("names each of those modules in SECURITY.md", () => {
    const sensitive = new Set([
      ...FETCH,
      ...WRITES,
      ...BUILTINS["node:child_process"]!,
      ...BUILTINS["node:http"]!,
      ...BUILTINS["node:fs"]!,
      ...BUILTINS["node:fs/promises"]!,
    ]);
    const missing = [...sensitive].filter((name) => !security.includes(`\`src/${name}.ts\``));
    expect(missing).toEqual([]);
  });
});
