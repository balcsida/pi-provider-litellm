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
// Call sites per module. A new one fails here until SECURITY.md has been read against it; the URL
// inside an existing call is not checked.
const CALLS: Record<string, { pattern: RegExp; sites: Record<string, number> }> = {
  // A direct call, `(options?.fetch ?? fetch)(...)`, or `globalThis.fetch` as a default.
  "network request": {
    pattern: /\bfetch\)?\(|globalThis\.fetch/g,
    sites: {
      classifiers: 1,
      discover: 1,
      "gcloud-token": 1,
      images: 1,
      index: 9,
      "proxy-version": 1,
      "public-catalog": 1,
      skills: 5,
    },
  },
  "disk write": {
    pattern: /\b(?:writeFile|appendFile|rename|rm|unlink|mkdir|createWriteStream)(?:Sync)?\(/g,
    sites: { "public-catalog": 3 },
  },
  "process start": {
    pattern: /(?<![.\w])(?:execFile|exec|spawn|fork)(?:Sync)?\(/g,
    sites: { index: 1 },
  },
  listener: { pattern: /\bcreateServer\(/g, sites: { index: 1 } },
};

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

  it("pins every Node built-in the source imports", () => {
    const actual: Record<string, string[]> = {};
    for (const [name, source] of sources) {
      for (const specifier of new Set(importSpecifiers(source, `${name}.ts`))) {
        if (specifier.startsWith("node:")) actual[specifier] = [...(actual[specifier] ?? []), name];
      }
    }
    expect(Object.fromEntries(Object.entries(actual).sort())).toEqual(BUILTINS);
  });

  it.for(Object.entries(CALLS))("pins every %s call site", ([, { pattern, sites }]) => {
    const actual: Record<string, number> = {};
    for (const [name, source] of sources) {
      const count = source.match(pattern)?.length ?? 0;
      if (count > 0) actual[name] = count;
    }
    expect(actual).toEqual(sites);
  });

  it("names each of those modules in SECURITY.md", () => {
    const sensitive = new Set([
      ...Object.values(CALLS).flatMap(({ sites }) => Object.keys(sites)),
      ...BUILTINS["node:fs"]!,
      ...BUILTINS["node:fs/promises"]!,
    ]);
    const missing = [...sensitive].filter((name) => !security.includes(`\`src/${name}.ts\``));
    expect(missing).toEqual([]);
  });
});
