import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { buildDataset, toJsonl } from "../src/datasets/build.js";
import type { ProblemRecord } from "../src/problems/types.js";

interface ProblemIndex {
  schemaVersion: 1;
  problems: Array<{ problemId: string; revision: number; path: string }>;
}
const index = JSON.parse(await readFile("problems/index.json", "utf8")) as ProblemIndex;
if (index.schemaVersion !== 1 || !Array.isArray(index.problems)) {
  throw new Error("problems/index.json has an unsupported schema");
}
const paths = new Set<string>();
const problems: ProblemRecord[] = [];
for (const entry of index.problems) {
  if (!/^problems\/[a-zA-Z0-9_-]+\/v[1-9][0-9]*\.json$/.test(entry.path)) {
    throw new Error(`invalid indexed problem path: ${entry.path}`);
  }
  if (paths.has(entry.path)) throw new Error(`duplicate indexed problem path: ${entry.path}`);
  paths.add(entry.path);
  const problem = JSON.parse(await readFile(entry.path, "utf8")) as ProblemRecord;
  if (problem.problemId !== entry.problemId || problem.revision !== entry.revision) {
    throw new Error(`index identity mismatch: ${entry.path}`);
  }
  problems.push(problem);
}

const dataset = buildDataset(problems);
const outputDirectory = "dist/dataset";
await mkdir(outputDirectory, { recursive: true });
for (const split of ["train", "dev", "challenge"] as const) {
  await writeFile(path.join(outputDirectory, `${split}.jsonl`), toJsonl(dataset.samples[split]));
}
await writeFile(
  path.join(outputDirectory, "manifest.json"),
  JSON.stringify(dataset.manifest, null, 2) + "\n",
);
process.stdout.write(
  `Built ${dataset.manifest.sampleCount} samples from ${dataset.manifest.eligibleProblemCount} retained problems. `
  + `train=${dataset.manifest.splits.train.sampleCount}, `
  + `dev=${dataset.manifest.splits.dev.sampleCount}, `
  + `challenge=${dataset.manifest.splits.challenge.sampleCount}\n`,
);
