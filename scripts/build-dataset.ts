import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { buildDataset, toJsonl } from "../src/datasets/build.js";
import type { ProblemRecord } from "../src/problems/types.js";

async function findProblemFiles(directory: string): Promise<string[]> {
  const entries = await readdir(directory, { withFileTypes: true });
  const files: string[] = [];
  for (const entry of entries) {
    if (entry.name.startsWith(".") || entry.name === "index.json") continue;
    const fullPath = path.join(directory, entry.name);
    if (entry.isDirectory()) files.push(...await findProblemFiles(fullPath));
    else if (entry.isFile() && entry.name.endsWith(".json")) files.push(fullPath);
  }
  return files;
}

const files = await findProblemFiles("problems");
const problems: ProblemRecord[] = [];
for (const file of files) problems.push(JSON.parse(await readFile(file, "utf8")) as ProblemRecord);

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
