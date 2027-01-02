import { mkdir, readFile, writeFile } from "node:fs/promises";
import type { TrainingSample } from "../src/datasets/types.js";
import {
  createConceptExamples, evaluateConceptClassifier, type ConceptClassifierModel,
} from "../src/training/concept-classifier.js";

async function load(path: string): Promise<TrainingSample[]> {
  return (await readFile(path, "utf8")).split("\n").filter(Boolean)
    .map((line) => JSON.parse(line) as TrainingSample);
}
const model = JSON.parse(await readFile("models/plm-concepts/current/model.json", "utf8")) as ConceptClassifierModel;
const output = "models/plm-concepts/current";
const dev = evaluateConceptClassifier(model, createConceptExamples(await load("dist/dataset/dev.jsonl")));
const challenge = evaluateConceptClassifier(model, createConceptExamples(await load("dist/dataset/challenge.jsonl")));
await mkdir(output, { recursive: true });
await writeFile(`${output}/predictions-dev.jsonl`, dev.predictions.map((row) => JSON.stringify({ split: "dev", ...row })).join("\n") + "\n");
await writeFile(`${output}/predictions-challenge.jsonl`, challenge.predictions.map((row) => JSON.stringify({ split: "challenge", ...row })).join("\n") + "\n");
await writeFile(`${output}/metrics.json`, JSON.stringify({
  schemaVersion: 1,
  modelVersion: model.modelVersion,
  evaluatedAt: new Date().toISOString(),
  dev: { problemCount: dev.predictions.length, perTag: dev.perTag },
  challenge: { problemCount: challenge.predictions.length, perTag: challenge.perTag },
  qualification: "metrics are internal diagnostics only; ChatGPT must review actual per-problem outputs before good/bad assessment",
}, null, 2) + "\n");
const manifestPath = `${output}/manifest.json`;
const manifest = JSON.parse(await readFile(manifestPath, "utf8")) as Record<string, unknown>;
manifest.evaluatedAt = new Date().toISOString();
manifest.devProblemCount = dev.predictions.length;
manifest.challengeProblemCount = challenge.predictions.length;
await writeFile(manifestPath, JSON.stringify(manifest, null, 2) + "\n");
process.stdout.write(`Evaluated PLM concept model ${model.modelVersion}: dev=${dev.predictions.length}, challenge=${challenge.predictions.length}.\n`);
