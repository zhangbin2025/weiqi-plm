import { mkdir, readFile, writeFile } from "node:fs/promises";
import type { TrainingSample } from "../src/datasets/types.js";
import {
  createConceptExamples, evaluateConceptClassifier, type ConceptClassifierModel,
} from "../src/training/concept-classifier.js";
import {
  buildEvaluationReferenceRecords, toModelInferenceRecords,
} from "../src/training/evaluation-records.js";

async function load(path: string): Promise<TrainingSample[]> {
  return (await readFile(path, "utf8")).split("\n").filter(Boolean)
    .map((line) => JSON.parse(line) as TrainingSample);
}
const model = JSON.parse(await readFile("models/plm-concepts/current/model.json", "utf8")) as ConceptClassifierModel;
const output = "models/plm-concepts/current";
const devSamples = await load("dist/dataset/dev.jsonl");
const challengeSamples = await load("dist/dataset/challenge.jsonl");
const dev = evaluateConceptClassifier(model, createConceptExamples(devSamples));
const challenge = evaluateConceptClassifier(model, createConceptExamples(challengeSamples));
const devInference = toModelInferenceRecords(dev.predictions, "dev", model.modelVersion);
const challengeInference = toModelInferenceRecords(challenge.predictions, "challenge", model.modelVersion);
const references = [
  ...buildEvaluationReferenceRecords(devSamples, "dev"),
  ...buildEvaluationReferenceRecords(challengeSamples, "challenge"),
].sort((a, b) => a.split.localeCompare(b.split) || a.problemId.localeCompare(b.problemId));
await mkdir(output, { recursive: true });
await writeFile(
  `${output}/predictions-dev.jsonl`,
  devInference.map((row) => JSON.stringify(row)).join("\n") + (devInference.length ? "\n" : ""),
);
await writeFile(
  `${output}/predictions-challenge.jsonl`,
  challengeInference.map((row) => JSON.stringify(row)).join("\n") + (challengeInference.length ? "\n" : ""),
);
await writeFile(
  `${output}/evaluation-references.jsonl`,
  references.map((row) => JSON.stringify(row)).join("\n") + (references.length ? "\n" : ""),
);
await writeFile(`${output}/metrics.json`, JSON.stringify({
  schemaVersion: 1,
  modelVersion: model.modelVersion,
  evaluatedAt: new Date().toISOString(),
  dev: { problemCount: dev.predictions.length, perTag: dev.perTag },
  challenge: { problemCount: challenge.predictions.length, perTag: challenge.perTag },
  evaluationReference: {
    problemCount: references.length,
    labelSource: "teacher-verified",
    storedSeparatelyFromModelInference: true,
  },
  qualification: "metrics are internal diagnostics only; ChatGPT must review actual per-problem outputs against the separate teacher reference before good/bad assessment",
}, null, 2) + "\n");
const manifestPath = `${output}/manifest.json`;
const manifest = JSON.parse(await readFile(manifestPath, "utf8")) as Record<string, unknown>;
manifest.evaluatedAt = new Date().toISOString();
manifest.devProblemCount = dev.predictions.length;
manifest.challengeProblemCount = challenge.predictions.length;
manifest.evaluationReferenceProblemCount = references.length;
manifest.inferenceContainsTeacherLabels = false;
await writeFile(manifestPath, JSON.stringify(manifest, null, 2) + "\n");
process.stdout.write(`Evaluated PLM concept model ${model.modelVersion}: dev=${dev.predictions.length}, challenge=${challenge.predictions.length}, separate references=${references.length}.\n`);
