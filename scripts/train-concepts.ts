import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import type { TrainingSample } from "../src/datasets/types.js";
import { createConceptExamples, trainConceptClassifier } from "../src/training/concept-classifier.js";

const input = "dist/dataset/train.jsonl";
const bytes = await readFile(input);
const samples = bytes.toString("utf8").split("\n").filter(Boolean).map((line) => JSON.parse(line) as TrainingSample);
const examples = createConceptExamples(samples);
const datasetSha256 = createHash("sha256").update(bytes).digest("hex");
const modelVersion = `plm-concepts-${datasetSha256.slice(0, 12)}`;
const model = trainConceptClassifier(examples, { modelVersion });
const output = "models/plm-concepts/current";
await mkdir(output, { recursive: true });
await writeFile(`${output}/model.json`, JSON.stringify(model, null, 2) + "\n");
await writeFile(`${output}/manifest.json`, JSON.stringify({
  schemaVersion: 2,
  modelSchemaVersion: model.schemaVersion,
  modelVersion,
  modelType: model.modelType,
  trainingProblemCount: model.trainingProblemCount,
  conceptCount: model.concepts.length,
  featureCount: model.featureNames.length,
  concepts: model.concepts,
  conceptSupport: model.conceptSupport,
  datasetSha256,
  trainedAt: model.trainedAt,
  qualification: "experimental-concept-classifier; ChatGPT tag-by-tag output review required before any good status",
}, null, 2) + "\n");
process.stdout.write(`Trained PLM concept classifier ${modelVersion} on ${examples.length} independent problems and ${model.concepts.length} dynamic tags.\n`);
