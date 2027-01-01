import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { FEATURE_NAMES, trainMoveRanker, uniqueMoveExamples, type MoveRankerModel } from "../src/training/move-ranker.js";
import type { TrainingSample } from "../src/datasets/types.js";

const input = "dist/dataset/train.jsonl";
const lines = (await readFile(input, "utf8")).split("\n").filter(Boolean);
const samples = lines.map((line) => JSON.parse(line) as TrainingSample);
const datasetManifest = JSON.parse(await readFile("dist/dataset/manifest.json", "utf8")) as unknown;
const datasetSha256 = createHash("sha256").update(await readFile(input)).digest("hex");
const examples = uniqueMoveExamples(samples);
const model: MoveRankerModel = examples.length
  ? trainMoveRanker(examples)
  : {
    schemaVersion: 1,
    modelType: "linear-softmax-go-move-ranker",
    qualification: "smoke-test-only-not-for-promotion",
    featureNames: [...FEATURE_NAMES],
    weights: Array<number>(FEATURE_NAMES.length).fill(0),
    trainingProblemCount: 0,
    epochs: 0,
    learningRate: 0.05,
    l2: 0.0001,
    trainedAt: new Date().toISOString(),
  };
await mkdir("dist/model", { recursive: true });
await writeFile("dist/model/move-ranker.json", JSON.stringify(model, null, 2) + "\n");
await writeFile("dist/model/training.json", JSON.stringify({
  schemaVersion: 1,
  objective: "rank the teacher-approved first answer move among legal candidates",
  trainingSampleRows: samples.length,
  distinctTrainingProblems: examples.length,
  modelType: model.modelType,
  epochs: model.epochs,
  learningRate: model.learningRate,
  l2: model.l2,
  datasetSha256,
  datasetManifest,
  sourceCommit: process.env.GITHUB_SHA ?? "local",
  qualification: examples.length ? "pipeline-smoke-test-only" : "no-training-data-no-training-performed",
}, null, 2) + "\n");
process.stdout.write(examples.length
  ? `Trained move ranker on ${examples.length} distinct problems (from ${samples.length} tag rows). Smoke test only.\n`
  : "No eligible reviewed problems; wrote an explicitly untrained placeholder model.\n");
