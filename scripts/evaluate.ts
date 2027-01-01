import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { evaluateMoveRanker, uniqueMoveExamples, type MoveRankerModel } from "../src/training/move-ranker.js";
import type { TrainingSample } from "../src/datasets/types.js";

async function loadSamples(path: string): Promise<TrainingSample[]> {
  const content = await readFile(path, "utf8");
  return content.split("\n").filter(Boolean).map((line) => JSON.parse(line) as TrainingSample);
}
const modelBytes = await readFile("dist/model/move-ranker.json");
const model = JSON.parse(modelBytes.toString("utf8")) as MoveRankerModel;
const modelSha256 = createHash("sha256").update(modelBytes).digest("hex");
const devBytes = await readFile("dist/dataset/dev.jsonl");
const challengeBytes = await readFile("dist/dataset/challenge.jsonl");
const dev = evaluateMoveRanker(model, uniqueMoveExamples(await loadSamples("dist/dataset/dev.jsonl")));
const challenge = evaluateMoveRanker(model, uniqueMoveExamples(await loadSamples("dist/dataset/challenge.jsonl")));
const report = {
  schemaVersion: 1,
  modelType: model.modelType,
  modelSha256,
  sourceCommit: process.env.GITHUB_SHA ?? "local",
  devDatasetSha256: createHash("sha256").update(devBytes).digest("hex"),
  challengeDatasetSha256: createHash("sha256").update(challengeBytes).digest("hex"),
  evaluationTask: "first-answer-move-ranking",
  dev,
  challenge,
  overallQualification: "not-qualified",
  reasons: [
    "fewer than 30 independent problems in each evaluation split",
    "current dataset is a narrow atari/capture sample and does not establish broad Go-concept understanding",
    "a successful pipeline run is not evidence of model generalization",
  ],
};
await mkdir("dist/evaluation", { recursive: true });
await writeFile("dist/evaluation/report.json", JSON.stringify(report, null, 2) + "\n");
process.stdout.write(
  `Evaluated dev top1=${dev.top1Accuracy ?? "n/a"}, `
  + `challenge top1=${challenge.top1Accuracy ?? "n/a"}; qualification=not-qualified.\n`,
);
