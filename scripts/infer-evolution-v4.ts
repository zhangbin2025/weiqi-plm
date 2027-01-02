import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import type { ProblemRecord } from "../src/problems/types.js";
import { toEvolutionV4Problem } from "../src/comparison/evolution-v4-input.js";
import { createExplainerV4 } from "../inference/src/evolution-v4.mjs";

interface IndexEntry { problemId: string; revision: number; path: string }
interface EvaluationReference { problemId: string; revision: number; split: "dev" | "challenge" }

const modelVersion = "0.5.23-purpose-eye-focused-loss-r53069506453";
const modelBaseUrl = pathToFileURL(resolve("models/evolution-v4/onnx") + "/").href;
const outputDir = "dist/comparison/weiqi-evolution-v4";
const index = JSON.parse(await readFile("problems/index.json", "utf8")) as { problems: IndexEntry[] };
const latest = new Map<string, IndexEntry>();
for (const item of index.problems) {
  const previous = latest.get(item.problemId);
  if (!previous || item.revision > previous.revision) latest.set(item.problemId, item);
}
const problems = new Map<string, ProblemRecord>();
for (const item of latest.values()) {
  const problem = JSON.parse(await readFile(item.path, "utf8")) as ProblemRecord;
  problems.set(problem.problemId, problem);
}
const references = (await readFile("models/plm-concepts/current/evaluation-references.jsonl", "utf8"))
  .split("\n").filter(Boolean).map((line) => JSON.parse(line) as EvaluationReference);
const explainer = createExplainerV4({ assetBaseUrl: modelBaseUrl });
const model = await explainer.initialize();
const predictions: Array<Record<string, unknown>> = [];
try {
  for (const [index, reference] of references.entries()) {
    const problem = problems.get(reference.problemId);
    if (!problem) {
      predictions.push({
        problemId: reference.problemId, revision: reference.revision, split: reference.split,
        status: "error", error: "problem revision not found in current index",
      });
      continue;
    }
    try {
      const result = await explainer.infer(toEvolutionV4Problem(problem, { includeAlternative: true, includeIncorrect: true }));
      predictions.push({
        problemId: problem.problemId, revision: problem.revision, split: reference.split,
        status: "ok", model: result.model, understanding: result.understanding,
      });
    } catch (error) {
      predictions.push({
        problemId: problem.problemId, revision: problem.revision, split: reference.split,
        status: "error", error: error instanceof Error ? error.message : String(error),
      });
    }
    if ((index + 1) % 10 === 0 || index + 1 === references.length) {
      process.stdout.write("V4 inference progress: " + (index + 1) + "/" + references.length + "\\n");
    }
  }
} finally {
  await explainer.dispose();
}
await mkdir(outputDir, { recursive: true });
const body = predictions.map((row) => JSON.stringify(row)).join("\n") + (predictions.length ? "\n" : "");
await writeFile(outputDir + "/predictions.jsonl", body);
const manifest = {
  schemaVersion: 1,
  model: {
    ...model,
    sourceRepository: "zhangbin2025/weiqi-evolution",
    modelVersion,
    modelAssetPath: "models/evolution-v4/onnx/",
  },
  source: "user-retained PLM problems with teacher-verified evaluation references",
  inferenceInputExcludesTeacherTags: true,
  branchRoleUse: "selects correct answer variations only; never included in the per-move feature tensor",
  predictionCount: predictions.length,
  successfulPredictionCount: predictions.filter((row) => row.status === "ok").length,
  errorCount: predictions.filter((row) => row.status === "error").length,
};
await writeFile(outputDir + "/manifest.json", JSON.stringify(manifest, null, 2) + "\n");
process.stdout.write("V4 comparison inference: " + manifest.successfulPredictionCount + "/" + predictions.length
  + " successful, " + manifest.errorCount + " errors.\n");
if (!manifest.successfulPredictionCount) process.exitCode = 1;
