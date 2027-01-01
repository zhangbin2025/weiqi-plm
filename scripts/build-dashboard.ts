import { readFile, mkdir, writeFile } from "node:fs/promises";
import type { ProblemRecord } from "../src/problems/types.js";

interface Index {
  schemaVersion: number;
  updatedAt?: string;
  problems: Array<{ problemId: string; revision: number; path: string }>;
}
interface DatasetManifest {
  sourceProblemCount?: number;
  eligibleProblemCount?: number;
  sampleCount?: number;
  splits?: Record<string, { problemCount?: number; sampleCount?: number }>;
}
interface Evaluation {
  modelType?: string;
  overallQualification?: string;
  reasons?: string[];
  dev?: { top1Accuracy?: number; exampleCount?: number };
  challenge?: { top1Accuracy?: number; exampleCount?: number };
}

const readJson = async <T>(path: string): Promise<T | undefined> => {
  try { return JSON.parse(await readFile(path, "utf8")) as T; }
  catch { return undefined; }
};
const index = await readJson<Index>("problems/index.json");
if (!index || !Array.isArray(index.problems)) throw new Error("Cannot build dashboard: problems/index.json is unavailable");
const records: ProblemRecord[] = [];
for (const item of index.problems) {
  const record = await readJson<ProblemRecord>(item.path);
  if (record) records.push(record);
}
const countBy = (values: string[]) => values.reduce<Record<string, number>>((result, value) => {
  result[value] = (result[value] ?? 0) + 1;
  return result;
}, {});
const humanStatus = (p: ProblemRecord) => p.humanReview.events.at(-1)?.decision ?? "pending";
const validation = countBy(records.map((p) => p.validation.status));
const teacher = countBy(records.map((p) => p.teacherReview.status));
const retention = countBy(records.map(humanStatus));
const tags: Record<string, { approved: number; pending: number }> = {};
for (const p of records) {
  const verified = new Set(p.teacherReview.verifiedTags);
  for (const tag of p.tags.filter((t) => t.startsWith("concept_"))) {
    tags[tag] ??= { approved: 0, pending: 0 };
    if (p.teacherReview.status === "approved" && verified.has(tag)) tags[tag]!.approved++;
    else tags[tag]!.pending++;
  }
}
const manifest = await readJson<DatasetManifest>("dist/dataset/manifest.json");
const evaluation = await readJson<Evaluation>("dist/evaluation/report.json");
let modelExists = false;
try { await readFile("dist/model/move-ranker.json"); modelExists = true; } catch { /* no model artifact */ }
const report = {
  schemaVersion: 1,
  generatedAt: new Date().toISOString(),
  sourceCommit: process.env.GITHUB_SHA ?? "local",
  sourceProblemCount: index.problems.length,
  readableProblemCount: records.length,
  retention,
  validation,
  teacherReview: teacher,
  training: {
    eligibleProblemCount: manifest?.eligibleProblemCount ?? 0,
    sampleCount: manifest?.sampleCount ?? 0,
    splits: manifest?.splits ?? {},
    modelArtifactPresent: modelExists,
  },
  evaluation: evaluation ? {
    modelType: evaluation.modelType ?? "unknown",
    qualification: evaluation.overallQualification ?? "unknown",
    devTop1: evaluation.dev?.top1Accuracy ?? null,
    devExamples: evaluation.dev?.exampleCount ?? null,
    challengeTop1: evaluation.challenge?.top1Accuracy ?? null,
    challengeExamples: evaluation.challenge?.exampleCount ?? null,
    reasons: evaluation.reasons ?? [],
  } : null,
  conceptTags: tags,
  workflow: {
    runId: process.env.GITHUB_RUN_ID ?? null,
    runNumber: process.env.GITHUB_RUN_NUMBER ?? null,
    runAttempt: process.env.GITHUB_RUN_ATTEMPT ?? null,
    event: process.env.GITHUB_EVENT_NAME ?? null,
  },
};
await mkdir("dashboard", { recursive: true });
await writeFile("dashboard/data.json", JSON.stringify(report, null, 2) + "\n");
process.stdout.write(`Dashboard data generated: ${records.length}/${index.problems.length} problem records read.\n`);
