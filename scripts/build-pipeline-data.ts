import { createHash } from "node:crypto";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import type { ProblemRecord } from "../src/problems/types.js";
import type { TrainingSample } from "../src/datasets/types.js";

type JsonObject = Record<string, unknown>;
const outputDir = "pipeline/current";

function sha256(value: string | Buffer): string {
  return createHash("sha256").update(value).digest("hex");
}
function jsonl(rows: JsonObject[]): string {
  return rows.map((row) => JSON.stringify(row)).join("\n") + (rows.length ? "\n" : "");
}
async function readJsonl(path: string): Promise<JsonObject[]> {
  const raw = await readFile(path, "utf8");
  return raw.split("\n").filter(Boolean).map((line) => JSON.parse(line) as JsonObject);
}

const index = JSON.parse(await readFile("problems/index.json", "utf8")) as {
  problems: Array<{ problemId: string; revision: number; path: string }>;
};
const latest = new Map<string, (typeof index.problems)[number]>();
for (const item of index.problems) {
  const previous = latest.get(item.problemId);
  if (!previous || item.revision > previous.revision) latest.set(item.problemId, item);
}
const problems: ProblemRecord[] = await Promise.all(
  [...latest.values()].sort((a, b) => a.problemId.localeCompare(b.problemId))
    .map(async (item) => JSON.parse(await readFile(item.path, "utf8")) as ProblemRecord),
);

const reviewFiles = (await readdir("reviews"))
  .filter((name) => /^chatgpt-teacher-review-.*-(?:batch-\d+|corrections-\d+)\.json$/.test(name))
  .sort();
const latestReviews = new Map<string, JsonObject>();
for (const name of reviewFiles) {
  const batch = JSON.parse(await readFile(`reviews/${name}`, "utf8")) as {
    reviewId: string; reviewedAt: string; sourceRevision: string;
    problems: Array<JsonObject & { problemId: string }>;
  };
  for (const entry of batch.problems) {
    const previous = latestReviews.get(entry.problemId);
    if (!previous || Date.parse(batch.reviewedAt) >= Date.parse(String(previous.reviewedAt))) {
      latestReviews.set(entry.problemId, {
        reviewId: batch.reviewId, reviewedAt: batch.reviewedAt,
        sourceRevision: batch.sourceRevision, sourceFile: name, ...entry,
      });
    }
  }
}
const teacherReviews = [...latestReviews.values()]
  .sort((a, b) => String(a.problemId).localeCompare(String(b.problemId)));

const conceptTags: JsonObject[] = [];
const ruleChecks: JsonObject[] = [];
const modelAssessments: JsonObject[] = [];
for (const problem of problems) {
  const review = problem.teacherReview;
  for (const tag of review.verifiedTags) {
    conceptTags.push({
      problemId: problem.problemId, revision: problem.revision, tag,
      labelStatus: "verified", teacherVerdict: review.status,
      evidence: review.findings,
    });
  }
  for (const tag of review.candidateTags ?? []) {
    conceptTags.push({
      problemId: problem.problemId, revision: problem.revision, tag,
      labelStatus: "candidate", teacherVerdict: review.status,
      evidence: review.findings,
    });
  }
  for (const check of problem.validation.checks) {
    ruleChecks.push({
      problemId: problem.problemId, revision: problem.revision,
      checkId: check.id, tag: check.id.startsWith("tag:") ? check.id.slice(4) : null,
      status: check.status, evidence: check.evidence ?? null,
    });
  }
  for (const assessment of problem.modelAssessments ?? []) {
    for (const item of assessment.assessments) {
      modelAssessments.push({
        problemId: problem.problemId, revision: problem.revision,
        modelVersion: assessment.modelVersion, assessedAt: assessment.assessedAt,
        tag: item.tag, status: item.status, evidence: item.evidence ?? null,
        modelEvidence: item.modelEvidence ?? null, outputRef: item.outputRef ?? null,
      });
    }
  }
}
conceptTags.sort((a, b) => String(a.tag).localeCompare(String(b.tag))
  || String(a.problemId).localeCompare(String(b.problemId)));
ruleChecks.sort((a, b) => String(a.problemId).localeCompare(String(b.problemId))
  || String(a.checkId).localeCompare(String(b.checkId)));
modelAssessments.sort((a, b) => String(a.modelVersion).localeCompare(String(b.modelVersion))
  || String(a.problemId).localeCompare(String(b.problemId)) || String(a.tag).localeCompare(String(b.tag)));

const trainingSamples: JsonObject[] = [];
for (const split of ["train", "dev", "challenge"] as const) {
  const rows = await readJsonl(`dist/dataset/${split}.jsonl`) as Array<TrainingSample & JsonObject>;
  for (const row of rows) trainingSamples.push({ ...row, split });
}
trainingSamples.sort((a, b) => String(a.sampleId).localeCompare(String(b.sampleId)));

const modelManifest = JSON.parse(await readFile("models/plm-concepts/current/manifest.json", "utf8")) as JsonObject;
const modelInference: JsonObject[] = [];
for (const split of ["dev", "challenge"] as const) {
  const rows = await readJsonl(`models/plm-concepts/current/predictions-${split}.jsonl`);
  for (const row of rows) modelInference.push({
    ...row, split, modelVersion: modelManifest.modelVersion,
    outputRef: `models/plm-concepts/current/predictions-${split}.jsonl#${String(row.problemId)}`,
    reasoningCapability: "label-probabilities-only; no generated Go-theory explanation",
  });
}
modelInference.sort((a, b) => String(a.split).localeCompare(String(b.split))
  || String(a.problemId).localeCompare(String(b.problemId)));

const artifacts: Record<string, { recordCount: number; sha256: string }> = {};
const outputs: Array<[string, JsonObject[]]> = [
  ["teacher-reviews.jsonl", teacherReviews],
  ["concept-tags.jsonl", conceptTags],
  ["training-samples.jsonl", trainingSamples],
  ["rule-checks.jsonl", ruleChecks],
  ["model-inference.jsonl", modelInference],
  ["model-assessments.jsonl", modelAssessments],
];
await mkdir(outputDir, { recursive: true });
for (const [name, rows] of outputs) {
  const body = jsonl(rows);
  await writeFile(`${outputDir}/${name}`, body);
  artifacts[name] = { recordCount: rows.length, sha256: sha256(body) };
}
const manifest = {
  schemaVersion: 1,
  sourceCommit: process.env.GITHUB_SHA ?? "local",
  workflowRunId: process.env.GITHUB_RUN_ID ?? null,
  modelVersion: modelManifest.modelVersion,
  sourceProblemCount: problems.length,
  reviewedProblemCount: teacherReviews.length,
  artifacts,
};
await writeFile(`${outputDir}/manifest.json`, JSON.stringify(manifest, null, 2) + "\n");
process.stdout.write(`Built persistent PLM pipeline records: ${Object.values(artifacts).map((item) => item.recordCount).join("/")} records across ${outputs.length} artifacts.\n`);
