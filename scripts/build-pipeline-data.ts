import { createHash } from "node:crypto";
import { mkdir, readFile, readdir, writeFile } from "node:fs/promises";
import type { ProblemRecord } from "../src/problems/types.js";
import type { TrainingSample } from "../src/datasets/types.js";
import { buildRuleRegressionCases } from "../src/rules/test-cases.js";
import { partitionProblemReviewRecords } from "../src/pipeline/reviews.js";
import { parseSgfPosition, replaySgf } from "../src/rules/sgf.js";

type JsonObject = Record<string, unknown>;
const outputDir = "pipeline/current";
const sourceCommit = process.env.GITHUB_SHA ?? "local";
const workflowRunId = process.env.GITHUB_RUN_ID ?? null;
const snapshotKey = workflowRunId ?? sourceCommit;
const snapshotDir = `pipeline/runs/${snapshotKey}`;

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
async function readOptionalJsonl(path: string): Promise<JsonObject[]> {
  try {
    return await readJsonl(path);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
}
async function readOptionalJson(path: string): Promise<JsonObject | null> {
  try {
    return JSON.parse(await readFile(path, "utf8")) as JsonObject;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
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
const latestReviews = new Map<string, JsonObject & { problemId: string }>();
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
const currentProblemIds = new Set(problems.map((problem) => problem.problemId));
const partitionedReviews = partitionProblemReviewRecords([...latestReviews.values()], currentProblemIds);
const teacherReviews = partitionedReviews.active
  .sort((a, b) => String(a.problemId).localeCompare(String(b.problemId)));
const orphanedTeacherReviews = partitionedReviews.orphaned
  .sort((a, b) => String(a.problemId).localeCompare(String(b.problemId)));

const ruleTestCases: JsonObject[] = buildRuleRegressionCases(problems)
  .map((row) => row as unknown as JsonObject);

const conceptTags: JsonObject[] = [];
const ruleChecks: JsonObject[] = [];
const modelAssessments: JsonObject[] = [];
for (const problem of problems) {
  const review = problem.teacherReview;
  for (const tag of review.verifiedTags) {
    conceptTags.push({
      problemId: problem.problemId, revision: problem.revision, tag,
      labelStatus: "verified", teacherVerdict: review.status,
      evidenceScope: (review.tagEvidence ?? []).some((item) => item.tag === tag) ? "tag-specific" : "problem-shared",
      tagEvidence: (review.tagEvidence ?? []).filter((item) => item.tag === tag),
      evidence: review.findings,
    });
  }
  for (const tag of review.candidateTags ?? []) {
    conceptTags.push({
      problemId: problem.problemId, revision: problem.revision, tag,
      labelStatus: "candidate", teacherVerdict: review.status,
      evidenceScope: (review.tagEvidence ?? []).some((item) => item.tag === tag) ? "tag-specific" : "problem-shared",
      tagEvidence: (review.tagEvidence ?? []).filter((item) => item.tag === tag),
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

const v4PurposeManifest = JSON.parse(await readFile(
  "dist/dataset/v4-purpose-supervision/manifest.json", "utf8",
)) as JsonObject;
const v4PurposeSupervision: Record<"train" | "dev" | "challenge", JsonObject[]> = {
  train: await readJsonl("dist/dataset/v4-purpose-supervision/train.jsonl"),
  dev: await readJsonl("dist/dataset/v4-purpose-supervision/dev.jsonl"),
  challenge: await readJsonl("dist/dataset/v4-purpose-supervision/challenge.jsonl"),
};
const v4PurposeSkipped = JSON.parse(await readFile(
  "dist/dataset/v4-purpose-supervision/skipped.json", "utf8",
)) as JsonObject[];

const modelManifest = JSON.parse(await readFile("models/plm-concepts/current/manifest.json", "utf8")) as JsonObject;
const modelInference: JsonObject[] = [];
for (const split of ["dev", "challenge"] as const) {
  const rows = await readJsonl(`models/plm-concepts/current/predictions-${split}.jsonl`);
  for (const row of rows) {
    if (Object.hasOwn(row, "trueTags") || Object.hasOwn(row, "teacherEvidence")
        || Object.hasOwn(row, "teacherExplanation")) {
      throw new Error("model inference record contains teacher-only reference data: " + String(row.problemId));
    }
    modelInference.push({
      ...row, split, modelVersion: modelManifest.modelVersion,
      outputRef: `${snapshotDir}/model-inference.jsonl#${String(row.problemId)}`,
      reasoningCapability: "sequence-feature probabilities with linear feature attribution; not a generated Go-theory explanation",
    });
  }
}
modelInference.sort((a, b) => String(a.split).localeCompare(String(b.split))
  || String(a.problemId).localeCompare(String(b.problemId)));

// V4 is a separately trained comparison model, not a PLM training input.
// Preserve its richer per-problem understanding output so ChatGPT can review
// the two models against the same teacher-reviewed positions.
const evaluationReferences = await readOptionalJsonl("models/plm-concepts/current/evaluation-references.jsonl");
evaluationReferences.sort((a, b) => String(a.split).localeCompare(String(b.split))
  || String(a.problemId).localeCompare(String(b.problemId)));
if (evaluationReferences.some((row) => row.referenceType !== "teacher-verified"
    || !Array.isArray(row.verifiedTags) || !Array.isArray(row.teacherEvidence))) {
  throw new Error("evaluation reference artifact has an invalid schema");
}

const plmV4PurposeReport = await readOptionalJson("models/plm-v4-purpose/current/training-report.json");
const plmV4PurposeManifest = await readOptionalJson("models/plm-v4-purpose/current/manifest.json");
const plmV4PurposePredictions = await readOptionalJsonl("models/plm-v4-purpose/current/challenge-predictions.jsonl");
if (!plmV4PurposeReport || !plmV4PurposeManifest) {
  throw new Error("PLM-owned V4 purpose model training artifacts are missing");
}
const plmV4PurposeByProblem = new Map<string, JsonObject[]>();
for (const row of plmV4PurposePredictions) {
  const problemId = String(row.problemId);
  const byVariation = new Map((plmV4PurposeByProblem.get(problemId) ?? [])
    .map((item) => [String(item.variationId), item]));
  const variationId = String(row.variationId);
  const previous = byVariation.get(variationId);
  if (previous) {
    const previousOutcome = String(previous.teacherVariationOutcome ?? "unresolved");
    const nextOutcome = String(row.teacherVariationOutcome ?? "unresolved");
    if (previousOutcome !== "unresolved" && nextOutcome !== "unresolved" && previousOutcome !== nextOutcome) {
      throw new Error("conflicting teacher variation outcomes for " + problemId + "/" + variationId);
    }
    if (previousOutcome === "unresolved" && nextOutcome !== "unresolved") byVariation.set(variationId, row);
  } else {
    byVariation.set(variationId, row);
  }
  plmV4PurposeByProblem.set(problemId, [...byVariation.values()]);
}
const evolutionV4Manifest = await readOptionalJson("dist/comparison/weiqi-evolution-v4/manifest.json");
const evolutionV4Inference = await readOptionalJsonl("dist/comparison/weiqi-evolution-v4/predictions.jsonl");
evolutionV4Inference.sort((a, b) => String(a.problemId).localeCompare(String(b.problemId)));
for (const row of evolutionV4Inference) {
  row.outputRef = `${snapshotDir}/evolution-v4-inference.jsonl#${String(row.problemId)}`;
}

const v4ByProblem = new Map(evolutionV4Inference
  .filter((row) => row.status === "ok")
  .map((row) => [String(row.problemId), row]));
const referenceByProblem = new Map(evaluationReferences
  .map((row) => [String(row.problemId), row]));
const problemById = new Map(problems.map((problem) => [problem.problemId, problem]));
const modelComparisons: JsonObject[] = [];
for (const prediction of modelInference) {
  const problemId = String(prediction.problemId);
  const v4 = v4ByProblem.get(problemId);
  const reference = referenceByProblem.get(problemId);
  const problem = problemById.get(problemId);
  if (!v4 || !reference || !problem) continue;
  const position = parseSgfPosition(problem.sgf);
  const replayed = replaySgf(position);
  const stones: Array<{ x: number; y: number; color: "black" | "white" }> = [];
  for (let y = 0; y < position.size; y++) {
    for (let x = 0; x < position.size; x++) {
      const color = replayed.board.get({ x, y });
      if (color) stones.push({ x, y, color: color === "B" ? "black" : "white" });
    }
  }
  const understanding = v4.understanding as JsonObject;
  const purpose = understanding.purpose as JsonObject | undefined;
  modelComparisons.push({
    problemId,
    revision: problem.revision,
    title: problem.source?.title ?? problemId,
    difficulty: problem.source?.difficulty ?? "",
    board: {
      boardSize: position.size,
      nextPlayer: replayed.toPlay === "B" ? "black" : "white",
      stones,
    },
    answer: {
      moves: problem.answer.moves,
      variations: problem.variations.map((variation) => ({
        id: variation.id, purpose: variation.purpose, moves: variation.moves,
      })),
    },
    models: {
      plm: { modelVersion: prediction.modelVersion, predictions: prediction.predictions },
      evolutionV4: {
        model: v4.model,
        primaryConcept: purpose?.primaryConcept ?? understanding.primaryConcept ?? null,
        conceptRoles: understanding.conceptRoles ?? purpose?.conceptRoles ?? [],
        variationPredictions: Array.isArray(understanding.variationAnalyses)
          ? (understanding.variationAnalyses as JsonObject[]).map((analysis) => {
            const hypothesis = analysis.modelHypothesis as JsonObject | undefined;
            return {
              variationId: analysis.variationId ?? null,
              primaryConcept: hypothesis?.primaryConcept ?? null,
              conceptRoles: hypothesis?.conceptRoles ?? [],
              variationOutcome: hypothesis?.variationOutcome ?? "unresolved",
              variationOutcomeConfidence: hypothesis?.variationOutcomeConfidence ?? 0,
            };
          }) : [],
        uncertainty: understanding.uncertainty ?? null,
      },
      plmV4Purpose: (() => {
        const predictions = plmV4PurposeByProblem.get(problemId);
        return predictions ? {
          modelVersion: plmV4PurposeManifest.version ?? null,
          variationPredictions: predictions.map((prediction) => ({
            variationId: prediction.variationId,
            primaryConcept: prediction.predictedPrimaryConcept ?? null,
            conceptRoles: prediction.predictedConceptRoles ?? [],
            conceptPresence: prediction.predictedConceptPresence ?? [],
            teacherVariationOutcome: prediction.teacherVariationOutcome ?? "unresolved",
            predictedVariationOutcome: prediction.predictedVariationOutcome ?? "unresolved",
            variationOutcomeConfidence: prediction.variationOutcomeConfidence ?? 0,
          })),
        } : null;
      })(),
    },
    reference: {
      type: reference.referenceType,
      verifiedTags: reference.verifiedTags,
      teacherEvidence: reference.teacherEvidence,
    },
  });
}
modelComparisons.sort((a, b) => String(a.problemId).localeCompare(String(b.problemId)));

const artifacts: Record<string, { recordCount: number; sha256: string }> = {};
const outputs: Array<[string, JsonObject[]]> = [
  ["teacher-reviews.jsonl", teacherReviews],
  ["orphaned-review-records.jsonl", orphanedTeacherReviews],
  ["concept-tags.jsonl", conceptTags],
  ["training-samples.jsonl", trainingSamples],
  ["v4-purpose-supervision-train.jsonl", v4PurposeSupervision.train],
  ["v4-purpose-supervision-dev.jsonl", v4PurposeSupervision.dev],
  ["v4-purpose-supervision-challenge.jsonl", v4PurposeSupervision.challenge],
  ["v4-purpose-supervision-skipped.jsonl", v4PurposeSkipped],
  ["plm-v4-purpose-challenge-predictions.jsonl", plmV4PurposePredictions],
  ["rule-checks.jsonl", ruleChecks],
  ["rule-test-cases.jsonl", ruleTestCases],
  ["model-inference.jsonl", modelInference],
  ["evaluation-references.jsonl", evaluationReferences],
  ["evolution-v4-inference.jsonl", evolutionV4Inference],
  ["model-assessments.jsonl", modelAssessments],
  ["model-comparison.jsonl", modelComparisons],
];
await mkdir(outputDir, { recursive: true });
await mkdir(snapshotDir, { recursive: true });
for (const [name, rows] of outputs) {
  const body = jsonl(rows);
  await writeFile(`${outputDir}/${name}`, body);
  await writeFile(`${snapshotDir}/${name}`, body);
  artifacts[name] = { recordCount: rows.length, sha256: sha256(body) };
}
const manifest = {
  schemaVersion: 1,
  sourceCommit,
  workflowRunId,
  snapshotPath: snapshotDir,
  modelVersion: modelManifest.modelVersion,
  plmV4PurposeModel: {
    available: true,
    modelVersion: plmV4PurposeManifest.version ?? null,
    architecture: plmV4PurposeReport.architecture ?? null,
    trainingAlgorithmVersion: plmV4PurposeReport.trainingAlgorithmVersion ?? null,
    featureCount: plmV4PurposeReport.featureCount ?? null,
    bestEpoch: plmV4PurposeReport.bestEpoch ?? null,
    bestDevelopmentScore: plmV4PurposeReport.bestDevelopmentScore ?? null,
    decisionThresholds: plmV4PurposeReport.decisionThresholds ?? plmV4PurposeManifest.decisionThresholds ?? null,
    candidateThresholdCalibration: plmV4PurposeReport.candidateThresholdCalibration ?? null,
    splits: plmV4PurposeReport.splits ?? {},
    training: plmV4PurposeReport.training ?? {},
    development: plmV4PurposeReport.development ?? {},
    challenge: plmV4PurposeReport.challenge ?? {},
  },
  v4PurposeSupervision: {
    modelArchitecture: v4PurposeManifest.modelArchitecture ?? null,
    preprocessingVersion: v4PurposeManifest.preprocessingVersion ?? null,
    featureCount: v4PurposeManifest.featureCount ?? null,
    concepts: v4PurposeManifest.concepts ?? [],
    splits: v4PurposeManifest.splits ?? {},
    skippedVariationCount: v4PurposeManifest.skippedVariationCount ?? v4PurposeSkipped.length,
    primaryTargetMaskedSequenceCount: v4PurposeManifest.primaryTargetMaskedSequenceCount ?? 0,
    problemSharedSequenceCount: v4PurposeManifest.problemSharedSequenceCount ?? 0,
    untypedTagTargetCount: v4PurposeManifest.untypedTagTargetCount ?? 0,
    variationOutcomeSupport: v4PurposeManifest.splits ?? {},
  },
  comparisonModels: {
    plmV4Purpose: {
      available: true,
      modelVersion: plmV4PurposeManifest.version ?? null,
      trainingAlgorithmVersion: plmV4PurposeReport.trainingAlgorithmVersion ?? null,
      challengeSupervisionRowCount: plmV4PurposePredictions.length,
      uniqueChallengeVariationCount: [...plmV4PurposeByProblem.values()].reduce((sum, rows) => sum + rows.length, 0),
    },
    evolutionV4: evolutionV4Manifest ? {
      available: true,
      model: evolutionV4Manifest.model ?? null,
      successfulPredictionCount: evolutionV4Inference.filter((row) => row.status === "ok").length,
      errorCount: evolutionV4Inference.filter((row) => row.status === "error").length,
    } : { available: false, successfulPredictionCount: 0, errorCount: 0 },
  },
  sourceProblemCount: problems.length,
  reviewedProblemCount: teacherReviews.length,
  orphanedReviewRecordCount: orphanedTeacherReviews.length,
  orphanedReviewProblemIds: orphanedTeacherReviews.map((row) => String(row.problemId)),
  evaluationReferenceProblemCount: evaluationReferences.length,
  ruleTestCaseCount: ruleTestCases.length,
  inferenceContainsTeacherLabels: false,
  artifacts,
};
const reportBody = JSON.stringify(plmV4PurposeReport, null, 2) + "\n";
await writeFile(`${outputDir}/plm-v4-purpose-training-report.json`, reportBody);
await writeFile(`${snapshotDir}/plm-v4-purpose-training-report.json`, reportBody);
artifacts["plm-v4-purpose-training-report.json"] = {
  recordCount: 1, sha256: sha256(reportBody),
};
const manifestBody = JSON.stringify(manifest, null, 2) + "\n";
await writeFile(`${outputDir}/manifest.json`, manifestBody);
await writeFile(`${snapshotDir}/manifest.json`, manifestBody);
process.stdout.write(`Built persistent PLM pipeline records: ${Object.values(artifacts).map((item) => item.recordCount).join("/")} records across ${outputs.length} artifacts.\n`);
