import { readFile, mkdir, writeFile } from "node:fs/promises";
import type { ProblemRecord, ModelKnowledgeStatus } from "../src/problems/types.js";

interface Index {
  schemaVersion: number;
  updatedAt?: string;
  problems: Array<{ problemId: string; revision: number; path: string }>;
}
interface DatasetManifest {
  splits?: Record<string, { problemIds?: string[] }>;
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
const manifest = await readJson<DatasetManifest>("dist/dataset/manifest.json");
const splitIds = Object.fromEntries(
  (["train", "dev", "challenge"] as const).map((split) => [
    split,
    new Set(manifest?.splits?.[split]?.problemIds ?? []),
  ]),
) as Record<"train" | "dev" | "challenge", Set<string>>;
const conceptModelManifest = await readJson<{
  modelVersion: string; trainingProblemCount: number; conceptCount: number; featureCount: number;
  datasetSha256: string; evaluatedAt?: string;
}>("models/plm-concepts/current/manifest.json");
const modelVersions = [...new Set([
  ...records.flatMap((p) => (p.modelAssessments ?? []).map((a) => a.modelVersion)),
  ...(conceptModelManifest?.modelVersion ? [conceptModelManifest.modelVersion] : []),
])].sort();
const selectedModelVersion = conceptModelManifest?.modelVersion ?? modelVersions.at(-1) ?? null;
const statusFor = (problem: ProblemRecord, tag: string, version: string | null): ModelKnowledgeStatus => {
  if (!version) return "unassessed";
  const record = [...(problem.modelAssessments ?? [])]
    .filter((a) => a.modelVersion === version)
    .sort((a, b) => a.assessedAt.localeCompare(b.assessedAt))
    .at(-1);
  return record?.assessments.find((a) => a.tag === tag)?.status ?? "unassessed";
};
const tags = [...new Set(records.flatMap((p) =>
  p.teacherReview.status === "approved" ? p.teacherReview.verifiedTags : [],
))].sort();
const aggregateTag = (tag: string, members: ProblemRecord[]) => {
  const problems = members.filter((p) => p.teacherReview.status === "approved" && p.teacherReview.verifiedTags.includes(tag));
  const ruleRows = problems.map((p) => {
    const check = p.validation.checks.find((item) => item.id === `tag:${tag}`);
    return {
      problemId: p.problemId,
      title: p.source?.title ?? p.problemId,
      difficulty: p.source?.difficulty ?? `${p.difficultyKyu}K`,
      status: check?.status ?? "pending",
      evidence: check?.evidence ?? "规则引擎尚未覆盖此标签",
      teacherEvidence: p.teacherReview.findings,
    };
  });
  const ruleStats = {
    passed: ruleRows.filter((p) => p.status === "passed").length,
    failed: ruleRows.filter((p) => p.status === "failed").length,
    pending: ruleRows.filter((p) => p.status === "pending").length,
    problems: ruleRows,
  };
  const modelStats = Object.fromEntries(modelVersions.map((version) => {
    const rows = problems.map((p) => ({
      problemId: p.problemId,
      revision: p.revision,
      title: p.source?.title ?? p.problemId,
      difficulty: p.source?.difficulty ?? `${p.difficultyKyu}K`,
      status: statusFor(p, tag, version),
      assessedAt: (p.modelAssessments ?? []).filter((a) => a.modelVersion === version)
        .sort((a, b) => a.assessedAt.localeCompare(b.assessedAt)).at(-1)?.assessedAt ?? null,
    }));
    const good = rows.filter((p) => p.status === "good").length;
    const bad = rows.filter((p) => p.status === "bad").length;
    const unassessed = rows.filter((p) => p.status === "unassessed").length;
    const masteryStatus = good + bad === 0 ? "unassessed" : bad === 0 ? "good" : "bad";
    return [version, { good, bad, unassessed, masteryStatus, problems: rows }];
  }));
  return { tag, problemCount: problems.length, ruleStats, modelStats };
};
const datasets = (["train", "dev", "challenge"] as const).map((split) => {
  const members = records.filter((p) => splitIds[split].has(p.problemId));
  return {
    id: split,
    problemCount: members.length,
    knowledgePoints: tags.map((tag) => aggregateTag(tag, members))
      .filter((item) => item.problemCount > 0),
  };
});
const globalKnowledgePoints = tags.map((tag) => aggregateTag(tag, records))
  .filter((item) => item.problemCount > 0);
const report = {
  schemaVersion: 3,
  generatedAt: new Date().toISOString(),
  sourceCommit: process.env.GITHUB_SHA ?? "local",
  sourceProblemCount: index.problems.length,
  readableProblemCount: records.length,
  humanSelection: records.reduce<Record<string, number>>((acc, p) => {
    const status = p.humanReview.events.at(-1)?.decision ?? "pending";
    acc[status] = (acc[status] ?? 0) + 1;
    return acc;
  }, {}),
  teacherReview: records.reduce<Record<string, number>>((acc, p) => {
    acc[p.teacherReview.status] = (acc[p.teacherReview.status] ?? 0) + 1;
    return acc;
  }, {}),
  reviewCoverage: {
    reviewed: records.filter((p) => Boolean(p.teacherReview.reviewedAt)).length,
    approved: records.filter((p) => p.teacherReview.status === "approved").length,
    approvedWithTags: records.filter((p) => p.teacherReview.status === "approved" && p.teacherReview.verifiedTags.length > 0).length,
    reviewedWithoutTags: records.filter((p) => Boolean(p.teacherReview.reviewedAt) && p.teacherReview.verifiedTags.length === 0).length,
    missingTagProblems: records.filter((p) => Boolean(p.teacherReview.reviewedAt) && p.teacherReview.verifiedTags.length === 0)
      .map((p) => ({ problemId: p.problemId, revision: p.revision, status: p.teacherReview.status, findings: p.teacherReview.findings })),
  },
  knowledgePointTags: tags,
  modelVersions,
  selectedModelVersion,
  conceptModel: conceptModelManifest ?? null,
  globalKnowledgePoints,
  datasets,
};
await mkdir("dashboard", { recursive: true });
await writeFile("dashboard/data.json", JSON.stringify(report, null, 2) + "\n");
process.stdout.write(`Dashboard generated: ${records.length}/${index.problems.length} problems, ${tags.length} teacher-verified knowledge point tags, model=${selectedModelVersion ?? "unassessed"}.\n`);
