import { readdir, readFile, writeFile } from "node:fs/promises";
import { processProblemForBatch } from "../src/problems/batch.js";
import { getHumanReviewStatus, normalizeMiniAppSelection, type ProblemRecord, type TeacherTagEvidence } from "../src/problems/types.js";
import { validateProblem } from "../src/problems/validate.js";
import { reconcileProblemTags } from "../src/problems/tags.js";

interface ProblemIndex {
  schemaVersion: 1;
  updatedAt: string;
  problems: Array<{ problemId: string; revision: number; path: string; humanReviewDecision?: string; machineValidationStatus?: string; teacherReviewStatus?: string }>;
}
interface ReviewEntry {
  problemId: string;
  verdict: "approved" | "needs_revision" | "rejected" | "uncertain";
  primaryConcept: string;
  secondaryConcepts: string[];
  tags: string[];
  evidence: string[];
  variationReview: string;
  tagEvidence?: TeacherTagEvidence[];
  /** Explicit per-tag adjudication allows verified and candidate tags to coexist. */
  verifiedTags?: string[];
  candidateTags?: string[];
  excludedTags?: string[];
}
interface ReviewBatch {
  schemaVersion: 1; reviewId: string; reviewer: "ChatGPT"; reviewedAt: string;
  sourceRepository: string; sourceRevision: string; reviewedCount: number; problems: ReviewEntry[];
}

const files = (await readdir("reviews"))
  .filter((name) => /^chatgpt-teacher-review-.*-(?:batch-\d+|corrections-\d+)\.json$/.test(name)).sort();
const reviews = new Map<string, { entry: ReviewEntry; reviewedAt: string }>();
for (const name of files) {
  const batch = JSON.parse(await readFile(`reviews/${name}`, "utf8")) as ReviewBatch;
  if (batch.schemaVersion !== 1 || !batch.reviewId || batch.reviewer !== "ChatGPT"
      || batch.sourceRepository !== "zhangbin2025/weiqi-plm"
      || !/^[a-fA-F0-9]{40}$/.test(batch.sourceRevision)
      || !Number.isFinite(Date.parse(batch.reviewedAt))
      || batch.reviewedCount !== batch.problems.length) throw new Error(`invalid ChatGPT review batch: ${name}`);
  for (const entry of batch.problems) {
    if (!entry.problemId || !entry.primaryConcept || !Array.isArray(entry.tags)
        || !Array.isArray(entry.secondaryConcepts) || !Array.isArray(entry.evidence)
        || !entry.variationReview || !["approved", "needs_revision", "rejected", "uncertain"].includes(entry.verdict)) {
      throw new Error(`invalid teacher review entry in ${name}`);
    }
    const previous = reviews.get(entry.problemId);
    if (!previous || Date.parse(batch.reviewedAt) > Date.parse(previous.reviewedAt)) {
      reviews.set(entry.problemId, { entry, reviewedAt: batch.reviewedAt });
    }
  }
}

const indexPath = "problems/index.json";
const index = JSON.parse(await readFile(indexPath, "utf8")) as ProblemIndex;
if (index.schemaVersion !== 1 || !Array.isArray(index.problems)) throw new Error("unsupported problems index");
const seen = new Set<string>();
const failures: string[] = [];
const counts = { passed: 0, pending: 0, failed: 0, changed: 0, retained: 0, teacherApproved: 0, needsRevision: 0, uncertain: 0, teacherPending: 0 };
for (const item of index.problems) {
  if (!/^problems\/[a-zA-Z0-9_-]+\/v[1-9][0-9]*\.json$/.test(item.path) || seen.has(item.path)) {
    failures.push(`${item.problemId}: invalid or duplicate path ${item.path}`); continue;
  }
  seen.add(item.path);
  try {
    const original = await readFile(item.path, "utf8");
    const problem = normalizeMiniAppSelection(JSON.parse(original) as ProblemRecord);
    if (problem.problemId !== item.problemId || problem.revision !== item.revision) throw new Error("index identity mismatch");
    const teacher = reviews.get(problem.problemId);
    if (teacher) {
      const { entry, reviewedAt } = teacher;
      const status = entry.verdict === "approved" ? "approved"
        : entry.verdict === "needs_revision" ? "needs_revision"
          : entry.verdict === "rejected" ? "rejected" : "uncertain";
      const reviewedTags = [...new Set(entry.tags.map((tag) => tag.trim()).filter(Boolean))];
      const verifiedTags = [...new Set((entry.verifiedTags
        ?? (entry.verdict === "approved" ? reviewedTags : [])).map((tag) => tag.trim()).filter(Boolean))];
      const candidateTags = [...new Set((entry.candidateTags
        ?? (entry.verdict === "approved" ? [] : reviewedTags)).map((tag) => tag.trim()).filter(Boolean))];
      const excludedTags = [...new Set((entry.excludedTags ?? []).map((tag) => tag.trim()).filter(Boolean))];
      if (excludedTags.some((tag) => verifiedTags.includes(tag) || candidateTags.includes(tag))) {
        throw new Error("a teacher tag cannot be both excluded and verified/candidate");
      }
      if (verifiedTags.some((tag) => candidateTags.includes(tag))) {
        throw new Error("a teacher tag cannot be both verified and candidate");
      }
      if (status === "approved" && (!entry.primaryConcept.trim() || !verifiedTags.length)) {
        throw new Error("approved teacher review requires a primary concept and tags");
      }

      problem.teacherReview = {
        status, reviewedAt,
        findings: [
          `主旨棋理：${entry.primaryConcept}`,
          ...(entry.secondaryConcepts.length ? [`次要棋理/效果：${entry.secondaryConcepts.join("、")}`] : []),
          ...entry.evidence, entry.variationReview,
        ],
        verifiedTags,
        candidateTags,
        excludedTags,
        ...(entry.tagEvidence ? { tagEvidence: entry.tagEvidence.map((item) => ({ ...item })) } : {}),
      };
    } else {
      // The former 85-problem manifest only confirmed broad source puzzle types.
      // It is not accepted as fine-grained Go-concept teacher review.
      problem.teacherReview = {
        status: "pending",
        findings: ["等待 ChatGPT 按棋盘、正解和全部变化完成细粒度棋理审核；旧题型级记录不作为棋理标签依据。"],
        verifiedTags: [],
      };
    }
    // Only source provenance and the latest verified teacher labels enter rule assertions.
    // Candidate, withdrawn, and stale historical labels remain outside problem.tags.
    problem.tags = reconcileProblemTags(problem.tags, problem.teacherReview.verifiedTags);
    // Apply teacher tags before machine verification so every new concept gets
    // an explicit passed/failed/pending rule check in the same persisted record.
    // Legacy assessments that only recorded a predicted-label hit cannot remain
    // "good" after the stricter reasoning-evidence contract was introduced.
    const currentVerifiedTags = new Set(problem.teacherReview.verifiedTags);
    problem.modelAssessments = (problem.modelAssessments ?? [])
      .map((record) => ({
        ...record,
        assessments: record.assessments
          .filter((assessment) => currentVerifiedTags.has(assessment.tag))
          .map((assessment) =>
            assessment.status === "good" && (!assessment.modelEvidence?.trim() || !assessment.outputRef?.trim())
              ? { ...assessment, status: "unassessed" as const }
              : assessment,
          ),
      }))
      .filter((record) => record.assessments.length > 0);
    const result = processProblemForBatch(problem);
    if (result.errors.length) throw new Error(result.errors.join("; "));
    counts[result.machineStatus]++;
    if (getHumanReviewStatus(result.problem) === "retained") counts.retained++;
    if (result.problem.teacherReview.status === "approved") counts.teacherApproved++;
    else if (result.problem.teacherReview.status === "needs_revision") counts.needsRevision++;
    else if (result.problem.teacherReview.status === "uncertain") counts.uncertain++;
    else counts.teacherPending++;
    const updated = JSON.stringify(result.problem, null, 2) + "\n";
    if (updated !== original) { await writeFile(item.path, updated); counts.changed++; }
    item.humanReviewDecision = getHumanReviewStatus(result.problem);
    item.machineValidationStatus = result.machineStatus;
    item.teacherReviewStatus = result.problem.teacherReview.status;
  } catch (error) {
    failures.push(`${item.path}: ${error instanceof Error ? error.message : String(error)}`);
  }
}
if (counts.changed) {
  index.updatedAt = new Date().toISOString();
  await writeFile(indexPath, JSON.stringify(index, null, 2) + "\n");
}
process.stdout.write(`Processed ${index.problems.length}: passed=${counts.passed}, pending=${counts.pending}, failed=${counts.failed}, retained=${counts.retained}, teacherApproved=${counts.teacherApproved}, needsRevision=${counts.needsRevision}, uncertain=${counts.uncertain}, teacherPending=${counts.teacherPending}, changed=${counts.changed}.\n`);
if (failures.length) { for (const failure of failures) process.stderr.write(failure + "\n"); process.exitCode = 1; }
