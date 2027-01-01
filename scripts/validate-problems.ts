import { readFile, writeFile } from "node:fs/promises";
import { processProblemForBatch } from "../src/problems/batch.js";
import { getHumanReviewStatus, type ProblemRecord } from "../src/problems/types.js";
import { validateProblem } from "../src/problems/validate.js";

interface ProblemIndex {
  schemaVersion: 1;
  updatedAt: string;
  problems: Array<{
    problemId: string;
    revision: number;
    path: string;
    humanReviewDecision?: string;
    machineValidationStatus?: string;
    teacherReviewStatus?: string;
  }>;
}

const reviewManifest = JSON.parse(await readFile("reviews/chatgpt-teacher-review-2027-01-02.json", "utf8")) as {
  reviewedAt: string;
  approvedProblemIds: string[];
  needsRevisionProblemIds: string[];
  findingsByPuzzleType: Record<string, string>;
  verifiedTagsByProblemId?: Record<string, string[]>;
  findingsByProblemId?: Record<string, string>;
  needsRevisionFinding: string;
};
const approvedIds = new Set(reviewManifest.approvedProblemIds);
const needsRevisionIds = new Set(reviewManifest.needsRevisionProblemIds);

const indexPath = "problems/index.json";
const index = JSON.parse(await readFile(indexPath, "utf8")) as ProblemIndex;
if (index.schemaVersion !== 1 || !Array.isArray(index.problems)) {
  throw new Error("problems/index.json has an unsupported schema");
}
const seenPaths = new Set<string>();
const failures: string[] = [];
const counts = { passed: 0, pending: 0, failed: 0, changed: 0, retained: 0, teacherApproved: 0, needsRevision: 0 };
for (const entry of index.problems) {
  if (!/^problems\/[a-zA-Z0-9_-]+\/v[1-9][0-9]*\.json$/.test(entry.path)) {
    failures.push(`${entry.problemId}: invalid index path ${entry.path}`);
    continue;
  }
  if (seenPaths.has(entry.path)) {
    failures.push(`${entry.problemId}: duplicate index path ${entry.path}`);
    continue;
  }
  seenPaths.add(entry.path);
  try {
    const original = await readFile(entry.path, "utf8");
    const problem = JSON.parse(original) as ProblemRecord;
    if (problem.problemId !== entry.problemId || problem.revision !== entry.revision) {
      throw new Error("index identity does not match problem record");
    }

    // The source provider is written only by the explicit PLM "收录" action.
    // Backfill that user curation event for historical imports. ChatGPT review
    // decisions are applied only for IDs explicitly listed in the review manifest.
    if (problem.source?.provider === "weiqi-bot-builtin-library") {
      const conceptTag = sourceConceptTag(problem.source.puzzleType);
      if (conceptTag && !problem.tags.includes(conceptTag)) problem.tags.push(conceptTag);
    }
    if (problem.source?.provider === "weiqi-bot-builtin-library" && problem.humanReview.events.length === 0) {
      problem.humanReview = {
        events: [{
          decision: "retained",
          decidedAt: problem.source.importedAt,
          reason: "用户在 PLM 中明确收录来源题目。",
        }],
      };
    }

    const result = processProblemForBatch(problem);
    if (result.errors.length) {
      failures.push(`${entry.path}: ${result.errors.join("; ")}`);
      continue;
    }
    if (needsRevisionIds.has(result.problem.problemId)) {
      result.problem.teacherReview = {
        status: "needs_revision",
        findings: [reviewManifest.needsRevisionFinding],
        verifiedTags: [],
      };
    } else if (approvedIds.has(result.problem.problemId)) {
      const reviewedTags = reviewManifest.verifiedTagsByProblemId?.[result.problem.problemId]
        ?? result.problem.teacherReview.verifiedTags;
      if (result.machineStatus === "passed"
          && result.problem.source?.answerRole === "correct"
          && reviewedTags.length > 0) {
        for (const tag of reviewedTags) {
          if (!result.problem.tags.includes(tag)) result.problem.tags.push(tag);
        }
        result.problem.teacherReview = {
          status: "approved",
          reviewedAt: reviewManifest.reviewedAt,
          findings: [reviewManifest.findingsByProblemId?.[result.problem.problemId]
            ?? reviewManifest.findingsByPuzzleType[result.problem.source.puzzleType]
            ?? "ChatGPT逐题审核已确认对应棋理标签。"],
          verifiedTags: reviewedTags,
        };
      } else {
        result.problem.teacherReview = {
          status: "pending",
          findings: ["ChatGPT暂不批准：来源答案角色、基础题型或机器事实核验未满足审核条件。"],
          verifiedTags: [],
        };
      }
    }

    const reviewErrors = validateProblem(result.problem);
    if (reviewErrors.length) {
      failures.push(`${entry.path}: ${reviewErrors.join("; ")}`);
      continue;
    }

    counts[result.machineStatus]++;
    if (getHumanReviewStatus(result.problem) === "retained") counts.retained++;
    if (result.problem.teacherReview.status === "approved") counts.teacherApproved++;
    if (result.problem.teacherReview.status === "needs_revision") counts.needsRevision++;
    const updated = JSON.stringify(result.problem, null, 2) + "\n";
    if (updated !== original) {
      await writeFile(entry.path, updated);
      counts.changed++;
    }
    entry.humanReviewDecision = getHumanReviewStatus(result.problem);
    entry.machineValidationStatus = result.machineStatus;
    entry.teacherReviewStatus = result.problem.teacherReview.status;
  } catch (error) {
    failures.push(`${entry.path}: ${error instanceof Error ? error.message : String(error)}`);
  }
}
if (counts.changed > 0) {
  index.updatedAt = new Date().toISOString();
  await writeFile(indexPath, JSON.stringify(index, null, 2) + "\n");
}
process.stdout.write(
  `Processed ${index.problems.length} indexed problems: `
  + `passed=${counts.passed}, pending=${counts.pending}, failed=${counts.failed}, `
  + `retained=${counts.retained}, changed=${counts.changed}.\n`,
);
if (failures.length) {
  for (const failure of failures) process.stderr.write(failure + "\n");
  process.exitCode = 1;
}
