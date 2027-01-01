import { getHumanReviewStatus, type ProblemRecord } from "./types.js";

const isTimestamp = (value: string): boolean =>
  Number.isFinite(Date.parse(value)) && /^\d{4}-\d{2}-\d{2}T/.test(value);

export function validateProblem(problem: ProblemRecord): string[] {
  const errors: string[] = [];

  if (problem.schemaVersion !== 1) errors.push("unsupported schemaVersion");
  if (!problem.problemId.trim()) errors.push("problemId is required");
  if (!Number.isInteger(problem.revision) || problem.revision < 1) {
    errors.push("revision must be a positive integer");
  }
  if (problem.supersedes !== undefined &&
      (!Number.isInteger(problem.supersedes) ||
       problem.supersedes < 1 ||
       problem.supersedes >= problem.revision)) {
    errors.push("supersedes must reference an earlier revision");
  }
  if (!isTimestamp(problem.createdAt)) errors.push("createdAt must be an ISO timestamp");
  if (!Number.isInteger(problem.difficultyKyu) ||
      problem.difficultyKyu < 1 ||
      problem.difficultyKyu > 30) {
    errors.push("difficultyKyu must be an integer from 1 to 30");
  }
  if (problem.tags.length === 0 || problem.tags.some((tag) => !tag.trim())) {
    errors.push("at least one non-empty tag is required");
  }
  if (!problem.designGoal.trim()) errors.push("designGoal is required");
  if (!problem.sgf.trim() || !problem.sgf.includes("(;")) {
    errors.push("sgf must contain an SGF game tree");
  }
  if (problem.answer.moves.length === 0) errors.push("answer must contain at least one move");
  if (!problem.answer.explanation.trim()) errors.push("answer explanation is required");

  if (problem.validation.status === "passed"
      && problem.validation.checks.some((check) => check.status !== "passed")) {
    errors.push("validation cannot pass while a rule check is pending or failed");
  }
  const checkIds = new Set<string>();
  for (const check of problem.validation.checks) {
    if (!check.id.trim()) errors.push("rule check id is required");
    if (checkIds.has(check.id)) errors.push(`duplicate rule check: ${check.id}`);
    checkIds.add(check.id);
    if (check.status === "failed" && problem.validation.status === "passed") {
      errors.push("validation cannot pass while a rule check has failed");
    }
  }

  if (problem.teacherReview.status === "approved" &&
      (!problem.teacherReview.reviewedAt ||
       !isTimestamp(problem.teacherReview.reviewedAt))) {
    errors.push("approved teacher review requires reviewedAt");
  }
  const verifiedTags = new Set<string>();
  for (const tag of problem.teacherReview.verifiedTags) {
    if (!problem.tags.includes(tag)) errors.push(`verified tag is not a problem tag: ${tag}`);
    if (verifiedTags.has(tag)) errors.push(`duplicate verified tag: ${tag}`);
    verifiedTags.add(tag);
  }

  let previousDecisionAt = "";
  for (const event of problem.humanReview.events) {
    if (!isTimestamp(event.decidedAt)) {
      errors.push("human review decisions require ISO timestamps");
    }
    if (previousDecisionAt && Date.parse(event.decidedAt) < Date.parse(previousDecisionAt)) {
      errors.push("human review events must be chronological");
    }
    previousDecisionAt = event.decidedAt;
  }

  const humanStatus = getHumanReviewStatus(problem);
  if (humanStatus === "retained") {
    if (problem.validation.status !== "passed") {
      errors.push("a problem cannot be retained before rule validation passes");
    }
    if (problem.teacherReview.status !== "approved") {
      errors.push("a problem cannot be retained before teacher approval");
    }
  }

  return errors;
}
