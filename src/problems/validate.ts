import { type ProblemRecord } from "./types.js";

const isTimestamp = (value: string): boolean =>
  Number.isFinite(Date.parse(value)) && /^\d{4}-\d{2}-\d{2}T/.test(value);

export function validateProblem(problem: ProblemRecord): string[] {
  const errors: string[] = [];
  if (problem.schemaVersion !== 1) errors.push("unsupported schemaVersion");
  if (!problem.problemId.trim()) errors.push("problemId is required");
  if (!Number.isInteger(problem.revision) || problem.revision < 1) errors.push("revision must be a positive integer");
  if (problem.supersedes !== undefined && (!Number.isInteger(problem.supersedes) || problem.supersedes < 1 || problem.supersedes >= problem.revision)) {
    errors.push("supersedes must reference an earlier revision");
  }
  if (!isTimestamp(problem.createdAt)) errors.push("createdAt must be an ISO timestamp");
  if (!Number.isInteger(problem.difficultyKyu) || problem.difficultyKyu < 1 || problem.difficultyKyu > 30) {
    errors.push("difficultyKyu must be an integer from 1 to 30");
  }
  if (problem.tags.length === 0 || problem.tags.some((tag) => !tag.trim())) errors.push("at least one non-empty tag is required");
  if (!problem.designGoal.trim()) errors.push("designGoal is required");
  if (!problem.sgf.trim() || !problem.sgf.includes("(;")) errors.push("sgf must contain an SGF game tree");
  if (problem.answer.moves.length === 0) errors.push("answer must contain at least one move");

  const hasBlockingRuleCheck = problem.validation.checks.some((check) =>
    check.status === "failed" || (check.status === "pending" && !check.id.startsWith("tag:")));
  if (problem.validation.status === "passed" && hasBlockingRuleCheck) {
    errors.push("validation cannot pass while a structural/legal rule check is pending or failed");
  }
  const checkIds = new Set<string>();
  for (const check of problem.validation.checks) {
    if (!check.id.trim()) errors.push("rule check id is required");
    if (checkIds.has(check.id)) errors.push(`duplicate rule check: ${check.id}`);
    checkIds.add(check.id);
  }
  if (problem.teacherReview.status !== "pending" && (!problem.teacherReview.reviewedAt || !isTimestamp(problem.teacherReview.reviewedAt))) {
    errors.push("completed teacher review requires reviewedAt");
  }
  if (problem.teacherReview.status === "approved" && problem.teacherReview.verifiedTags.length === 0) {
    errors.push("approved teacher review requires at least one verified Go-concept tag");
  }
  const verifiedTags = new Set<string>();
  for (const tag of problem.teacherReview.verifiedTags) {
    if (!problem.tags.includes(tag)) errors.push(`verified tag is not a problem tag: ${tag}`);
    if (verifiedTags.has(tag)) errors.push(`duplicate verified tag: ${tag}`);
    verifiedTags.add(tag);
  }
  const excludedTags = new Set<string>();
  for (const tag of problem.teacherReview.excludedTags ?? []) {
    if (!tag.trim()) errors.push("excluded tags must be non-empty");
    if (verifiedTags.has(tag) || (problem.teacherReview.candidateTags ?? []).includes(tag)) {
      errors.push(`excluded tag cannot also be verified or candidate: ${tag}`);
    }
    if (excludedTags.has(tag)) errors.push(`duplicate excluded tag: ${tag}`);
    excludedTags.add(tag);
  }
  const candidateTags = new Set<string>();
  for (const tag of problem.teacherReview.candidateTags ?? []) {
    if (!tag.trim()) errors.push("candidate tags must be non-empty");
    if (verifiedTags.has(tag)) errors.push(`candidate tag cannot also be verified: ${tag}`);
    if (candidateTags.has(tag)) errors.push(`duplicate candidate tag: ${tag}`);
    candidateTags.add(tag);
  }
  if (problem.teacherReview.status !== "pending" && problem.teacherReview.status !== "approved"
      && candidateTags.size === 0) {
    errors.push("non-approved completed teacher review requires candidateTags");
  }
  for (const item of problem.teacherReview.tagEvidence ?? []) {
    if (!verifiedTags.has(item.tag) && !candidateTags.has(item.tag)) {
      errors.push(`tag evidence references an unreviewed tag: ${item.tag}`);
    }
    if (!["primary", "supporting"].includes(item.role)) errors.push(`invalid tag evidence role: ${item.tag}`);
    if (!item.evidence.trim()) errors.push(`tag evidence requires an explanation: ${item.tag}`);
    const variation = problem.variations.find((candidate) => candidate.id === item.variationId);
    if (!variation) errors.push(`tag evidence references an unknown variation: ${item.variationId}`);
    if (!item.moveIndices.length || item.moveIndices.some((index) =>
      !Number.isInteger(index) || index < 0 || !variation || index >= variation.moves.length)) {
      errors.push(`tag evidence has invalid move indices: ${item.tag}`);
    }
    if ((item.opponentResponseMoveIndices ?? []).some((index) =>
      !Number.isInteger(index) || index < 0 || !variation || index >= variation.moves.length)) {
      errors.push(`tag evidence has invalid opponent response indices: ${item.tag}`);
    }
    if ((item.points ?? []).some((point) => !/^[a-s]{2}$/.test(point))) {
      errors.push(`tag evidence has invalid board points: ${item.tag}`);
    }
  }
  const tagEvidenceTags = (problem.teacherReview.tagEvidence ?? []).map((item) => item.tag);
  if (new Set(tagEvidenceTags).size !== tagEvidenceTags.length) errors.push("duplicate per-tag teacher evidence");
  if (problem.teacherReview.tagEvidence && problem.teacherReview.status === "approved"
      && verifiedTags.size !== tagEvidenceTags.length) {
    errors.push("approved tag evidence must cover every verified tag");
  }
  const modelAssessmentKeys = new Set<string>();
  for (const record of problem.modelAssessments ?? []) {
    if (!record.modelVersion.trim()) errors.push("model assessment requires modelVersion");
    if (!isTimestamp(record.assessedAt)) errors.push("model assessment requires an ISO assessedAt timestamp");
    const assessmentTags = new Set<string>();
    for (const assessment of record.assessments) {
      if (!verifiedTags.has(assessment.tag)) errors.push(`model assessment tag is not teacher-verified: ${assessment.tag}`);
      if (assessmentTags.has(assessment.tag)) errors.push(`duplicate model assessment tag: ${assessment.tag}`);
      assessmentTags.add(assessment.tag);
      if (!["good", "bad", "unassessed"].includes(assessment.status)) errors.push(`invalid model assessment status for tag: ${assessment.tag}`);
      if (assessment.status !== "unassessed" && !assessment.evidence?.trim()) errors.push(`model assessment requires evidence for ${assessment.tag}`);
      if (assessment.status === "good" && !assessment.modelEvidence?.trim()) {
        errors.push(`good assessment requires model-generated reasoning evidence for ${assessment.tag}`);
      }
      if (assessment.status === "good" && !assessment.outputRef?.trim()) {
        errors.push(`good assessment requires a traceable model output reference for ${assessment.tag}`);
      }
    }
    const key = `${record.modelVersion}@${record.assessedAt}`;
    if (modelAssessmentKeys.has(key)) errors.push(`duplicate model assessment record: ${key}`);
    modelAssessmentKeys.add(key);
  }
  let previousDecisionAt = "";
  for (const event of problem.humanReview.events) {
    if (!isTimestamp(event.decidedAt)) errors.push("human review decisions require ISO timestamps");
    if (previousDecisionAt && Date.parse(event.decidedAt) < Date.parse(previousDecisionAt)) errors.push("human review events must be chronological");
    previousDecisionAt = event.decidedAt;
  }
  return errors;
}
