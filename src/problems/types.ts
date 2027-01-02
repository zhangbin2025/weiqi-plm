export type CheckStatus = "passed" | "failed" | "pending";
export type ModelKnowledgeStatus = "good" | "bad" | "unassessed";

export interface RuleCheck {
  id: string;
  status: CheckStatus;
  evidence?: string;
}

export interface ProblemVariation {
  id: string;
  purpose: string;
  moves: string[];
}

export interface ProblemReviewEvent {
  decision: "retained" | "discarded" | "voided";
  decidedAt: string;
  reason?: string;
}

export interface ModelKnowledgeAssessment {
  tag: string;
  status: ModelKnowledgeStatus;
  evidence?: string;
  /** Model-generated concept reasoning. A label hit alone is never mastery evidence. */
  modelEvidence?: string;
  outputRef?: string;
}

export interface ModelAssessmentRecord {
  modelVersion: string;
  assessedAt: string;
  assessments: ModelKnowledgeAssessment[];
}

export interface TeacherTagEvidence {
  tag: string;
  role: "primary" | "supporting";
  variationId: string;
  /** Zero-based move indices in the referenced variation. */
  moveIndices: number[];
  /** Zero-based opponent reply indices that the teacher considered. */
  opponentResponseMoveIndices?: number[];
  stateIndices?: number[];
  points?: string[];
  evidence: string;
  counterfactual?: string;
}

export interface ProblemRecord {
  schemaVersion: 1;
  problemId: string;
  revision: number;
  supersedes?: number;
  createdAt: string;
  difficultyKyu: number;
  tags: string[];
  designGoal: string;
  sgf: string;
  answer: {
    moves: string[];
    explanation: string;
  };
  variations: ProblemVariation[];
  validation: {
    status: CheckStatus;
    checks: RuleCheck[];
  };
  teacherReview: {
    status: "pending" | "approved" | "needs_revision" | "rejected" | "uncertain";
    reviewedAt?: string;
    findings: string[];
    verifiedTags: string[];
    /** Explicitly reviewed and ruled-out concepts; absence from verifiedTags alone is not a negative label. */
    excludedTags?: string[];
    /** Reviewed but not admitted as ground truth; never enters training. */
    candidateTags?: string[];
    /** Per-tag links to the exact variation and move evidence; absent on legacy reviews. */
    tagEvidence?: TeacherTagEvidence[];
  };
  /** Per-model performance on each teacher-verified knowledge point. Missing entries mean unassessed. */
  modelAssessments?: ModelAssessmentRecord[];
  humanReview: {
    events: ProblemReviewEvent[];
  };
  source?: {
    provider: string;
    reference: string;
    sourceProblemId: string;
    title: string;
    puzzleType: string;
    difficulty: string;
    date: string;
    importedAt: string;
    answerRole: "correct" | "unmarked";
  };
}

export function getHumanReviewStatus(
  problem: Pick<ProblemRecord, "humanReview">,
): "pending" | "retained" | "discarded" | "voided" {
  return problem.humanReview.events.at(-1)?.decision ?? "pending";
}

/**
 * A problem imported through the PLM mini-app is already user-selected:
 * pressing its import action is the retention decision. Older host writes may
 * omit the event, so restore that decision from trusted source provenance.
 * Explicit retained/discarded/voided events are never overwritten.
 */
export function normalizeMiniAppSelection(problem: ProblemRecord): ProblemRecord {
  if (problem.source?.provider !== "weiqi-bot-builtin-library" || problem.humanReview.events.length > 0) return problem;
  return { ...problem, humanReview: { events: [{ decision: "retained", decidedAt: problem.source.importedAt, reason: "用户通过 PLM 小程序主动提交来源题目；提交即代表已筛选。" }] } };
}
