export type CheckStatus = "passed" | "failed" | "pending";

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
  decision: "retained" | "discarded";
  decidedAt: string;
  reason?: string;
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
    status: "pending" | "approved" | "needs_revision" | "rejected";
    reviewedAt?: string;
    findings: string[];
    verifiedTags: string[];
  };
  humanReview: {
    events: ProblemReviewEvent[];
  };
}

export function getHumanReviewStatus(
  problem: Pick<ProblemRecord, "humanReview">,
): "pending" | "retained" | "discarded" {
  return problem.humanReview.events.at(-1)?.decision ?? "pending";
}
