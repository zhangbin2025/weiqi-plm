import { validateProblem } from "./validate.js";
import type { ProblemRecord, ProblemReviewEvent } from "./types.js";

type ProblemContent = Pick<
  ProblemRecord,
  "difficultyKyu" | "tags" | "designGoal" | "sgf" | "answer" | "variations"
>;

export function createNextRevision(
  previous: ProblemRecord,
  content: ProblemContent,
  createdAt: string,
): ProblemRecord {
  const next: ProblemRecord = {
    ...previous,
    ...content,
    revision: previous.revision + 1,
    supersedes: previous.revision,
    createdAt,
    validation: { status: "pending", checks: [] },
    teacherReview: { status: "pending", findings: [], verifiedTags: [] },
    humanReview: { events: [] },
  };
  const errors = validateProblem(next);
  if (errors.length) throw new Error(errors.join("; "));
  return next;
}

export function recordHumanDecision(
  problem: ProblemRecord,
  event: ProblemReviewEvent,
): ProblemRecord {
  const next: ProblemRecord = {
    ...problem,
    humanReview: {
      events: [...problem.humanReview.events, event],
    },
  };
  const errors = validateProblem(next);
  if (errors.length) throw new Error(errors.join("; "));
  return next;
}
