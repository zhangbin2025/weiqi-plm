import { getHumanReviewStatus, type ProblemRecord } from "../problems/types.js";
import type { TrainingSample } from "./types.js";

function validationAllowsTraining(problem: ProblemRecord): boolean {
  return problem.validation.checks.length > 0
    && problem.validation.checks
      .filter((check) => !check.id.startsWith("tag:"))
      .every((check) => check.status === "passed");
}

export function extractTrainingSamples(problem: ProblemRecord): TrainingSample[] {
  if (getHumanReviewStatus(problem) !== "retained") return [];
  if (!validationAllowsTraining(problem) || problem.teacherReview.status !== "approved") {
    return [];
  }

  return problem.teacherReview.verifiedTags.map((concept): TrainingSample => ({
    schemaVersion: 1,
    sampleId: `${problem.problemId}@${problem.revision}:${concept}`,
    source: {
      problemId: problem.problemId,
      revision: problem.revision,
    },
    input: {
      sgf: problem.sgf,
      difficultyKyu: problem.difficultyKyu,
      designGoal: problem.designGoal,
      variations: problem.variations.map((variation) => ({
        id: variation.id,
        purpose: variation.purpose,
        moves: [...variation.moves],
      })),
    },
    target: {
      concept,
      moves: [...problem.answer.moves],
      explanation: problem.answer.explanation,
      teacherEvidence: [...problem.teacherReview.findings],
      allVerifiedTags: [...problem.teacherReview.verifiedTags],
      tagEvidence: (problem.teacherReview.tagEvidence ?? [])
        .filter((item) => item.tag === concept)
        .map((item) => ({ ...item, moveIndices: [...item.moveIndices] })),
    },
    split: "unassigned",
  }));
}
