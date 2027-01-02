import { getHumanReviewStatus, type ProblemRecord } from "../problems/types.js";
import type { TrainingSample } from "./types.js";

function validationAllowsTraining(problem: ProblemRecord): boolean {
  return problem.validation.status === "passed"
    || (problem.validation.status === "pending"
      && problem.validation.checks.length > 0
      && problem.validation.checks.every((check) =>
        check.status === "passed" || (check.status === "pending" && check.id.startsWith("tag:")),
      ));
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
    },
    target: {
      concept,
      moves: [...problem.answer.moves],
      explanation: problem.answer.explanation,
    },
    split: "unassigned",
  }));
}
