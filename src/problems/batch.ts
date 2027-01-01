import { validateProblem } from "./validate.js";
import type { ProblemRecord } from "./types.js";
import { verifyProblemFacts } from "../rules/verify.js";

export interface ProblemBatchResult {
  problem: ProblemRecord;
  errors: string[];
  machineStatus: "passed" | "failed" | "pending";
}

export function processProblemForBatch(problem: ProblemRecord): ProblemBatchResult {
  const verification = verifyProblemFacts(problem);
  const updated: ProblemRecord = {
    ...problem,
    validation: {
      status: verification.status,
      checks: verification.checks,
    },
  };
  return {
    problem: updated,
    errors: validateProblem(updated),
    machineStatus: verification.status,
  };
}
