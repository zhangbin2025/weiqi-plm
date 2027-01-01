import { describe, expect, it } from "vitest";
import { getHumanReviewStatus, type ProblemRecord } from "../../src/problems/types.js";
import { validateProblem } from "../../src/problems/validate.js";

const baseProblem: ProblemRecord = {
  schemaVersion: 1,
  problemId: "plm-test-001",
  revision: 1,
  createdAt: "2027-01-01T00:00:00.000Z",
  difficultyKyu: 15,
  tags: ["eye_making", "life_and_death"],
  designGoal: "Test a clear eye-making objective.",
  sgf: "(;GM[1]FF[4]SZ[9];B[cc];W[dd])",
  answer: {
    moves: ["ee"],
    explanation: "The move secures the eye point.",
  },
  variations: [],
  validation: {
    status: "passed",
    checks: [{ id: "sgf_parse", status: "passed" }],
  },
  teacherReview: {
    status: "approved",
    reviewedAt: "2027-01-01T00:01:00.000Z",
    findings: [],
    verifiedTags: ["eye_making"],
  },
  humanReview: {
    events: [],
  },
};

describe("problem records", () => {
  it("accepts a reviewed candidate without treating it as retained", () => {
    expect(validateProblem(baseProblem)).toEqual([]);
    expect(getHumanReviewStatus(baseProblem)).toBe("pending");
  });

  it("requires rule validation and teacher approval before retention", () => {
    const problem: ProblemRecord = {
      ...baseProblem,
      validation: { status: "pending", checks: [] },
      teacherReview: { status: "pending", findings: [], verifiedTags: [] },
      humanReview: {
        events: [{ decision: "retained", decidedAt: "2027-01-01T00:02:00.000Z" }],
      },
    };

    expect(validateProblem(problem)).toEqual(expect.arrayContaining([
      "a problem cannot be retained before rule validation passes",
      "a problem cannot be retained before teacher approval",
    ]));
    expect(getHumanReviewStatus(problem)).toBe("retained");
  });

  it("keeps discarded decisions in the record rather than deleting it", () => {
    const problem: ProblemRecord = {
      ...baseProblem,
      humanReview: {
        events: [{
          decision: "discarded",
          decidedAt: "2027-01-01T00:02:00.000Z",
          reason: "Ambiguous answer.",
        }],
      },
    };

    expect(validateProblem(problem)).toEqual([]);
    expect(getHumanReviewStatus(problem)).toBe("discarded");
  });
});
