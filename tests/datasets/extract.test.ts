import { describe, expect, it } from "vitest";
import { extractTrainingSamples } from "../../src/datasets/extract.js";
import type { ProblemRecord } from "../../src/problems/types.js";

const problem: ProblemRecord = {
  schemaVersion: 1,
  problemId: "plm-dataset-001",
  revision: 1,
  createdAt: "2027-01-01T00:00:00.000Z",
  difficultyKyu: 15,
  tags: ["eye_making", "life_and_death"],
  designGoal: "Make an eye.",
  sgf: "(;GM[1]FF[4]SZ[9];B[cc])",
  answer: { moves: ["dd"], explanation: "Makes an eye." },
  variations: [],
  validation: { status: "passed", checks: [{ id: "sgf", status: "passed" }] },
  teacherReview: {
    status: "approved",
    reviewedAt: "2027-01-01T00:01:00.000Z",
    findings: [],
    verifiedTags: ["eye_making"],
  },
  humanReview: {
    events: [{ decision: "retained", decidedAt: "2027-01-01T00:02:00.000Z" }],
  },
};

describe("training sample extraction", () => {
  it("extracts only teacher-verified tags from retained problems", () => {
    const samples = extractTrainingSamples(problem);
    expect(samples).toHaveLength(1);
    expect(samples[0]?.target.concept).toBe("eye_making");
    expect(samples[0]?.split).toBe("unassigned");
    expect(samples[0]?.source).toEqual({ problemId: problem.problemId, revision: 1 });
  });

  it("does not treat a user's retain decision as a training label", () => {
    const pendingTeacher = {
      ...problem,
      teacherReview: { status: "pending" as const, findings: [], verifiedTags: [] },
    };
    expect(extractTrainingSamples(pendingTeacher)).toEqual([]);
  });

  it("does not extract discarded problems", () => {
    const discarded = {
      ...problem,
      humanReview: {
        events: [{
          decision: "discarded" as const,
          decidedAt: "2027-01-01T00:03:00.000Z",
        }],
      },
    };
    expect(extractTrainingSamples(discarded)).toEqual([]);
  });
});
