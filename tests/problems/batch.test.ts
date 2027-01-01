import { describe, expect, it } from "vitest";
import { processProblemForBatch } from "../../src/problems/batch.js";
import type { ProblemRecord } from "../../src/problems/types.js";

function problem(tag: string): ProblemRecord {
  return {
    schemaVersion: 1,
    problemId: "plm-test-batch",
    revision: 1,
    createdAt: "2027-01-01T00:00:00.000Z",
    difficultyKyu: 15,
    tags: [tag],
    designGoal: "Verify a supplied answer against the SGF position.",
    sgf: "(;GM[1]FF[4]SZ[9]AB[bc][cb][dc]AW[cc]PL[B])",
    answer: { moves: ["cd"], explanation: "Black captures the white stone." },
    variations: [],
    validation: { status: "pending", checks: [] },
    teacherReview: { status: "pending", findings: [], verifiedTags: [] },
    humanReview: { events: [] },
  };
}

describe("daily problem batch", () => {
  it("persists machine checks for pending imports without teacher approval", () => {
    const result = processProblemForBatch(problem("capture"));
    expect(result.machineStatus, JSON.stringify(result.problem.validation.checks)).toBe("passed");
    expect(result.problem.validation.status).toBe("passed");
    expect(result.problem.validation.checks.map((check) => check.id)).toContain("tag:capture");
    expect(result.problem.teacherReview.status).toBe("pending");
    expect(result.problem.teacherReview.verifiedTags).toEqual([]);
  });

  it("keeps unsupported concepts pending rather than inventing a verified label", () => {
    const result = processProblemForBatch(problem("eye_making"));
    expect(result.machineStatus).toBe("pending");
    expect(result.problem.validation.status).toBe("pending");
    expect(result.problem.validation.checks.find((check) => check.id === "tag:eye_making")?.status)
      .toBe("pending");
    expect(result.problem.teacherReview.verifiedTags).toEqual([]);
  });
});
