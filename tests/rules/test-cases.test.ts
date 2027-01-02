import { describe, expect, it } from "vitest";
import type { ProblemRecord } from "../../src/problems/types.js";
import { buildRuleRegressionCases } from "../../src/rules/test-cases.js";

function problem(decision: "retained" | "discarded" | "pending" = "retained"): ProblemRecord {
  return {
    schemaVersion: 1,
    problemId: "p1",
    revision: 1,
    createdAt: "2027-01-01T00:00:00.000Z",
    difficultyKyu: 15,
    tags: ["做眼"],
    designGoal: "Make an eye.",
    sgf: "(;GM[1]FF[4]SZ[9]PL[B])",
    answer: { moves: ["dd"], explanation: "Black creates an eye." },
    variations: [{ id: "correct-1", purpose: "correct", moves: ["dd", "ee"] }],
    validation: { status: "passed", checks: [{ id: "tag:做眼", status: "passed", evidence: "Created a true eye at ee." }] },
    teacherReview: {
      status: "approved",
      reviewedAt: "2027-01-01T00:01:00.000Z",
      findings: ["Teacher verified eye-making."],
      verifiedTags: ["做眼"],
      tagEvidence: [{
        tag: "做眼", role: "primary", variationId: "correct-1",
        moveIndices: [0], points: ["dd"], evidence: "The move creates a distinct eye point.",
      }],
    },
    humanReview: { events: decision === "pending" ? [] : [{ decision, decidedAt: "2027-01-01T00:02:00.000Z" }] },
  };
}

describe("teacher-positive rule regression cases", () => {
  it("exports replayable cases with teacher evidence and actual rule results", () => {
    const [row] = buildRuleRegressionCases([problem()]);
    expect(row).toMatchObject({
      caseId: "p1@1:做眼",
      caseType: "teacher-verified-positive",
      expected: { tagPresent: true },
      actual: { status: "passed", evidence: "Created a true eye at ee." },
      outcome: "passed",
      humanReviewStatus: "retained",
      evidenceScope: "tag-specific",
      input: { answerMoves: ["dd"], variations: [{ id: "correct-1", purpose: "correct", moves: ["dd", "ee"] }] },
    });
  });

  it("includes teacher-approved pending puzzles without retaining them", () => {
    const [row] = buildRuleRegressionCases([problem("pending")]);
    expect(row?.humanReviewStatus).toBe("pending");
    expect(row?.outcome).toBe("passed");
  });

  it("excludes problems explicitly discarded by the user", () => {
    expect(buildRuleRegressionCases([problem("discarded")])).toEqual([]);
  });

  it("marks missing tag verifiers as unsupported rather than passing them", () => {
    const unsupported = problem();
    unsupported.validation.checks = [];
    const [row] = buildRuleRegressionCases([unsupported]);
    expect(row?.actual.status).toBe("missing");
    expect(row?.outcome).toBe("unsupported");
  });
});
