import { describe, expect, it } from "vitest";
import type { ProblemRecord } from "../../src/problems/types.js";
import { validateProblem } from "../../src/problems/validate.js";

function problemWithAssessment(modelEvidence?: string): ProblemRecord {
  return {
    schemaVersion: 1,
    problemId: "test-problem",
    revision: 1,
    createdAt: "2027-01-02T00:00:00.000Z",
    difficultyKyu: 13,
    tags: ["做眼"],
    designGoal: "验证模型是否真正理解做眼。",
    sgf: "(;GM[1]SZ[9])",
    answer: { moves: ["aa"], explanation: "做眼" },
    variations: [],
    validation: { status: "passed", checks: [] },
    teacherReview: {
      status: "approved",
      reviewedAt: "2027-01-02T00:00:00.000Z",
      findings: ["教师确认做眼"],
      verifiedTags: ["做眼"],
    },
    modelAssessments: [{
      modelVersion: "test-model",
      assessedAt: "2027-01-02T00:00:00.000Z",
      assessments: [{
        tag: "做眼",
        status: "good",
        evidence: "预测标签与教师标签一致。",
        ...(modelEvidence ? { modelEvidence } : {}),
        outputRef: "predictions.jsonl#test-problem",
      }],
    }],
    humanReview: { events: [] },
  };
}

describe("model understanding evidence", () => {
  it("rejects good when the model did not provide its own concept reasoning", () => {
    expect(validateProblem(problemWithAssessment())).toContain(
      "good assessment requires model-generated reasoning evidence for 做眼",
    );
  });

  it("accepts good only when model reasoning and a traceable output are present", () => {
    expect(validateProblem(problemWithAssessment("模型指出该点填补本方眼位，并验证后续对手应手无法破坏两眼。"))).toEqual([]);
  });
});
