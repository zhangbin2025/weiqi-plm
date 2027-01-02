import { describe, expect, it } from "vitest";
import { getHumanReviewStatus, normalizeMiniAppSelection, type ProblemRecord } from "../../src/problems/types.js";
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
  answer: { moves: ["ee"], explanation: "The move secures the eye point." },
  variations: [],
  validation: { status: "passed", checks: [{ id: "sgf_parse", status: "passed" }] },
  teacherReview: {
    status: "approved",
    reviewedAt: "2027-01-01T00:01:00.000Z",
    findings: [],
    verifiedTags: ["eye_making"],
  },
  humanReview: { events: [] },
};

describe("problem records", () => {

  it("treats a mini-app import as the user's selection without a second retention step", () => {
    const imported: ProblemRecord = {
      ...baseProblem,
      source: { provider: "weiqi-bot-builtin-library", reference: "lib://life-and-death/one", sourceProblemId: "one", title: "Source puzzle", puzzleType: "死活", difficulty: "15K", date: "2027-01-02", importedAt: "2027-01-02T00:00:00.000Z", answerRole: "correct" },
      humanReview: { events: [] },
    };
    const normalized = normalizeMiniAppSelection(imported);
    expect(getHumanReviewStatus(normalized)).toBe("retained");
    expect(normalized.humanReview.events[0]?.decidedAt).toBe(imported.source?.importedAt);
  });

  it("does not override an explicit discard or a non-mini-app source", () => {
    const discarded: ProblemRecord = {
      ...baseProblem,
      source: { provider: "weiqi-bot-builtin-library", reference: "lib://life-and-death/two", sourceProblemId: "two", title: "Source puzzle", puzzleType: "死活", difficulty: "15K", date: "2027-01-02", importedAt: "2027-01-02T00:00:00.000Z", answerRole: "correct" },
      humanReview: { events: [{ decision: "discarded", decidedAt: "2027-01-02T00:01:00.000Z" }] },
    };
    expect(getHumanReviewStatus(normalizeMiniAppSelection(discarded))).toBe("discarded");
    expect(normalizeMiniAppSelection(baseProblem)).toBe(baseProblem);
  });

  it("accepts an arbitrary ChatGPT-reviewed concept tag such as 挖", () => {
    const problem: ProblemRecord = {
      ...baseProblem,
      tags: [...baseProblem.tags, "挖"],
      teacherReview: { status: "approved", reviewedAt: "2027-01-02T00:00:00.000Z", findings: ["Teacher evidence"], verifiedTags: ["挖"] },
    };
    expect(validateProblem(problem)).toEqual([]);
  });

  it("validates per-tag evidence against the exact variation and move", () => {
    const problem: ProblemRecord = {
      ...baseProblem,
      variations: [{ id: "correct-1", purpose: "correct", moves: ["ee", "ff"] }],
      teacherReview: {
        ...baseProblem.teacherReview,
        tagEvidence: [{
          tag: "eye_making", role: "primary", variationId: "correct-1",
          moveIndices: [0], opponentResponseMoveIndices: [1],
          points: ["ee"], evidence: "The move creates a distinct eye point.",
        }],
      },
    };
    expect(validateProblem(problem)).toEqual([]);
    const invalid = {
      ...problem,
      teacherReview: {
        ...problem.teacherReview,
        tagEvidence: [{
          tag: "eye_making", role: "primary" as const, variationId: "missing",
          moveIndices: [4], points: ["zz"], evidence: "",
        }],
      },
    };
    expect(validateProblem(invalid)).toEqual(expect.arrayContaining([
      "tag evidence references an unknown variation: missing",
      "tag evidence has invalid move indices: eye_making",
      "tag evidence requires an explanation: eye_making",
      "tag evidence has invalid board points: eye_making",
    ]));
  });

  it("tracks model mastery only against teacher-verified dynamic knowledge tags", () => {
    const problem: ProblemRecord = {
      ...baseProblem,
      modelAssessments: [{
        modelVersion: "purpose-v4.2",
        assessedAt: "2027-01-02T00:00:00.000Z",
        assessments: [{
          tag: "eye_making",
          status: "good",
          evidence: "Reviewer checked the explanation against the teacher-confirmed concept.",
          modelEvidence: "The model explains how the move creates a distinct eye space and why the opponent cannot immediately destroy it.",
          outputRef: "predictions.jsonl#plm-test-001",
        }],
      }],
    };
    expect(validateProblem(problem)).toEqual([]);
  });

  it("rejects model mastery labels without teacher verification or evidence", () => {
    const problem: ProblemRecord = {
      ...baseProblem,
      modelAssessments: [{
        modelVersion: "purpose-v4.2",
        assessedAt: "2027-01-02T00:00:00.000Z",
        assessments: [
          { tag: "挖", status: "good" },
          { tag: "eye_making", status: "bad" },
        ],
      }],
    };
    expect(validateProblem(problem)).toEqual(expect.arrayContaining([
      "model assessment tag is not teacher-verified: 挖",
      "model assessment requires evidence for eye_making",
    ]));
  });

  it("preserves uncertain teacher review and candidate tags without promoting them to ground truth", () => {
    const problem: ProblemRecord = {
      ...baseProblem,
      tags: [...baseProblem.tags],
      teacherReview: {
        status: "uncertain",
        reviewedAt: "2027-01-02T00:00:00.000Z",
        findings: ["Local move fact is established; overall purpose remains uncertain."],
        verifiedTags: [],
        candidateTags: ["挖"],
      },
    };
    expect(validateProblem(problem)).toEqual([]);
  });

  it("rejects approved reviews without verified Go-concept tags", () => {
    const problem: ProblemRecord = {
      ...baseProblem,
      teacherReview: {
        status: "approved",
        reviewedAt: "2027-01-02T00:00:00.000Z",
        findings: [],
        verifiedTags: [],
      },
    };
    expect(validateProblem(problem)).toContain("approved teacher review requires at least one verified Go-concept tag");
  });

  it("accepts a reviewed candidate without treating it as retained", () => {
    expect(validateProblem(baseProblem)).toEqual([]);
    expect(getHumanReviewStatus(baseProblem)).toBe("pending");
  });

  it("keeps user retention independent from machine and teacher review gates", () => {
    const problem: ProblemRecord = {
      ...baseProblem,
      validation: { status: "pending", checks: [] },
      teacherReview: { status: "pending", findings: [], verifiedTags: [] },
      humanReview: {
        events: [{ decision: "retained", decidedAt: "2027-01-01T00:02:00.000Z" }],
      },
    };
    expect(validateProblem(problem)).toEqual([]);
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
