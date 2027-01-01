import { describe, expect, it } from "vitest";
import { createNextRevision, recordHumanDecision } from "../../src/problems/lifecycle.js";
import { getHumanReviewStatus } from "../../src/problems/types.js";
import type { ProblemRecord } from "../../src/problems/types.js";

const approvedProblem: ProblemRecord = {
  schemaVersion: 1,
  problemId: "plm-life-001",
  revision: 1,
  createdAt: "2027-01-01T00:00:00.000Z",
  difficultyKyu: 15,
  tags: ["eye_making"],
  designGoal: "Create an eye.",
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

describe("problem lifecycle", () => {
  it("starts every edited revision with fresh validation and reviews", () => {
    const next = createNextRevision(approvedProblem, {
      difficultyKyu: 14,
      tags: ["eye_making", "life_and_death"],
      designGoal: "Create two eyes.",
      sgf: "(;GM[1]FF[4]SZ[9];B[cc];W[dd])",
      answer: { moves: ["ee"], explanation: "Creates two eyes." },
      variations: [],
    }, "2027-01-02T00:00:00.000Z");

    expect(next.revision).toBe(2);
    expect(next.supersedes).toBe(1);
    expect(next.validation.status).toBe("pending");
    expect(next.teacherReview.status).toBe("pending");
    expect(next.humanReview.events).toEqual([]);
  });

  it("allows a user to retain a problem independently of machine and teacher approval", () => {
    expect(() => recordHumanDecision({
      ...approvedProblem,
      validation: { status: "pending", checks: [] },
      teacherReview: { status: "pending", findings: [], verifiedTags: [] },
      humanReview: { events: [] },
    }, {
      decision: "retained",
      decidedAt: "2027-01-01T00:03:00.000Z",
    })).toMatchObject({ humanReview: { events: [{ decision: "retained" }] } });
    expect(getHumanReviewStatus(recordHumanDecision({
      ...approvedProblem,
      validation: { status: "pending", checks: [] },
      teacherReview: { status: "pending", findings: [], verifiedTags: [] },
      humanReview: { events: [] },
    }, {
      decision: "retained",
      decidedAt: "2027-01-01T00:03:00.000Z",
    }))).toBe("retained");
  });

  it("appends review decisions without erasing earlier decisions", () => {
    const updated = recordHumanDecision(approvedProblem, {
      decision: "discarded",
      decidedAt: "2027-01-01T00:03:00.000Z",
      reason: "The teaching point is unclear.",
    });

    expect(updated.humanReview.events).toHaveLength(2);
    expect(updated.humanReview.events[0]?.decision).toBe("retained");
    expect(updated.humanReview.events[1]?.decision).toBe("discarded");
  });
});
