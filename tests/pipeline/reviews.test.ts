import { describe, expect, it } from "vitest";
import { partitionProblemReviewRecords } from "../../src/pipeline/reviews.js";

describe("partitionProblemReviewRecords", () => {
  it("keeps only reviews for current indexed problems in the active set", () => {
    const records = [
      { problemId: "active-a", reviewId: "review-a" },
      { problemId: "orphan-b", reviewId: "review-b" },
      { problemId: "active-c", reviewId: "review-c" },
    ];
    const result = partitionProblemReviewRecords(records, new Set(["active-a", "active-c"]));
    expect(result.active.map((row) => row.problemId)).toEqual(["active-a", "active-c"]);
    expect(result.orphaned.map((row) => row.problemId)).toEqual(["orphan-b"]);
    expect(result.active[0]?.reviewId).toBe("review-a");
  });

  it("preserves all current review revisions without silently dropping duplicates", () => {
    const records = [
      { problemId: "active-a", reviewId: "review-old" },
      { problemId: "active-a", reviewId: "review-correction" },
    ];
    const result = partitionProblemReviewRecords(records, new Set(["active-a"]));
    expect(result.active.map((row) => row.reviewId)).toEqual(["review-old", "review-correction"]);
    expect(result.orphaned).toEqual([]);
  });
});
