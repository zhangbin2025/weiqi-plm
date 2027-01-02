import { describe, expect, it } from "vitest";
import { toEvolutionV4Problem } from "../../src/comparison/evolution-v4-input.js";
import type { ProblemRecord } from "../../src/problems/types.js";

describe("Evolution V4 comparison input", () => {
  it("uses only the selected answer line and excludes teacher labels", () => {
    const problem = {
      problemId: "v4-input-fixture",
      revision: 1,
      sgf: "(;SZ[9]PL[B]AB[aa]AW[bb])",
      variations: [
        { id: "answer", purpose: "correct", moves: ["cc", "dd"] },
        { id: "alternative", purpose: "alternative", moves: ["gg", "hh"] },
        { id: "failed", purpose: "incorrect", moves: ["ee", "ff"] },
      ],
      tags: ["做眼"],
      teacherReview: { status: "approved", verifiedTags: ["做眼"], findings: ["teacher-only"] },
    } as unknown as ProblemRecord;

    const input = toEvolutionV4Problem(problem);
    expect(input.variations).toHaveLength(1);
    expect(input.variations[0]?.id).toBe("answer");
    const trainingInput = toEvolutionV4Problem(problem, { includeAlternative: true });
    expect(trainingInput.variations.map((variation) => variation.id)).toEqual(["answer", "alternative"]);
    const allReviewedBranches = toEvolutionV4Problem(problem, { includeAlternative: true, includeIncorrect: true });
    expect(allReviewedBranches.variations.map((variation) => variation.id)).toEqual(["answer", "alternative", "failed"]);
    expect(allReviewedBranches.variations[2]?.role).toBe("incorrect");
    expect(input.variations[0]?.moves).toEqual([
      { kind: "play", x: 2, y: 2, color: "black" },
      { kind: "play", x: 3, y: 3, color: "white" },
    ]);
    expect(JSON.stringify(input)).not.toContain("做眼");
    expect(JSON.stringify(input)).not.toContain("teacher-only");
    expect(input.stones).toEqual([
      { x: 0, y: 0, color: "black" },
      { x: 1, y: 1, color: "white" },
    ]);
  });
});
