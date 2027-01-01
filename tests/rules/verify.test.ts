import { describe, expect, it } from "vitest";
import { verifyProblemFacts } from "../../src/rules/verify.js";

describe("rule verification", () => {
  it("verifies an atari capture from the SGF board facts", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[bc][cb][dc]AW[cc]PL[B])",
      answer: { moves: ["cd"], explanation: "Black plays the last liberty and captures the white stone." },
      tags: ["atari", "capture"],
    });
    expect(result.status).toBe("passed");
    expect(result.checks.map((check) => check.id)).toEqual([
      "sgf_parse", "sgf_replay", "answer_legal", "tag:atari", "tag:capture",
    ]);
  });

  it("does not claim a rule concept is verified when no verifier exists", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B])",
      answer: { moves: ["dd"], explanation: "Test move." },
      tags: ["eye_making"],
    });
    expect(result.status).toBe("pending");
    expect(result.checks.at(-1)?.status).toBe("pending");
  });

  it("rejects an illegal suicide answer", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[bc][cb][dc][cd]PL[B])",
      answer: { moves: ["cc"], explanation: "Illegal move." },
      tags: ["capture"],
    });
    expect(result.status).toBe("failed");
    expect(result.checks.at(-1)?.id).toBe("answer_legal");
  });
});
