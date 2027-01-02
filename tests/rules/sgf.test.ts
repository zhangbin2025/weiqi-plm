import { describe, expect, it } from "vitest";
import { parseSgfPosition, replaySgf } from "../../src/rules/sgf.js";
import { verifyProblemFacts } from "../../src/rules/verify.js";

describe("SGF rule input", () => {
  it("replays setup stones and alternating root-sequence moves", () => {
    const position = parseSgfPosition("(;GM[1]FF[4]SZ[9]AB[aa]PL[B];B[bb];W[cc])");
    const result = replaySgf(position);

    expect(result.board.get({ x: 0, y: 0 })).toBe("B");
    expect(result.board.get({ x: 1, y: 1 })).toBe("B");
    expect(result.board.get({ x: 2, y: 2 })).toBe("W");
    expect(result.toPlay).toBe("B");
  });

  it("keeps every child variation out of the initial puzzle position", () => {
    const position = parseSgfPosition("(;GM[1]FF[4]SZ[9]PL[B]AB[aa](;C[correct];B[bb])(;C[wrong];B[cc];W[dd]))");
    expect(position.moves).toEqual([]);
    expect(position.board.get({ x: 0, y: 0 })).toBe("B");
    expect(replaySgf(position).toPlay).toBe("B");
  });

  it("accumulates repeated AB/AW properties and verifies the resulting capture", () => {
    const sgf = "(;GM[1]FF[4]CA[UTF-8]SZ[9]PL[B]AW[fa]AB[ga]AW[fb]AB[gb]AW[hb]AB[fc]AW[gc]AW[fd]AB[gd]AW[hd])";
    const position = parseSgfPosition(sgf);
    expect(position.board.get({ x: 6, y: 2 })).toBe("W");
    expect(position.board.get({ x: 6, y: 3 })).toBe("B");
    const result = verifyProblemFacts({
      sgf,
      answer: { moves: ["hc"], explanation: "Black captures the white stone at gc." },
      tags: ["直接提子"],
    });
    expect(result.checks.find((check) => check.id === "tag:直接提子")).toMatchObject({
      status: "passed",
      evidence: "1 stones captured by the answer",
    });
  });

  it("rejects a move played out of turn in the root sequence", () => {
    expect(() => parseSgfPosition("(;GM[1]FF[4]SZ[9]PL[B];W[bb])"))
      .toThrow(/move order/);
  });
});
