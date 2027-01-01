import { describe, expect, it } from "vitest";
import { parseSgfPosition, replaySgf } from "../../src/rules/sgf.js";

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

  it("rejects a move played out of turn in the root sequence", () => {
    expect(() => parseSgfPosition("(;GM[1]FF[4]SZ[9]PL[B];W[bb])"))
      .toThrow(/move order/);
  });
});
