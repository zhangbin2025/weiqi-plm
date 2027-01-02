import type { ProblemRecord } from "../problems/types.js";
import { parseSgfPosition, replaySgf } from "../rules/sgf.js";

const ROLES = new Set(["correct", "incorrect", "alternative"]);

export function toEvolutionV4Problem(
  problem: ProblemRecord,
  options: { includeAlternative?: boolean; includeIncorrect?: boolean } = {},
) {
  const position = parseSgfPosition(problem.sgf);
  const replayed = replaySgf(position);
  const stones: Array<{ x: number; y: number; color: "black" | "white" }> = [];
  for (let y = 0; y < position.size; y++) {
    for (let x = 0; x < position.size; x++) {
      const color = replayed.board.get({ x, y });
      if (color) stones.push({ x, y, color: color === "B" ? "black" : "white" });
    }
  }

  return {
    problemId: problem.problemId,
    boardSize: position.size,
    nextPlayer: replayed.toPlay === "B" ? "black" as const : "white" as const,
    stones,
    variations: problem.variations.filter((variation) =>
      variation.purpose === "correct"
      || (options.includeIncorrect && variation.purpose === "incorrect")
      || (options.includeAlternative && variation.purpose === "alternative"),
    ).map((variation) => {
      let color: "black" | "white" = replayed.toPlay === "B" ? "black" : "white";
      const moves = variation.moves.map((coordinate) => {
        if (coordinate === "" || coordinate === "tt") {
          const move = { kind: "pass" as const, color };
          color = color === "black" ? "white" : "black";
          return move;
        }
        if (!/^[a-s]{2}$/.test(coordinate)) {
          throw new Error(problem.problemId + ": invalid SGF variation coordinate " + coordinate);
        }
        const move = {
          kind: "play" as const,
          x: coordinate.charCodeAt(0) - 97,
          y: coordinate.charCodeAt(1) - 97,
          color,
        };
        if (move.x >= position.size || move.y >= position.size) {
          throw new Error(problem.problemId + ": variation coordinate outside board " + coordinate);
        }
        color = color === "black" ? "white" : "black";
        return move;
      });
      return {
        id: variation.id,
        // Only teacher/source-designated answer lines are evaluated. This role
        // selects the answer branch and is not encoded in the feature tensor.
        role: ROLES.has(variation.purpose) ? variation.purpose : "unknown",
        moves,
      };
    }),
  };
}
