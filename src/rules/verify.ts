import type { ProblemRecord, RuleCheck } from "../problems/types.js";
import { parseSgfPosition, replaySgf } from "./sgf.js";
import { GoBoard, type StoneColor } from "./board.js";
import type { SgfPosition } from "./sgf.js";

const supportedTags = new Set(["atari", "capture", "connection", "escape", "cutting"]);
const isSourceMetadata = (tag: string): boolean =>
  tag === "imported_from_weiqi_bot" || tag.startsWith("source_type_") || tag.startsWith("source_rank_") || tag.startsWith("concept_");

type VerifiableProblem = Pick<ProblemRecord, "sgf" | "answer" | "tags">
  & Partial<Pick<ProblemRecord, "variations">>;

export function verifyProblemFacts(problem: VerifiableProblem): {
  status: "passed" | "failed" | "pending";
  checks: RuleCheck[];
} {
  const checks: RuleCheck[] = [];
  let position: SgfPosition;
  try {
    position = parseSgfPosition(problem.sgf);
    checks.push({ id: "sgf_parse", status: "passed", evidence: `valid ${position.size}x${position.size} SGF root position; variations kept separate` });
  } catch (error) {
    checks.push({ id: "sgf_parse", status: "failed", evidence: error instanceof Error ? error.message : String(error) });
    return { status: "failed", checks };
  }

  let board: GoBoard;
  let toPlay: StoneColor;
  try {
    ({ board, toPlay } = replaySgf(position));
    checks.push({ id: "sgf_replay", status: "passed", evidence: `${position.moves.length} root-sequence moves replayed` });
  } catch (error) {
    checks.push({ id: "sgf_replay", status: "failed", evidence: error instanceof Error ? error.message : String(error) });
    return { status: "failed", checks };
  }

  const baseBoard = board;
  const baseToPlay = toPlay;
  for (const [index, variation] of (problem.variations ?? []).entries()) {
    let branchBoard = baseBoard;
    let branchToPlay = baseToPlay;
    try {
      if (!variation.moves.length) throw new Error("variation has no moves");
      for (const coordinate of variation.moves) {
        if (!/^[a-s]{2}$/.test(coordinate)) throw new Error("invalid variation coordinate: " + coordinate);
        branchBoard = branchBoard.play({
          x: coordinate.charCodeAt(0) - 97,
          y: coordinate.charCodeAt(1) - 97,
          color: branchToPlay,
        }).board;
        branchToPlay = branchToPlay === "B" ? "W" : "B";
      }
      checks.push({
        id: `variation:${variation.id || index + 1}:legal`,
        status: "passed",
        evidence: `${variation.moves.length} moves replayed independently from the root position (${variation.purpose})`,
      });
    } catch (error) {
      checks.push({
        id: `variation:${variation.id || index + 1}:legal`,
        status: "failed",
        evidence: error instanceof Error ? error.message : String(error),
      });
    }
  }
  if (checks.some((check) => check.status === "failed")) return { status: "failed", checks };

  if (!problem.answer.moves.length) {
    checks.push({ id: "answer_moves", status: "failed", evidence: "answer has no moves" });
    return { status: "failed", checks };
  }

  let captures = 0;
  let atariFacts = 0;
  let connectionFacts = 0;
  let escapeFacts = 0;
  let cuttingFacts = 0;
  try {
    for (const coordinate of problem.answer.moves) {
      if (!/^[a-s]{2}$/.test(coordinate)) throw new Error("invalid answer coordinate: " + coordinate);
      const move = {
        x: coordinate.charCodeAt(0) - 97,
        y: coordinate.charCodeAt(0) - 97,
        color: toPlay,
      };
      const endangeredFriendly = board.groups(toPlay).filter((group) => group.liberties.length === 1
        && group.liberties[0]?.x === move.x && group.liberties[0]?.y === move.y);
      const result = board.play(move);
      captures += result.captured.length;
      if (endangeredFriendly.length > 0 && result.captured.length === 0
        && result.board.groupAt(move).liberties.length > 1) escapeFacts++;
      const adjacentEnemyGroups = result.board.groups(toPlay === "B" ? "W" : "B").filter((group) =>
        group.stones.some((stone) => Math.abs(stone.x - move.x) + Math.abs(stone.y - move.y) === 1));
      atariFacts += Math.max(result.atariGroupsBefore.length, adjacentEnemyGroups.filter((group) => group.liberties.length === 1).length);
      if (result.captured.length === 0 && adjacentEnemyGroups.length >= 2) cuttingFacts++;
      if (result.connectedGroupsBefore.length >= 2) connectionFacts++;
      board = result.board;
      toPlay = toPlay === "B" ? "W" : "B";
    }
    checks.push({ id: "answer_legal", status: "passed", evidence: `${problem.answer.moves.length} legal answer moves from the root position` });
  } catch (error) {
    checks.push({ id: "answer_legal", status: "failed", evidence: error instanceof Error ? error.message : String(error) });
    return { status: "failed", checks };
  }

  let unsupported = false;
  for (const tag of problem.tags) {
    if (isSourceMetadata(tag)) continue;
    if (!supportedTags.has(tag)) {
      unsupported = true;
      checks.push({ id: `tag:${tag}`, status: "pending", evidence: "no dedicated rule verifier yet" });
    } else if (tag === "capture") {
      checks.push({ id: "tag:capture", status: captures > 0 ? "passed" : "failed", evidence: `${captures} stones captured by the answer` });
    } else if (tag === "atari") {
      checks.push({ id: "tag:atari", status: atariFacts > 0 ? "passed" : "failed", evidence: `${atariFacts} adjacent groups were in atari before the answer` });
    } else if (tag === "escape") {
      checks.push({ id: "tag:escape", status: escapeFacts > 0 ? "passed" : "failed", evidence: `${escapeFacts} moves extended a friendly group from one liberty to more than one without capturing` });
    } else if (tag === "cutting") {
      checks.push({ id: "tag:cutting", status: cuttingFacts > 0 ? "passed" : "failed", evidence: `${cuttingFacts} moves wedged between at least two distinct adjacent enemy groups without capturing` });
    } else if (tag === "connection") {
      checks.push({ id: "tag:connection", status: connectionFacts > 0 ? "passed" : "failed", evidence: `${connectionFacts} answer moves joined at least two previously separate friendly groups` });
    }
  }
  if (checks.some((check) => check.status === "failed")) return { status: "failed", checks };
  if (unsupported || checks.some((check) => check.status === "pending")) return { status: "pending", checks };
  return { status: "passed", checks };
}
