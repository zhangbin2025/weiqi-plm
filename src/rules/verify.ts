import type { ProblemRecord, RuleCheck } from "../problems/types.js";
import { parseSgfPosition, replaySgf } from "./sgf.js";
import { GoBoard, type Move, type Point, type StoneColor } from "./board.js";
import type { SgfPosition } from "./sgf.js";

type RuleConcept = "atari" | "doubleAtari" | "capture" | "connection" | "extension" | "escape"
  | "cutting" | "pressure" | "squeeze" | "contact" | "ko" | "snapback" | "jump" | "captureOrPressure";
const ruleConceptByTag = new Map<string, RuleConcept>([
  ["atari", "atari"], ["打吃", "atari"],
  ["双打", "doubleAtari"],
  ["capture", "capture"], ["提子", "capture"], ["直接提子", "capture"],
  ["connection", "connection"], ["连接", "connection"], ["延伸", "extension"],
  ["escape", "escape"], ["逃出", "escape"], ["长气", "escape"],
  ["cutting", "cutting"], ["切断", "cutting"], ["防止连接", "cutting"],
  ["紧气", "pressure"], ["挤", "squeeze"], ["靠", "contact"],
  ["打劫", "ko"], ["倒脱靴", "snapback"], ["二间跳", "jump"],
  ["收气", "captureOrPressure"],
]);
const isSourceMetadata = (tag: string): boolean =>
  tag === "imported_from_weiqi_bot" || tag.startsWith("source_type_")
  || tag.startsWith("source_rank_") || tag.startsWith("concept_");
const samePoint = (a: Point, b: Point): boolean => a.x === b.x && a.y === b.y;
const adjacent = (a: Point, b: Point): boolean =>
  Math.abs(a.x - b.x) + Math.abs(a.y - b.y) === 1;

function sameBoard(left: GoBoard, right: GoBoard): boolean {
  if (left.size !== right.size) return false;
  for (let y = 0; y < left.size; y++) {
    for (let x = 0; x < left.size; x++) {
      if (left.get({ x, y }) !== right.get({ x, y })) return false;
    }
  }
  return true;
}

function isSimpleKo(before: GoBoard, move: Move, after: GoBoard, captured: Point[]): boolean {
  if (captured.length !== 1) return false;
  const capturedPoint = captured[0];
  if (!capturedPoint) return false;
  const own = after.groupAt(move);
  if (own.stones.length !== 1 || own.liberties.length !== 1
      || !samePoint(own.liberties[0]!, capturedPoint)) return false;
  const opponent: StoneColor = move.color === "B" ? "W" : "B";
  try {
    const recapture = after.play({ ...capturedPoint, color: opponent });
    return recapture.captured.length === 1
      && samePoint(recapture.captured[0]!, move)
      && sameBoard(recapture.board, before);
  } catch {
    return false;
  }
}

function isTwoSpaceJump(board: GoBoard, move: Move): boolean {
  return board.groups(move.color).some((group) => group.stones.some((stone) => {
    if (stone.y === move.y && Math.abs(stone.x - move.x) === 2) {
      return board.get({ x: (stone.x + move.x) / 2, y: move.y }) === null;
    }
    if (stone.x === move.x && Math.abs(stone.y - move.y) === 2) {
      return board.get({ x: move.x, y: (stone.y + move.y) / 2 }) === null;
    }
    return false;
  }));
}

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
    let previousBoard: GoBoard | undefined;
    try {
      if (!variation.moves.length) throw new Error("variation has no moves");
      for (const coordinate of variation.moves) {
        if (!/^[a-s]{2}$/.test(coordinate)) throw new Error("invalid variation coordinate: " + coordinate);
        const before = branchBoard;
        const result = branchBoard.play({
          x: coordinate.charCodeAt(0) - 97,
          y: coordinate.charCodeAt(1) - 97,
          color: branchToPlay,
        });
        if (previousBoard && sameBoard(result.board, previousBoard)) {
          throw new Error("illegal immediate ko recapture");
        }
        previousBoard = before;
        branchBoard = result.board;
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
  let doubleAtariFacts = 0;
  let connectionFacts = 0;
  let extensionFacts = 0;
  let escapeFacts = 0;
  let cuttingFacts = 0;
  let pressureFacts = 0;
  let squeezeFacts = 0;
  let contactFacts = 0;
  let koFacts = 0;
  let snapbackFacts = 0;
  let jumpFacts = 0;
  let firstMove: Move | undefined;
  let firstMoveWasCaptured = false;
  let previousAnswerBoard: GoBoard | undefined;
  try {
    for (const [moveIndex, coordinate] of problem.answer.moves.entries()) {
      if (!/^[a-s]{2}$/.test(coordinate)) throw new Error("invalid answer coordinate: " + coordinate);
      const move: Move = {
        x: coordinate.charCodeAt(0) - 97,
        y: coordinate.charCodeAt(1) - 97,
        color: toPlay,
      };
      const enemy: StoneColor = toPlay === "B" ? "W" : "B";
      const enemyGroupsBefore = board.groups(enemy);
      const adjacentEnemyBefore = enemyGroupsBefore.filter((group) =>
        group.stones.some((stone) => adjacent(stone, move)));
      const endangeredFriendly = board.groups(toPlay).filter((group) =>
        group.liberties.length === 1 && samePoint(group.liberties[0]!, move));
      const jumpBefore = isTwoSpaceJump(board, move);
      const beforeMove = board;
      const result = board.play(move);
      if (previousAnswerBoard && sameBoard(result.board, previousAnswerBoard)) {
        throw new Error("illegal immediate ko recapture");
      }
      previousAnswerBoard = beforeMove;
      const reducedEnemyGroups = adjacentEnemyBefore.filter((group) => {
        const survivingStone = group.stones.find((stone) => result.board.get(stone) === enemy);
        if (!survivingStone) return false;
        const afterGroup = result.board.groupAt(survivingStone);
        return afterGroup.liberties.length < group.liberties.length;
      });
      captures += result.captured.length;
      if (endangeredFriendly.length > 0 && result.captured.length === 0
          && result.board.groupAt(move).liberties.length > 1) escapeFacts++;
      const adjacentEnemyAfter = result.board.groups(enemy).filter((group) =>
        group.stones.some((stone) => adjacent(stone, move)));
      const newAtariGroups = adjacentEnemyAfter.filter((group) => group.liberties.length === 1
        && enemyGroupsBefore.some((previous) => previous.liberties.length > 1
          && previous.stones.some((stone) => group.stones.some((afterStone) => samePoint(stone, afterStone)))));
      atariFacts += Math.max(result.atariGroupsBefore.length, newAtariGroups.length);
      if (newAtariGroups.length >= 2) doubleAtariFacts++;
      if (result.captured.length === 0 && adjacentEnemyBefore.length >= 2) cuttingFacts++;
      if (result.connectedGroupsBefore.length >= 2) connectionFacts++;
      if (result.connectedGroupsBefore.length === 1) extensionFacts++;
      if (reducedEnemyGroups.length > 0) pressureFacts++;
      if (reducedEnemyGroups.length >= 2) squeezeFacts++;
      if (adjacentEnemyBefore.length > 0) contactFacts++;
      if (jumpBefore) jumpFacts++;
      if (isSimpleKo(board, move, result.board, result.captured)) koFacts++;
      if (moveIndex === 1 && firstMove) {
        firstMoveWasCaptured = result.captured.some((point) => samePoint(point, firstMove!));
      }
      if (moveIndex === 2 && firstMoveWasCaptured && firstMove
          && samePoint(move, firstMove) && result.captured.length > 1) snapbackFacts++;
      if (moveIndex === 0) firstMove = move;
      board = result.board;
      toPlay = toPlay === "B" ? "W" : "B";
    }
    checks.push({ id: "answer_legal", status: "passed", evidence: `${problem.answer.moves.length} legal answer moves from the root position` });
  } catch (error) {
    checks.push({ id: "answer_legal", status: "failed", evidence: error instanceof Error ? error.message : String(error) });
    return { status: "failed", checks };
  }

  for (const tag of problem.tags) {
    if (isSourceMetadata(tag)) continue;
    const concept = ruleConceptByTag.get(tag);
    if (!concept) {
      checks.push({ id: `tag:${tag}`, status: "pending", evidence: "no dedicated rule verifier yet; teacher-approved sample remains eligible for dataset construction" });
      continue;
    }
    let passed = false;
    let evidence = "";
    switch (concept) {
      case "atari": passed = atariFacts > 0; evidence = `${atariFacts} adjacent groups were put in atari by the answer`; break;
      case "doubleAtari": passed = doubleAtariFacts > 0; evidence = `${doubleAtariFacts} answer moves put at least two distinct enemy groups in atari simultaneously`; break;
      case "capture": passed = captures > 0; evidence = `${captures} stones captured by the answer`; break;
      case "connection": passed = connectionFacts > 0; evidence = `${connectionFacts} answer moves joined at least two previously separate friendly groups`; break;
      case "extension": passed = extensionFacts > 0; evidence = `${extensionFacts} answer moves extended one existing friendly group without bridging two separate groups`; break;
      case "escape": passed = escapeFacts > 0; evidence = `${escapeFacts} moves extended a friendly group from one liberty to more than one without capturing`; break;
      case "cutting": passed = cuttingFacts > 0; evidence = `${cuttingFacts} moves were played adjacent to at least two distinct enemy groups without capturing`; break;
      case "pressure": passed = pressureFacts > 0; evidence = `${pressureFacts} answer moves reduced liberties of adjacent enemy groups`; break;
      case "squeeze": passed = squeezeFacts > 0; evidence = `${squeezeFacts} moves reduced liberties of at least two adjacent enemy groups at once`; break;
      case "contact": passed = contactFacts > 0; evidence = `${contactFacts} answer moves were played in direct contact with an enemy group`; break;
      case "ko": passed = koFacts > 0; evidence = `${koFacts} answer moves create a simple ko recapture shape`; break;
      case "snapback": passed = snapbackFacts > 0; evidence = `${snapbackFacts} answer sequences sacrifice a stone and immediately recapture a larger group`; break;
      case "jump": passed = jumpFacts > 0; evidence = `${jumpFacts} answer moves make a two-space jump from an existing friendly stone`; break;
      case "captureOrPressure": passed = captures > 0 || pressureFacts > 0; evidence = `${captures} stones captured; ${pressureFacts} moves reduced adjacent enemy liberties`; break;
    }
    checks.push({ id: `tag:${tag}`, status: passed ? "passed" : "failed", evidence });
  }
  if (checks.some((check) => check.status === "failed")) return { status: "failed", checks };
  // Unknown or not-yet-implemented concept verifiers are visible as pending
  // coverage, but do not invalidate legal SGF/answer replay or teacher-approved data.
  if (checks.some((check) => check.status === "pending")) {
    return { status: "pending", checks };
  }
  return { status: "passed", checks };
}
