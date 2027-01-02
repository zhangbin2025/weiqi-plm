import type { ProblemRecord, RuleCheck } from "../problems/types.js";
import { parseSgfPosition, replaySgf } from "./sgf.js";
import { GoBoard, type Move, type Point, type StoneColor } from "./board.js";
import type { SgfPosition } from "./sgf.js";

type RuleConcept = "atari" | "doubleAtari" | "capture" | "connection" | "extension" | "escape"
  | "cutting" | "pressure" | "squeeze" | "contact" | "ko" | "snapback" | "jump" | "captureOrPressure" | "eyeMaking"
  | "sacrifice" | "sacrificeCapture" | "sacrificeConnection" | "sacrificeAtari" | "sequentialAtari" | "smallKnight" | "threeSpaceJump" | "tigerMouth" | "peep" | "smallPoint" | "hane" | "eyeBreaking";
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
  ["弃子", "sacrifice"], ["弃子换取提子", "sacrificeCapture"],
  ["弃子换取连接", "sacrificeConnection"], ["弃子引征", "sacrificeAtari"],
  ["连环打吃", "sequentialAtari"], ["小飞", "smallKnight"], ["三间跳", "threeSpaceJump"],
  ["做眼", "eyeMaking"], ["eye_making", "eyeMaking"], ["破眼", "eyeBreaking"], ["eye_breaking", "eyeBreaking"],
  ["虎", "tigerMouth"], ["虎口", "tigerMouth"], ["刺", "peep"], ["尖", "smallPoint"], ["小尖", "smallPoint"], ["扳", "hane"],
]);
const isSourceMetadata = (tag: string): boolean =>
  tag === "imported_from_weiqi_bot" || tag.startsWith("source_type_")
  || tag.startsWith("source_rank_") || tag.startsWith("concept_");
const samePoint = (a: Point, b: Point): boolean => a.x === b.x && a.y === b.y;
const adjacent = (a: Point, b: Point): boolean =>
  Math.abs(a.x - b.x) + Math.abs(a.y - b.y) === 1;

type SinglePointEyeStatus = "true_eye" | "false_eye";

function singlePointEyeMap(board: GoBoard, color: StoneColor): Map<string, SinglePointEyeStatus> {
  const enemy: StoneColor = color === "B" ? "W" : "B";
  const result = new Map<string, SinglePointEyeStatus>();
  for (let y = 0; y < board.size; y++) {
    for (let x = 0; x < board.size; x++) {
      const point = { x, y };
      if (board.get(point) !== null) continue;
      const orthogonal = [
        { x: x - 1, y }, { x: x + 1, y },
        { x, y: y - 1 }, { x, y: y + 1 },
      ];
      if (orthogonal.some((next) => board.isOnBoard(next) && board.get(next) !== color)) continue;
      const adjacentGroups = new Set<string>();
      for (const next of orthogonal) {
        if (!board.isOnBoard(next) || board.get(next) !== color) continue;
        const group = board.groupAt(next);
        const groupKey = group.stones
          .map((stone) => `${stone.x},${stone.y}`)
          .sort()
          .join("|");
        if (groupKey) adjacentGroups.add(groupKey);
      }
      // A shared eye between separate friendly groups is not counted as either group's eye.
      if (adjacentGroups.size !== 1) continue;
      const diagonals = [
        { x: x - 1, y: y - 1 }, { x: x + 1, y: y - 1 },
        { x: x - 1, y: y + 1 }, { x: x + 1, y: y + 1 },
      ];
      const enemyDiagonals = diagonals.filter((next) =>
        board.isOnBoard(next) && board.get(next) === enemy).length;
      const onEdge = x === 0 || y === 0 || x === board.size - 1 || y === board.size - 1;
      const falseThreshold = onEdge ? 1 : 2;
      result.set(`${x},${y}`, enemyDiagonals >= falseThreshold ? "false_eye" : "true_eye");
    }
  }
  return result;
}

function createdTrueEyes(
  before: Map<string, SinglePointEyeStatus>,
  after: Map<string, SinglePointEyeStatus>,
): Point[] {
  const created: Point[] = [];
  for (const [key, status] of after) {
    if (status !== "true_eye" || before.get(key) === "true_eye") continue;
    const [x, y] = key.split(",").map(Number);
    created.push({ x: x ?? 0, y: y ?? 0 });
  }
  return created;
}

function destroyedTrueEyes(
  before: Map<string, SinglePointEyeStatus>,
  after: Map<string, SinglePointEyeStatus>,
  afterBoard: GoBoard,
): Point[] {
  const destroyed: Point[] = [];
  for (const [key, status] of before) {
    if (status !== "true_eye" || after.get(key) === "true_eye") continue;
    const [x, y] = key.split(",").map(Number);
    const point = { x: x ?? 0, y: y ?? 0 };
    // A legal invasion cannot occupy a true eye directly; count only empty points
    // whose eye status was broken by changing the surrounding shape.
    if (afterBoard.get(point) === null) destroyed.push(point);
  }
  return destroyed;
}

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

function isSmallKnightMove(board: GoBoard, move: Move): boolean {
  return board.groups(move.color).some((group) => group.stones.some((stone) => {
    const dx = Math.abs(stone.x - move.x);
    const dy = Math.abs(stone.y - move.y);
    return (dx === 2 && dy === 1) || (dx === 1 && dy === 2);
  }));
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

function isThreeSpaceJump(board: GoBoard, move: Move): boolean {
  return board.groups(move.color).some((group) => group.stones.some((stone) => {
    if (stone.y === move.y && Math.abs(stone.x - move.x) === 3) {
      const direction = Math.sign(move.x - stone.x);
      return board.get({ x: stone.x + direction, y: move.y }) === null
        && board.get({ x: stone.x + direction * 2, y: move.y }) === null;
    }
    if (stone.x === move.x && Math.abs(stone.y - move.y) === 3) {
      const direction = Math.sign(move.y - stone.y);
      return board.get({ x: move.x, y: stone.y + direction }) === null
        && board.get({ x: move.x, y: stone.y + direction * 2 }) === null;
    }
    return false;
  }));
}

function isTigerMouthMove(board: GoBoard, move: Move): boolean {
  const enemy: StoneColor = move.color === "B" ? "W" : "B";
  const diagonalFriendly = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
    .map(([dx, dy]) => ({ x: move.x + dx!, y: move.y + dy! }))
    .filter((point) => board.isOnBoard(point) && board.get(point) === move.color).length;
  const orthogonalEnemy = [[-1, 0], [1, 0], [0, -1], [0, 1]]
    .map(([dx, dy]) => ({ x: move.x + dx!, y: move.y + dy! }))
    .filter((point) => board.isOnBoard(point) && board.get(point) === enemy).length;
  return diagonalFriendly >= 2 && orthogonalEnemy >= 1;
}

function isPeepMove(board: GoBoard, move: Move): boolean {
  const enemy: StoneColor = move.color === "B" ? "W" : "B";
  const oppositePairs = [
    [{ x: move.x - 1, y: move.y }, { x: move.x + 1, y: move.y }],
    [{ x: move.x, y: move.y - 1 }, { x: move.x, y: move.y + 1 }],
  ];
  return oppositePairs.some(([first, second]) => {
    if (!first || !second || !board.isOnBoard(first) || !board.isOnBoard(second)
        || board.get(first) !== enemy || board.get(second) !== enemy) return false;
    const firstGroup = board.groupAt(first).stones;
    const secondGroup = board.groupAt(second).stones;
    return !firstGroup.every((stone) => secondGroup.some((candidate) => samePoint(stone, candidate)));
  });
}

function isSmallPointMove(board: GoBoard, move: Move): boolean {
  const diagonalFriendly = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
    .map(([dx, dy]) => ({ x: move.x + dx!, y: move.y + dy! }))
    .filter((point) => board.isOnBoard(point) && board.get(point) === move.color).length;
  const orthogonalFriendly = [[-1, 0], [1, 0], [0, -1], [0, 1]]
    .map(([dx, dy]) => ({ x: move.x + dx!, y: move.y + dy! }))
    .filter((point) => board.isOnBoard(point) && board.get(point) === move.color).length;
  return diagonalFriendly >= 1 && orthogonalFriendly === 0;
}

function sameGroup(board: GoBoard, first: Point, second: Point): boolean {
  const firstStones = board.groupAt(first).stones;
  const secondStones = board.groupAt(second).stones;
  return firstStones.length === secondStones.length
    && firstStones.every((stone) => secondStones.some((candidate) => samePoint(stone, candidate)));
}

function isHaneMove(board: GoBoard, move: Move): boolean {
  const enemy: StoneColor = move.color === "B" ? "W" : "B";
  const orthogonal = [[-1, 0], [1, 0], [0, -1], [0, 1]]
    .map(([dx, dy]) => ({ x: move.x + dx!, y: move.y + dy! }))
    .filter((point) => board.isOnBoard(point));
  const diagonal = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
    .map(([dx, dy]) => ({ x: move.x + dx!, y: move.y + dy! }))
    .filter((point) => board.isOnBoard(point));
  const friendlyOrthogonal = orthogonal.filter((point) => board.get(point) === move.color);
  const enemyOrthogonal = orthogonal.filter((point) => board.get(point) === enemy);
  const enemyDiagonal = diagonal.filter((point) => board.get(point) === enemy);
  return friendlyOrthogonal.length > 0
    && enemyOrthogonal.some((orthogonalEnemy) => enemyDiagonal.some((diagonalEnemy) => sameGroup(board, orthogonalEnemy, diagonalEnemy)));
}

type VerifiableProblem = Pick<ProblemRecord, "sgf" | "answer" | "tags">
  & Partial<Pick<ProblemRecord, "variations">>
  & { teacherReview?: Pick<ProblemRecord["teacherReview"], "tagEvidence"> };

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
  const sequentialAtariMoveIndices: number[] = [];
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
  let smallKnightFacts = 0;
  let threeSpaceJumpFacts = 0;
  let tigerMouthFacts = 0;
  let peepFacts = 0;
  let smallPointFacts = 0;
  let haneFacts = 0;
  const eyeMakingFacts: { moveIndex: number; move: Move; createdPoints: Point[] }[] = [];
  const eyeBreakingFacts: { moveIndex: number; move: Move; brokenPoints: Point[] }[] = [];
  const vulnerableSolverGroups: { moveIndex: number; stones: Point[]; forcingKinds: string[] }[] = [];
  const sacrificeEvents: {
    solverMoveIndex: number;
    captureMoveIndex: number;
    groupSize: number;
    initialForcingKinds: Set<string>;
    compensationKinds: Set<string>;
    compensationMoveIndices: number[];
  }[] = [];
  const solverColor = baseToPlay;
  let previousOpponentCapture: { moveIndex: number; move: Move; capturedCount: number } | undefined;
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
      const smallKnightBefore = isSmallKnightMove(board, move);
      const threeSpaceJumpBefore = isThreeSpaceJump(board, move);
      const tigerMouthBefore = isTigerMouthMove(board, move);
      const peepBefore = isPeepMove(board, move);
      const smallPointBefore = isSmallPointMove(board, move);
      const haneBefore = isHaneMove(board, move);
      const eyesBefore = toPlay === solverColor ? singlePointEyeMap(board, solverColor) : undefined;
      const enemyEyesBefore = toPlay === solverColor ? singlePointEyeMap(board, enemy) : undefined;
      const beforeMove = board;
      const result = board.play(move);
      const createdPoints = eyesBefore
        ? createdTrueEyes(eyesBefore, singlePointEyeMap(result.board, solverColor))
        : [];
      if (createdPoints.length) eyeMakingFacts.push({ moveIndex, move, createdPoints });
      const brokenPoints = enemyEyesBefore
        ? destroyedTrueEyes(enemyEyesBefore, singlePointEyeMap(result.board, enemy), result.board)
        : [];
      if (brokenPoints.length) eyeBreakingFacts.push({ moveIndex, move, brokenPoints });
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
      if (move.color === solverColor && newAtariGroups.length > 0) sequentialAtariMoveIndices.push(moveIndex);
      if (newAtariGroups.length >= 2) doubleAtariFacts++;
      if (result.captured.length === 0 && adjacentEnemyBefore.length >= 2) cuttingFacts++;
      if (result.connectedGroupsBefore.length >= 2) connectionFacts++;
      if (result.connectedGroupsBefore.length === 1) extensionFacts++;
      if (reducedEnemyGroups.length > 0) pressureFacts++;
      if (reducedEnemyGroups.length >= 2) squeezeFacts++;
      if (adjacentEnemyBefore.length > 0) contactFacts++;
      if (move.color === solverColor && jumpBefore) jumpFacts++;
      if (move.color === solverColor && smallKnightBefore) smallKnightFacts++;
      if (move.color === solverColor && threeSpaceJumpBefore) threeSpaceJumpFacts++;
      if (move.color === solverColor && tigerMouthBefore) tigerMouthFacts++;
      if (move.color === solverColor && peepBefore) peepFacts++;
      if (move.color === solverColor && smallPointBefore) smallPointFacts++;
      if (move.color === solverColor && haneBefore) haneFacts++;
      if (isSimpleKo(board, move, result.board, result.captured)) koFacts++;
      if (move.color === solverColor && previousOpponentCapture
          && previousOpponentCapture.moveIndex === moveIndex - 1
          && result.captured.length > previousOpponentCapture.capturedCount
          && result.captured.some((point) => samePoint(point, previousOpponentCapture!.move))) {
        snapbackFacts++;
      }
      previousOpponentCapture = move.color !== solverColor && result.captured.length > 0
        ? { moveIndex, move, capturedCount: result.captured.length }
        : undefined;
      const forcingKinds = new Set<string>();
      if (newAtariGroups.length > 0) forcingKinds.add("atari");
      if (reducedEnemyGroups.length > 0) forcingKinds.add("pressure");
      if (result.captured.length > 0) forcingKinds.add("capture");
      if (result.connectedGroupsBefore.length >= 2) forcingKinds.add("connection");
      if (createdPoints.length > 0) forcingKinds.add("eye");
      if (move.color === solverColor) {
        for (const event of sacrificeEvents) {
          if (moveIndex <= event.captureMoveIndex) continue;
          for (const kind of forcingKinds) event.compensationKinds.add(kind);
          if (forcingKinds.size > 0) event.compensationMoveIndices.push(moveIndex);
        }
        const atariGroupKey = (stones: Point[]) => stones
          .map((stone) => `${stone.x},${stone.y}`)
          .sort()
          .join("|");
        const atariBefore = new Set(board.groups(solverColor)
          .filter((group) => group.liberties.length === 1)
          .map((group) => atariGroupKey(group.stones)));
        const atariAfter = result.board.groups(solverColor)
          .filter((group) => group.liberties.length === 1);
        for (const group of atariAfter) {
          const key = atariGroupKey(group.stones);
          const newlyAtari = !atariBefore.has(key);
          if (!newlyAtari && forcingKinds.size === 0) continue;
          if (vulnerableSolverGroups.some((candidate) => atariGroupKey(candidate.stones) === key)) continue;
          vulnerableSolverGroups.push({
            moveIndex,
            stones: group.stones.map((stone) => ({ ...stone })),
            forcingKinds: [...forcingKinds],
          });
        }
      } else {
        const capturedKeys = new Set(result.captured.map((point) => `${point.x},${point.y}`));
        const capturedCandidates = vulnerableSolverGroups.filter((candidate) =>
          candidate.stones.some((stone) => capturedKeys.has(`${stone.x},${stone.y}`)));
        for (const candidate of capturedCandidates) {
          sacrificeEvents.push({
            solverMoveIndex: candidate.moveIndex,
            captureMoveIndex: moveIndex,
            groupSize: candidate.stones.length,
            initialForcingKinds: new Set(candidate.forcingKinds),
            compensationKinds: new Set(),
            compensationMoveIndices: [],
          });
        }
        for (let index = vulnerableSolverGroups.length - 1; index >= 0; index--) {
          if (capturedCandidates.includes(vulnerableSolverGroups[index]!)) vulnerableSolverGroups.splice(index, 1);
        }
      }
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
    const teacherEvidence = problem.teacherReview?.tagEvidence?.filter((entry) => entry.tag === tag) ?? [];
    if (teacherEvidence.length > 0) {
      const evidenceResults = teacherEvidence.map((entry) => {
        const variation = problem.variations?.find((candidate) => candidate.id === entry.variationId);
        if (!variation) {
          return { status: "pending" as const, evidence: `teacher evidence references missing variation ${entry.variationId}` };
        }
        const referencedIndices = [...entry.moveIndices, ...(entry.opponentResponseMoveIndices ?? [])];
        if (referencedIndices.some((index) => !Number.isInteger(index) || index < 0 || index >= variation.moves.length)) {
          return { status: "pending" as const, evidence: `teacher evidence references out-of-range moves in ${entry.variationId}` };
        }
        const lastReferencedIndex = referencedIndices.length > 0 ? Math.max(...referencedIndices) : variation.moves.length - 1;
        const branch = verifyProblemFacts({
          sgf: problem.sgf,
          answer: { ...problem.answer, moves: variation.moves.slice(0, lastReferencedIndex + 1) },
          tags: [tag],
          variations: [],
        });
        const check = branch.checks.find((candidate) => candidate.id === `tag:${tag}`);
        return {
          status: check?.status ?? "pending" as const,
          evidence: `${entry.variationId} moves [${referencedIndices.join(",")}]: ${check?.evidence ?? "no tag-specific check returned"}`,
        };
      });
      const successful = evidenceResults.filter((result) => result.status === "passed");
      if (successful.length > 0) {
        checks.push({ id: `tag:${tag}`, status: "passed", evidence: `verified on teacher-cited variation evidence: ${successful.map((result) => result.evidence).join("; ")}` });
        continue;
      }
      const pendingEvidence = evidenceResults.filter((result) => result.status === "pending");
      if (pendingEvidence.length > 0) {
        checks.push({ id: `tag:${tag}`, status: "pending", evidence: pendingEvidence.map((result) => result.evidence).join("; ") });
        continue;
      }
      checks.push({ id: `tag:${tag}`, status: "failed", evidence: evidenceResults.map((result) => result.evidence).join("; ") });
      continue;
    }
    const concept = ruleConceptByTag.get(tag);
    if (!concept) {
      checks.push({ id: `tag:${tag}`, status: "pending", evidence: "no dedicated rule verifier yet; teacher-approved sample remains eligible for dataset construction" });
      continue;
    }
    let passed = false;
    let pending = false;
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
      case "snapback": passed = snapbackFacts > 0; evidence = `${snapbackFacts} sequences immediately recapture the opponent's capturing stone after it captures a solver group`; break;
      case "jump": passed = jumpFacts > 0; evidence = `${jumpFacts} answer moves make a two-space jump from an existing friendly stone`; break;
      case "smallKnight": passed = smallKnightFacts > 0; evidence = `${smallKnightFacts} answer moves use a 2-by-1 knight-move offset from an existing friendly stone`; break;
      case "threeSpaceJump": passed = threeSpaceJumpFacts > 0; evidence = `${threeSpaceJumpFacts} solver moves make a straight three-space jump with two empty intermediate points from an existing friendly stone`; break;
      case "tigerMouth": passed = tigerMouthFacts > 0; evidence = `${tigerMouthFacts} solver moves complete a tiger-mouth shape: at least two diagonal friendly stones and an orthogonally adjacent enemy stone`; break;
      case "peep": passed = peepFacts > 0; evidence = `${peepFacts} solver moves occupy a shared point between two distinct enemy groups on opposite sides`; break;
      case "smallPoint": passed = smallPointFacts > 0; evidence = `${smallPointFacts} solver moves make a one-point diagonal extension from a friendly stone without an orthogonally adjacent friendly stone`; break;
      case "hane": passed = haneFacts > 0; evidence = `${haneFacts} solver moves turn around an enemy group while remaining orthogonally connected to a friendly group`; break;
      case "captureOrPressure": passed = captures > 0 || pressureFacts > 0; evidence = `${captures} stones captured; ${pressureFacts} moves reduced adjacent enemy liberties`; break;
      case "eyeMaking": {
        passed = eyeMakingFacts.length > 0;
        const points = eyeMakingFacts.flatMap((fact) => fact.createdPoints)
          .map((point) => String.fromCharCode(97 + point.x) + String.fromCharCode(97 + point.y));
        evidence = `${eyeMakingFacts.length} solver moves created verified single-point true-eye(s): ${points.join(", ") || "none"}; shared eyes are excluded`;
        break;
      }
      case "eyeBreaking": {
        passed = eyeBreakingFacts.length > 0;
        pending = !passed;
        const points = eyeBreakingFacts.flatMap((fact) => fact.brokenPoints)
          .map((point) => String.fromCharCode(97 + point.x) + String.fromCharCode(97 + point.y));
        evidence = passed
          ? `${eyeBreakingFacts.length} solver moves broke opponent single-point true-eye(s): ${points.join(", ")}`
          : "no directly verified single-point true-eye break; multi-point eye destruction remains unverified";
        break;
      }
      case "sequentialAtari": {
        const sequences = sequentialAtariMoveIndices.filter((moveIndex, index, values) =>
          index === 0 || moveIndex - (values[index - 1] ?? moveIndex) >= 2);
        passed = sequences.length >= 2;
        evidence = `${sequentialAtariMoveIndices.length} solver moves created new atari pressure at indices [${sequentialAtariMoveIndices.join(",")}]; repeated forcing sequence=${passed}`;
        break;
      }
      case "sacrifice":
      case "sacrificeCapture":
      case "sacrificeConnection":
      case "sacrificeAtari": {
        const hasCapturedSolverGroup = sacrificeEvents.length > 0;
        const compensation = (event: typeof sacrificeEvents[number]) => {
          if (concept === "sacrificeCapture") return event.compensationKinds.has("capture");
          if (concept === "sacrificeConnection") return event.compensationKinds.has("connection");
          if (concept === "sacrificeAtari") {
            return event.initialForcingKinds.has("atari") || event.initialForcingKinds.has("pressure")
              || event.compensationKinds.has("atari") || event.compensationKinds.has("pressure");
          }
          return event.initialForcingKinds.size > 0 || event.compensationKinds.size > 0;
        };
        const qualified = sacrificeEvents.filter(compensation);
        passed = qualified.length > 0;
        pending = !passed;
        const details = sacrificeEvents.map((event) =>
          `${event.solverMoveIndex < 0 ? "root position" : `solver move ${event.solverMoveIndex}`} lost ${event.groupSize} stone(s) to opponent move ${event.captureMoveIndex}; initial=[${[...event.initialForcingKinds].join(",")}]; compensation=[${[...event.compensationKinds].join(",")}] at [${event.compensationMoveIndices.join(",")}]`);
        evidence = hasCapturedSolverGroup
          ? `${sacrificeEvents.length} vulnerable solver group(s) were captured; ${qualified.length} had compensation matching ${concept}: ${details.join("; ")}`
          : `no vulnerable solver group was captured in the supplied line; tracked one-liberty candidates=${vulnerableSolverGroups.length}; intentional sacrifice remains unproven`;
        break;
      }
    }
    checks.push({ id: `tag:${tag}`, status: passed ? "passed" : pending ? "pending" : "failed", evidence });
  }
  if (checks.some((check) => check.status === "failed")) return { status: "failed", checks };
  // Unknown or not-yet-implemented concept verifiers are visible as pending
  // coverage, but do not invalidate legal SGF/answer replay or teacher-approved data.
  if (checks.some((check) => check.status === "pending")) {
    return { status: "pending", checks };
  }
  return { status: "passed", checks };
}
