import { parseSgfPosition, replaySgf } from "../rules/sgf.js";
import { GoBoard, type GroupInfo, type Point, type StoneColor } from "../rules/board.js";
import type { TrainingSample } from "../datasets/types.js";

export const FEATURE_NAMES = [
  "bias", "x_normalized", "y_normalized", "center_distance",
  "edge_distance", "adjacent_own", "adjacent_enemy", "adjacent_empty",
  "adjacent_own_groups", "adjacent_enemy_groups", "min_friendly_liberties",
  "min_enemy_liberties", "friendly_atari_groups", "enemy_atari_groups",
  "captured_stones", "captured_groups", "resulting_liberties",
  "resulting_group_size", "resulting_atari", "move_is_corner",
] as const;

export interface MoveCandidate {
  coordinate: string;
  features: number[];
}

export interface MoveExample {
  problemId: string;
  revision: number;
  target: string;
  candidates: MoveCandidate[];
}

export interface MoveRankerModel {
  schemaVersion: 1;
  modelType: "linear-softmax-go-move-ranker";
  qualification: "smoke-test-only-not-for-promotion";
  featureNames: string[];
  weights: number[];
  trainingProblemCount: number;
  epochs: number;
  learningRate: number;
  l2: number;
  trainedAt: string;
}

function coordinate(point: Point): string {
  return String.fromCharCode(97 + point.x) + String.fromCharCode(97 + point.y);
}

function neighbours(board: GoBoard, point: Point): Point[] {
  return [
    { x: point.x - 1, y: point.y }, { x: point.x + 1, y: point.y },
    { x: point.x, y: point.y - 1 }, { x: point.x, y: point.y + 1 },
  ].filter((next) => board.isOnBoard(next));
}

function uniqueAdjacentGroups(board: GoBoard, points: Point[], color: StoneColor): GroupInfo[] {
  const groups = new Map<string, GroupInfo>();
  for (const point of points) {
    if (board.get(point) !== color) continue;
    const group = board.groupAt(point);
    const first = group.stones[0];
    if (first) groups.set(coordinate(first), group);
  }
  return [...groups.values()];
}

export function createMoveExample(sample: TrainingSample): MoveExample {
  const position = parseSgfPosition(sample.input.sgf);
  const { board, toPlay } = replaySgf(position);
  const target = sample.target.moves[0];
  if (!target || !/^[a-s]{2}$/.test(target)) throw new Error("sample has no valid first answer move");
  const targetPoint = { x: target.charCodeAt(0) - 97, y: target.charCodeAt(1) - 97 };
  const enemy: StoneColor = toPlay === "B" ? "W" : "B";
  const allGroups = board.groups();
  const friendlyGroups = allGroups.filter((group) => group.color === toPlay);
  const enemyGroups = allGroups.filter((group) => group.color === enemy);
  const boardArea = position.size * position.size;
  const candidates: MoveCandidate[] = [];

  for (let y = 0; y < position.size; y++) {
    for (let x = 0; x < position.size; x++) {
      const point = { x, y };
      if (board.get(point) !== null) continue;
      let result;
      try { result = board.play({ ...point, color: toPlay }); } catch { continue; }
      const adjacent = neighbours(board, point);
      const ownGroups = uniqueAdjacentGroups(board, adjacent, toPlay);
      const opposingGroups = uniqueAdjacentGroups(board, adjacent, enemy);
      const resultingGroup = result.board.groupAt(point);
      const ownAtari = friendlyGroups.filter((group) => group.liberties.length === 1).length;
      const enemyAtari = enemyGroups.filter((group) => group.liberties.length === 1).length;
      const edgeDistance = Math.min(x, y, position.size - 1 - x, position.size - 1 - y);
      const center = (position.size - 1) / 2;
      const centerDistance = (Math.abs(x - center) + Math.abs(y - center)) / (2 * center || 1);
      const capturedGroups = opposingGroups.filter((group) =>
        group.stones.some((stone) => result.captured.some((captured) =>
          captured.x === stone.x && captured.y === stone.y,
        )),
      ).length;
      const features = [
        1,
        x / Math.max(1, position.size - 1),
        y / Math.max(1, position.size - 1),
        centerDistance,
        edgeDistance / Math.max(1, center),
        adjacent.filter((next) => board.get(next) === toPlay).length / 4,
        adjacent.filter((next) => board.get(next) === enemy).length / 4,
        adjacent.filter((next) => board.get(next) === null).length / 4,
        ownGroups.length / 4,
        opposingGroups.length / 4,
        ownGroups.length ? Math.min(5, ...ownGroups.map((group) => group.liberties.length)) / 5 : 0,
        opposingGroups.length ? Math.min(5, ...opposingGroups.map((group) => group.liberties.length)) / 5 : 0,
        ownAtari / Math.max(1, friendlyGroups.length),
        enemyAtari / Math.max(1, enemyGroups.length),
        result.captured.length / boardArea,
        capturedGroups / Math.max(1, opposingGroups.length),
        Math.min(5, resultingGroup.liberties.length) / 5,
        resultingGroup.stones.length / boardArea,
        resultingGroup.liberties.length === 1 ? 1 : 0,
        edgeDistance === 0 && (x === 0 || x === position.size - 1)
          && (y === 0 || y === position.size - 1) ? 1 : 0,
      ];
      candidates.push({ coordinate: coordinate(point), features });
    }
  }

  if (!candidates.some((candidate) => candidate.coordinate === target)) {
    throw new Error(`answer move ${target} is not a legal candidate for ${sample.source.problemId}`);
  }
  return {
    problemId: sample.source.problemId,
    revision: sample.source.revision,
    target,
    candidates,
  };
}

export function uniqueMoveExamples(samples: TrainingSample[]): MoveExample[] {
  const unique = new Map<string, MoveExample>();
  for (const sample of samples) {
    const key = `${sample.source.problemId}@${sample.source.revision}`;
    const example = createMoveExample(sample);
    const existing = unique.get(key);
    if (existing && existing.target !== example.target) {
      throw new Error(`conflicting answer targets for ${key}`);
    }
    if (!existing) unique.set(key, example);
  }
  return [...unique.values()].sort((a, b) => a.problemId.localeCompare(b.problemId));
}

function softmax(scores: number[]): number[] {
  const max = Math.max(...scores);
  const exps = scores.map((score) => Math.exp(score - max));
  const sum = exps.reduce((total, value) => total + value, 0);
  return exps.map((value) => value / sum);
}

export function trainMoveRanker(
  examples: MoveExample[],
  options: { epochs?: number; learningRate?: number; l2?: number } = {},
): MoveRankerModel {
  if (!examples.length) throw new Error("training split has no distinct problems");
  const epochs = options.epochs ?? 300;
  const learningRate = options.learningRate ?? 0.05;
  const l2 = options.l2 ?? 0.0001;
  if (!Number.isInteger(epochs) || epochs < 1 || learningRate <= 0 || l2 < 0) {
    throw new Error("invalid training options");
  }
  const weights = Array<number>(FEATURE_NAMES.length).fill(0);
  for (let epoch = 0; epoch < epochs; epoch++) {
    for (const example of examples) {
      const targetIndex = example.candidates.findIndex((candidate) => candidate.coordinate === example.target);
      if (targetIndex < 0) throw new Error(`target candidate missing for ${example.problemId}`);
      const probabilities = softmax(example.candidates.map((candidate) =>
        candidate.features.reduce((score, value, index) => score + value * (weights[index] ?? 0), 0),
      ));
      const gradient = Array<number>(weights.length).fill(0);
      example.candidates.forEach((candidate, candidateIndex) => {
        const error = (probabilities[candidateIndex] ?? 0) - (candidateIndex === targetIndex ? 1 : 0);
        candidate.features.forEach((value, featureIndex) => {
          gradient[featureIndex] = (gradient[featureIndex] ?? 0) + error * value;
        });
      });
      gradient.forEach((value, index) => {
        weights[index] = (weights[index] ?? 0) - learningRate
          * (value + l2 * (weights[index] ?? 0));
      });
    }
  }
  return {
    schemaVersion: 1,
    modelType: "linear-softmax-go-move-ranker",
    qualification: "smoke-test-only-not-for-promotion",
    featureNames: [...FEATURE_NAMES],
    weights,
    trainingProblemCount: examples.length,
    epochs,
    learningRate,
    l2,
    trainedAt: new Date().toISOString(),
  };
}

export function rankMoves(model: MoveRankerModel, example: MoveExample): Array<{
  coordinate: string; score: number; probability: number;
}> {
  if (model.featureNames.join("|") !== FEATURE_NAMES.join("|")
    || model.weights.length !== FEATURE_NAMES.length) {
    throw new Error("model feature schema mismatch");
  }
  const scores = example.candidates.map((candidate) =>
    candidate.features.reduce((score, value, index) => score + value * (model.weights[index] ?? 0), 0),
  );
  const probabilities = softmax(scores);
  return example.candidates.map((candidate, index) => ({
    coordinate: candidate.coordinate,
    score: scores[index] ?? 0,
    probability: probabilities[index] ?? 0,
  })).sort((a, b) => b.score - a.score || a.coordinate.localeCompare(b.coordinate));
}

export function evaluateMoveRanker(model: MoveRankerModel, examples: MoveExample[]) {
  const rows = examples.map((example) => {
    const ranked = rankMoves(model, example);
    const rank = ranked.findIndex((candidate) => candidate.coordinate === example.target) + 1;
    return {
      problemId: example.problemId,
      target: example.target,
      predicted: ranked[0]?.coordinate ?? null,
      targetRank: rank,
      top1: rank === 1,
      top3: rank > 0 && rank <= 3,
      reciprocalRank: rank > 0 ? 1 / rank : 0,
    };
  });
  const count = rows.length;
  return {
    problemCount: count,
    top1Accuracy: count ? rows.filter((row) => row.top1).length / count : null,
    top3Accuracy: count ? rows.filter((row) => row.top3).length / count : null,
    meanReciprocalRank: count ? rows.reduce((sum, row) => sum + row.reciprocalRank, 0) / count : null,
    examples: rows,
    qualification: count < 30 ? "insufficient-independent-problems" : "metrics-only-review-required",
  };
}
