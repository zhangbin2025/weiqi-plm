import { parseSgfPosition, replaySgf } from "../rules/sgf.js";
import { type GoBoard, type Point, type StoneColor } from "../rules/board.js";
import type { TrainingSample } from "../datasets/types.js";

export const CONCEPT_FEATURE_NAMES = [
  "bias", "board_size", "difficulty", "black_stone_density", "white_stone_density",
  "black_group_count", "white_group_count", "black_atari_ratio", "white_atari_ratio",
  "black_eye_density", "white_eye_density", "black_mean_liberties", "white_mean_liberties",
  "to_play_black", "first_move_x", "first_move_y", "first_move_center_distance",
  "first_move_edge_distance", "adjacent_friendly_stones", "adjacent_enemy_stones",
  "adjacent_empty_points", "adjacent_friendly_groups", "adjacent_enemy_groups",
  "captured_stones", "resulting_liberties", "resulting_group_size",
  "new_atari_groups", "connected_friendly_groups",
] as const;

export interface ConceptExample {
  problemId: string;
  revision: number;
  labels: string[];
  features: number[];
}

export interface ConceptClassifierModel {
  schemaVersion: 1;
  modelType: "multilabel-go-concept-classifier";
  modelVersion: string;
  featureNames: string[];
  concepts: string[];
  weights: number[][];
  biases: number[];
  trainingProblemCount: number;
  epochs: number;
  learningRate: number;
  l2: number;
  trainedAt: string;
}

export interface ConceptPrediction {
  concept: string;
  probability: number;
  predicted: boolean;
}

export interface ConceptProblemPrediction {
  problemId: string;
  revision: number;
  trueTags: string[];
  predictions: ConceptPrediction[];
}

function coordinate(point: Point): string {
  return String.fromCharCode(97 + point.x) + String.fromCharCode(97 + point.y);
}

function adjacentPoints(board: GoBoard, point: Point): Point[] {
  return [
    { x: point.x - 1, y: point.y }, { x: point.x + 1, y: point.y },
    { x: point.x, y: point.y - 1 }, { x: point.x, y: point.y + 1 },
  ].filter((next) => board.isOnBoard(next));
}

function uniqueAdjacentGroups(board: GoBoard, points: Point[], color: StoneColor) {
  const groups = new Map<string, ReturnType<GoBoard["groupAt"]>>();
  for (const point of points) {
    if (board.get(point) !== color) continue;
    const group = board.groupAt(point);
    const first = group.stones[0];
    if (first) groups.set(coordinate(first), group);
  }
  return [...groups.values()];
}

function eyePointCount(board: GoBoard, color: StoneColor): number {
  let count = 0;
  for (let y = 0; y < board.size; y++) {
    for (let x = 0; x < board.size; x++) {
      const point = { x, y };
      if (board.get(point) !== null) continue;
      const neighbours = adjacentPoints(board, point);
      if (neighbours.length >= 2 && neighbours.every((next) => board.get(next) === color)) count++;
    }
  }
  return count;
}

function mean(values: number[]): number {
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
}

export function extractConceptFeatures(sample: TrainingSample): number[] {
  const position = parseSgfPosition(sample.input.sgf);
  const { board, toPlay } = replaySgf(position);
  const firstMove = sample.target.moves[0];
  if (!firstMove || !/^[a-s]{2}$/.test(firstMove)) throw new Error("sample has no valid first answer move");
  const point = { x: firstMove.charCodeAt(0) - 97, y: firstMove.charCodeAt(1) - 97 };
  if (!board.isOnBoard(point) || board.get(point) !== null) throw new Error("first answer move is not an empty on-board point");

  const enemy: StoneColor = toPlay === "B" ? "W" : "B";
  const blackGroups = board.groups("B");
  const whiteGroups = board.groups("W");
  const friendlyGroups = toPlay === "B" ? blackGroups : whiteGroups;
  const enemyGroups = toPlay === "B" ? whiteGroups : blackGroups;
  const adjacent = adjacentPoints(board, point);
  const adjacentFriendly = uniqueAdjacentGroups(board, adjacent, toPlay);
  const adjacentEnemy = uniqueAdjacentGroups(board, adjacent, enemy);
  const result = board.play({ ...point, color: toPlay });
  const resultingGroup = result.board.groupAt(point);
  const newAtariGroups = enemyGroups.filter((group) => {
    if (group.liberties.length <= 1) return false;
    const first = group.stones[0];
    if (!first || result.board.get(first) !== enemy) return false;
    return result.board.groupAt(first).liberties.length === 1;
  }).length;

  const area = board.size * board.size;
  const center = (board.size - 1) / 2;
  const edgeDistance = Math.min(point.x, point.y, board.size - 1 - point.x, board.size - 1 - point.y);
  const centerDistance = (Math.abs(point.x - center) + Math.abs(point.y - center)) / (2 * center || 1);
  const blackStones = blackGroups.reduce((sum, group) => sum + group.stones.length, 0);
  const whiteStones = whiteGroups.reduce((sum, group) => sum + group.stones.length, 0);
  const features = [
    1,
    board.size / 19,
    sample.input.difficultyKyu / 30,
    blackStones / area,
    whiteStones / area,
    blackGroups.length / area,
    whiteGroups.length / area,
    blackGroups.filter((group) => group.liberties.length === 1).length / Math.max(1, blackGroups.length),
    whiteGroups.filter((group) => group.liberties.length === 1).length / Math.max(1, whiteGroups.length),
    eyePointCount(board, "B") / area,
    eyePointCount(board, "W") / area,
    mean(blackGroups.map((group) => group.liberties.length)) / board.size,
    mean(whiteGroups.map((group) => group.liberties.length)) / board.size,
    toPlay === "B" ? 1 : 0,
    point.x / Math.max(1, board.size - 1),
    point.y / Math.max(1, board.size - 1),
    centerDistance,
    edgeDistance / Math.max(1, center),
    adjacent.filter((next) => board.get(next) === toPlay).length / 4,
    adjacent.filter((next) => board.get(next) === enemy).length / 4,
    adjacent.filter((next) => board.get(next) === null).length / 4,
    adjacentFriendly.length / 4,
    adjacentEnemy.length / 4,
    result.captured.length / area,
    resultingGroup.liberties.length / 5,
    resultingGroup.stones.length / area,
    newAtariGroups / Math.max(1, enemyGroups.length),
    result.connectedGroupsBefore.length / 4,
  ];
  if (features.some((value) => !Number.isFinite(value))) throw new Error("concept feature extraction produced a non-finite value");
  return features;
}

export function createConceptExamples(samples: TrainingSample[]): ConceptExample[] {
  const grouped = new Map<string, ConceptExample>();
  for (const sample of samples) {
    const key = `${sample.source.problemId}@${sample.source.revision}`;
    const features = extractConceptFeatures(sample);
    const existing = grouped.get(key);
    if (existing) {
      if (existing.features.some((value, index) => Math.abs(value - (features[index] ?? 0)) > 1e-9)) {
        throw new Error(`conflicting input features for ${key}`);
      }
      existing.labels = [...new Set([...existing.labels, sample.target.concept])].sort();
    } else {
      grouped.set(key, {
        problemId: sample.source.problemId,
        revision: sample.source.revision,
        labels: [sample.target.concept],
        features,
      });
    }
  }
  return [...grouped.values()].sort((a, b) => a.problemId.localeCompare(b.problemId));
}

function sigmoid(value: number): number {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const exp = Math.exp(value);
  return exp / (1 + exp);
}

export function trainConceptClassifier(
  examples: ConceptExample[],
  options: { modelVersion: string; epochs?: number; learningRate?: number; l2?: number },
): ConceptClassifierModel {
  if (!examples.length) throw new Error("concept training split has no independent problems");
  const concepts = [...new Set(examples.flatMap((example) => example.labels))].sort();
  if (!concepts.length) throw new Error("concept training split has no labels");
  if (examples.some((example) => example.features.length !== CONCEPT_FEATURE_NAMES.length)) {
    throw new Error("concept feature schema mismatch");
  }
  const epochs = options.epochs ?? 500;
  const learningRate = options.learningRate ?? 0.08;
  const l2 = options.l2 ?? 0.001;
  if (!options.modelVersion.trim() || !Number.isInteger(epochs) || epochs < 1 || learningRate <= 0 || l2 < 0) {
    throw new Error("invalid concept classifier training options");
  }
  const weights = concepts.map(() => Array<number>(CONCEPT_FEATURE_NAMES.length).fill(0));
  const biases = concepts.map(() => 0);
  concepts.forEach((concept, conceptIndex) => {
    const positiveCount = examples.filter((example) => example.labels.includes(concept)).length;
    const positiveWeight = Math.max(1, Math.min(5, (examples.length - positiveCount) / Math.max(1, positiveCount)));
    for (let epoch = 0; epoch < epochs; epoch++) {
      const gradient = Array<number>(CONCEPT_FEATURE_NAMES.length).fill(0);
      let biasGradient = 0;
      for (const example of examples) {
        const row = weights[conceptIndex]!;
        const score = (biases[conceptIndex] ?? 0)
          + example.features.reduce((sum, value, index) => sum + value * (row[index] ?? 0), 0);
        const target = example.labels.includes(concept) ? 1 : 0;
        const error = (sigmoid(score) - target) * (target ? positiveWeight : 1);
        example.features.forEach((value, index) => {
          gradient[index] = (gradient[index] ?? 0) + error * value;
        });
        biasGradient += error;
      }
      const scale = learningRate / examples.length;
      weights[conceptIndex] = weights[conceptIndex]!.map((weight, index) =>
        weight - scale * ((gradient[index] ?? 0) + l2 * weight),
      );
      biases[conceptIndex] = (biases[conceptIndex] ?? 0) - scale * biasGradient;
    }
  });
  return {
    schemaVersion: 1,
    modelType: "multilabel-go-concept-classifier",
    modelVersion: options.modelVersion,
    featureNames: [...CONCEPT_FEATURE_NAMES],
    concepts,
    weights,
    biases,
    trainingProblemCount: examples.length,
    epochs,
    learningRate,
    l2,
    trainedAt: new Date().toISOString(),
  };
}

export function predictConcepts(
  model: ConceptClassifierModel,
  features: number[],
  threshold = 0.5,
): ConceptPrediction[] {
  if (model.featureNames.join("|") !== CONCEPT_FEATURE_NAMES.join("|")
    || features.length !== CONCEPT_FEATURE_NAMES.length
    || model.weights.length !== model.concepts.length
    || model.biases.length !== model.concepts.length) {
    throw new Error("concept classifier schema mismatch");
  }
  return model.concepts.map((concept, index) => {
    const score = (model.biases[index] ?? 0)
      + features.reduce((sum, value, featureIndex) =>
        sum + value * (model.weights[index]?.[featureIndex] ?? 0), 0);
    const probability = sigmoid(score);
    return { concept, probability: Number(probability.toFixed(6)), predicted: probability >= threshold };
  }).sort((a, b) => b.probability - a.probability || a.concept.localeCompare(b.concept));
}

export function evaluateConceptClassifier(
  model: ConceptClassifierModel,
  examples: ConceptExample[],
  threshold = 0.5,
): { perTag: Array<{ tag: string; support: number; predicted: number; truePositive: number; precision: number | null; recall: number | null; f1: number | null }>; predictions: ConceptProblemPrediction[] } {
  const predictions = examples.map((example) => ({
    problemId: example.problemId,
    revision: example.revision,
    trueTags: [...example.labels].sort(),
    predictions: predictConcepts(model, example.features, threshold),
  }));
  const perTag = model.concepts.map((tag) => {
    let truePositive = 0;
    let falsePositive = 0;
    let falseNegative = 0;
    for (const row of predictions) {
      const expected = row.trueTags.includes(tag);
      const predicted = row.predictions.find((item) => item.concept === tag)?.predicted ?? false;
      if (expected && predicted) truePositive++;
      else if (!expected && predicted) falsePositive++;
      else if (expected && !predicted) falseNegative++;
    }
    const support = truePositive + falseNegative;
    const predicted = truePositive + falsePositive;
    const precision = predicted ? truePositive / predicted : null;
    const recall = support ? truePositive / support : null;
    const f1 = precision !== null && recall !== null && precision + recall > 0
      ? 2 * precision * recall / (precision + recall) : null;
    return { tag, support, predicted, truePositive, precision, recall, f1 };
  });
  return { perTag, predictions };
}
