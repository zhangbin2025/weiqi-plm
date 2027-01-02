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
  "sequence_answer_move_count", "sequence_answer_capture_count",
  "sequence_answer_atari_events", "sequence_answer_connection_events",
  "sequence_answer_pressure_events", "sequence_answer_squeeze_events",
  "sequence_answer_contact_events", "sequence_answer_escape_events",
  "sequence_answer_jump_events", "sequence_answer_mean_own_liberties",
  "sequence_answer_min_own_liberties", "sequence_answer_mean_own_group_size",
  "sequence_answer_opponent_response_moves",
] as const;

export interface ConceptExample {
  problemId: string;
  revision: number;
  labels: string[];
  features: number[];
}

export interface ConceptClassifierModel {
  schemaVersion: 2;
  modelType: "multilabel-go-concept-sequence-classifier";
  modelVersion: string;
  featureNames: string[];
  concepts: string[];
  /** Number of independent teacher-labelled training problems per concept. */
  conceptSupport: Record<string, number>;
  weights: number[][];
  biases: number[];
  trainingProblemCount: number;
  epochs: number;
  learningRate: number;
  l2: number;
  trainedAt: string;
}

export interface ConceptFeatureContribution {
  featureName: string;
  featureValue: number;
  weight: number;
  contribution: number;
}

export interface ConceptPrediction {
  concept: string;
  probability: number;
  predicted: boolean;
  trainingProblemCount: number;
  decisionTrace: {
    bias: number;
    logit: number;
    topFeatureContributions: ConceptFeatureContribution[];
  };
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

interface SequenceSummary {
  moveCount: number;
  captures: number;
  atariEvents: number;
  connectionEvents: number;
  pressureEvents: number;
  squeezeEvents: number;
  contactEvents: number;
  escapeEvents: number;
  jumpEvents: number;
  meanOwnLiberties: number;
  minOwnLiberties: number;
  meanOwnGroupSize: number;
  opponentResponseMoves: number;
}

function samePoint(left: Point, right: Point): boolean {
  return left.x === right.x && left.y === right.y;
}

function isTwoSpaceJump(board: GoBoard, point: Point, color: StoneColor): boolean {
  return board.groups(color).some((group) => group.stones.some((stone) => {
    if (stone.y === point.y && Math.abs(stone.x - point.x) === 2) {
      return board.get({ x: (stone.x + point.x) / 2, y: point.y }) === null;
    }
    if (stone.x === point.x && Math.abs(stone.y - point.y) === 2) {
      return board.get({ x: point.x, y: (stone.y + point.y) / 2 }) === null;
    }
    return false;
  }));
}

function summarizeSequence(
  startBoard: GoBoard,
  firstPlayer: StoneColor,
  moves: string[],
): SequenceSummary {
  let board = startBoard;
  let toPlay = firstPlayer;
  let captures = 0, atariEvents = 0, connectionEvents = 0;
  let pressureEvents = 0, squeezeEvents = 0, contactEvents = 0;
  let escapeEvents = 0, jumpEvents = 0, opponentResponseMoves = 0;
  const ownLiberties: number[] = [];
  const ownGroupSizes: number[] = [];
  for (const [moveIndex, raw] of moves.entries()) {
    if (raw === "tt") {
      if (moveIndex % 2 === 1) opponentResponseMoves++;
      toPlay = toPlay === "B" ? "W" : "B";
      continue;
    }
    if (!/^[a-s]{2}$/.test(raw)) throw new Error("variation has an invalid move coordinate");
    const point = { x: raw.charCodeAt(0) - 97, y: raw.charCodeAt(1) - 97 };
    if (!board.isOnBoard(point) || board.get(point) !== null) throw new Error("variation contains an occupied or off-board move");
    const enemy: StoneColor = toPlay === "B" ? "W" : "B";
    const enemyBefore = board.groups(enemy);
    const adjacentEnemyBefore = enemyBefore.filter((group) =>
      group.stones.some((stone) => Math.abs(stone.x - point.x) + Math.abs(stone.y - point.y) === 1));
    const endangeredFriendly = board.groups(toPlay).filter((group) =>
      group.liberties.length === 1 && samePoint(group.liberties[0]!, point));
    const jumpBefore = isTwoSpaceJump(board, point, toPlay);
    const result = board.play({ ...point, color: toPlay });
    const enemyAfter = result.board.groups(enemy);
    const newAtari = enemyAfter.filter((group) => group.liberties.length === 1
      && enemyBefore.some((previous) => previous.liberties.length > 1
        && previous.stones.some((stone) => group.stones.some((after) => samePoint(stone, after)))));
    const reducedEnemy = adjacentEnemyBefore.filter((group) => {
      const surviving = group.stones.find((stone) => result.board.get(stone) === enemy);
      return surviving ? result.board.groupAt(surviving).liberties.length < group.liberties.length : false;
    });
    captures += result.captured.length;
    atariEvents += newAtari.length;
    if (result.connectedGroupsBefore.length >= 2) connectionEvents++;
    if (reducedEnemy.length > 0) pressureEvents++;
    if (reducedEnemy.length >= 2) squeezeEvents++;
    if (adjacentEnemyBefore.length > 0) contactEvents++;
    if (endangeredFriendly.length > 0 && result.captured.length === 0
        && result.board.groupAt(point).liberties.length > 1) escapeEvents++;
    if (jumpBefore) jumpEvents++;
    const ownAfter = result.board.groupAt(point);
    ownLiberties.push(ownAfter.liberties.length);
    ownGroupSizes.push(ownAfter.stones.length);
    if (moveIndex % 2 === 1) opponentResponseMoves++;
    board = result.board;
    toPlay = toPlay === "B" ? "W" : "B";
  }
  return {
    moveCount: moves.length,
    captures,
    atariEvents,
    connectionEvents,
    pressureEvents,
    squeezeEvents,
    contactEvents,
    escapeEvents,
    jumpEvents,
    meanOwnLiberties: mean(ownLiberties),
    minOwnLiberties: ownLiberties.length ? Math.min(...ownLiberties) : 0,
    meanOwnGroupSize: mean(ownGroupSizes),
    opponentResponseMoves,
  };
}

function meanMetric(rows: SequenceSummary[], key: keyof SequenceSummary): number {
  return rows.length ? mean(rows.map((row) => Number(row[key]))) : 0;
}

function extractSequenceFeatures(sample: TrainingSample, board: GoBoard, toPlay: StoneColor): number[] {
  const answer = summarizeSequence(board, toPlay, sample.target.moves);
  const countScale = 1 / Math.max(1, board.size * board.size);
  return [
    answer.moveCount / Math.max(1, board.size),
    answer.captures * countScale,
    answer.atariEvents * countScale,
    answer.connectionEvents / Math.max(1, answer.moveCount),
    answer.pressureEvents / Math.max(1, answer.moveCount),
    answer.squeezeEvents / Math.max(1, answer.moveCount),
    answer.contactEvents / Math.max(1, answer.moveCount),
    answer.escapeEvents * countScale,
    answer.jumpEvents * countScale,
    answer.meanOwnLiberties / board.size,
    answer.minOwnLiberties / board.size,
    answer.meanOwnGroupSize * countScale,
    answer.opponentResponseMoves / Math.max(1, answer.moveCount),
  ];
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
  const sequenceFeatures = extractSequenceFeatures(sample, board, toPlay);
  const combined = [...features, ...sequenceFeatures];
  if (combined.length !== CONCEPT_FEATURE_NAMES.length) throw new Error("concept feature schema length mismatch");
  if (combined.some((value) => !Number.isFinite(value))) throw new Error("concept feature extraction produced a non-finite value");
  return combined;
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
  const conceptSupport = Object.fromEntries(concepts.map((concept) => [
    concept, examples.filter((example) => example.labels.includes(concept)).length,
  ]));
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
    schemaVersion: 2,
    modelType: "multilabel-go-concept-sequence-classifier",
    modelVersion: options.modelVersion,
    featureNames: [...CONCEPT_FEATURE_NAMES],
    concepts,
    conceptSupport,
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
  if (model.schemaVersion !== 2 || !model.conceptSupport
    || model.featureNames.join("|") !== CONCEPT_FEATURE_NAMES.join("|")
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
    const row = model.weights[index] ?? [];
    const topFeatureContributions = features.map((featureValue, featureIndex) => ({
      featureName: model.featureNames[featureIndex] ?? `feature_${featureIndex}`,
      featureValue,
      weight: row[featureIndex] ?? 0,
      contribution: featureValue * (row[featureIndex] ?? 0),
    })).filter((item) => item.featureName !== "bias" && Math.abs(item.contribution) > 1e-9)
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution)
        || a.featureName.localeCompare(b.featureName))
      .slice(0, 5)
      .map((item) => ({
        featureName: item.featureName,
        featureValue: Number(item.featureValue.toFixed(6)),
        weight: Number(item.weight.toFixed(6)),
        contribution: Number(item.contribution.toFixed(6)),
      }));
    return {
      concept,
      probability: Number(probability.toFixed(6)),
      predicted: probability >= threshold,
      trainingProblemCount: model.conceptSupport[concept] ?? 0,
      decisionTrace: {
        bias: Number((model.biases[index] ?? 0).toFixed(6)),
        logit: Number(score.toFixed(6)),
        topFeatureContributions,
      },
    };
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
