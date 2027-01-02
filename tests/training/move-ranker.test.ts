import { describe, expect, it } from "vitest";
import { evaluateMoveRanker, FEATURE_NAMES, trainMoveRanker, uniqueMoveExamples } from "../../src/training/move-ranker.js";
import type { TrainingSample } from "../../src/datasets/types.js";

function sample(problemId: string, move: string, concept: string): TrainingSample {
  return {
    schemaVersion: 1,
    sampleId: `${problemId}@1:${concept}`,
    source: { problemId, revision: 1 },
    input: { sgf: "(;GM[1]FF[4]SZ[9]AB[ce][ee][df]AW[de])", difficultyKyu: 15, designGoal: "Test a local move.", variations: [] },
    target: { concept, moves: [move], explanation: "Capture.", teacherEvidence: ["Teacher-verified move evidence."], allVerifiedTags: [concept] },
    split: "train",
  };
}

describe("move ranker", () => {
  it("deduplicates multiple verified tags into one move-learning example", () => {
    const examples = uniqueMoveExamples([
      sample("p1", "dd", "atari"),
      sample("p1", "dd", "capture"),
    ]);
    expect(examples).toHaveLength(1);
    expect(examples[0]?.candidates.length).toBeGreaterThan(1);
    expect(examples[0]?.target).toBe("dd");
  });

  it("encodes the answer capture and adjacent atari as board-derived candidate features", () => {
    const example = uniqueMoveExamples([sample("p1", "dd", "capture")])[0];
    const target = example?.candidates.find((candidate) => candidate.coordinate === "dd");
    expect(target).toBeDefined();
    expect(target?.features[FEATURE_NAMES.indexOf("enemy_atari_groups")]).toBe(1);
    expect(target?.features[FEATURE_NAMES.indexOf("captured_stones")]).toBeGreaterThan(0);
    expect(target?.features[FEATURE_NAMES.indexOf("captured_groups")]).toBe(1);
  });

  it("trains and evaluates a deterministic legal-move ranking model", () => {
    const examples = uniqueMoveExamples([
      sample("p1", "dd", "atari"),
      sample("p1", "dd", "capture"),
    ]);
    const model = trainMoveRanker(examples, { epochs: 5 });
    expect(model.weights).toHaveLength(model.featureNames.length);
    expect(model.modelType).toBe("linear-softmax-go-move-ranker");
    expect(model.qualification).toBe("smoke-test-only-not-for-promotion");
    const result = evaluateMoveRanker(model, examples);
    expect(result.problemCount).toBe(1);
    expect(result.qualification).toBe("insufficient-independent-problems");
  });

  it("rejects an illegal target move", () => {
    expect(() => uniqueMoveExamples([sample("p1", "ce", "capture")]))
      .toThrow("not a legal candidate");
  });
});
