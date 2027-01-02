import { describe, expect, it } from "vitest";
import type { TrainingSample } from "../../src/datasets/types.js";
import {
  CONCEPT_FEATURE_NAMES,
  createConceptExamples,
  extractConceptFeatures,
  evaluateConceptClassifier,
  predictConcepts,
  trainConceptClassifier,
} from "../../src/training/concept-classifier.js";

function sample(
  problemId: string,
  concept: string,
  moves: string[] = ["cd"],
  variations: TrainingSample["input"]["variations"] = [],
): TrainingSample {
  return {
    schemaVersion: 1,
    sampleId: `${problemId}:${concept}`,
    source: { problemId, revision: 1 },
    input: {
      sgf: "(;GM[1]FF[4]SZ[9]AB[bc][cb][dc]AW[cc]PL[B])",
      difficultyKyu: 15,
      designGoal: "Test a local tactical concept.",
      variations,
    },
    target: { concept, moves, explanation: "Black captures the white stone.", teacherEvidence: ["Teacher-verified capture evidence."], allVerifiedTags: [concept] },
    split: "train",
  };
}

describe("dynamic Go-concept classifier", () => {
  it("groups multi-tag rows into one independent problem example", () => {
    const examples = createConceptExamples([
      sample("p1", "挖"), sample("p1", "打吃"), sample("p2", "做眼"),
    ]);
    expect(examples).toHaveLength(2);
    expect(examples[0]?.labels).toEqual(["打吃", "挖"]);
    expect(examples[0]?.features).toHaveLength(CONCEPT_FEATURE_NAMES.length);
  });

  it("uses later answer moves and alternative branches, not only the first move", () => {
    const shortLine = sample("p1", "打吃", ["cd"]);
    const longerLine = sample("p2", "打吃", ["cd", "de"]);
    const withAlternative = sample("p3", "打吃", ["cd"], [
      { id: "bad", purpose: "incorrect", moves: ["aa", "bb"] },
    ]);
    const shortFeatures = extractConceptFeatures(shortLine);
    const longerFeatures = extractConceptFeatures(longerLine);
    const alternativeFeatures = extractConceptFeatures(withAlternative);
    const moveCountIndex = CONCEPT_FEATURE_NAMES.indexOf("sequence_answer_move_count");
    const incorrectCountIndex = CONCEPT_FEATURE_NAMES.indexOf("incorrect_branch_count");
    expect(longerFeatures[moveCountIndex]).toBeGreaterThan(shortFeatures[moveCountIndex]!);
    expect(alternativeFeatures[incorrectCountIndex]).toBeGreaterThan(shortFeatures[incorrectCountIndex]!);
  });

  it("trains and predicts arbitrary teacher-created tags without a fixed label enum", () => {
    const examples = createConceptExamples([
      sample("p1", "挖"), sample("p1", "打吃"),
      sample("p2", "挖"), sample("p3", "做眼"),
      sample("p4", "做眼"), sample("p5", "倒脱靴"),
    ]);
    const model = trainConceptClassifier(examples, { modelVersion: "test-dynamic-tags", epochs: 40 });
    expect(model.concepts).toEqual(["倒脱靴", "做眼", "打吃", "挖"]);
    expect(model.schemaVersion).toBe(2);
    expect(model.trainingProblemCount).toBe(5);
    expect(model.conceptSupport["做眼"]).toBe(2);
    expect(model.conceptSupport["倒脱靴"]).toBe(1);
    const output = predictConcepts(model, examples[0]!.features);
    expect(output).toHaveLength(4);
    expect(output.every((row) => Number.isFinite(row.probability))).toBe(true);
    expect(output.every((row) => row.trainingProblemCount >= 1)).toBe(true);
    expect(output.every((row) => row.decisionTrace.topFeatureContributions.length <= 5)).toBe(true);
    expect(output.every((row) => Number.isFinite(row.decisionTrace.logit))).toBe(true);
    const report = evaluateConceptClassifier(model, examples);
    expect(report.predictions).toHaveLength(5);
    expect(report.perTag.map((row) => row.tag)).toEqual(model.concepts);
  });
});
