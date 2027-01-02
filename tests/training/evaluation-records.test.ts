import { describe, expect, it } from "vitest";
import type { TrainingSample } from "../../src/datasets/types.js";
import type { ConceptProblemPrediction } from "../../src/training/concept-classifier.js";
import {
  buildEvaluationReferenceRecords,
  toModelInferenceRecords,
} from "../../src/training/evaluation-records.js";

function sample(tag: string, sampleId = tag): TrainingSample {
  return {
    schemaVersion: 1,
    sampleId,
    source: { problemId: "p1", revision: 2 },
    input: {
      sgf: "(;GM[1]FF[4]SZ[9]PL[B])",
      difficultyKyu: 15,
      designGoal: "test",
      variations: [],
    },
    target: {
      concept: tag,
      moves: ["aa"],
      explanation: `Teacher explanation for ${tag}`,
      teacherEvidence: [`Evidence for ${tag}`],
      allVerifiedTags: ["做眼", "连接"],
    },
    split: "challenge",
  };
}

describe("separated model inference and teacher references", () => {
  it("never copies teacher trueTags into model inference records", () => {
    const rows: ConceptProblemPrediction[] = [{
      problemId: "p1", revision: 2, trueTags: ["做眼"],
      predictions: [{ concept: "做眼", probability: 0.81, predicted: true, trainingProblemCount: 3, decisionTrace: { bias: 0, logit: 1.45, topFeatureContributions: [] } }],
    }];
    const [inference] = toModelInferenceRecords(rows, "challenge", "plm-test");
    expect(inference).toEqual({
      problemId: "p1", revision: 2, split: "challenge", modelVersion: "plm-test",
      predictions: [{ concept: "做眼", probability: 0.81, predicted: true, trainingProblemCount: 3, decisionTrace: { bias: 0, logit: 1.45, topFeatureContributions: [] } }],
    });
    expect(inference).not.toHaveProperty("trueTags");
    expect(inference).not.toHaveProperty("teacherEvidence");
  });

  it("keeps verified tags and teacher evidence in a separate reference record", () => {
    const refs = buildEvaluationReferenceRecords([sample("做眼", "s1"), sample("连接", "s2")], "challenge");
    expect(refs).toHaveLength(1);
    expect(refs[0]).toMatchObject({
      problemId: "p1", revision: 2, split: "challenge",
      referenceType: "teacher-verified",
      verifiedTags: ["做眼", "连接"],
      teacherEvidence: expect.arrayContaining(["Evidence for 连接", "Evidence for 做眼"]),
      sampleIds: ["s1", "s2"],
    });
  });
});
