import type { TrainingSample } from "../datasets/types.js";
import type { ConceptProblemPrediction } from "./concept-classifier.js";

export type EvaluationSplit = "dev" | "challenge";

export interface ModelInferenceRecord {
  problemId: string;
  revision: number;
  split: EvaluationSplit;
  modelVersion: string;
  predictions: ConceptProblemPrediction["predictions"];
}

export interface EvaluationReferenceRecord {
  problemId: string;
  revision: number;
  split: EvaluationSplit;
  referenceType: "teacher-verified";
  verifiedTags: string[];
  teacherEvidence: string[];
  teacherExplanation: string[];
  sampleIds: string[];
}

export function toModelInferenceRecords(
  rows: ConceptProblemPrediction[],
  split: EvaluationSplit,
  modelVersion: string,
): ModelInferenceRecord[] {
  return rows.map(({ problemId, revision, predictions }) => ({
    problemId, revision, split, modelVersion,
    predictions: predictions.map((prediction) => ({ ...prediction })),
  })).sort((a, b) => a.problemId.localeCompare(b.problemId));
}

export function buildEvaluationReferenceRecords(
  samples: TrainingSample[],
  split: EvaluationSplit,
): EvaluationReferenceRecord[] {
  const grouped = new Map<string, EvaluationReferenceRecord>();
  for (const sample of samples) {
    const key = `${sample.source.problemId}@${sample.source.revision}`;
    const existing = grouped.get(key) ?? {
      problemId: sample.source.problemId,
      revision: sample.source.revision,
      split,
      referenceType: "teacher-verified" as const,
      verifiedTags: [],
      teacherEvidence: [],
      teacherExplanation: [],
      sampleIds: [],
    };
    existing.verifiedTags.push(...sample.target.allVerifiedTags);
    existing.teacherEvidence.push(...sample.target.teacherEvidence);
    existing.teacherExplanation.push(sample.target.explanation);
    existing.sampleIds.push(sample.sampleId);
    grouped.set(key, existing);
  }
  return [...grouped.values()]
    .map((row) => ({
      ...row,
      verifiedTags: [...new Set(row.verifiedTags)].sort(),
      teacherEvidence: [...new Set(row.teacherEvidence)].sort(),
      teacherExplanation: [...new Set(row.teacherExplanation)].sort(),
      sampleIds: [...new Set(row.sampleIds)].sort(),
    }))
    .sort((a, b) => a.problemId.localeCompare(b.problemId));
}
