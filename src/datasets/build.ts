import { createHash } from "node:crypto";
import { extractTrainingSamples } from "./extract.js";
import { validateProblem } from "../problems/validate.js";
import { getHumanReviewStatus, type ProblemRecord } from "../problems/types.js";
import { verifyProblemFacts } from "../rules/verify.js";
import type { TrainingSample } from "./types.js";

export type DatasetSplit = "train" | "dev" | "challenge";

export interface DatasetBuildResult {
  schemaVersion: 1;
  assignment: Record<string, DatasetSplit>;
  samples: Record<DatasetSplit, TrainingSample[]>;
  manifest: {
    schemaVersion: 1;
    splitMethod: "stable-position-group-hash-v1";
    sourceProblemCount: number;
    eligibleProblemCount: number;
    sampleCount: number;
    splits: Record<DatasetSplit, { problemCount: number; sampleCount: number; problemIds: string[] }>;
  };
}

function stableKey(problemId: string): string {
  return createHash("sha256").update(problemId).digest("hex");
}

function emptyDataset(sourceProblemCount: number): DatasetBuildResult {
  const emptySplit = () => ({ problemCount: 0, sampleCount: 0, problemIds: [] as string[] });
  return {
    schemaVersion: 1,
    assignment: {},
    samples: { train: [], dev: [], challenge: [] },
    manifest: {
      schemaVersion: 1,
      splitMethod: "stable-position-group-hash-v1",
      sourceProblemCount,
      eligibleProblemCount: 0,
      sampleCount: 0,
      splits: { train: emptySplit(), dev: emptySplit(), challenge: emptySplit() },
    },
  };
}

export function selectLatestProblemRevisions(problems: ProblemRecord[]): ProblemRecord[] {
  const latest = new Map<string, ProblemRecord>();
  const seenRevisions = new Set<string>();
  for (const problem of problems) {
    const key = `${problem.problemId}@${problem.revision}`;
    if (seenRevisions.has(key)) throw new Error(`duplicate problem revision: ${key}`);
    seenRevisions.add(key);
    const previous = latest.get(problem.problemId);
    if (!previous || problem.revision > previous.revision) latest.set(problem.problemId, problem);
  }
  return [...latest.values()].sort((a, b) => a.problemId.localeCompare(b.problemId));
}

export function buildDataset(problems: ProblemRecord[]): DatasetBuildResult {
  const latest = selectLatestProblemRevisions(problems);
  for (const problem of latest) {
    const errors = validateProblem(problem);
    const verified = verifyProblemFacts(problem);
    if (verified.status !== problem.validation.status) {
      errors.push(`stored validation status ${problem.validation.status} does not match rule result ${verified.status}`);
    }
    const storedChecks = new Map(problem.validation.checks.map((check) => [check.id, check.status]));
    for (const check of verified.checks) {
      if (storedChecks.get(check.id) !== check.status) {
        errors.push(`rule check ${check.id} is stored as ${storedChecks.get(check.id) ?? "missing"}, expected ${check.status}`);
      }
    }
    if (errors.length) throw new Error(`${problem.problemId}@${problem.revision}: ${errors.join("; ")}`);
  }

  const eligible = latest.filter((problem) => {
    const validationAllowsTraining = problem.validation.checks.length > 0
      && problem.validation.checks
        .filter((check) => !check.id.startsWith("tag:"))
        .every((check) => check.status === "passed");
    return getHumanReviewStatus(problem) === "retained"
      && validationAllowsTraining
      && problem.teacherReview.status === "approved"
      && problem.teacherReview.verifiedTags.length > 0;
  });
  if (eligible.length < 3) return emptyDataset(problems.length);

  const positionGroups = new Map<string, ProblemRecord[]>();
  for (const problem of eligible) {
    const fingerprint = stableKey(problem.sgf.replace(/\s+/g, ""));
    const group = positionGroups.get(fingerprint) ?? [];
    group.push(problem);
    positionGroups.set(fingerprint, group);
  }
  const orderedGroups = [...positionGroups.entries()]
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([fingerprint, group]) => ({
      fingerprint,
      problems: group.sort((a, b) => a.problemId.localeCompare(b.problemId)),
    }));
  if (orderedGroups.length < 3) return emptyDataset(problems.length);
  // Once the dataset is large enough, allocate 70% to training and keep
  // independent 15% dev / 15% challenge holdouts. Small fixtures retain the
  // conservative 60/20/20 split so all three partitions remain populated.
  const trainRatio = orderedGroups.length >= 10 ? 0.7 : 0.6;
  const devRatio = orderedGroups.length >= 10 ? 0.15 : 0.2;
  const trainGroupCount = Math.max(1, Math.floor(orderedGroups.length * trainRatio));
  const devGroupCount = Math.max(1, Math.floor(orderedGroups.length * devRatio));
  if (trainGroupCount + devGroupCount >= orderedGroups.length) return emptyDataset(problems.length);

  const assignment: Record<string, DatasetSplit> = {};
  orderedGroups.forEach((group, index) => {
    const split: DatasetSplit = index < trainGroupCount
      ? "train"
      : index < trainGroupCount + devGroupCount ? "dev" : "challenge";
    for (const problem of group.problems) assignment[problem.problemId] = split;
  });

  const samples: Record<DatasetSplit, TrainingSample[]> = {
    train: [], dev: [], challenge: [],
  };
  for (const problem of eligible) {
    const split = assignment[problem.problemId];
    if (!split) throw new Error(`missing split assignment for ${problem.problemId}`);
    for (const sample of extractTrainingSamples(problem)) samples[split].push({ ...sample, split });
  }
  for (const split of Object.keys(samples) as DatasetSplit[]) {
    samples[split].sort((a, b) => a.sampleId.localeCompare(b.sampleId));
  }

  const splitProblemIds = (split: DatasetSplit) =>
    eligible.filter((problem) => assignment[problem.problemId] === split)
      .map((problem) => problem.problemId).sort();
  const splitStats = (["train", "dev", "challenge"] as const).reduce((result, split) => {
    result[split] = {
      problemCount: splitProblemIds(split).length,
      sampleCount: samples[split].length,
      problemIds: splitProblemIds(split),
    };
    return result;
  }, {} as DatasetBuildResult["manifest"]["splits"]);

  const allAssigned = Object.values(assignment);
  if (!allAssigned.includes("train") || !allAssigned.includes("dev") || !allAssigned.includes("challenge")) {
    throw new Error("dataset split is incomplete");
  }
  const problemSplitCount = new Map<string, number>();
  for (const split of ["train", "dev", "challenge"] as const) {
    for (const sample of samples[split]) {
      problemSplitCount.set(sample.source.problemId, (problemSplitCount.get(sample.source.problemId) ?? 0) + 1);
    }
  }
  if ([...problemSplitCount.keys()].some((problemId) =>
    ["train", "dev", "challenge"].filter((split) =>
      samples[split as DatasetSplit].some((sample) => sample.source.problemId === problemId),
    ).length !== 1,
  )) throw new Error("problem leakage detected across dataset splits");

  return {
    schemaVersion: 1,
    assignment,
    samples,
    manifest: {
      schemaVersion: 1,
      splitMethod: "stable-position-group-hash-v1",
      sourceProblemCount: problems.length,
      eligibleProblemCount: eligible.length,
      sampleCount: Object.values(samples).reduce((sum, items) => sum + items.length, 0),
      splits: splitStats,
    },
  };
}

export function toJsonl(samples: TrainingSample[]): string {
  return samples.length ? samples.map((sample) => JSON.stringify(sample)).join("\n") + "\n" : "";
}
