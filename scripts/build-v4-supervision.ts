import { mkdir, readFile, writeFile } from "node:fs/promises";
import type { ProblemRecord, TeacherTagEvidence } from "../src/problems/types.js";
import { toEvolutionV4Problem } from "../src/comparison/evolution-v4-input.js";
import { encodeVariationSequenceV5 } from "../inference/src/evolution-v4.mjs";

type Split = "train" | "dev" | "challenge";
interface SampleRow {
  source: { problemId: string; revision: number };
  split: Split;
  target: { tagEvidence?: TeacherTagEvidence[] };
}
interface EvidenceGroup {
  variationId: string;
  tags: Map<string, "primary" | "supporting">;
  moveIndices: Set<number>;
  evidenceKeys: Set<string>;
  untypedTargets: Set<string>;
  variationOutcome: "works" | "fails" | "unresolved";
}
interface SupervisionRow {
  schemaVersion: 1;
  problemId: string;
  revision: number;
  split: Split;
  variationId: string;
  features: number[][];
  targets: { concept: string; role: "primary" | "supporting" }[];
  primaryConcept: string | null;
  untypedTargets: string[];
  negativeTargets: string[];
  evidenceScope: "move-specific" | "problem-shared";
  evidenceMoveIndices: number[];
  variationOutcome: "works" | "fails" | "unresolved";
}

const index = JSON.parse(await readFile("problems/index.json", "utf8")) as {
  problems: Array<{ problemId: string; revision: number; path: string }>;
};
const latest = new Map<string, (typeof index.problems)[number]>();
for (const item of index.problems) {
  const previous = latest.get(item.problemId);
  if (!previous || item.revision > previous.revision) latest.set(item.problemId, item);
}
const problems = new Map<string, ProblemRecord>();
for (const item of latest.values()) {
  problems.set(item.problemId, JSON.parse(await readFile(item.path, "utf8")) as ProblemRecord);
}
const splitByProblem = new Map<string, Split>();
const evidenceByProblem = new Map<string, Map<string, EvidenceGroup>>();
for (const split of ["train", "dev", "challenge"] as const) {
  const raw = await readFile("dist/dataset/" + split + ".jsonl", "utf8");
  const rows = raw.split("\n").filter(Boolean).map((line) => JSON.parse(line) as SampleRow);
  for (const row of rows) {
    const problemId = row.source.problemId;
    const existingSplit = splitByProblem.get(problemId);
    if (existingSplit && existingSplit !== split) throw new Error("problem split leakage: " + problemId);
    splitByProblem.set(problemId, split);
    if (!row.target.tagEvidence?.length) continue;
    const groups = evidenceByProblem.get(problemId) ?? new Map<string, EvidenceGroup>();
    evidenceByProblem.set(problemId, groups);
    for (const evidence of row.target.tagEvidence) {
      if (!evidence.variationId || !evidence.moveIndices.length) continue;
      const group = groups.get(evidence.variationId) ?? {
        variationId: evidence.variationId,
        tags: new Map<string, "primary" | "supporting">(),
        moveIndices: new Set<number>(),
        evidenceKeys: new Set<string>(),
        untypedTargets: new Set<string>(),
        variationOutcome: "unresolved",
      };
      groups.set(evidence.variationId, group);
      const previousRole = group.tags.get(evidence.tag);
      if (previousRole && previousRole !== evidence.role) {
        throw new Error(problemId + "/" + evidence.variationId + ": conflicting teacher roles for " + evidence.tag);
      }
      group.tags.set(evidence.tag, evidence.role);
      for (const moveIndex of [...evidence.moveIndices, ...(evidence.opponentResponseMoveIndices ?? [])]) {
        if (!Number.isInteger(moveIndex) || moveIndex < 0) throw new Error("invalid teacher evidence move index");
        group.moveIndices.add(moveIndex);
      }
      group.evidenceKeys.add(evidence.tag + ":" + evidence.role + ":" + evidence.moveIndices.join(","));
    }
  }
}

// Legacy approved reviews can have verified problem-level tags without move-specific evidence.
// Keep those labels as role-unknown presence supervision on each validated correct variation.
for (const [problemId, split] of splitByProblem) {
  const problem = problems.get(problemId);
  if (!problem || problem.teacherReview.status !== "approved") continue;
  const groups = evidenceByProblem.get(problemId) ?? new Map<string, EvidenceGroup>();
  const evidencedTags = new Set([...groups.values()].flatMap((group) => [...group.tags.keys()]));
  const untypedTags = problem.teacherReview.verifiedTags.filter((tag) => !evidencedTags.has(tag));
  if (!untypedTags.length) continue;
  const correctVariations = problem.variations.filter((variation) => variation.purpose === "correct" && variation.moves.length > 0);
  for (const variation of correctVariations) {
    const key = variation.id + "\\u0000problem-shared";
    const group = groups.get(key) ?? {
      variationId: variation.id,
      tags: new Map<string, "primary" | "supporting">(),
      moveIndices: new Set<number>(),
      evidenceKeys: new Set<string>(),
      untypedTargets: new Set<string>(),
      variationOutcome: "unresolved",
    };
    for (const tag of untypedTags) group.untypedTargets.add(tag);
    groups.set(key, group);
  }
  if (groups.size) evidenceByProblem.set(problemId, groups);
  void split;
}

// Teacher-reviewed branch labels are independent supervision from the user-selected PLM problem set.
for (const [problemId] of splitByProblem) {
  const problem = problems.get(problemId);
  if (!problem || problem.teacherReview.status !== "approved") continue;
  const groups = evidenceByProblem.get(problemId) ?? new Map<string, EvidenceGroup>();
  for (const variation of problem.variations) {
    if (variation.purpose !== "correct" && variation.purpose !== "incorrect") continue;
    const group = groups.get(variation.id) ?? {
      variationId: variation.id,
      tags: new Map<string, "primary" | "supporting">(),
      moveIndices: new Set<number>(),
      evidenceKeys: new Set<string>(),
      untypedTargets: new Set<string>(),
      variationOutcome: "unresolved" as const,
    };
    group.variationOutcome = variation.purpose === "correct" ? "works" : "fails";
    groups.set(variation.id, group);
  }
  if (groups.size) evidenceByProblem.set(problemId, groups);
}

const outputs: Record<Split, SupervisionRow[]> = { train: [], dev: [], challenge: [] };
const skipped: Array<{ problemId: string; variationId: string; reason: string }> = [];
for (const [problemId, groups] of evidenceByProblem) {
  const problem = problems.get(problemId);
  if (!problem) throw new Error("teacher-evidenced problem is missing: " + problemId);
  const split = splitByProblem.get(problemId);
  if (!split) throw new Error("teacher-evidenced problem has no dataset split: " + problemId);
  const input = toEvolutionV4Problem(problem, { includeAlternative: true, includeIncorrect: true });
  for (const group of groups.values()) {
    const primary = [...group.tags].filter(([, role]) => role === "primary").map(([tag]) => tag);
    if (primary.length > 1) {
      skipped.push({ problemId, variationId: group.variationId, reason: "multiple primary tags: " + primary.join(", ") });
      continue;
    }
    if (group.tags.size === 0 && group.untypedTargets.size === 0 && group.variationOutcome === "unresolved") continue;
    const variation = input.variations.find((item) => item.id === group.variationId);
    if (!variation?.moves.length) {
      skipped.push({ problemId, variationId: group.variationId, reason: "teacher-evidenced variation has no moves" });
      continue;
    }
    const lastMoveIndex = group.moveIndices.size
      ? Math.max(...group.moveIndices)
      : variation.moves.length - 1;
    try {
      const features = encodeVariationSequenceV5(input, group.variationId, lastMoveIndex);
      if (!features.length || features.some((row) => row.length !== 191 || row.some((value) => !Number.isFinite(value)))) {
        throw new Error("V4 feature sequence failed the 191-value finite-number contract");
      }
      outputs[split].push({
        schemaVersion: 1,
        problemId,
        revision: problem.revision,
        split,
        variationId: group.variationId,
        features,
        targets: [...group.tags].map(([concept, role]) => ({ concept, role }))
          .sort((a, b) => a.concept.localeCompare(b.concept)),
        primaryConcept: primary[0] ?? null,
        untypedTargets: [...group.untypedTargets].sort((a, b) => a.localeCompare(b)),
        negativeTargets: [...new Set(problem.teacherReview.excludedTags ?? [])].sort((a, b) => a.localeCompare(b)),
        evidenceScope: group.untypedTargets.size > 0 ? "problem-shared" : "move-specific",
        evidenceMoveIndices: [...group.moveIndices].sort((a, b) => a - b),
        variationOutcome: group.variationOutcome,
      });
    } catch (error) {
      skipped.push({
        problemId, variationId: group.variationId,
        reason: error instanceof Error ? error.message : String(error),
      });
    }
  }
}
for (const split of ["train", "dev", "challenge"] as const) {
  outputs[split].sort((a, b) => a.problemId.localeCompare(b.problemId) || a.variationId.localeCompare(b.variationId));
}
const ontology = JSON.parse(await readFile("schemas/concept-ontology-v4.json", "utf8")) as {
  referenceVocabulary: { repository: string; modelVersion: string; conceptCount: number; conceptIds: string[] };
  mappings: Record<string, { evolutionV4RelatedConcepts: string[]; relation: string }>;
  dynamicConceptPolicy: { fixedMaximum: number | null; unknownTeacherTags: string; mapping: string };
};
const concepts = [...new Set([
  ...ontology.referenceVocabulary.conceptIds,
  ...[...outputs.train, ...outputs.dev, ...outputs.challenge].flatMap((row) => [
    ...row.targets.map((target) => target.concept), ...row.untypedTargets, ...row.negativeTargets,
  ]),
  ...[...problems.values()].filter((problem) => problem.teacherReview.status === "approved")
    .flatMap((problem) => [...problem.teacherReview.verifiedTags, ...(problem.teacherReview.excludedTags ?? [])]),
])].sort((a, b) => a.localeCompare(b));
const outputDir = "dist/dataset/v4-purpose-supervision";
await mkdir(outputDir, { recursive: true });
for (const split of ["train", "dev", "challenge"] as const) {
  const body = outputs[split].map((row) => JSON.stringify(row)).join("\n") + (outputs[split].length ? "\n" : "");
  await writeFile(outputDir + "/" + split + ".jsonl", body);
}
await writeFile(outputDir + "/skipped.json", JSON.stringify(skipped, null, 2) + "\n");
const manifest = {
  schemaVersion: 1,
  modelArchitecture: "weiqi-evolution-v4-rule-facts-bidirectional-gru",
  preprocessingVersion: "counterfactual-rule-features-v5",
  featureCount: 191,
  concepts,
  conceptVocabularySource: "reference ontology plus every approved PLM teacher tag in train/dev/challenge; unsupported concepts remain explicitly untrained",
  source: "retained PLM problems with approved teacher tagEvidence and reviewed variation outcomes",
  conceptOntology: {
    referenceRepository: ontology.referenceVocabulary.repository,
    referenceModelVersion: ontology.referenceVocabulary.modelVersion,
    referenceConceptCount: ontology.referenceVocabulary.conceptCount,
    fixedMaximum: ontology.dynamicConceptPolicy.fixedMaximum,
    mappings: Object.fromEntries(concepts.map((concept) => [concept, ontology.mappings[concept] ?? {
      evolutionV4RelatedConcepts: [], relation: "unmapped-dynamic-concept",
    }])),
    dynamicUnknownTagsPreserved: true,
  },
  targetRoles: ["primary", "supporting"],
  variationOutcomeTargets: ["works", "fails"],
  variationOutcomeSource: "approved teacher-reviewed variation purpose; alternative branches remain masked",
  inferenceInputsExcludeTeacherTags: true,
  teacherRoleUsage: "supervision targets only; never included in the 191-value feature sequences",
  splits: Object.fromEntries((["train", "dev", "challenge"] as const).map((split) => [
    split,
    {
      sequenceCount: outputs[split].length,
      problemCount: new Set(outputs[split].map((row) => row.problemId)).size,
      variationOutcomeSupport: Object.fromEntries((["works", "fails", "unresolved"] as const).map((outcome) => [
        outcome, outputs[split].filter((row) => row.variationOutcome === outcome).length,
      ])),
      conceptSupport: Object.fromEntries(concepts.map((concept) => [
        concept, outputs[split].filter((row) =>
          row.targets.some((target) => target.concept === concept) || row.untypedTargets.includes(concept),
        ).length,
      ])),
    },
  ])),
  skippedVariationCount: skipped.length,
  primaryTargetMaskedSequenceCount: [...outputs.train, ...outputs.dev, ...outputs.challenge]
    .filter((row) => row.primaryConcept === null).length,
  problemSharedSequenceCount: [...outputs.train, ...outputs.dev, ...outputs.challenge]
    .filter((row) => row.evidenceScope === "problem-shared").length,
  untypedTagTargetCount: [...outputs.train, ...outputs.dev, ...outputs.challenge]
    .reduce((count, row) => count + row.untypedTargets.length, 0),
  skippedReasons: Object.fromEntries([...new Set(skipped.map((item) => item.reason))].map((reason) => [
    reason, skipped.filter((item) => item.reason === reason).length,
  ])),
};
await writeFile(outputDir + "/manifest.json", JSON.stringify(manifest, null, 2) + "\n");
process.stdout.write("Built V4 purpose supervision: train=" + outputs.train.length
  + ", dev=" + outputs.dev.length + ", challenge=" + outputs.challenge.length
  + ", concepts=" + concepts.length + ", skipped=" + skipped.length + "\n");
