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
  evidenceMoveIndices: number[];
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

const outputs: Record<Split, SupervisionRow[]> = { train: [], dev: [], challenge: [] };
const skipped: Array<{ problemId: string; variationId: string; reason: string }> = [];
for (const [problemId, groups] of evidenceByProblem) {
  const problem = problems.get(problemId);
  if (!problem) throw new Error("teacher-evidenced problem is missing: " + problemId);
  const split = splitByProblem.get(problemId);
  if (!split) throw new Error("teacher-evidenced problem has no dataset split: " + problemId);
  const input = toEvolutionV4Problem(problem, { includeAlternative: true });
  for (const group of groups.values()) {
    const primary = [...group.tags].filter(([, role]) => role === "primary").map(([tag]) => tag);
    if (primary.length > 1) {
      skipped.push({ problemId, variationId: group.variationId, reason: "multiple primary tags: " + primary.join(", ") });
      continue;
    }
    const lastMoveIndex = Math.max(...group.moveIndices);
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
        evidenceMoveIndices: [...group.moveIndices].sort((a, b) => a - b),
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
const concepts = [...new Set(outputs.train.flatMap((row) => row.targets.map((target) => target.concept)))]
  .sort((a, b) => a.localeCompare(b));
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
  source: "retained PLM problems with approved teacher tagEvidence",
  targetRoles: ["primary", "supporting"],
  inferenceInputsExcludeTeacherTags: true,
  teacherRoleUsage: "supervision targets only; never included in the 191-value feature sequences",
  splits: Object.fromEntries((["train", "dev", "challenge"] as const).map((split) => [
    split,
    {
      sequenceCount: outputs[split].length,
      problemCount: new Set(outputs[split].map((row) => row.problemId)).size,
      conceptSupport: Object.fromEntries(concepts.map((concept) => [
        concept, outputs[split].filter((row) => row.targets.some((target) => target.concept === concept)).length,
      ])),
    },
  ])),
  skippedVariationCount: skipped.length,
  primaryTargetMaskedSequenceCount: [...outputs.train, ...outputs.dev, ...outputs.challenge]
    .filter((row) => row.primaryConcept === null).length,
  skippedReasons: Object.fromEntries([...new Set(skipped.map((item) => item.reason))].map((reason) => [
    reason, skipped.filter((item) => item.reason === reason).length,
  ])),
};
await writeFile(outputDir + "/manifest.json", JSON.stringify(manifest, null, 2) + "\n");
process.stdout.write("Built V4 purpose supervision: train=" + outputs.train.length
  + ", dev=" + outputs.dev.length + ", challenge=" + outputs.challenge.length
  + ", concepts=" + concepts.length + ", skipped=" + skipped.length + "\n");
