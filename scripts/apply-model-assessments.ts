import { readdir, readFile, writeFile } from "node:fs/promises";
import type { ModelAssessmentRecord, ProblemRecord } from "../src/problems/types.js";
import { validateProblem } from "../src/problems/validate.js";

interface AssessmentEntry {
  problemId: string;
  assessments: ModelAssessmentRecord["assessments"];
}
interface AssessmentBatch {
  schemaVersion: 1;
  reviewId: string;
  reviewer: "ChatGPT";
  modelVersion: string;
  assessedAt: string;
  problems: AssessmentEntry[];
}

const files = (await readdir("reviews"))
  .filter((name) => /^chatgpt-model-assessment-.*\.json$/.test(name)).sort();
const byProblem = new Map<string, Array<{ modelVersion: string; assessedAt: string; assessments: ModelAssessmentRecord["assessments"] }>>();
for (const name of files) {
  const batch = JSON.parse(await readFile(`reviews/${name}`, "utf8")) as AssessmentBatch;
  if (batch.schemaVersion !== 1 || batch.reviewer !== "ChatGPT" || !batch.reviewId
    || !batch.modelVersion.trim() || !Number.isFinite(Date.parse(batch.assessedAt))
    || !Array.isArray(batch.problems)) throw new Error(`invalid model assessment batch: ${name}`);
  for (const entry of batch.problems) {
    if (!entry.problemId || !Array.isArray(entry.assessments)) throw new Error(`invalid model assessment entry: ${name}`);
    const rows = byProblem.get(entry.problemId) ?? [];
    rows.push({ modelVersion: batch.modelVersion, assessedAt: batch.assessedAt, assessments: entry.assessments });
    byProblem.set(entry.problemId, rows);
  }
}

const index = JSON.parse(await readFile("problems/index.json", "utf8")) as {
  problems: Array<{ problemId: string; path: string }>;
};
let changed = 0;
const errors: string[] = [];
for (const item of index.problems) {
  const entries = byProblem.get(item.problemId);
  if (!entries?.length) continue;
  try {
    const original = await readFile(item.path, "utf8");
    const problem = JSON.parse(original) as ProblemRecord;
    for (const entry of entries) {
      // A predicted tag crossing a probability threshold is not proof of Go
      // understanding. Require the model's own concept-specific reasoning and
      // a traceable output before accepting a ChatGPT "good" assessment.
      const verifiedTags = new Set(problem.teacherReview.verifiedTags);
      const supplied = new Map(entry.assessments
        .filter((assessment) => verifiedTags.has(assessment.tag))
        .map((assessment) => [assessment.tag, assessment]));
      const assessments = [...verifiedTags].map((tag) => {
        const assessment = supplied.get(tag);
        if (!assessment) return { tag, status: "unassessed" as const };
        if (assessment.status === "good" && (!assessment.modelEvidence?.trim() || !assessment.outputRef?.trim())) {
          return { ...assessment, status: "unassessed" as const };
        }
        return assessment;
      });
      const record: ModelAssessmentRecord = {
        modelVersion: entry.modelVersion,
        assessedAt: entry.assessedAt,
        assessments,
      };
      const previous = (problem.modelAssessments ?? [])
        .map((row) => ({
          ...row,
          assessments: row.assessments.filter((assessment) => verifiedTags.has(assessment.tag)),
        }))
        .filter((row) => row.assessments.length > 0
          && (row.modelVersion !== record.modelVersion || row.assessedAt !== record.assessedAt));
      problem.modelAssessments = [...previous, record]
        .sort((a, b) => a.assessedAt.localeCompare(b.assessedAt));
    }
    const validationErrors = validateProblem(problem);
    if (validationErrors.length) throw new Error(validationErrors.join("; "));
    const updated = JSON.stringify(problem, null, 2) + "\n";
    if (updated !== original) { await writeFile(item.path, updated); changed++; }
  } catch (error) {
    errors.push(`${item.path}: ${error instanceof Error ? error.message : String(error)}`);
  }
}
process.stdout.write(`Applied ChatGPT model assessments to ${changed} problem records from ${files.length} review files.\n`);
if (errors.length) { for (const error of errors) process.stderr.write(error + "\n"); process.exitCode = 1; }
