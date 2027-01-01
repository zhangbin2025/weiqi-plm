import { readdir, readFile } from "node:fs/promises";
import path from "node:path";
import { validateProblem, verifyProblemFacts, type ProblemRecord } from "../src/index.js";

async function findProblemFiles(directory: string): Promise<string[]> {
  const entries = await readdir(directory, { withFileTypes: true });
  const files: string[] = [];
  for (const entry of entries) {
    if (entry.name.startsWith(".") || entry.name === "index.json") continue;
    const fullPath = path.join(directory, entry.name);
    if (entry.isDirectory()) files.push(...await findProblemFiles(fullPath));
    else if (entry.isFile() && entry.name.endsWith(".json")) files.push(fullPath);
  }
  return files;
}

const files = await findProblemFiles("problems");
const failures: string[] = [];
let pending = 0;
for (const file of files) {
  try {
    const problem = JSON.parse(await readFile(file, "utf8")) as ProblemRecord;
    const errors = validateProblem(problem);
    if (problem.validation.status === "pending") {
      pending++;
    } else {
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
    }
    if (errors.length) failures.push(`${file}: ${errors.join("; ")}`);
  } catch (error) {
    failures.push(`${file}: ${error instanceof Error ? error.message : String(error)}`);
  }
}

if (failures.length) {
  for (const failure of failures) process.stderr.write(failure + "\n");
  process.exitCode = 1;
} else {
  process.stdout.write(`Validated ${files.length} problem records; ${pending} pending validation.\n`);
}
