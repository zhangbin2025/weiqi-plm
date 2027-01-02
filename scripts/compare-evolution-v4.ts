import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseSgfPosition, replaySgf } from "../src/rules/sgf.js";

type Color = "black" | "white";
type V4Move = { kind: "play"; color: Color; x: number; y: number };
type V4Variation = { id: string; role: "correct" | "incorrect" | "alternative"; moves: V4Move[] };
type V4Problem = {
  problemId: string;
  boardSize: number;
  nextPlayer: Color;
  stones: Array<{ x: number; y: number; color: Color }>;
  variations: V4Variation[];
};
type ProblemRecord = {
  problemId: string;
  path: string;
  sgf: string;
  answer: { moves: string[] };
  variations: Array<{ id: string; purpose: string; moves: string[] }>;
  teacherReview: { status: string; verifiedTags: string[] };
  validation: { status: string; checks: Array<{ id: string; status: string }> };
  humanReview: { events: Array<{ decision: string }> };
};

const repository = "zhangbin2025/weiqi-plm";
const commit = process.env.GITHUB_SHA ?? "main";
const modelPath = "models/candidates-v4/0.5.23-purpose-eye-focused-loss-r53069506453/onnx";
const assetBaseUrl = `https://raw.githubusercontent.com/${repository}/${commit}/${modelPath}/`;
const outputDirectory = "dist/comparison/weiqi-evolution-v4";
const ort = await import("onnxruntime-web");
ort.env.wasm.wasmPaths = pathToFileURL(resolve("node_modules/onnxruntime-web/dist") + "/").href;
ort.env.wasm.numThreads = 1;
(globalThis as typeof globalThis & { ort?: typeof ort }).ort = ort;

const { createExplainerV4 } = await import("../inference/src/v4.mjs");
const engine = createExplainerV4({ assetBaseUrl });
const initialized = await engine.initialize();
const index = JSON.parse(await readFile("problems/index.json", "utf8")) as {
  problems: Array<{ problemId: string; path: string }>;
};
const records: ProblemRecord[] = [];
for (const item of index.problems) {
  const problem = JSON.parse(await readFile(item.path, "utf8")) as ProblemRecord;
  const structurallyLegal = problem.validation.checks.length > 0
    && problem.validation.checks
      .filter((check) => !check.id.startsWith("tag:"))
      .every((check) => check.status === "passed");
  const retained = problem.humanReview.events.at(-1)?.decision === "retained";
  if (problem.teacherReview.status !== "approved" || !structurallyLegal || !retained) continue;
  records.push(problem);
}

function toMoves(coordinates: string[], firstPlayer: Color): V4Move[] {
  return coordinates.map((coordinate, index) => {
    if (!/^[a-s]{2}$/.test(coordinate)) throw new Error("invalid coordinate: " + coordinate);
    return {
      kind: "play",
      color: index % 2 === 0 ? firstPlayer : firstPlayer === "black" ? "white" : "black",
      x: coordinate.charCodeAt(0) - 97,
      y: coordinate.charCodeAt(1) - 97,
    };
  });
}

const outputs: Array<Record<string, unknown>> = [];
let errors = 0;
try {
  for (const problem of records) {
    try {
      const position = parseSgfPosition(problem.sgf);
      const replayed = replaySgf(position);
      const nextPlayer: Color = replayed.toPlay === "B" ? "black" : "white";
      const stones: V4Problem["stones"] = [];
      for (let y = 0; y < position.size; y++) {
        for (let x = 0; x < position.size; x++) {
          const color = replayed.board.get({ x, y });
          if (color) stones.push({ x, y, color: color === "B" ? "black" : "white" });
        }
      }
      const candidates = [
        { id: "answer", role: "correct" as const, moves: problem.answer.moves },
        ...problem.variations
          .filter((variation) => variation.purpose === "correct")
          .map((variation, index) => ({ id: variation.id || `correct-${index + 1}`, role: "correct" as const, moves: variation.moves })),
      ];
      const seen = new Set<string>();
      const variations: V4Variation[] = candidates
        .filter((variation) => variation.moves.length > 0)
        .filter((variation) => {
          const key = variation.moves.join(",");
          if (seen.has(key)) return false;
          seen.add(key);
          return true;
        })
        .map((variation) => ({
          id: variation.id,
          role: variation.role,
          moves: toMoves(variation.moves, nextPlayer),
        }));
      const input: V4Problem = { problemId: problem.problemId, boardSize: position.size, nextPlayer, stones, variations };
      const result = await engine.infer(input);
      outputs.push({
        problemId: problem.problemId,
        sourcePath: problem.path,
        teacherTags: problem.teacherReview.verifiedTags,
        comparisonOnly: true,
        model: result.model,
        understanding: result.understanding,
        status: "ok",
      });
    } catch (error) {
      errors++;
      outputs.push({
        problemId: problem.problemId,
        sourcePath: problem.path,
        teacherTags: problem.teacherReview.verifiedTags,
        comparisonOnly: true,
        status: "error",
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }
} finally {
  await engine.dispose();
}

await mkdir(outputDirectory, { recursive: true });
await writeFile(
  `${outputDirectory}/predictions.jsonl`,
  outputs.map((record) => JSON.stringify(record)).join("\n") + "\n",
);
await writeFile(
  `${outputDirectory}/manifest.json`,
  JSON.stringify({
    schemaVersion: 1,
    comparisonOnly: true,
    trainingEligible: false,
    teacherLabelSource: false,
    sourceCommit: commit,
    model: initialized,
    modelAssetBaseUrl: assetBaseUrl,
    eligibleProblemCount: records.length,
    successfulPredictionCount: outputs.filter((record) => record.status === "ok").length,
    errorCount: errors,
    outputFile: "predictions.jsonl",
  }, null, 2) + "\n",
);
console.log(`V4 comparison complete: ${outputs.length} problems, ${errors} errors; comparison-only, not used for PLM training or teacher labels.`);
