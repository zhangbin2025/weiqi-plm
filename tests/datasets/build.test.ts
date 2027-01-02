import { describe, expect, it } from "vitest";
import { buildDataset, selectLatestProblemRevisions, toJsonl } from "../../src/datasets/build.js";
import type { ProblemRecord } from "../../src/problems/types.js";

function makeProblem(
  problemId: string,
  revision = 1,
  decision: "retained" | "discarded" | "voided" = "retained",
): ProblemRecord {
  const offset = ["a", "b", "c", "d"].indexOf(problemId);
  const x = 3 + Math.max(0, offset);
  const point = (px: number, py: number) => String.fromCharCode(97 + px) + String.fromCharCode(97 + py);
  const target = point(x, 3);
  const center = point(x, 4);
  const sgf = `(;GM[1]FF[4]SZ[9]AB[${point(x - 1, 4)}][${point(x + 1, 4)}][${point(x, 5)}]AW[${center}])`;
  return {
    schemaVersion: 1,
    problemId,
    revision,
    createdAt: "2027-01-01T00:00:00.000Z",
    difficultyKyu: 15,
    tags: ["atari", "capture"],
    designGoal: "Capture a group in atari.",
    sgf,
    answer: { moves: [target], explanation: "Captures the group." },
    variations: [],
    validation: { status: "passed", checks: [
      { id: "sgf_parse", status: "passed" },
      { id: "sgf_replay", status: "passed" },
      { id: "answer_legal", status: "passed" },
      { id: "tag:atari", status: "passed" },
      { id: "tag:capture", status: "passed" },
    ] },
    teacherReview: {
      status: "approved",
      reviewedAt: "2027-01-01T00:01:00.000Z",
      findings: [],
      verifiedTags: ["atari", "capture"],
    },
    humanReview: {
      events: [{ decision, decidedAt: "2027-01-01T00:02:00.000Z" }],
    },
  };
}

describe("dataset builder", () => {
  it("creates deterministic problem-level splits and keeps all labels together", () => {
    const problems = ["a", "b", "c", "d"].map((id) => makeProblem(id));
    const first = buildDataset(problems);
    const second = buildDataset([...problems].reverse());
    expect(first.assignment).toEqual(second.assignment);
    expect(first.manifest.sampleCount).toBe(8);
    expect(first.manifest.eligibleProblemCount).toBe(4);
    expect(first.manifest.splits.train.problemCount).toBe(2);
    expect(first.manifest.splits.dev.problemCount).toBe(1);
    expect(first.manifest.splits.challenge.problemCount).toBe(1);
    for (const split of ["train", "dev", "challenge"] as const) {
      const byProblem = new Map<string, Set<string>>();
      for (const sample of first.samples[split]) {
        const labels = byProblem.get(sample.source.problemId) ?? new Set<string>();
        labels.add(sample.target.concept);
        byProblem.set(sample.source.problemId, labels);
        expect(sample.split).toBe(split);
      }
      for (const labels of byProblem.values()) expect([...labels].sort()).toEqual(["atari", "capture"]);
    }
  });

  it("allocates 70/15/15 across sufficiently large independent position groups", () => {
    const point = (x: number, y: number) =>
      String.fromCharCode(97 + x) + String.fromCharCode(97 + y);
    const problems = Array.from({ length: 20 }, (_, index) => {
      const problem = makeProblem(`p${index}`);
      problem.sgf = problem.sgf.replace("SZ[9]", `SZ[9]AB[${point(index % 3, Math.floor(index / 3))}]`);
      return problem;
    });
    const dataset = buildDataset(problems);
    expect(dataset.manifest.eligibleProblemCount).toBe(20);
    expect(dataset.manifest.splits.train.problemCount).toBe(14);
    expect(dataset.manifest.splits.dev.problemCount).toBe(3);
    expect(dataset.manifest.splits.challenge.problemCount).toBe(3);
  });

  it("trains teacher-approved samples while a dynamic concept rule remains pending", () => {
    const a = makeProblem("a");
    a.tags.push("弃子");
    a.teacherReview.verifiedTags.push("弃子");
    a.validation.status = "pending";
    a.validation.checks.push({ id: "tag:弃子", status: "pending" });
    const dataset = buildDataset([a, makeProblem("b"), makeProblem("c"), makeProblem("d")]);
    expect(dataset.manifest.eligibleProblemCount).toBe(4);
    expect(Object.values(dataset.samples).flat().some((sample) => sample.target.concept === "弃子")).toBe(true);
  });

  it("keeps teacher-approved samples trainable when a concept rule check is bad", () => {
    const a = makeProblem("a");
    a.tags.push("双打");
    a.teacherReview.verifiedTags.push("双打");
    a.validation.status = "failed";
    a.validation.checks.push({ id: "tag:双打", status: "failed" });
    const dataset = buildDataset([a, makeProblem("b"), makeProblem("c"), makeProblem("d")]);
    expect(dataset.manifest.eligibleProblemCount).toBe(4);
    expect(Object.values(dataset.samples).flat().some((sample) => sample.target.concept === "双打")).toBe(true);
  });

  it("keeps identical SGF positions together to prevent cross-split leakage", () => {
    const problems = ["a", "b", "c", "d"].map((id) => makeProblem(id));
    const duplicate = makeProblem("e");
    expect(duplicate.sgf).toBe(problems[0]?.sgf);
    const dataset = buildDataset([...problems, duplicate]);
    expect(dataset.assignment.a).toBe(dataset.assignment.e);
  });

  it("uses only the latest revision, including its latest human decision", () => {
    const old = makeProblem("same", 1, "retained");
    const latest = makeProblem("same", 2, "discarded");
    const selected = selectLatestProblemRevisions([old, latest]);
    expect(selected).toEqual([latest]);
    const dataset = buildDataset([old, latest, makeProblem("b"), makeProblem("c")]);
    expect(dataset.manifest.sampleCount).toBe(0);
    expect(dataset.manifest.eligibleProblemCount).toBe(0);
  });

  it("rejects duplicate revisions and safely produces no dataset below the minimum", () => {
    expect(() => selectLatestProblemRevisions([makeProblem("a"), makeProblem("a")]))
      .toThrow("duplicate problem revision");
    const dataset = buildDataset([makeProblem("a"), makeProblem("b")]);
    expect(dataset.manifest.sampleCount).toBe(0);
    expect(dataset.samples.train).toEqual([]);
  });

  it("excludes voided questions from every training split", () => {
    const dataset = buildDataset([
      makeProblem("a", 1, "voided"),
      makeProblem("b"),
      makeProblem("c"),
    ]);
    expect(dataset.manifest.sampleCount).toBe(0);
    expect(dataset.assignment).toEqual({});
  });

  it("serializes JSONL with one record per line", () => {
    const samples = buildDataset(["a", "b", "c"].map((id) => makeProblem(id))).samples.train;
    const lines = toJsonl(samples).trim().split("\n");
    expect(lines).toHaveLength(samples.length);
    expect(lines.map((line) => JSON.parse(line).split)).toEqual(samples.map(() => "train"));
  });
});
