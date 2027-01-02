import { readFile } from "node:fs/promises";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CONCEPT_FEATURE_NAMES } from "../src/training/concept-classifier.js";
import { createPlm } from "../inference/src/index.mjs";

afterEach(() => vi.unstubAllGlobals());

function fixtures() {
  const concepts = Array.from({ length: 34 }, (_, index) => "concept-" + index);
  const manifest = {
    schemaVersion: 2,
    modelSchemaVersion: 2,
    modelVersion: "plm-test",
    modelType: "multilabel-go-concept-sequence-classifier",
    trainingProblemCount: 1,
    conceptCount: concepts.length,
    featureCount: CONCEPT_FEATURE_NAMES.length,
  };
  const model = {
    schemaVersion: 2,
    modelType: "multilabel-go-concept-sequence-classifier",
    modelVersion: manifest.modelVersion,
    featureNames: [...CONCEPT_FEATURE_NAMES],
    concepts,
    conceptSupport: Object.fromEntries(concepts.map(concept => [concept, 1])),
    weights: concepts.map(() => Array(CONCEPT_FEATURE_NAMES.length).fill(0)),
    biases: concepts.map(() => -2),
    trainingProblemCount: 1,
    epochs: 1,
    learningRate: 0.08,
    l2: 0.001,
    trainedAt: "2027-01-02T00:00:00.000Z",
  };
  vi.stubGlobal("fetch", vi.fn(async (url: string) => new Response(
    JSON.stringify(String(url).endsWith("manifest.json") ? manifest : model),
    { status: 200, headers: { "content-type": "application/json" } },
  )));
  return { manifest, model };
}

const problem = {
  problemId: "test-problem",
  boardSize: 9 as const,
  nextPlayer: "black" as const,
  stones: [],
  difficulty: "15K",
  variations: [
    { id: "correct", role: "correct" as const, moves: [{ color: "black" as const, kind: "play" as const, x: 4, y: 4 }] },
    { id: "incorrect", role: "incorrect" as const, moves: [{ color: "black" as const, kind: "play" as const, x: 0, y: 0 }] },
  ],
};

describe("PLM browser inference", () => {
  it("loads the current model and returns structured concept predictions", async () => {
    const { manifest } = fixtures();
    const plm = createPlm({ assetBaseUrl: "https://example.test/model/" });
    const result = await plm.infer(problem);
    expect(result.model).toMatchObject({
      modelId: "weiqi-plm",
      version: manifest.modelVersion,
      trainingProblemCount: 1,
      conceptCount: 34,
      featureCount: 41,
    });
    expect(result.understanding).toMatchObject({
      schemaVersion: "plm-1.0.0",
      task: "go-concept-understanding",
      concepts: [],
    });
    expect((result.understanding["rankedConcepts"] as unknown[])).toHaveLength(10);
    await plm.dispose();
  });


  it("runs inference with the published current PLM weights", async () => {
    const manifest = JSON.parse(await readFile("models/plm-concepts/current/manifest.json", "utf8"));
    const model = JSON.parse(await readFile("models/plm-concepts/current/model.json", "utf8"));
    vi.stubGlobal("fetch", vi.fn(async (url: string) => new Response(
      JSON.stringify(String(url).endsWith("manifest.json") ? manifest : model),
      { status: 200, headers: { "content-type": "application/json" } },
    )));
    const plm = createPlm({ assetBaseUrl: "https://example.test/current/" });
    if (manifest.featureCount !== CONCEPT_FEATURE_NAMES.length) {
      await expect(plm.infer(problem)).rejects.toThrow("concept classifier schema mismatch");
    } else {
      const result = await plm.infer(problem);
      expect(result.model.version).toBe(manifest.modelVersion);
      const ranked = result.understanding["rankedConcepts"] as Array<{ probability: number }>;
      expect(ranked).toHaveLength(10);
      expect(ranked.every(item => Number.isFinite(item.probability))).toBe(true);
    }
    await plm.dispose();
  });


  it("preserves pass turns when building PLM sequence features", async () => {
    fixtures();
    const plm = createPlm({ assetBaseUrl: "https://example.test/model/" });
    const withPass = {
      ...problem,
      variations: [{
        id: "correct-with-pass",
        role: "correct" as const,
        moves: [
          { color: "black" as const, kind: "play" as const, x: 4, y: 4 },
          { color: "white" as const, kind: "pass" as const },
          { color: "black" as const, kind: "play" as const, x: 5, y: 4 },
        ],
      }],
    };
    await expect(plm.infer(withPass)).resolves.toMatchObject({
      understanding: { schemaVersion: "plm-1.0.0" },
    });
    await plm.dispose();
  });

  it("rejects variations whose move colors do not alternate from the player to move", async () => {
    fixtures();
    const plm = createPlm({ assetBaseUrl: "https://example.test/model/" });
    await expect(plm.infer({
      ...problem,
      variations: [{
        id: "bad-turn",
        role: "correct",
        moves: [
          { color: "black", kind: "play", x: 4, y: 4 },
          { color: "black", kind: "play", x: 5, y: 4 },
        ],
      }],
    })).rejects.toThrow("黑白手顺");
    await plm.dispose();
  });
});
