import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { webcrypto } from "node:crypto";
import { createPlm } from "../inference/src/index.mjs";

const { sessionRun, createSession } = vi.hoisted(() => ({
  sessionRun: vi.fn(),
  createSession: vi.fn(),
}));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

const concepts = [
  "做眼", "破眼", "征子", "枷吃", "双打", "打吃", "提子", "连接", "切断",
  "小尖", "小飞", "刺", "扳", "虎", "挖", "挤", "靠", "长气",
  "逃出", "收气", "紧气", "直接提子", "连环打吃", "补断", "弃子",
  "弃子引征", "弃子换取提子", "弃子换取连接", "打劫", "先手官子",
  "二间跳", "三间跳", "倒脱靴", "防止连接",
];
const modelBytes = new Uint8Array([0x08, 0x01, 0x12, 0x03, 0x76, 0x34, 0x21]);

async function fixtures() {
  const digest = await webcrypto.subtle.digest("SHA-256", modelBytes);
  const modelSha256 = [...new Uint8Array(digest)].map(value => value.toString(16).padStart(2, "0")).join("");
  const manifest = {
    schemaVersion: "4.0.0",
    modelId: "weiqi-plm-v4-purpose",
    version: "plm-v4-purpose-test",
    modelType: "rule-conditioned-bidirectional-gru-purpose-classifier",
    preprocessingVersion: "counterfactual-rule-features-v5",
    inputFeatureCount: 191,
    conceptNames: concepts,
    roleNames: ["primary", "supporting", "incidental"],
    modelFile: "purpose-v4.onnx",
    modelSha256,
    runtime: "onnxruntime-web",
    experimental: true,
  };
  vi.stubGlobal("ort", {
    env: { wasm: {} },
    Tensor: class Tensor {
      constructor(type: string, data: Float32Array, dims: number[]) {
        Object.assign(this, { type, data, dims });
      }
    },
    InferenceSession: { create: createSession },
  });
  vi.stubGlobal("crypto", webcrypto);
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    if (String(url).endsWith("manifest.json")) {
      return new Response(JSON.stringify(manifest), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    }
    return new Response(modelBytes, { status: 200 });
  }));
  const roles = new Float32Array(concepts.length * 3);
  const primary = new Float32Array(concepts.length);
  primary[0] = 4;
  sessionRun.mockResolvedValue({
    concept_roles: { data: roles },
    primary_concept: { data: primary },
    variation_outcome: { data: new Float32Array([2, 0]) },
  });
  createSession.mockResolvedValue({
    run: sessionRun,
    release: vi.fn(async () => {}),
  });
  return { manifest };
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

describe("PLM V4 Purpose browser inference", () => {
  beforeEach(() => {
    sessionRun.mockReset();
    createSession.mockReset();
  });

  it("loads the published 191-feature ONNX model and returns purpose roles plus replay facts", async () => {
    const { manifest } = await fixtures();
    const plm = createPlm({ assetBaseUrl: "https://example.test/models/plm-v4-purpose/current/" });
    const status = await plm.initialize();
    expect(status).toMatchObject({
      modelId: "weiqi-plm-v4-purpose",
      version: manifest.version,
      conceptCount: 34,
      featureCount: 191,
    });
    const result = await plm.infer(problem);
    expect(result.model).toMatchObject({
      modelId: "weiqi-plm-v4-purpose",
      version: manifest.version,
      artifactSha256: manifest.modelSha256,
    });
    expect(result.understanding).toMatchObject({
      schemaVersion: "4.0.0",
      primaryConcept: "做眼",
      purpose: { primaryConcept: "做眼" },
    });
    expect(result.understanding["conceptRoles"]).toHaveLength(10);
    expect(result.understanding["verifiedVariationFacts"]).toHaveLength(2);
    const variationAnalyses = result.understanding["variationAnalyses"] as Array<Record<string, unknown>>;
    expect(variationAnalyses).toHaveLength(2);
    expect(variationAnalyses[0]).toMatchObject({
      assessment: "unresolved",
      modelHypothesis: { primaryConcept: "做眼", variationOutcome: "works" },
    });
    expect(createSession).toHaveBeenCalledWith(expect.any(Uint8Array), { executionProviders: ["wasm"] });
    expect(sessionRun).toHaveBeenCalledTimes(2);
    await plm.dispose();
  });

  it("preserves pass turns when building the V4 sequence features", async () => {
    await fixtures();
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
      understanding: { schemaVersion: "4.0.0" },
    });
    await plm.dispose();
  });

  it("rejects variations whose move colors do not alternate", async () => {
    await fixtures();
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
    })).rejects.toThrow("move turn order is invalid");
    await plm.dispose();
  });

  it("rejects a manifest that points to a different model family", async () => {
    const { manifest } = await fixtures();
    vi.stubGlobal("fetch", vi.fn(async (url: string) => new Response(
      JSON.stringify(String(url).endsWith("manifest.json") ? { ...manifest, modelId: "weiqi-plm" } : modelBytes),
      { status: 200 },
    )));
    const plm = createPlm({ assetBaseUrl: "https://example.test/model/" });
    await expect(plm.initialize()).rejects.toThrow("Unsupported or incomplete V4 purpose manifest");
    await plm.dispose();
  });
});
