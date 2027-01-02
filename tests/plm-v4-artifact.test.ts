import { describe, expect, it } from "vitest";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { createPlm } from "../inference/src/index.mjs";

describe("published PLM V4 Purpose artifact", () => {
  it("loads the checked-in ONNX artifact and completes a real browser-compatible inference", async () => {
    const assetBaseUrl = pathToFileURL(resolve("models/plm-v4-purpose/current") + "/").href;
    const plm = createPlm({ assetBaseUrl });
    try {
      const model = await plm.initialize();
      expect(model).toMatchObject({
        modelId: "weiqi-plm-v4-purpose",
        conceptCount: 34,
        featureCount: 191,
      });
      const result = await plm.infer({
        problemId: "plm-v4-runtime-smoke",
        boardSize: 9,
        nextPlayer: "black",
        stones: [],
        variations: [{
          id: "correct",
          role: "correct",
          moves: [{ color: "black", kind: "play", x: 4, y: 4 }],
        }],
      });
      expect(result.model.artifactSha256).toMatch(/^[a-f0-9]{64}$/);
      expect(result.understanding).toMatchObject({
        schemaVersion: "4.0.0",
        problemId: "plm-v4-runtime-smoke",
      });
      expect(result.understanding["verifiedVariationFacts"]).toHaveLength(1);
      const analyses = result.understanding["variationAnalyses"] as Array<Record<string, unknown>>;
      expect(analyses).toHaveLength(1);
      expect(analyses[0]?.["modelHypothesis"]).toMatchObject({
        variationOutcome: expect.stringMatching(/^(works|fails)$/),
      });
    } finally {
      await plm.dispose();
    }
  }, 30_000);
});
