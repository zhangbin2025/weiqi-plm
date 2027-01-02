import { createExplainerV4 } from "./evolution-v4.mjs";

const DEFAULT_ASSET_BASE = "https://raw.githubusercontent.com/zhangbin2025/weiqi-plm/main/models/plm-v4-purpose/current/";
const MODEL_ID = "weiqi-plm-v4-purpose";
const MODEL_VERSION_PREFIX = "plm-v4-purpose-";
const FEATURE_COUNT = 191;

export function createPlm(options = {}) {
  const runtime = createExplainerV4({
    assetBaseUrl: options.assetBaseUrl || DEFAULT_ASSET_BASE,
  });
  let modelInfo = null;
  let initializing = null;

  async function initialize() {
    if (modelInfo) return modelInfo;
    if (initializing) return initializing;
    initializing = (async () => {
      const loaded = await runtime.initialize();
      if (loaded.modelId !== MODEL_ID || !loaded.version.startsWith(MODEL_VERSION_PREFIX)) {
        throw new Error("加载的不是 weiqi-plm V4 Purpose 正式模型");
      }
      modelInfo = {
        modelId: MODEL_ID,
        version: loaded.version,
        conceptCount: 34,
        featureCount: FEATURE_COUNT,
      };
      return modelInfo;
    })();
    try {
      return await initializing;
    } catch (error) {
      modelInfo = null;
      throw error;
    } finally {
      initializing = null;
    }
  }

  return {
    initialize,
    async infer(problem) {
      await initialize();
      if (!problem || ![9, 13, 19].includes(problem.boardSize)
        || !Array.isArray(problem.stones) || !Array.isArray(problem.variations)
        || !["black", "white"].includes(problem.nextPlayer)) {
        throw new Error("PLM输入棋盘格式无效");
      }
      const result = await runtime.infer(problem);
      return {
        understanding: result.understanding,
        model: {
          ...modelInfo,
          artifactSha256: result.model.artifactSha256,
          manifestSha256: result.model.manifestSha256,
        },
      };
    },
    async dispose() {
      await runtime.dispose();
      modelInfo = null;
      initializing = null;
    },
  };
}
