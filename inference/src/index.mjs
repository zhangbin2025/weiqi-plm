import { extractConceptFeatures, predictConcepts } from "../../src/training/concept-classifier.ts";

const DEFAULT_ASSET_BASE = "https://raw.githubusercontent.com/zhangbin2025/weiqi-plm/main/models/plm-concepts/current/";
const COORDINATE = "abcdefghijklmnopqrs";

function pointToSgf(x, y, size) {
  if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x >= size || y >= size) throw new Error("棋盘坐标超出范围");
  return COORDINATE[x] + COORDINATE[y];
}
function moveToSgf(move, size) {
  if (move.kind === "pass") throw new Error("PLM当前特征模型不接受包含虚手的答案变化");
  if (move.kind !== "play") throw new Error("答案变化包含未知棋步类型");
  return pointToSgf(move.x, move.y, size);
}
function buildSample(problem) {
  const size = problem.boardSize;
  const black = problem.stones.filter(stone => stone.color === "black").map(stone => pointToSgf(stone.x, stone.y, size));
  const white = problem.stones.filter(stone => stone.color === "white").map(stone => pointToSgf(stone.x, stone.y, size));
  if (new Set([...black, ...white]).size !== black.length + white.length) throw new Error("棋盘包含重复或冲突的棋子坐标");
  const setup = [...black.map(point => "AB[" + point + "]"), ...white.map(point => "AW[" + point + "]")].join("");
  const sgf = "(;SZ[" + size + "]PL[" + (problem.nextPlayer === "black" ? "B" : "W") + "]" + setup + ")";
  const variations = problem.variations.flatMap((variation, index) => {
    if (!["correct", "incorrect", "alternative"].includes(variation.role)) return [];
    let lastMove = variation.moves.length - 1;
    while (lastMove >= 0 && variation.moves[lastMove]?.kind === "pass") lastMove--;
    const moves = variation.moves.slice(0, lastMove + 1);
    if (moves.some(move => move.kind === "pass")) {
      if (variation.role === "correct") throw new Error("PLM当前特征模型不支持正解变化中途停着");
      return [];
    }
    let nextColor = problem.nextPlayer;
    const coordinates = moves.map(move => {
      if (move.color !== nextColor) throw new Error("答案变化的黑白手顺与棋盘先后手不一致");
      nextColor = nextColor === "black" ? "white" : "black";
      return moveToSgf(move, size);
    });
    return [{
      id: String(variation.id || "variation-" + index),
      purpose: variation.role,
      moves: coordinates,
    }];
  });
  const target = variations.find(variation => variation.purpose === "correct" && variation.moves.length > 0);
  if (!target) throw new Error("题目没有可供PLM分析的正解变化");
  const difficulty = String(problem.difficulty || "").match(/(\d+)\s*([KD])/i);
  return {
    schemaVersion: 1, sampleId: String(problem.problemId || "live-inference"),
    source: { problemId: String(problem.problemId || "live-inference"), revision: 1 },
    input: { sgf, difficultyKyu: difficulty ? Number(difficulty[1]) * (difficulty[2].toUpperCase() === "D" ? -1 : 1) : 15, designGoal: "", variations },
    target: { concept: "__inference__", moves: target.moves, explanation: "", teacherEvidence: [], allVerifiedTags: [] },
    split: "unassigned",
  };
}
function validateModel(model, manifest) {
  if (!model || model.schemaVersion !== 2 || model.modelType !== "multilabel-go-concept-sequence-classifier"
    || model.modelVersion !== manifest.modelVersion || !Array.isArray(model.concepts) || !Array.isArray(model.featureNames)
    || !Array.isArray(model.weights) || !Array.isArray(model.biases)) throw new Error("PLM模型文件与manifest不匹配");
  if (model.concepts.length !== manifest.conceptCount || model.featureNames.length !== manifest.featureCount
    || model.weights.length !== model.concepts.length || model.biases.length !== model.concepts.length) throw new Error("PLM模型维度校验失败");
}
export function createPlm(options = {}) {
  const assetBaseUrl = options.assetBaseUrl || DEFAULT_ASSET_BASE;
  let model = null, modelInfo = null, loading = null;
  async function initialize() {
    if (model && modelInfo) return modelInfo;
    if (loading) return loading;
    loading = (async () => {
      const [manifestResponse, modelResponse] = await Promise.all([
        fetch(assetBaseUrl + "manifest.json", { cache: "no-store" }),
        fetch(assetBaseUrl + "model.json", { cache: "no-store" }),
      ]);
      if (!manifestResponse.ok || !modelResponse.ok) throw new Error("PLM模型文件下载失败");
      const manifest = await manifestResponse.json(), candidate = await modelResponse.json();
      if (manifest.schemaVersion !== 2 || manifest.modelSchemaVersion !== 2 || manifest.modelType !== "multilabel-go-concept-sequence-classifier") throw new Error("不支持的PLM模型格式");
      validateModel(candidate, manifest);
      model = candidate;
      modelInfo = { modelId: "weiqi-plm", version: candidate.modelVersion, trainingProblemCount: candidate.trainingProblemCount, conceptCount: candidate.concepts.length, featureCount: candidate.featureNames.length };
      return modelInfo;
    })();
    try { return await loading; } catch (error) { model = null; modelInfo = null; throw error; } finally { loading = null; }
  }
  return {
    initialize,
    async infer(problem) {
      await initialize();
      if (!problem || ![9, 13, 19].includes(problem.boardSize) || !Array.isArray(problem.stones)
        || !Array.isArray(problem.variations) || !["black", "white"].includes(problem.nextPlayer)) throw new Error("PLM输入棋盘格式无效");
      const sample = buildSample(problem);
      const predictions = predictConcepts(model, extractConceptFeatures(sample));
      const understanding = {
        schemaVersion: "plm-1.0.0", model: modelInfo, task: "go-concept-understanding",
        input: { problemId: sample.source.problemId, boardSize: problem.boardSize, nextPlayer: problem.nextPlayer, variationCount: problem.variations.length },
        concepts: predictions.filter(item => item.predicted).map(item => ({ concept: item.concept, probability: item.probability, trainingProblemCount: item.trainingProblemCount, evidence: item.decisionTrace.topFeatureContributions })),
        rankedConcepts: predictions.slice(0, 10).map(item => ({ concept: item.concept, probability: item.probability, predicted: item.predicted, trainingProblemCount: item.trainingProblemCount })),
        limitations: ["这是PLM模型预测的棋理概念，不代表规则事实已核验。", "低样本标签的预测需要教师或规则证据复核。", "本模型不生成胜负结论、变化因果或自然语言解释。"],
      };
      return { understanding, model: modelInfo };
    },
    async dispose() { model = null; modelInfo = null; },
  };
}
