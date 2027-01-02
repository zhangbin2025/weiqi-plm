export type V4Color = "black" | "white";
export type V4Move =
  | { kind: "play"; color: V4Color; x: number; y: number }
  | { kind: "pass"; color: V4Color };
export interface V4Variation {
  id: string;
  role: "correct" | "incorrect" | "alternative";
  moves: V4Move[];
}
export interface V4Problem {
  problemId: string;
  boardSize: number;
  nextPlayer: V4Color;
  stones: Array<{ x: number; y: number; color: V4Color }>;
  variations: V4Variation[];
}
export interface V4ModelIdentity {
  modelId: string;
  version: string;
}
export interface V4InferenceResult {
  model: Record<string, unknown>;
  understanding: Record<string, unknown>;
}
export interface V4Explainer {
  initialize(): Promise<V4ModelIdentity>;
  infer(problem: V4Problem): Promise<V4InferenceResult>;
  dispose(): Promise<void>;
}
export function createExplainerV4(options: { assetBaseUrl: string }): V4Explainer;
