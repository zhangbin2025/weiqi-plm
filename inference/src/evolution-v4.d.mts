export interface EvolutionV4Inference {
  initialize(): Promise<{ modelId: string; version: string }>;
  infer(problem: unknown): Promise<{
    understanding: Record<string, unknown>;
    model: Record<string, unknown>;
  }>;
  dispose(): Promise<void>;
}
export function createExplainerV4(options?: {
  assetBaseUrl?: string;
  maxTokens?: number;
}): EvolutionV4Inference;

export function encodeVariationSequenceV5(
  problem: { boardSize: number; nextPlayer: "black" | "white"; stones: unknown[]; variations: Array<{ id: string; moves: unknown[] }> },
  variationId: string,
  lastMoveIndex: number,
): number[][];
