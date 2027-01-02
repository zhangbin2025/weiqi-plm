export interface EvolutionV4Inference {
  initialize(): Promise<{ modelId: 'weiqi-plm-v4-purpose' | string; version: string }>;
  infer(problem: unknown): Promise<{
    understanding: Record<string, unknown>;
    model: { modelId: string; version: string; artifactSha256: string; manifestSha256: string };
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
