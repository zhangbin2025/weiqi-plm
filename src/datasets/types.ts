export interface TrainingSample {
  schemaVersion: 1;
  sampleId: string;
  source: {
    problemId: string;
    revision: number;
  };
  input: {
    sgf: string;
    difficultyKyu: number;
  };
  target: {
    concept: string;
    moves: string[];
    explanation: string;
  };
  split: "unassigned" | "train" | "dev" | "challenge";
}
