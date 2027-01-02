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
    designGoal: string;
    /** Every supplied branch is retained as a separate replayable line. */
    variations: Array<{ id: string; purpose: string; moves: string[] }>;
  };
  target: {
    concept: string;
    moves: string[];
    explanation: string;
    /** Teacher findings are supervision evidence, not free-form source metadata. */
    teacherEvidence: string[];
    allVerifiedTags: string[];
    tagEvidence?: import("../problems/types.js").TeacherTagEvidence[];
  };
  split: "unassigned" | "train" | "dev" | "challenge";
}
