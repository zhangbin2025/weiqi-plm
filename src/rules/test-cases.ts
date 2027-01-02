import { getHumanReviewStatus, type ProblemRecord, type CheckStatus, type TeacherTagEvidence } from "../problems/types.js";

export interface RuleRegressionCase {
  caseId: string;
  problemId: string;
  revision: number;
  tag: string;
  caseType: "teacher-verified-positive";
  expected: { tagPresent: true };
  actual: { status: CheckStatus | "missing"; evidence: string | null };
  outcome: "passed" | "mismatch" | "unsupported";
  humanReviewStatus: "pending" | "retained" | "discarded" | "voided";
  evidenceScope: "tag-specific" | "problem-shared";
  teacherEvidence: TeacherTagEvidence[] | string[];
  input: {
    sgf: string;
    answerMoves: string[];
    variations: Array<{ id: string; purpose: string; moves: string[] }>;
  };
}

export function buildRuleRegressionCases(problems: ProblemRecord[]): RuleRegressionCase[] {
  const cases: RuleRegressionCase[] = [];
  for (const problem of problems) {
    const humanReviewStatus = getHumanReviewStatus(problem);
    if (problem.teacherReview.status !== "approved"
        || humanReviewStatus === "discarded" || humanReviewStatus === "voided") continue;
    for (const tag of problem.teacherReview.verifiedTags) {
      const check = problem.validation.checks.find((item) => item.id === `tag:${tag}`);
      const tagEvidence = (problem.teacherReview.tagEvidence ?? []).filter((item) => item.tag === tag);
      const status = check?.status ?? "missing";
      cases.push({
        caseId: `${problem.problemId}@${problem.revision}:${tag}`,
        problemId: problem.problemId,
        revision: problem.revision,
        tag,
        caseType: "teacher-verified-positive",
        expected: { tagPresent: true },
        actual: { status, evidence: check?.evidence ?? null },
        outcome: status === "passed" ? "passed" : status === "failed" ? "mismatch" : "unsupported",
        humanReviewStatus,
        evidenceScope: tagEvidence.length ? "tag-specific" : "problem-shared",
        teacherEvidence: tagEvidence.length ? tagEvidence : problem.teacherReview.findings,
        input: {
          sgf: problem.sgf,
          answerMoves: [...problem.answer.moves],
          variations: problem.variations.map((variation) => ({
            id: variation.id, purpose: variation.purpose, moves: [...variation.moves],
          })),
        },
      });
    }
  }
  return cases.sort((a, b) => a.caseId.localeCompare(b.caseId));
}
