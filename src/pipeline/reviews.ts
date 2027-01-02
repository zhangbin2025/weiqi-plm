export function partitionProblemReviewRecords<T extends { problemId: string }>(
  records: readonly T[],
  currentProblemIds: ReadonlySet<string>,
): { active: T[]; orphaned: T[] } {
  const active: T[] = [];
  const orphaned: T[] = [];
  for (const record of records) {
    (currentProblemIds.has(record.problemId) ? active : orphaned).push(record);
  }
  return { active, orphaned };
}
