const isSourceMetadata = (tag: string): boolean =>
  tag === "imported_from_weiqi_bot" || tag.startsWith("source_type_")
  || tag.startsWith("source_rank_") || tag.startsWith("concept_");

/** Keep source provenance plus current teacher-verified labels; drop withdrawn/stale labels. */
export function reconcileProblemTags(existingTags: string[], verifiedTags: string[]): string[] {
  return [...new Set([...existingTags.filter(isSourceMetadata), ...verifiedTags])];
}
