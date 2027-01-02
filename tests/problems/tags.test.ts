import { describe, expect, it } from "vitest";
import { reconcileProblemTags } from "../../src/problems/tags.js";

describe("problem tag reconciliation", () => {
  it("preserves source metadata and current verified labels while removing withdrawn labels", () => {
    expect(reconcileProblemTags(
      ["imported_from_weiqi_bot", "source_type_手筋", "source_rank_14K", "concept_tesuji", "连接", "挤"],
      ["挤", "紧气"],
    )).toEqual(["imported_from_weiqi_bot", "source_type_手筋", "source_rank_14K", "concept_tesuji", "挤", "紧气"]);
  });
});
