import { describe, expect, it } from "vitest";
import { verifyProblemFacts } from "../../src/rules/verify.js";
import { parseSgfPosition } from "../../src/rules/sgf.js";

describe("rule verification", () => {
  it("keeps the answer point empty in the imported setup position", () => {
    const position = parseSgfPosition("(;GM[1]FF[4]SZ[9]AB[bc][cb][dc]AW[cc]PL[B])");
    expect(position.board.get({ x: 2, y: 3 })).toBeNull();
    expect(position.board.get({ x: 3, y: 2 })).toBe("B");
  });

  it("verifies an atari capture from the SGF board facts", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[bc][cb][dc]AW[cc]PL[B])",
      answer: { moves: ["cd"], explanation: "Black plays the last liberty and captures the white stone." },
      tags: ["atari", "capture"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.map((check) => check.id)).toEqual([
      "sgf_parse", "sgf_replay", "answer_legal", "tag:atari", "tag:capture",
    ]);
  });

  it("replays every imported variation independently from the root position", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[aa])",
      answer: { moves: ["bb"], explanation: "Black plays a legal move." },
      tags: ["imported_from_weiqi_bot", "source_type_死活", "source_rank_15K", "concept_life_and_death"],
      variations: [
        { id: "correct", purpose: "correct", moves: ["bb"] },
        { id: "alternative", purpose: "alternative", moves: ["cc", "dd"] },
      ],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.filter((check) => check.id.startsWith("variation:")))
      .toHaveLength(2);
    expect(result.checks.every((check) => check.status === "passed")).toBe(true);
  });

  it("keeps ChatGPT-reviewed concept labels separate from machine rule coverage", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B])",
      answer: { moves: ["dd"], explanation: "A basic life-and-death move." },
      tags: ["concept_life_and_death"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.some((check) => check.id === "tag:concept_life_and_death")).toBe(false);
  });

  it("fails an illegal move in any variation without contaminating the answer branch", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[aa])",
      answer: { moves: ["bb"], explanation: "Black plays a legal move." },
      tags: ["imported_from_weiqi_bot"],
      variations: [
        { id: "correct", purpose: "correct", moves: ["bb"] },
        { id: "bad", purpose: "incorrect", moves: ["aa"] },
      ],
    });
    expect(result.status).toBe("failed");
    expect(result.checks.find((check) => check.id === "variation:bad:legal")?.status).toBe("failed");
  });

  it("verifies an immediate connection of two separate friendly groups", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[dc][de]PL[B])",
      answer: { moves: ["dd"], explanation: "Black joins the two adjacent friendly groups." },
      tags: ["connection"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:connection")?.evidence)
      .toContain("joined at least two previously separate friendly groups");
  });

  it("does not verify a connection when the move touches fewer than two friendly groups", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[dc]PL[B])",
      answer: { moves: ["dd"], explanation: "Black plays beside one friendly group." },
      tags: ["connection"],
    });
    expect(result.status).toBe("failed");
  });

  it("verifies an atari that leaves an adjacent enemy group with one liberty", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[bc][cb]AW[cc]PL[B])",
      answer: { moves: ["dc"], explanation: "Black reduces the adjacent white group to one liberty." },
      tags: ["atari"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:atari")?.evidence).toContain("adjacent groups");
  });

  it("verifies a cut played between two separate adjacent enemy groups", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AW[dc][de]PL[B])",
      answer: { moves: ["dd"], explanation: "Black wedges between two separate white groups." },
      tags: ["cutting"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:cutting")?.evidence).toContain("at least two distinct adjacent enemy groups");
  });

  it("verifies an escape that extends a friendly group from its last liberty", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[bc][cb][dc]AW[cc]PL[W])",
      answer: { moves: ["cd"], explanation: "White extends from its only liberty and saves the group." },
      tags: ["escape"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:escape")?.evidence).toContain("extended a friendly group");
  });

  it("keeps unsupported dynamic concepts pending without blocking legal dataset eligibility", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B])",
      answer: { moves: ["dd"], explanation: "Test move." },
      tags: ["eye_making"],
    });
    expect(result.status).toBe("passed");
    expect(result.checks.at(-1)?.status).toBe("pending");
  });

  it("verifies Chinese teacher labels for atari, pressure, contact and connection", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[dc][de]AW[dd]PL[B])",
      answer: { moves: ["dd"], explanation: "Black connects two friendly groups and puts the white stone in atari." },
      tags: ["连接", "打吃", "靠", "紧气"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.filter((check) => check.id.startsWith("tag:")).every((check) => check.status === "passed")).toBe(true);
  });

  it("verifies a two-space jump concept from board facts", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[ed]PL[B])",
      answer: { moves: ["eb"], explanation: "Black makes a two-space jump." },
      tags: ["二间跳"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
  });

  it("verifies simple ko and snapback sequences", () => {
    const ko = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[fa][eb]AW[ca][ea][db])",
      answer: { moves: ["da"], explanation: "Black takes a stone and creates a ko." },
      tags: ["打劫"],
    });
    expect(ko.status, JSON.stringify(ko.checks)).toBe("passed");
    const snapback = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[de][ee][cf][ff][fg][eh][fh]AW[fe][ge][ef][gf][cg][eg][gg][dh][gh])",
      answer: { moves: ["dg", "df", "dg"], explanation: "Black sacrifices one stone and recaptures three white stones." },
      tags: ["倒脱靴"],
      variations: [{ id: "snapback", purpose: "correct", moves: ["dg", "df", "dg"] }],
    });
    expect(snapback.status, JSON.stringify(snapback.checks)).toBe("passed");
    expect(snapback.checks.find((check) => check.id === "tag:倒脱靴")?.status).toBe("passed");
  });

  it("rejects a branch that plays on a root setup stone", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[dg])",
      answer: { moves: ["aa"], explanation: "A legal answer move." },
      tags: ["imported_from_weiqi_bot"],
      variations: [{ id: "occupied", purpose: "incorrect", moves: ["ce", "df", "cf", "dg", "cg"] }],
    });
    expect(result.status).toBe("failed");
    expect(result.checks.find((check) => check.id === "variation:occupied:legal")?.evidence).toContain("occupied point");
  });

  it("rejects an illegal suicide answer", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AW[bc][cb][dc][cd]PL[B])",
      answer: { moves: ["cc"], explanation: "Illegal move." },
      tags: ["capture"],
    });
    expect(result.status).toBe("failed");
    expect(result.checks.at(-1)?.id).toBe("answer_legal");
  });
});
