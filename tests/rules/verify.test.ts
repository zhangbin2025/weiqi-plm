import { describe, expect, it } from "vitest";
import { verifyProblemFacts } from "../../src/rules/verify.js";
import { parseSgfPosition } from "../../src/rules/sgf.js";

describe("rule verification", () => {
  it("keeps the answer point empty in the imported setup position", () => {
    const position = parseSgfPosition("(;GM[1]FF[4]SZ[9]AB[bc][cb][dc]AW[cc]PL[B])");
    expect(position.board.get({ x: 2, y: 3 })).toBeNull();
    expect(position.board.get({ x: 3, y: 2 })).toBe("B");
  });

  it("verifies Chinese teacher labels for atari, connection, contact and pressure", () => {
    const capture = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[bc][cb][dc]AW[cc]PL[B])",
      answer: { moves: ["cd"], explanation: "Black captures the white stone in atari." },
      tags: ["打吃", "直接提子"],
    });
    expect(capture.status, JSON.stringify(capture.checks)).toBe("passed");

    const connection = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[dc][de]PL[B])",
      answer: { moves: ["dd"], explanation: "Black joins two separate friendly groups." },
      tags: ["连接"],
    });
    expect(connection.status, JSON.stringify(connection.checks)).toBe("passed");

    const extension = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[de]PL[B])",
      answer: { moves: ["ee"], explanation: "Black extends the existing chain by one point." },
      tags: ["延伸"],
    });
    expect(extension.status, JSON.stringify(extension.checks)).toBe("passed");

    const contact = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[bc][cb]AW[cc]PL[B])",
      answer: { moves: ["dc"], explanation: "Black makes a contact play and reduces liberties." },
      tags: ["靠", "紧气"],
    });
    expect(contact.status, JSON.stringify(contact.checks)).toBe("passed");
  });

  it("verifies a squeeze that reduces liberties of two separate enemy groups", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AW[dc][fc]PL[B])",
      answer: { moves: ["ec"], explanation: "Black squeezes between two white groups." },
      tags: ["挤"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
  });

  it("verifies a simultaneous double-atari", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[ga][db][ec]AW[fa][eb]PL[B])",
      answer: { moves: ["fb"], explanation: "Black puts two separate white stones in atari at once." },
      tags: ["双打"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
  });

  it("verifies a small-knight move from either 2-by-1 orientation", () => {
    const horizontal = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[dc][gf]PL[B])",
      answer: { moves: ["ee"], explanation: "Black plays a small-knight move relative to both friendly stones." },
      tags: ["小飞"],
    });
    expect(horizontal.checks.find((check) => check.id === "tag:小飞")?.status).toBe("passed");

    const vertical = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[cc]PL[B])",
      answer: { moves: ["de"], explanation: "Black makes the rotated 2-by-1 small-knight move." },
      tags: ["小飞"],
    });
    expect(vertical.checks.find((check) => check.id === "tag:小飞")?.status).toBe("passed");
  });

  it("does not classify a diagonal or straight extension as a small-knight move", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AB[cc]PL[B])",
      answer: { moves: ["dd"], explanation: "Black plays adjacent diagonally, not a small-knight move." },
      tags: ["小飞"],
    });
    expect(result.checks.find((check) => check.id === "tag:小飞")?.status).toBe("failed");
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

  it("does not mistake a smaller recapture of an old atari group for snapback or sacrifice", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]CA[UTF-8]SZ[9]PL[B]AB[ba]AW[ca]AB[bb]AW[cb]AB[db]AB[fb]AB[gb]AW[hb]AW[bc]AW[cc]AW[dc]AB[ec]AW[fc]AW[gc]AW[hc]AW[dd]AB[ed]AW[fd]AW[ee])",
      answer: { moves: ["ea", "eb", "ec"], explanation: "White captures two pre-existing black stones; Black recaptures only the single white capturing stone." },
      tags: ["倒脱靴", "弃子"],
      variations: [{ id: "not-snapback", purpose: "correct", moves: ["ea", "eb", "ec"] }],
    });
    expect(result.checks.find((check) => check.id === "tag:倒脱靴")?.status).toBe("failed");
    expect(result.checks.find((check) => check.id === "tag:弃子")?.status).toBe("pending");
  });

  it("verifies a three-space jump with two empty intermediate points", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]CA[UTF-8]SZ[13]PL[B]AB[id][jd][kd][ke][kj]AW[hc][jc][kc][hd][he])",
      answer: { moves: ["jg"], explanation: "Black makes a three-space jump from jd with je and jf empty." },
      tags: ["三间跳"],
    });
    expect(result.checks.find((check) => check.id === "tag:三间跳")?.status).toBe("passed");
  });

  it("does not call a three-space jump when an intermediate point is occupied", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]CA[UTF-8]SZ[13]PL[B]AB[id][jd][jf][kd][ke][kj]AW[hc][jc][kc][hd][he])",
      answer: { moves: ["jg"], explanation: "The path from jd is blocked by jf." },
      tags: ["三间跳"],
    });
    expect(result.checks.find((check) => check.id === "tag:三间跳")?.status).toBe("failed");
  });

  it("verifies a tiger-mouth shape from two diagonal friendly stones and an adjacent enemy stone", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[cd][ed]AW[dd])",
      answer: { moves: ["de"], explanation: "Black completes a tiger-mouth shape around the adjacent white stone." },
      tags: ["虎"],
    });
    expect(result.checks.find((check) => check.id === "tag:虎")?.status).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:虎")?.evidence).toContain("diagonal friendly stones");
  });

  it("does not classify a diagonal shape as a tiger mouth without an adjacent enemy stone", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[cd][ed])",
      answer: { moves: ["de"], explanation: "The two diagonal friendly stones alone do not form a tiger mouth." },
      tags: ["虎"],
    });
    expect(result.checks.find((check) => check.id === "tag:虎")?.status).toBe("failed");
  });

  it("verifies a peep at the shared point between two distinct enemy groups", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AW[fe][he])",
      answer: { moves: ["ge"], explanation: "Black peeps at the shared point between two separate white groups." },
      tags: ["刺"],
    });
    expect(result.checks.find((check) => check.id === "tag:刺")?.status).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:刺")?.evidence).toContain("two distinct enemy groups");
  });

  it("does not call an ordinary contact move a peep when there is no opposing enemy stone", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AW[fe])",
      answer: { moves: ["ge"], explanation: "Only one adjacent white group is present." },
      tags: ["刺"],
    });
    expect(result.checks.find((check) => check.id === "tag:刺")?.status).toBe("failed");
  });

  it("does not call a shared point a peep when the enemy stones already belong to one connected group", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AW[fe][he][ff][fg][gg][hg][hf])",
      answer: { moves: ["ge"], explanation: "The white stones are already connected around the other side." },
      tags: ["刺"],
    });
    expect(result.checks.find((check) => check.id === "tag:刺")?.status).toBe("failed");
  });

  it("verifies a small-point diagonal extension from one friendly stone", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[ff]AW[ef])",
      answer: { moves: ["ee"], explanation: "Black makes a one-point diagonal extension from ff." },
      tags: ["小尖"],
    });
    expect(result.checks.find((check) => check.id === "tag:小尖")?.status).toBe("passed");
  });

  it("does not classify a diagonal point as a small point when it extends an orthogonal friendly chain", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[ff][ef])",
      answer: { moves: ["ee"], explanation: "The move is orthogonally connected to the friendly chain." },
      tags: ["小尖"],
    });
    expect(result.checks.find((check) => check.id === "tag:小尖")?.status).toBe("failed");
  });

  it("verifies a hane that turns around an enemy group while connected to a friendly chain", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AW[cd][dd][ed][cg][dg]AB[ce][cf][ef])",
      answer: { moves: ["ee"], explanation: "Black turns around the connected white group while remaining connected to its own chain." },
      tags: ["扳"],
    });
    expect(result.checks.find((check) => check.id === "tag:扳")?.status).toBe("passed");
  });

  it("does not classify a plain contact as a hane without a diagonal enemy stone", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AW[ed]AB[ef])",
      answer: { moves: ["ee"], explanation: "This is a contact move without a turning shape." },
      tags: ["扳"],
    });
    expect(result.checks.find((check) => check.id === "tag:扳")?.status).toBe("failed");
  });

  it("verifies a teacher-tagged capture in a cited variation beyond the primary answer", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]CA[UTF-8]SZ[9]PL[B]AB[eb]AW[fb]AW[gb]AB[dc]AB[fc]AW[gc]AB[fd]AW[gd]AW[hd]AW[fe]AB[ge]AW[he]AB[gf]AB[hf]AB[gg](;C[正解图];B[ee])(;C[变化图];B[ee];W[ff];B[eg])(;C[变化图];B[ee];W[ff];B[eg];W[ed];B[ec];W[ef];B[df];W[de];B[fg])(;C[失败图];B[ef];W[ce]))",
      answer: { moves: ["ee"], explanation: "The primary answer is one move; the cited continuation contains the verified capture." },
      tags: ["提子"],
      variations: [
        { id: "variation-0001", purpose: "correct", moves: ["ee"] },
        { id: "variation-0002", purpose: "alternative", moves: ["ee", "ff", "eg"] },
        { id: "variation-0003", purpose: "alternative", moves: ["ee", "ff", "eg", "ed", "ec", "ef", "df", "de", "fg"] },
        { id: "variation-0004", purpose: "incorrect", moves: ["ef", "ce"] },
      ],
      teacherReview: {
        tagEvidence: [{
          tag: "提子",
          role: "supporting",
          variationId: "variation-0003",
          moveIndices: [8],
          points: ["fg"],
          evidence: "B[fg] captures the surrounding white group in the cited long branch.",
        }],
      },
    });
    expect(result.checks.find((check) => check.id === "tag:提子")?.status).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:提子")?.evidence).toContain("variation-0003");
  });

  it("verifies repeated atari pressure across a full alternating sequence", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]CA[UTF-8]SZ[9]PL[B]AW[cc]AW[bd]AW[be]AB[ce]AB[de]AB[af]AB[bf]AW[cf]AW[df]AW[ef]AW[bg]AB[cg]AB[dg]AB[eg]AB[fg]AW[bh]AW[ch]AW[dh]AW[eh])",
      answer: { moves: ["ee", "ff", "gf", "fe", "fd", "ge", "he", "gd", "gc"], explanation: "Black repeatedly puts the adjacent white group under atari pressure." },
      tags: ["连环打吃"],
    });
    expect(result.checks.find((check) => check.id === "tag:连环打吃")?.status).toBe("passed");
  });

  it("does not call a single atari a repeated atari sequence", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[bc][cb]AW[cc])",
      answer: { moves: ["cd"], explanation: "Black creates only one atari." },
      tags: ["连环打吃"],
    });
    expect(result.checks.find((check) => check.id === "tag:连环打吃")?.status).toBe("failed");
  });

  it("verifies a forcing sacrifice followed by a capture", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AW[bc][dc][cd][gf]AB[ff][gg][ge])",
      answer: { moves: ["cc", "cb", "hf"], explanation: "Black offers a vulnerable stone, then captures a white stone after it is taken." },
      tags: ["弃子", "弃子换取提子"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:弃子")?.evidence).toContain("captured");
    expect(result.checks.find((check) => check.id === "tag:弃子换取提子")?.status).toBe("passed");
  });

  it("tracks a pre-existing friendly group captured after a forcing move", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]CA[UTF-8]SZ[9]PL[B]AW[eb]AB[fb]AB[gb]AB[ec]AW[fc]AB[gc]AW[fd]AB[gd]AW[fe]AB[ge]AW[ef]AB[ff]AW[gf]AW[gg]AW[fh])",
      answer: { moves: ["ee", "fg", "ed"], explanation: "Black creates forcing pressure; White captures a pre-existing vulnerable black stone; Black continues the attack." },
      tags: ["弃子"],
    });
    expect(result.checks.find((check) => check.id === "tag:弃子")?.status).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:弃子")?.evidence).toContain("solver move 0");
  });

  it("keeps an unproven sacrifice pending when no solver stone is captured", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AW[bc][dc][cd][gf]AB[ff][gg][ge])",
      answer: { moves: ["cc"], explanation: "Black creates a vulnerable one-liberty group, but the line does not show it being sacrificed." },
      tags: ["弃子"],
    });
    expect(result.status).toBe("pending");
    expect(result.checks.find((check) => check.id === "tag:弃子")?.status).toBe("pending");
  });

  it("does not claim sacrifice-for-capture without a later capture", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AW[bc][dc][cd][gf]AB[ff][gg][ge])",
      answer: { moves: ["cc", "cb"], explanation: "White captures the offered black stone; no later black capture is shown." },
      tags: ["弃子换取提子"],
    });
    expect(result.status).toBe("pending");
    expect(result.checks.find((check) => check.id === "tag:弃子换取提子")?.status).toBe("pending");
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

  it("rejects an immediate ko recapture in a variation", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[fa][eb]AW[ca][ea][db])",
      answer: { moves: ["aa"], explanation: "A legal answer move." },
      tags: ["imported_from_weiqi_bot"],
      variations: [{ id: "ko", purpose: "incorrect", moves: ["da", "ea"] }],
    });
    expect(result.status).toBe("failed");
    expect(result.checks.find((check) => check.id === "variation:ko:legal")?.evidence).toContain("illegal immediate ko recapture");
  });

  it("verifies eye-making when an answer creates a new true eye for one friendly group", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AW[bf][df][bg][dg][eg][eh]AB[ah][bh][dh][bi][di])",
      answer: { moves: ["ch"], explanation: "Black connects the two friendly groups and creates a second true eye." },
      tags: ["做眼"],
    });
    expect(result.status, JSON.stringify(result.checks)).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:做眼")?.evidence).toContain("true-eye");
  });

  it("does not count a shared eye between disconnected groups as eye-making", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[de][fe][ed][ef])",
      answer: { moves: ["aa"], explanation: "Black plays away from a shared eye point." },
      tags: ["做眼"],
    });
    expect(result.status).toBe("failed");
    expect(result.checks.find((check) => check.id === "tag:做眼")?.status).toBe("failed");
  });

  it("does not mistake an ordinary move for eye-making", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]PL[B]AB[dd][fd]AW[ed])",
      answer: { moves: ["ee"], explanation: "Black makes a local move without creating a true eye." },
      tags: ["做眼"],
    });
    expect(result.status).toBe("failed");
    expect(result.checks.find((check) => check.id === "tag:做眼")?.status).toBe("failed");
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
    expect(result.checks.filter((check) => check.id.startsWith("variation:"))).toHaveLength(2);
    expect(result.checks.every((check) => check.status === "passed")).toBe(true);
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

  it("rejects an illegal suicide answer", () => {
    const result = verifyProblemFacts({
      sgf: "(;GM[1]FF[4]SZ[9]AW[bc][cb][dc][cd]PL[B])",
      answer: { moves: ["cc"], explanation: "Illegal move." },
      tags: ["capture"],
    });
    expect(result.status).toBe("failed");
    expect(result.checks.at(-1)?.id).toBe("answer_legal");
  });
  it("verifies breaking an opponent single-point true eye by making it false", () => {
    const sgf = "(;GM[1]FF[4]SZ[9]PL[B]AW[de][fe][ed][ef][ce][be][bd][bc][cc][dc][ec][fc][gc][hc][hd][he][ge][hf][hg][gg][fg][eg][eh][dh][ch][bh][bg][bf])";
    const result = verifyProblemFacts({
      sgf,
      answer: { moves: ["dd", "aa", "fd"], explanation: "Black occupies two diagonal points and destroys White's single-point eye." },
      tags: ["破眼"],
    });
    expect(result.checks.find((check) => check.id === "tag:破眼")?.status).toBe("passed");
    expect(result.checks.find((check) => check.id === "tag:破眼")?.evidence).toContain("ee");
  });

  it("keeps an unproven multi-point or partial eye attack pending", () => {
    const sgf = "(;GM[1]FF[4]SZ[9]PL[B]AW[de][fe][ed][ef][ce][be][bd][bc][cc][dc][ec][fc][gc][hc][hd][he][ge][hf][hg][gg][fg][eg][eh][dh][ch][bh][bg][bf])";
    const result = verifyProblemFacts({
      sgf,
      answer: { moves: ["dd", "aa"], explanation: "One diagonal move does not yet destroy the opponent's true eye." },
      tags: ["破眼"],
    });
    expect(result.checks.find((check) => check.id === "tag:破眼")?.status).toBe("pending");
  });
});
