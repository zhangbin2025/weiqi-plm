import { GoBoard, type Move, type Point, type StoneColor } from "./board.js";

export interface SgfPosition {
  size: number;
  board: GoBoard;
  toPlay: StoneColor;
  moves: Move[];
}

type SgfNode = Record<string, string[]>;

function readValue(source: string, start: number): { value: string; next: number } {
  let value = "";
  let index = start + 1;
  while (index < source.length) {
    const char = source[index++];
    if (char === "]") return { value, next: index };
    if (char === "\\") {
      if (index < source.length) value += source[index++];
    } else value += char;
  }
  throw new Error("unterminated SGF property");
}

// Parse every child tree, but return only the root sequence. Variations are
// independent continuations and must never be flattened into the initial line.
function parseTree(source: string): SgfNode[] {
  let index = 0;
  const skip = () => { while (/\s/.test(source[index] || "")) index++; };
  const parseNode = (): SgfNode => {
    index++;
    const properties: SgfNode = {};
    while (index < source.length) {
      skip();
      const match = /^[A-Z]+/.exec(source.slice(index));
      if (!match) break;
      const key = match[0];
      index += key.length;
      skip();
      const values: string[] = [];
      while (source[index] === "[") {
        const parsed = readValue(source, index);
        values.push(parsed.value);
        index = parsed.next;
        skip();
      }
      if (!values.length) throw new Error("SGF property has no value: " + key);
      properties[key] = [...(properties[key] ?? []), ...values];
    }
    return properties;
  };
  const parseGameTree = (): SgfNode[] => {
    skip();
    if (source[index] !== "(") throw new Error("SGF game tree expected");
    index++;
    const sequence: SgfNode[] = [];
    skip();
    while (source[index] === ";") sequence.push(parseNode());
    skip();
    while (source[index] === "(") {
      parseGameTree();
      skip();
    }
    if (source[index] !== ")") throw new Error("unterminated SGF game tree");
    index++;
    return sequence;
  };
  const nodes = parseGameTree();
  skip();
  if (index !== source.length) throw new Error("unexpected data after SGF game tree");
  if (!nodes.length) throw new Error("SGF has no nodes");
  return nodes;
}

export function parseSgfPosition(sgf: string): SgfPosition {
  if (typeof sgf !== "string" || !sgf.trim()) throw new Error("SGF is empty");
  const nodes = parseTree(sgf);
  const root = nodes[0];
  if (!root) throw new Error("SGF root node is missing");
  const size = Number(root.SZ?.[0] ?? 19);
  let board = new GoBoard(size);
  const parsePoint = (value: string): Point => {
    if (!/^[a-s]{2}$/.test(value)) throw new Error("invalid SGF coordinate: " + value);
    return { x: value.charCodeAt(0) - 97, y: value.charCodeAt(1) - 97 };
  };
  for (const [property, color] of [["AB", "B"], ["AW", "W"]] as const) {
    for (const value of root[property] ?? []) {
      const [fromText, toText] = value.split(":");
      const from = parsePoint(fromText ?? "");
      const to = parsePoint(toText ?? fromText ?? "");
      for (let y = from.y; y <= to.y; y++) {
        for (let x = from.x; x <= to.x; x++) {
          board = board.withSetup({ x, y }, color);
        }
      }
    }
  }
  let toPlay: StoneColor = root.PL?.[0] === "W" ? "W" : "B";
  const moves: Move[] = [];
  for (const node of nodes) {
    const color: StoneColor | undefined = node.B !== undefined ? "B" : node.W !== undefined ? "W" : undefined;
    if (!color) continue;
    if (color !== toPlay) throw new Error("SGF move order does not match player to move");
    const value = (color === "B" ? node.B : node.W)?.[0] ?? "";
    if (!value) {
      toPlay = color === "B" ? "W" : "B";
      continue;
    }
    const point = parsePoint(value);
    moves.push({ ...point, color });
    toPlay = color === "B" ? "W" : "B";
  }
  return { size, board, toPlay, moves };
}

export function replaySgf(position: SgfPosition): { board: GoBoard; toPlay: StoneColor } {
  let board = position.board;
  let toPlay: StoneColor = position.moves[0]?.color ?? position.toPlay;
  for (const move of position.moves) {
    if (move.color !== toPlay) throw new Error("SGF move order is inconsistent");
    board = board.play(move).board;
    toPlay = toPlay === "B" ? "W" : "B";
  }
  return { board, toPlay };
}
