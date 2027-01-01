export type StoneColor = "B" | "W";
export interface Point { x: number; y: number; }
export interface Move extends Point { color: StoneColor; }
export interface GroupInfo { color: StoneColor; stones: Point[]; liberties: Point[]; }
export interface PlayResult {
  board: GoBoard;
  captured: Point[];
  atariGroupsBefore: GroupInfo[];
  connectedGroupsBefore: GroupInfo[];
}

export class GoBoard {
  readonly size: number;
  private readonly cells: (StoneColor | null)[][];

  constructor(size: number, cells?: (StoneColor | null)[][]) {
    if (!Number.isInteger(size) || size < 2 || size > 25) throw new Error("invalid board size");
    this.size = size;
    this.cells = cells
      ? cells.map((row) => [...row])
      : Array.from({ length: size }, () => Array<StoneColor | null>(size).fill(null));
  }

  get(point: Point): StoneColor | null {
    if (!this.isOnBoard(point)) throw new Error("point is outside board");
    return this.cells[point.y]?.[point.x] ?? null;
  }

  isOnBoard(point: Point): boolean {
    return Number.isInteger(point.x) && Number.isInteger(point.y)
      && point.x >= 0 && point.y >= 0 && point.x < this.size && point.y < this.size;
  }

  withSetup(point: Point, color: StoneColor): GoBoard {
    if (!this.isOnBoard(point)) throw new Error("setup stone is outside board");
    if (this.get(point) !== null) throw new Error("setup stones overlap");
    const cells = this.cells.map((row) => [...row]);
    const target = cells[point.y];
    if (!target) throw new Error("invalid setup row");
    target[point.x] = color;
    return new GoBoard(this.size, cells);
  }

  groupAt(point: Point): GroupInfo {
    const color = this.get(point);
    if (!color) throw new Error("group point is empty");
    const stones: Point[] = [];
    const liberties = new Map<string, Point>();
    const seen = new Set<string>();
    const stack = [point];
    while (stack.length) {
      const current = stack.pop();
      if (!current) continue;
      const key = current.x + "," + current.y;
      if (seen.has(key)) continue;
      seen.add(key);
      stones.push(current);
      for (const next of this.neighbours(current)) {
        const value = this.get(next);
        if (value === null) liberties.set(next.x + "," + next.y, next);
        else if (value === color && !seen.has(next.x + "," + next.y)) stack.push(next);
      }
    }
    return { color, stones, liberties: [...liberties.values()] };
  }

  groups(color?: StoneColor): GroupInfo[] {
    const result: GroupInfo[] = [];
    const seen = new Set<string>();
    for (let y = 0; y < this.size; y++) {
      for (let x = 0; x < this.size; x++) {
        const current = this.cells[y]?.[x] ?? null;
        const key = x + "," + y;
        if (!current || (color && current !== color) || seen.has(key)) continue;
        const group = this.groupAt({ x, y });
        result.push(group);
        for (const stone of group.stones) seen.add(stone.x + "," + stone.y);
      }
    }
    return result;
  }

  play(move: Move): PlayResult {
    if (!this.isOnBoard(move)) throw new Error("move is outside board");
    if (this.get(move) !== null) throw new Error("move is on an occupied point");
    const enemy: StoneColor = move.color === "B" ? "W" : "B";
    const adjacentFriendly = this.neighbours(move)
      .filter((point) => this.get(point) === move.color)
      .map((point) => this.groupAt(point));
    const uniqueFriendly = new Map<string, GroupInfo>();
    for (const group of adjacentFriendly) {
      const first = group.stones[0];
      if (first) uniqueFriendly.set(first.x + "," + first.y, group);
    }
    const adjacentEnemy = this.neighbours(move)
      .filter((point) => this.get(point) === enemy)
      .map((point) => this.groupAt(point));
    const uniqueEnemy = new Map<string, GroupInfo>();
    for (const group of adjacentEnemy) {
      const first = group.stones[0];
      if (first) uniqueEnemy.set(first.x + "," + first.y, group);
    }
    const atariGroupsBefore = [...uniqueEnemy.values()].filter((group) =>
      group.liberties.length === 1
      && group.liberties[0]?.x === move.x
      && group.liberties[0]?.y === move.y);
    const cells = this.cells.map((row) => [...row]);
    const row = cells[move.y];
    if (!row) throw new Error("invalid move row");
    row[move.x] = move.color;
    let board = new GoBoard(this.size, cells);
    const captured: Point[] = [];
    for (const group of uniqueEnemy.values()) {
      const first = group.stones[0];
      if (!first || board.get(first) === null) continue;
      const after = board.groupAt(first);
      if (after.liberties.length === 0) {
        for (const stone of after.stones) captured.push(stone);
      }
    }
    if (captured.length) {
      const nextCells = board.cells.map((line) => [...line]);
      for (const stone of captured) {
        const target = nextCells[stone.y];
        if (target) target[stone.x] = null;
      }
      board = new GoBoard(this.size, nextCells);
    }
    if (board.groupAt(move).liberties.length === 0) throw new Error("move is suicide");
    return { board, captured, atariGroupsBefore, connectedGroupsBefore: [...uniqueFriendly.values()] };
  }

  private neighbours(point: Point): Point[] {
    return [
      { x: point.x - 1, y: point.y },
      { x: point.x + 1, y: point.y },
      { x: point.x, y: point.y - 1 },
      { x: point.x, y: point.y + 1 },
    ].filter((next) => this.isOnBoard(next));
  }
}
