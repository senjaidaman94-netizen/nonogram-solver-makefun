// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
//
// Strategy (all deterministic, budgeted by work, never by the clock):
//   1. Exact line propagation to a fixed point (each row/column solved on its
//      own, again and again) - the standard nonogram line solver.
//   2. Loopy belief propagation over the grid: each row/column factor sends
//      extrinsic marginal messages (computed by an exact per-line DP over
//      placements) to its cells, damped, iterated a fixed number of times.
//      On random planted grids this pins almost every cell to >0.999 belief.
//   3. Fix the very confident cells and run an exact depth-first search on
//      the remainder, branching on the most confident unknown cell and trying
//      the belief-preferred value first. A few fallback thresholds are tried
//      if the first search runs out of its work budget.
//   4. If every search fails, answer with the belief-propagation threshold
//      grid (always in the valid format, so the instance is answered).
//
// The solver is written from scratch for this bounty. It does not copy the
// kit's baseline or any other entrant's code.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let i = 0; i < height!; i++) {
    const s = lines[1 + i]!.trim();
    rows.push(s === '0' ? [] : s.split(' ').map(Number));
  }
  for (let i = 0; i < width!; i++) {
    const s = lines[1 + height! + i]!.trim();
    cols.push(s === '0' ? [] : s.split(' ').map(Number));
  }
  return { width: width!, height: height!, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solver: given a line of known/unknown cells and its clue, find
// every cell that is the same in all consistent placements.
// Returns 'contradiction' if no placement is consistent, otherwise the
// forced values (UNKNOWN where the cell still varies).
// ---------------------------------------------------------------------------
function solveLine(cells: Int8Array, clue: number[]): { status: 'ok' | 'contradiction'; forced: Int8Array } {
  const L = cells.length;
  const k = clue.length;
  const cap = 2; // counts are only needed as 0 / 1 / 2+
  const add = (a: number, b: number) => Math.min(cap, a + b);

  // fwd[j][i]: ways to place the first j blocks in the first i cells.
  const fwd: number[][] = Array.from({ length: k + 1 }, () => new Array<number>(L + 1).fill(0));
  fwd[0]![0] = 1;
  for (let i = 1; i <= L; i++) fwd[0]![i] = cells[i - 1] !== FILLED ? fwd[0]![i - 1]! : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && cells[i - 1] !== FILLED) v = add(v, fwd[j]![i - 1]!);
      const s = i - len;
      if (s >= 0) {
        let blockOk = true;
        for (let c = s; c < i; c++) if (cells[c] === EMPTY) { blockOk = false; break; }
        if (blockOk) {
          const prev = j === 1 ? fwd[0]![s]! : (s >= 1 && cells[s - 1] !== FILLED ? fwd[j - 1]![s - 1]! : 0);
          v = add(v, prev);
        }
      }
      fwd[j]![i] = v;
    }
  }
  if (fwd[k]![L] === 0) return { status: 'contradiction', forced: new Int8Array(L) };

  // bwd[j][i]: ways to place blocks j..k-1 in cells i..L-1.
  const bwd: number[][] = Array.from({ length: k + 1 }, () => new Array<number>(L + 1).fill(0));
  bwd[k]![L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k]![i] = cells[i] !== FILLED ? bwd[k]![i + 1]! : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && cells[i] !== FILLED) v = add(v, bwd[j]![i + 1]!);
      const e = i + len;
      if (e <= L) {
        let blockOk = true;
        for (let c = i; c < e; c++) if (cells[c] === EMPTY) { blockOk = false; break; }
        if (blockOk) {
          const nxt = j === k - 1 ? bwd[k]![e]! : (e < L && cells[e] !== FILLED ? bwd[j + 1]![e + 1]! : 0);
          v = add(v, nxt);
        }
      }
      bwd[j]![i] = v;
    }
  }

  const forced = new Int8Array(L);
  for (let c = 0; c < L; c++) {
    let filledPossible = false;
    for (let j = 0; j < k && !filledPossible; j++) {
      const len = clue[j]!;
      for (let s = Math.max(0, c - len + 1); s <= Math.min(c, L - len); s++) {
        const e = s + len;
        let blockOk = true;
        for (let cc = s; cc < e; cc++) if (cells[cc] === EMPTY) { blockOk = false; break; }
        if (!blockOk) continue;
        const pre = j === 0 ? fwd[0]![s]! : (s >= 1 && cells[s - 1] !== FILLED ? fwd[j]![s - 1]! : 0);
        if (pre === 0) continue;
        const post = j === k - 1 ? bwd[k]![e]! : (e < L && cells[e] !== FILLED ? bwd[j + 1]![e + 1]! : 0);
        if (post === 0) continue;
        filledPossible = true;
        break;
      }
    }
    let emptyPossible = false;
    for (let j = 0; j <= k && !emptyPossible; j++) {
      if (fwd[j]![c]! > 0 && bwd[j]![c + 1]! > 0) emptyPossible = true;
    }
    if (!filledPossible && !emptyPossible) return { status: 'contradiction', forced: new Int8Array(L) };
    forced[c] = filledPossible && !emptyPossible ? FILLED : !filledPossible && emptyPossible ? EMPTY : UNKNOWN;
  }
  return { status: 'ok', forced };
}

// Propagate line solving to a fixed point. work counts solveLine calls.
// Returns 'contradiction' | 'solved' | 'unknown'.
function lineSolve(p: Puzzle, grid: Int8Array, budget: { n: number; limit: number }): 'contradiction' | 'solved' | 'unknown' {
  const { width: W, height: H } = p;
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (budget.n >= budget.limit) return 'unknown';
      for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x]!;
      const r = solveLine(rowCells, p.rows[y]!);
      budget.n++;
      if (r.status === 'contradiction') return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN && r.forced[x] !== UNKNOWN) {
          grid[y * W + x] = r.forced[x]!;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (budget.n >= budget.limit) return 'unknown';
      for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x]!;
      const r = solveLine(colCells, p.cols[x]!);
      budget.n++;
      if (r.status === 'contradiction') return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN && r.forced[y] !== UNKNOWN) {
          grid[y * W + x] = r.forced[y]!;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'unknown';
  return 'solved';
}

// ---------------------------------------------------------------------------
// Per-line marginals: probability that each cell is filled, given per-cell
// prior probabilities and the clue, computed by an exact placement DP in
// probability space (inputs clamped so products never underflow).
// Returns null when no placement is consistent.
// ---------------------------------------------------------------------------
function lineMarginals(p: number[], clue: number[]): Float64Array | null {
  const L = p.length;
  const k = clue.length;
  const pp = new Float64Array(L);
  const q = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    const v = Math.max(1e-4, Math.min(1 - 1e-4, p[i]!));
    pp[i] = v;
    q[i] = 1 - v;
  }
  const preProd = new Float64Array(L + 1);
  preProd[0] = 1;
  for (let i = 0; i < L; i++) preProd[i + 1] = preProd[i]! * pp[i]!;
  const blockProb = (s: number, len: number) => preProd[s + len]! / preProd[s]!;

  const fwd: Float64Array[] = Array.from({ length: k + 1 }, () => new Float64Array(L + 1));
  fwd[0]![0] = 1;
  for (let i = 1; i <= L; i++) fwd[0]![i] = fwd[0]![i - 1]! * q[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = fwd[j]![i - 1]! * q[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        const prev = j === 1 ? fwd[0]![s]! : s >= 1 ? fwd[j - 1]![s - 1]! * q[s - 1]! : 0;
        v += prev * blockProb(s, len);
      }
      fwd[j]![i] = v;
    }
  }
  const total = fwd[k]![L]!;
  if (!(total > 0) || !isFinite(total)) return null;

  const bwd: Float64Array[] = Array.from({ length: k + 1 }, () => new Float64Array(L + 1));
  bwd[k]![L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k]![i] = bwd[k]![i + 1]! * q[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[j]![i + 1]! * q[i]!;
      const e = i + len;
      if (e <= L) {
        const nxt = j === k - 1 ? bwd[k]![e]! : e < L ? bwd[j + 1]![e + 1]! * q[e]! : 0;
        v += blockProb(i, len) * nxt;
      }
      bwd[j]![i] = v;
    }
  }

  const out = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    let sum = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = Math.max(0, c - len + 1); s <= Math.min(c, L - len); s++) {
        const e = s + len;
        const pre = j === 0 ? fwd[0]![s]! : s >= 1 ? fwd[j]![s - 1]! * q[s - 1]! : 0;
        if (pre === 0) continue;
        const post = j === k - 1 ? bwd[k]![e]! : e < L ? bwd[j + 1]![e + 1]! * q[e]! : 0;
        if (post === 0) continue;
        sum += pre * blockProb(s, len) * post;
      }
    }
    out[c] = Math.max(0, Math.min(1, sum / total));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Loopy belief propagation with extrinsic (message) updates.
// belief[y][x] is the estimated probability that the cell is filled.
// ---------------------------------------------------------------------------
const clamp01 = (v: number) => Math.max(1e-6, Math.min(1 - 1e-6, v));
const logit = (v: number) => Math.log(clamp01(v) / (1 - clamp01(v)));
const sigmoid = (l: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, l))));

function beliefPropagation(p: Puzzle, maxIter: number): number[][] | null {
  const { width: W, height: H } = p;
  const prior: number[][] = Array.from({ length: H }, (_, y) => {
    const rowDensity = p.rows[y]!.reduce((a, b) => a + b, 0) / W;
    return new Array<number>(W).fill(rowDensity);
  });
  for (let x = 0; x < W; x++) {
    const colDensity = p.cols[x]!.reduce((a, b) => a + b, 0) / H;
    for (let y = 0; y < H; y++) prior[y]![x] = (prior[y]![x]! + colDensity) / 2;
  }
  let rowMsg: number[][] = Array.from({ length: H }, () => new Array<number>(W).fill(0));
  let colMsg: number[][] = Array.from({ length: H }, () => new Array<number>(W).fill(0));
  const pinRow = new Array<number>(W);
  const pinCol = new Array<number>(H);

  for (let iter = 0; iter < maxIter; iter++) {
    const newRowMsg: number[][] = Array.from({ length: H }, () => new Array<number>(W));
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) pinRow[x] = sigmoid(logit(prior[y]![x]!) + colMsg[y]![x]!);
      const m = lineMarginals(pinRow, p.rows[y]!);
      if (!m) return null;
      for (let x = 0; x < W; x++) newRowMsg[y]![x] = logit(m[x]!) - logit(pinRow[x]!);
    }
    const newColMsg: number[][] = Array.from({ length: H }, () => new Array<number>(W));
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) pinCol[y] = sigmoid(logit(prior[y]![x]!) + rowMsg[y]![x]!);
      const m = lineMarginals(pinCol, p.cols[x]!);
      if (!m) return null;
      for (let y = 0; y < H; y++) newColMsg[y]![x] = logit(m[y]!) - logit(pinCol[y]!);
    }
    let maxChange = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const nr = 0.5 * rowMsg[y]![x]! + 0.5 * newRowMsg[y]![x]!;
        const nc = 0.5 * colMsg[y]![x]! + 0.5 * newColMsg[y]![x]!;
        maxChange = Math.max(maxChange, Math.abs(nr - rowMsg[y]![x]!), Math.abs(nc - colMsg[y]![x]!));
        rowMsg[y]![x] = nr;
        colMsg[y]![x] = nc;
      }
    }
    if (maxChange < 0.01) break;
  }
  const belief: number[][] = Array.from({ length: H }, () => new Array<number>(W));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      belief[y]![x] = sigmoid(logit(prior[y]![x]!) + rowMsg[y]![x]! + colMsg[y]![x]!);
    }
  }
  return belief;
}

// ---------------------------------------------------------------------------
// Exact DFS on the cells left unknown, guided by the belief: branch on the
// most confident unknown cell, trying the belief-preferred value first.
// Budget is counted in line-solve calls, never in wall time.
// ---------------------------------------------------------------------------
function guidedDFS(p: Puzzle, belief: number[][], start: Int8Array, workLimit: number, globalWork: { n: number; limit: number }): Int8Array | null {
  const W = p.width;
  let used = 0;
  const visit = (grid: Int8Array, depth: number): Int8Array | null => {
    if (depth > 400) return null;
    if (used >= workLimit || globalWork.n >= globalWork.limit) return null;
    const budget = { n: 0, limit: workLimit - used };
    const status = lineSolve(p, grid, budget);
    used += budget.n;
    globalWork.n += budget.n;
    if (status === 'contradiction' || used >= workLimit || globalWork.n >= globalWork.limit) return null;
    if (status === 'solved') return grid;
    let best = -1;
    let bestConf = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = belief[(i / W) | 0]![i % W]!;
      const conf = Math.abs(b - 0.5);
      if (conf > bestConf) { bestConf = conf; best = i; }
    }
    if (best < 0) return null;
    const b = belief[(best / W) | 0]![best % W]!;
    const vals = b >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of vals) {
      const g = grid.slice();
      g[best] = v;
      const res = visit(g, depth + 1);
      if (res) return res;
      if (used >= workLimit || globalWork.n >= globalWork.limit) return null;
    }
    return null;
  };
  return visit(start.slice(), 0);
}

function gridFromBelief(belief: number[][], threshold: number): Int8Array {
  const H = belief.length;
  const W = belief[0]!.length;
  const grid = new Int8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const b = belief[y]![x]!;
      grid[y * W + x] = b > threshold ? FILLED : b < 1 - threshold ? EMPTY : UNKNOWN;
    }
  }
  return grid;
}

function thresholdGrid(belief: number[][]): Int8Array {
  const H = belief.length;
  const W = belief[0]!.length;
  const grid = new Int8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) grid[y * W + x] = belief[y]![x]! > 0.5 ? FILLED : EMPTY;
  }
  return grid;
}

function solvePuzzle(p: Puzzle, globalWork: { n: number; limit: number }): Int8Array {
  const W = p.width;
  const H = p.height;
  const cells = W * H;

  // 1. Plain line solving (may already finish small/easy puzzles).
  const plain = new Int8Array(cells);
  const plainBudget = { n: 0, limit: 10000 };
  if (lineSolve(p, plain, plainBudget) === 'solved') return plain;
  const fallback = plain; // partial grid, unknowns as '.' below

  // 2. Belief propagation, then guided DFS at decreasing confidence thresholds.
  const attempts: { bpIter: number; thresholds: { th: number; work: number }[] }[] = [
    { bpIter: cells <= 800 ? 60 : 80, thresholds: [{ th: 0.999, work: 20000 }, { th: 0.99, work: 10000 }, { th: 0.95, work: 5000 }] },
    { bpIter: 120, thresholds: [{ th: 0.999, work: 20000 }, { th: 0.99, work: 10000 }] },
  ];
  for (const attempt of attempts) {
    if (globalWork.n >= globalWork.limit) break;
    const belief = beliefPropagation(p, attempt.bpIter);
    if (!belief) continue;
    for (const t of attempt.thresholds) {
      if (globalWork.n >= globalWork.limit) break;
      const start = gridFromBelief(belief, t.th);
      const sol = guidedDFS(p, belief, start, t.work, globalWork);
      if (sol) return sol;
    }
    // Keep the threshold grid of the last (most iterated) belief pass as a
    // better fallback than the plain partial grid.
    const tg = thresholdGrid(belief);
    // Only use it if it is at least as "decided" as the plain fallback; the
    // threshold grid is always fully decided, so prefer it.
    fallback.set(tg);
  }
  return fallback;
}

function gridToText(grid: Int8Array, p: Puzzle): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT).sort((a, b) => {
  const pa = parsePuzzle(readFileSync(join(INPUT, a, 'puzzle.txt'), 'utf8'));
  const pb = parsePuzzle(readFileSync(join(INPUT, b, 'puzzle.txt'), 'utf8'));
  return pa.width * pa.height - pb.width * pb.height;
});
const puzzles = new Map<string, Puzzle>();
for (const id of ids) puzzles.set(id, parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')));

const globalWork = { n: 0, limit: 200000 };
for (const id of ids) {
  const p = puzzles.get(id)!;
  const solution = solvePuzzle(p, globalWork);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridToText(solution, p));
}
