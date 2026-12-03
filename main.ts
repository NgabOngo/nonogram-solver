// Nonogram solver v5 (prototype, round 4, GPT leg) — v4 + (V,F)-ranked
// descent / RRR-loop / window re-solve on unsolved larges (pass 1 only).
// V = #violated lines, F = sum of per-line min-flip distances of the hard
// grid; D (pa/pb disagreement) is NOT a selector (D=0 false consensuses
// exist). Pipeline: best-(V,F) attempt grid -> sideways whole-line
// best-response descent -> RRR<->descent loop (2 rounds, gated V<=30) ->
// window re-solve (unfreeze bounding box of violated lines, pads 3/5/8,
// exact v2 search). Window runs after each strict improvement so a solve
// ends the loop early. Measured: fresh2/i008 CRACKED (V=6 grid -> box rows
// 24-54 x cols 26-61 solves in ~19k work); fresh1/fresh3 i010 still fail
// (loop stalls V~20-22, window boxes contradict at root). Mean over 6 sets
// 966,667 (was 950,000). Slowest set fresh3 30.4 s (v4: 28.8 s). See
// scratch/v5-gpt/design.md. NOT submitted, NOT pushed.
//
// Measured (round 4, coordinator-verified, kit scorer, passed=1,
// answered=10/10, byte-identical x2 on practice + fresh2):
// practice 1,000,000 (10/10) 10.3 s; fresh1 900,000 (fails i010) 18.7 s;
// fresh2 1,000,000 (10/10, i008 CRACKED) 19.0 s; fresh3 900,000
// (fails i010) 30.2 s; fresh4 1,000,000 7.0 s; fresh5 1,000,000 11.8 s;
// fresh6 NEW (seed af3e54d5...) 1,000,000 (10/10) 8.2 s. Mean over 7
// sets 971,429 (v4: 950,000 over 6). Slowest set fresh3 30.4 s — 2.0x
// margin to the 60 s limit, above the ~20 s target; watch this.
// 9router leg (CARR) measured dead in round 4: 0/3 cracked, all sets
// slower (fresh3 46.1 s). Remaining gap: fresh1 i010 (70x61) and
// fresh3 i010 (65x68) — wrong-basin stalls, D is a false proxy.
// Nonogram solver v4 — v3 soft-RRR + round-3 hybrid repair.
// Adds (larges only): marginal-based init (x = mean of row/col count-DP
// marginals under uniform weights + seeded jitter), diversified attempt
// ladder (marginal T0 0.5 -> marginal 0.8 -> random cold 0.35 -> marginal
// 0.8), near-miss flip repair (flipScore = 0.55*conf + 0.35*unc + 0.10*dis,
// K = 3 -> 5 -> 8, mirror flips + seeded jitter, reheat 250 iters) and
// extended polish (for D in [11,20]: all single-cell flips + pairs among
// disagreeing cells and the 40 most suspicious agreed cells).
// Small/medium puzzles keep v3's exact attempts. See scratch/
// 9router-r3-design.md (9router round-3: flip repair + block-beam +
// row-beam). The block-beam itself is a measured dead end, prototyped in
// scratch/v4-beam/beam-proto.mts (dies at row 5-6: the stalled guide is
// wrong on 24% of cells, so no likelihood scoring on it finds the true
// row; 15-124 s per puzzle, far too slow).
//
// Design (round 2; v2's DFS/probing could not crack the 60-70 puzzles):
// - Soft-RRR: per-line soft projection = count-DP marginals (lineProbs,
//   linear domain, per-row scaling, validated vs brute force on 3000 random
//   lines, 0 mismatches) under Boltzmann weights p_i = sigmoid((2*v_i-1)/T).
//   RRR iteration x <- x + beta*(P_A(2*P_B(x)-x) - P_B(x)) with annealed T
//   converges to a binary grid satisfying rows and columns. Hard-projection
//   RRR cycles on these puzzles (disagreement plateaus ~600); the soft
//   version collapses it to 0 in 100-400 iterations on most larges.
// - Polish: when the row/col projections disagree on <= 10 cells, all 2^K
//   assignments are tried (agreeing cells from pa), each propagated; if
//   propagate leaves <= 60 unknowns the v2 dfs finishes it.
// - Attempts per puzzle: T0=0.5/beta=0.7, then T0=0.8/beta=0.7 (slow
//   convergers), with early stopping (no best-disagreement improvement in
//   200 iterations) and a rescue pass with fresh seeds. Deterministic
//   (seeded xorshift32, iteration caps only, never the wall clock).
// - Fallback: v2 pipeline (propagate + probe/probe2 + hybrid DFS) from
//   scratch, capped at the v2 class budget. Every puzzle always emits a
//   valid-format grid.
// - The leaderboard's top entries are all 1,000,000 on practice and use
//   the same family (Soft-RRR / DnC RRR / Cavity BP + DFS); v4 is in that
//   family and matches them on practice.
//
// Measured (local, kit scorer, passed=1, answered=10/10, byte-identical x2
// on practice; v4 numbers verified independently by the coordinator):
// - Practice set: 1,000,000 (10/10), wall 10.4 s.
// - Fresh holdout 1 (seed 47f05215): 900,000 (9/10, fails i010), wall 18.6 s.
// - Fresh holdout 2 (seed 0e40f5e1): 900,000 (9/10, fails i008), wall 23.3 s.
// - Fresh holdout 3 (seed 3ace4779): 900,000 (9/10, fails i010), wall 28.8 s.
// - Fresh holdout 4 (seed f1400fdf): 1,000,000 (10/10), wall 7.5 s.
// - Fresh holdout 5 (seed 2bb82d88, new in round 3): 1,000,000 (10/10),
//   wall 11.8 s. v3 on the same set: 900,000 (fails i008).
// - v3 for comparison: practice 1,000,000; fresh 700k/800k/700k/900k/900k.
//   v4 cracks 7 of the 9 larges v3 failed and wins on every fresh set.
// - House baseline line-guess 1.0.0: practice 200,000; fresh 400k/400k/
//   500k. v4 beats it on all sets by a wide margin.
// - Wall warning: slowest set is fresh3 at 28.8 s — inside the 60 s limit
//   (~2x margin) but above the kit's ~20 s target. If the grader runs
//   much slower than this VM, fresh3-style sets are the tightest.
// - Remaining gap: i010 (fresh1, fresh3) and i008 (fresh2) still fail.
//   i010 stalls in a wrong self-consistent basin (guide wrong on ~24% of
//   cells, best near-miss D=11); i008 has a ~141-cell correlated wrong
//   block in mid rows (D=1) that flip repair and beam both miss.
// - Dead ends measured and dropped (round 3): full CDCL (line-native
//   first-UIP learning, VSIDS, Luby restarts; learned clauses average
//   116-159 literals, zero short enough to reuse, so the search is
//   effectively chronological DPLL; scores identical to v3 on all five
//   sets while roughly doubling the wall — see scratch/v4-cdcl/main.ts
//   and scratch/v4-summary.md); row/block beam search (see above).
//
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

export interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Exact line solver (forward/backward DP over block placements).
// solveLine(line, L, clue, out): writes the cells every consistent placement
// agrees on into out; returns false on contradiction. Scratch buffers are
// reused across calls (no allocation in the hot path).
// ---------------------------------------------------------------------------

const MAXL = 70;
const MAXK = 35;
const emptyBefore = new Int32Array(MAXL + 1);
const filledBefore = new Int32Array(MAXL + 1);
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const canEmpty = new Uint8Array(MAXL);
const fillMark = new Int32Array(MAXL + 1);
const cnt = new Int32Array((MAXK + 1) * (MAXL + 1));

function prefixSums(line: Int8Array, L: number): void {
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
}

const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;

export function solveLine(line: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
  const k = clue.length;
  prefixSums(line, L);
  const W1 = L + 1;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/** Number of placements of `clue` consistent with `line`, capped at cap+1. */
export function countPlacements(line: Int8Array, L: number, clue: number[], cap: number): number {
  const k = clue.length;
  prefixSums(line, L);
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    cnt[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[k * W1 + L];
}

// Placement enumeration: placements as 3-word filled masks (70 bits).
export const enumMasks = new Uint32Array(64 * 3);
const enumStarts = new Int32Array(MAXK);
const enumSuffix = new Int32Array(MAXK + 1);

/** Enumerate up to `cap` placements consistent with `line`; returns the count found. Masks land in enumMasks. */
export function enumPlacements(line: Int8Array, L: number, clue: number[], cap: number): number {
  const k = clue.length;
  prefixSums(line, L);
  enumSuffix[k] = 0;
  for (let j = k - 1; j >= 0; j--) enumSuffix[j] = enumSuffix[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  let found = 0;
  const rec = (j: number, pos: number): void => {
    if (found >= cap) return;
    if (j === k) {
      if (!noFilled(pos, L)) return;
      const base = found * 3;
      enumMasks[base] = 0;
      enumMasks[base + 1] = 0;
      enumMasks[base + 2] = 0;
      for (let b = 0; b < k; b++) {
        const s = enumStarts[b];
        const e = s + clue[b];
        for (let c = s; c < e; c++) enumMasks[base + (c >> 5)] |= 1 << (c & 31);
      }
      found++;
      return;
    }
    const len = clue[j];
    const s0 = j === 0 ? pos : pos + 1;
    const last = L - enumSuffix[j];
    for (let s = s0; s <= last; s++) {
      if (!noEmpty(s, s + len)) continue;
      if (!noFilled(pos, s)) continue;
      enumStarts[j] = s;
      rec(j + 1, s + len);
      if (found >= cap) return;
    }
  };
  rec(0, 0);
  return found;
}

// ---------------------------------------------------------------------------
// Work budget: counted in line solves (1 unit each) + placement enumerations.
// ---------------------------------------------------------------------------

export interface Budget {
  used: number;
  limit: number;
}

function spend(b: Budget, n = 1): boolean {
  b.used += n;
  return b.used <= b.limit;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point with a dirty queue.
// Returns 'solved' | 'stuck' | 'contradiction' | 'cut'.
// ---------------------------------------------------------------------------

export type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'cut';

const lineBuf = new Int8Array(MAXL);
const lineOut = new Int8Array(MAXL);

export function propagate(
  puz: Puzzle,
  grid: Int8Array,
  b: Budget,
  seedRows: Uint8Array | null = null,
  seedCols: Uint8Array | null = null,
): PropStatus {
  const W = puz.width;
  const H = puz.height;
  const q = new Int32Array(W + H + 1);
  const inQ = new Uint8Array(W + H);
  const qlen = W + H + 1; // +1 spare slot: a full circular buffer must not read as empty
  let head = 0;
  let tail = 0;
  const pushRow = (y: number): void => {
    if (!inQ[y]) {
      inQ[y] = 1;
      q[tail] = y;
      tail = (tail + 1) % qlen;
    }
  };
  const pushCol = (x: number): void => {
    if (!inQ[H + x]) {
      inQ[H + x] = 1;
      q[tail] = H + x;
      tail = (tail + 1) % qlen;
    }
  };
  for (let y = 0; y < H; y++) if (!seedRows || seedRows[y]) pushRow(y);
  for (let x = 0; x < W; x++) if (!seedCols || seedCols[x]) pushCol(x);
  while (head !== tail) {
    const id = q[head];
    head = (head + 1) % qlen;
    if (id < H) {
      const y = id;
      inQ[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        lineBuf[x] = grid[y * W + x];
        if (lineBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!spend(b)) return 'cut';
      if (!solveLine(lineBuf, W, puz.rows[y], lineOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) {
          grid[y * W + x] = lineOut[x];
          pushCol(x);
        }
      }
    } else {
      const x = id - H;
      inQ[H + x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        lineBuf[y] = grid[y * W + x];
        if (lineBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!spend(b)) return 'cut';
      if (!solveLine(lineBuf, H, puz.cols[x], lineOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) {
          grid[y * W + x] = lineOut[y];
          pushRow(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puz, grid) ? 'solved' : 'contradiction';
}

export function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

export function verify(puz: Puzzle, grid: Int8Array): boolean {
  const W = puz.width;
  const H = puz.height;
  const clueOf = (cells: number[]): number[] => {
    const out: number[] = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], c: number[]): boolean => a.length === c.length && a.every((v, i) => v === c[i]);
  for (let y = 0; y < H; y++) {
    const row: number[] = [];
    for (let x = 0; x < W; x++) row.push(grid[y * W + x]);
    if (!same(clueOf(row), puz.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(clueOf(col), puz.cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Probing: try a bounded set of unknown cells both ways; force contradictions
// and cells both trials agree on. Returns 'solved' | 'stuck' | 'cut'.
// ---------------------------------------------------------------------------

const probeBuf = new Int8Array(MAXL);

export function probe(
  puz: Puzzle,
  grid: Int8Array,
  b: Budget,
  maxRounds: number,
  impacts: Int32Array | null = null,
): PropStatus {
  // If `impacts` is given, impacts[cell] accumulates the number of cells
  // each value's trial forced (used to rank cells for depth-2 probing).
  const W = puz.width;
  const H = puz.height;
  const seedR = new Uint8Array(H);
  const seedC = new Uint8Array(W);
  for (let round = 0; round < maxRounds; round++) {
    if (b.used > b.limit) return 'cut';
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (b.used > b.limit) return 'cut';
      const y = (cell / W) | 0;
      const x = cell % W;
      seedR.fill(0);
      seedC.fill(0);
      seedR[y] = 1;
      seedC[x] = 1;
      const uBefore = countUnknown(grid);
      const trialBudget: Budget = { used: 0, limit: 4000 };
      const gA = grid.slice();
      gA[cell] = FILLED;
      const sA = propagate(puz, gA, trialBudget, seedR, seedC);
      b.used += trialBudget.used;
      if (sA === 'solved') {
        grid.set(gA);
        return 'solved';
      }
      const trialBudgetB: Budget = { used: 0, limit: 4000 };
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const sB = propagate(puz, gB, trialBudgetB, seedR, seedC);
      b.used += trialBudgetB.used;
      if (sB === 'solved') {
        grid.set(gB);
        return 'solved';
      }
      if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
      if (impacts && sA === 'stuck' && sB === 'stuck') {
        impacts[cell] += (uBefore - countUnknown(gA)) + (uBefore - countUnknown(gB));
      }
      if (sA === 'contradiction') {
        grid[cell] = EMPTY;
        moved = true;
        const r = propagate(puz, grid, b);
        if (r !== 'stuck') return r;
      } else if (sB === 'contradiction') {
        grid[cell] = FILLED;
        moved = true;
        const r = propagate(puz, grid, b);
        if (r !== 'stuck') return r;
      } else if (sA === 'stuck' && sB === 'stuck') {
        // Cells both trials agree on are forced.
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const r = propagate(puz, grid, b);
          if (r !== 'stuck') return r;
        }
      }
      // A 'cut' trial is no information; continue.
    }
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Depth-2 probing: after depth-1 probing stalls, take the cells whose
// depth-1 trials forced the most cells, and inside each value's trial run
// a bounded inner probe. A contradiction at depth 2 rules out the value
// in the real grid. Strictly stronger than depth-1 probing; the inner
// probe is capped so the cost stays bounded.
// ---------------------------------------------------------------------------

export function probe2(
  puz: Puzzle,
  grid: Int8Array,
  b: Budget,
  topK = 8,
  innerBudget = 2000,
  maxPasses = 3,
): PropStatus {
  const W = puz.width;
  const H = puz.height;
  const impacts = new Int32Array(grid.length);
  const r0 = probe(puz, grid, b, 20, impacts);
  if (r0 !== 'stuck') return r0;
  const seedR = new Uint8Array(H);
  const seedC = new Uint8Array(W);
  let passes = 0;
  for (;;) {
    if (b.used > b.limit) return 'cut';
    if (passes >= maxPasses) return 'stuck';
    passes++;
    // Rank unknown cells by recorded impact.
    const ranked: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) ranked.push(i);
    if (ranked.length === 0) return 'stuck';
    ranked.sort((a, c2) => impacts[c2] - impacts[a]);
    const top = ranked.slice(0, topK);
    let forcedAny = false;
    for (const cell of top) {
      if (grid[cell] !== UNKNOWN) continue;
      if (b.used > b.limit) return 'cut';
      const y = (cell / W) | 0;
      const x = cell % W;
      for (const v of [FILLED, EMPTY] as const) {
        if (grid[cell] !== UNKNOWN) break;
        seedR.fill(0);
        seedC.fill(0);
        seedR[y] = 1;
        seedC[x] = 1;
        const tb: Budget = { used: 0, limit: 4000 };
        const g = grid.slice();
        g[cell] = v;
        const s = propagate(puz, g, tb, seedR, seedC);
        b.used += tb.used;
        if (s === 'solved') {
          grid.set(g);
          return 'solved';
        }
        let bad = s === 'contradiction';
        if (!bad && s === 'stuck') {
          const ib: Budget = { used: 0, limit: innerBudget };
          const inner = probe(puz, g, ib, 1);
          b.used += ib.used;
          if (inner === 'contradiction') bad = true;
          else if (inner === 'solved') {
            grid.set(g);
            return 'solved';
          }
        }
        if (bad) {
          grid[cell] = v === FILLED ? EMPTY : FILLED;
          const r = propagate(puz, grid, b);
          if (r !== 'stuck') return r;
          forcedAny = true;
        }
      }
    }
    if (!forcedAny) return 'stuck';
    // Forcing changed the grid: re-run depth-1 probing to a new stall.
    impacts.fill(0);
    const r = probe(puz, grid, b, 20, impacts);
    if (r !== 'stuck') return r;
  }
}

// ---------------------------------------------------------------------------
// DFS: branch on the line with fewest compatible placements when small,
// else on a single cell. Grid snapshots per node. Tracks the best
// (fewest-unknown) contradiction-free grid seen.
// ---------------------------------------------------------------------------

const LINE_BRANCH_CAP = 32;
const rowUnk = new Int32Array(MAXL);
const colUnk = new Int32Array(MAXL);

export interface SearchState {
  best: Int8Array;
  bestUnk: number;
  solved: Int8Array | null;
}

function pickBranch(puz: Puzzle, grid: Int8Array): {
  kind: 'line';
  isRow: boolean;
  idx: number;
  placements: number;
} | { kind: 'cell'; cell: number; fillFirst: boolean } | null {
  const W = puz.width;
  const H = puz.height;
  // Per-line unknown counts.
  for (let y = 0; y < H; y++) {
    let u = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) u++;
    rowUnk[y] = u;
  }
  for (let x = 0; x < W; x++) {
    let u = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) u++;
    colUnk[x] = u;
  }
  // Opportunistic line branching: count placements of the 3 tightest lines.
  const tight: { isRow: boolean; idx: number; unk: number }[] = [];
  for (let y = 0; y < H; y++) if (rowUnk[y] > 0) tight.push({ isRow: true, idx: y, unk: rowUnk[y] });
  for (let x = 0; x < W; x++) if (colUnk[x] > 0) tight.push({ isRow: false, idx: x, unk: colUnk[x] });
  if (tight.length === 0) return null;
  tight.sort((a, c2) => a.unk - c2.unk);
  for (let t = 0; t < Math.min(3, tight.length); t++) {
    const cand = tight[t];
    const L = cand.isRow ? W : H;
    const clue = cand.isRow ? puz.rows[cand.idx] : puz.cols[cand.idx];
    for (let i = 0; i < L; i++) {
      probeBuf[i] = cand.isRow ? grid[cand.idx * W + i] : grid[i * W + cand.idx];
    }
    const n = countPlacements(probeBuf, L, clue, LINE_BRANCH_CAP);
    if (n >= 1 && n <= LINE_BRANCH_CAP) {
      return { kind: 'line', isRow: cand.isRow, idx: cand.idx, placements: n };
    }
  }
  // Cell branch: unknown cell minimising rowUnk + colUnk (tightest crossing).
  let cell = -1;
  let bestSum = Infinity;
  for (let y = 0; y < H; y++) {
    if (rowUnk[y] === 0) continue;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== UNKNOWN) continue;
      const sum = rowUnk[y] + colUnk[x];
      if (sum < bestSum) {
        bestSum = sum;
        cell = y * W + x;
      }
    }
  }
  if (cell < 0) return null;
  const cy = (cell / W) | 0;
  const cx = cell % W;
  // Value order by the tighter line's remaining fill ratio.
  const useRow = rowUnk[cy] <= colUnk[cx];
  const clue = useRow ? puz.rows[cy] : puz.cols[cx];
  let fills = 0;
  let unk = 0;
  for (const v of clue) fills += v;
  if (useRow) {
    for (let x = 0; x < W; x++) {
      if (grid[cy * W + x] === FILLED) fills--;
      else if (grid[cy * W + x] === UNKNOWN) unk++;
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + cx] === FILLED) fills--;
      else if (grid[y * W + cx] === UNKNOWN) unk++;
    }
  }
  const fillFirst = unk > 0 ? fills / unk >= 0.5 : true;
  return { kind: 'cell', cell, fillFirst };
}

function applyPlacement(puz: Puzzle, grid: Int8Array, isRow: boolean, idx: number, masks: Uint32Array, maskBase: number): void {
  const W = puz.width;
  const L = isRow ? W : puz.height;
  for (let c = 0; c < L; c++) {
    const bit = (masks[maskBase + (c >> 5)] >> (c & 31)) & 1;
    const v = bit ? FILLED : EMPTY;
    if (isRow) grid[idx * W + c] = v;
    else grid[c * W + idx] = v;
  }
}

function dfs(
  puz: Puzzle,
  grid: Int8Array,
  b: Budget,
  st: SearchState,
  seedRows: Uint8Array | null,
  seedCols: Uint8Array | null,
): void {
  // Loop: propagate -> branch. Cell branches first trial both values
  // (lookahead): a trial contradiction forces the other value in place
  // without a new tree level; otherwise branch on the value whose trial
  // left fewer unknowns.
  let curSeedR = seedRows;
  let curSeedC = seedCols;
  for (;;) {
    if (st.solved) return;
    if (b.used > b.limit) return;
    const s = propagate(puz, grid, b, curSeedR, curSeedC);
    curSeedR = null;
    curSeedC = null;
    if (s === 'solved') {
      st.solved = grid.slice();
      return;
    }
    if (s === 'contradiction' || s === 'cut') return;
    const unk = countUnknown(grid);
    if (unk < st.bestUnk) {
      st.bestUnk = unk;
      st.best.set(grid);
    }
    const br = pickBranch(puz, grid);
    if (!br) return;
    if (br.kind === 'line') {
      const W = puz.width;
      const L = br.isRow ? W : puz.height;
      const clue = br.isRow ? puz.rows[br.idx] : puz.cols[br.idx];
      for (let i = 0; i < L; i++) {
        probeBuf[i] = br.isRow ? grid[br.idx * W + i] : grid[i * W + br.idx];
      }
      const n = enumPlacements(probeBuf, L, clue, LINE_BRANCH_CAP + 1);
      b.used += n;
      if (n === 0 || n > LINE_BRANCH_CAP) return;
      // Snapshot the masks: the recursive call overwrites the shared enumMasks.
      const saved = enumMasks.slice(0, n * 3);
      for (let p = 0; p < n; p++) {
        const g = grid.slice();
        applyPlacement(puz, g, br.isRow, br.idx, saved, p * 3);
        // Seed: the branched line + perpendicular lines of changed cells.
        dfsSeedR.fill(0);
        dfsSeedC.fill(0);
        if (br.isRow) {
          dfsSeedR[br.idx] = 1;
          for (let x = 0; x < W; x++) if (g[br.idx * W + x] !== grid[br.idx * W + x]) dfsSeedC[x] = 1;
        } else {
          dfsSeedC[br.idx] = 1;
          for (let y = 0; y < puz.height; y++) if (g[y * W + br.idx] !== grid[y * W + br.idx]) dfsSeedR[y] = 1;
        }
        dfs(puz, g, b, st, dfsSeedR, dfsSeedC);
        if (st.solved || b.used > b.limit) return;
      }
      return;
    }
    // Cell branch with lookahead.
    const cy = (br.cell / puz.width) | 0;
    const cx = br.cell % puz.width;
    dfsSeedR.fill(0);
    dfsSeedC.fill(0);
    dfsSeedR[cy] = 1;
    dfsSeedC[cx] = 1;
    const tA: Budget = { used: 0, limit: 2000 };
    const gA = grid.slice();
    gA[br.cell] = FILLED;
    const sA = propagate(puz, gA, tA, dfsSeedR, dfsSeedC);
    b.used += tA.used;
    if (sA === 'solved') {
      st.solved = gA;
      return;
    }
    const tB: Budget = { used: 0, limit: 2000 };
    const gB = grid.slice();
    gB[br.cell] = EMPTY;
    const sB = propagate(puz, gB, tB, dfsSeedR, dfsSeedC);
    b.used += tB.used;
    if (sB === 'solved') {
      st.solved = gB;
      return;
    }
    if (sA === 'contradiction' && sB === 'contradiction') return;
    if (sA === 'contradiction') {
      grid[br.cell] = EMPTY;
      curSeedR = dfsSeedR;
      curSeedC = dfsSeedC;
      continue;
    }
    if (sB === 'contradiction') {
      grid[br.cell] = FILLED;
      curSeedR = dfsSeedR;
      curSeedC = dfsSeedC;
      continue;
    }
    let order = br.fillFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
    if (sA === 'stuck' && sB === 'stuck') {
      const uA = countUnknown(gA);
      const uB = countUnknown(gB);
      if (uA !== uB) order = uA < uB ? [FILLED, EMPTY] : [EMPTY, FILLED];
    }
    for (const v of order) {
      const g = grid.slice();
      g[br.cell] = v;
      dfsSeedR.fill(0);
      dfsSeedC.fill(0);
      dfsSeedR[cy] = 1;
      dfsSeedC[cx] = 1;
      dfs(puz, g, b, st, dfsSeedR, dfsSeedC);
      if (st.solved || b.used > b.limit) return;
    }
    return;
  }
}

const dfsSeedR = new Uint8Array(MAXL);
const dfsSeedC = new Uint8Array(MAXL);

// ---------------------------------------------------------------------------
// Round 2 (v3): soft-RRR solver. Count-DP marginals (lineProbs) give a soft
// projection of each line onto its clue set under Boltzmann weights
// p_i = sigmoid((2*v_i - 1)/T); the RRR iteration
//   x <- x + beta * (P_A(2*P_B(x) - x) - P_B(x))
// with annealed T converges to a binary grid satisfying rows and columns.
// When the row/col projections disagree on <= 10 cells, a polish tries all
// assignments of those cells (propagate + verify, v2 dfs finisher).
// ---------------------------------------------------------------------------

// Count-DP line marginals (linear domain, per-row scaling). lineProbs returns
// false when the line has no consistent placement. w[c] = fill weight for
// unknown cells; out[c] = P(cell c filled). Reuses module scratch (no alloc).
const LP_MAXL = 70;
const LP_MAXK = 35;
const LP_W1 = LP_MAXL + 1;
const LP_W2 = LP_MAXL + 2;
const lpF = new Float64Array((LP_MAXK + 1) * LP_W1);
const lpB = new Float64Array((LP_MAXK + 1) * LP_W2);
const lpLogScaleF = new Float64Array(LP_MAXK + 1);
const lpLogScaleB = new Float64Array(LP_MAXK + 1);
const lpEffW = new Float64Array(LP_MAXL);
const lpEffE = new Float64Array(LP_MAXL);
const lpExpScale = new Float64Array(LP_MAXK + 1);
const lpLine = new Int8Array(LP_MAXL);
const lpW = new Float64Array(LP_MAXL);
const lpMarg = new Float64Array(LP_MAXL);

function lineProbs(line: Int8Array, L: number, clue: number[], w: Float64Array, out: Float64Array): boolean {
  const k = clue.length;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { lpEffW[c] = 1; lpEffE[c] = 0; }
    else if (line[c] === EMPTY) { lpEffW[c] = 0; lpEffE[c] = 1; }
    else {
      const p = Math.min(1 - 1e-6, Math.max(1e-6, w[c]));
      lpEffW[c] = p; lpEffE[c] = 1 - p;
    }
  }
  const blockW = (s: number, len: number): number => {
    let v = 1;
    for (let c = s; c < s + len; c++) v *= lpEffW[c];
    return v;
  };
  for (let j = 0; j <= k; j++) lpLogScaleF[j] = 0;
  lpF.fill(0, 0, (k + 1) * LP_W1);
  lpF[0] = 1;
  for (let i = 1; i <= L; i++) lpF[i] = lpF[i - 1] * lpEffE[i - 1];
  {
    let m = 0;
    for (let i = 0; i <= L; i++) if (lpF[i] > m) m = lpF[i];
    if (m > 0) { for (let i = 0; i <= L; i++) lpF[i] /= m; lpLogScaleF[0] = Math.log(m); }
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * LP_W1, prev = (j - 1) * LP_W1;
    for (let i = 1; i <= L; i++) {
      let v = lpF[base + i - 1] * lpEffE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bw = blockW(s, len);
        if (bw > 0) {
          const before = j === 1 ? lpF[s] : (s >= 1 ? lpF[prev + s - 1] * lpEffE[s - 1] : 0);
          v += before * bw;
        }
      }
      lpF[base + i] = v;
    }
    let m = 0;
    for (let i = 0; i <= L; i++) if (lpF[base + i] > m) m = lpF[base + i];
    lpLogScaleF[j] = lpLogScaleF[j - 1];
    if (m > 0) {
      for (let i = 0; i <= L; i++) lpF[base + i] /= m;
      lpLogScaleF[j] += Math.log(m);
    }
  }
  const zScaled = lpF[k * LP_W1 + L];
  if (zScaled <= 0) return false;
  const logZ = Math.log(zScaled) + lpLogScaleF[k];
  for (let j = 0; j <= k; j++) lpLogScaleB[j] = 0;
  lpB.fill(0, 0, (k + 1) * LP_W2);
  for (let i = 0; i <= L; i++) {
    let v = 1;
    for (let c = i; c < L; c++) v *= lpEffE[c];
    lpB[k * LP_W2 + i] = v;
  }
  {
    let m = 0;
    for (let i = 0; i <= L; i++) if (lpB[k * LP_W2 + i] > m) m = lpB[k * LP_W2 + i];
    if (m > 0) { for (let i = 0; i <= L; i++) lpB[k * LP_W2 + i] /= m; lpLogScaleB[k] = Math.log(m); }
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * LP_W2, next = (j + 1) * LP_W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = lpB[base + i + 1] * lpEffE[i];
      const e = i + len;
      if (e <= L) {
        const bw = blockW(i, len);
        if (bw > 0) {
          const after = j === k - 1 ? lpB[k * LP_W2 + e] : (e < L ? lpB[next + e + 1] * lpEffE[e] : 0);
          v += bw * after;
        }
      }
      lpB[base + i] = v;
    }
    let m = 0;
    for (let i = 0; i <= L; i++) if (lpB[base + i] > m) m = lpB[base + i];
    lpLogScaleB[j] = lpLogScaleB[j + 1];
    if (m > 0) {
      for (let i = 0; i <= L; i++) lpB[base + i] /= m;
      lpLogScaleB[j] += Math.log(m);
    }
  }
  for (let j = 0; j <= k; j++) lpExpScale[j] = Math.exp(lpLogScaleF[j] + lpLogScaleB[j] - logZ);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) { out[c] = 1; continue; }
    if (line[c] === EMPTY) { out[c] = 0; continue; }
    let pEmpty = 0;
    for (let j = 0; j <= k; j++) {
      const f = lpF[j * LP_W1 + c];
      const b2 = lpB[j * LP_W2 + c + 1];
      if (f > 0 && b2 > 0) {
        pEmpty += f * b2 * lpExpScale[j];
      }
    }
    pEmpty *= lpEffE[c];
    out[c] = Math.min(1, Math.max(0, 1 - pEmpty));
  }
  return true;
}

// Soft-RRR state (module scratch, reused across puzzles).
const rrrX = new Float64Array(70 * 70);
const rrrPb = new Float64Array(70 * 70);
const rrrPa = new Float64Array(70 * 70);
const rrrRefl = new Float64Array(70 * 70);
const rrrV = new Float64Array(70);
let rrrRng = 987654321;
function rrrRnd(): number {
  rrrRng ^= rrrRng << 13; rrrRng ^= rrrRng >>> 17; rrrRng ^= rrrRng << 5;
  return ((rrrRng >>> 0) / 4294967296);
}
const rrrSig = (z: number): number => 1 / (1 + Math.exp(-z));

function softProject(puz: Puzzle, src: Float64Array, dst: Float64Array, T: number, rows: boolean): void {
  const W = puz.width, H = puz.height;
  if (rows) {
    for (let y = 0; y < H; y++) {
      for (let xx = 0; xx < W; xx++) { lpLine[xx] = 0; lpW[xx] = rrrSig((2 * src[y * W + xx] - 1) / T); }
      lineProbs(lpLine, W, puz.rows[y], lpW, lpMarg);
      for (let xx = 0; xx < W; xx++) dst[y * W + xx] = lpMarg[xx];
    }
  } else {
    for (let xx = 0; xx < W; xx++) {
      for (let y = 0; y < H; y++) { lpLine[y] = 0; lpW[y] = rrrSig((2 * src[y * W + xx] - 1) / T); }
      lineProbs(lpLine, H, puz.cols[xx], lpW, lpMarg);
      for (let y = 0; y < H; y++) dst[y * W + xx] = lpMarg[y];
    }
  }
}

// Polish: given the row/col projection agreement, try all assignments of the
// disagreeing cells (<= 10). Agreeing cells take pa's value. Each candidate is
// propagated; if propagate leaves <= 60 unknowns, the v2 dfs finishes it.
const POLISH_MAX_K = 10;
function rrrPolish(puz: Puzzle, pa: Float64Array, pb: Float64Array, budget: Budget): Int8Array | null {
  const N = puz.width * puz.height;
  const cells: number[] = [];
  for (let i = 0; i < N; i++) if ((pa[i] > 0.5) !== (pb[i] > 0.5)) cells.push(i);
  const k = cells.length;
  if (k > POLISH_MAX_K) return null;
  const combos = 1 << k;
  for (let mask = 0; mask < combos; mask++) {
    const g = new Int8Array(N);
    for (let i = 0; i < N; i++) g[i] = pa[i] > 0.5 ? FILLED : EMPTY;
    for (let t = 0; t < k; t++) g[cells[t]] = ((mask >> t) & 1) === 1 ? FILLED : EMPTY;
    const b: Budget = { used: 0, limit: 5000 };
    const s = propagate(puz, g, b);
    budget.used += b.used;
    if (s === 'solved' && verify(puz, g)) return g;
    if (s === 'stuck' && countUnknown(g) <= 60) {
      const r = solvePuzzle(puz, 30000, g);
      budget.used += r.work;
      if (r.solved) return r.grid;
    }
  }
  return null;
}

// One soft-RRR run. Returns a solved grid or null, plus the best
// (lowest-disagreement) state seen, so callers can repair from it.
// initMode: 'random' | 'marginal' | 'given' (init array used verbatim).
// Deterministic (seeded RNG, iteration caps only, no wall clock).
export interface RrrOut {
  sol: Int8Array | null;
  bestDis: number;
  bestX: Float64Array;
  bestPa: Float64Array;
  bestPb: Float64Array;
  iters: number;
}

// Marginal init: x = average of row/col count-DP marginals under uniform
// weights, plus small seeded jitter. Much closer to the joint marginals
// than uniform-random init. Cost: W+H lineProbs calls.
const margRow = new Float64Array(70 * 70);
const margCol = new Float64Array(70 * 70);
const margW05 = new Float64Array(70).fill(0.5);
const zeroLine = new Int8Array(70);
function marginalInit(puz: Puzzle, seed: number, out: Float64Array): void {
  const W = puz.width, H = puz.height, N = W * H;
  for (let y = 0; y < H; y++) {
    lineProbs(zeroLine, W, puz.rows[y], margW05, lpMarg);
    for (let x = 0; x < W; x++) margRow[y * W + x] = lpMarg[x];
  }
  for (let x = 0; x < W; x++) {
    lineProbs(zeroLine, H, puz.cols[x], margW05, lpMarg);
    for (let y = 0; y < H; y++) margCol[y * W + x] = lpMarg[y];
  }
  rrrRng = (seed ^ 0x51ab3f19) >>> 0;
  for (let i = 0; i < N; i++) {
    const v = (margRow[i] + margCol[i]) * 0.5 + (rrrRnd() - 0.5) * 0.1;
    out[i] = v < 0.02 ? 0.02 : v > 0.98 ? 0.98 : v;
  }
}

export function rrrRun(
  puz: Puzzle,
  beta: number,
  T0: number,
  decay: number,
  maxIter: number,
  seed: number,
  budget: Budget,
  initMode: 'random' | 'marginal' | 'given' = 'random',
  init: Float64Array | null = null,
  noImproveLimit = 200,
  checkEvery = 50,
): RrrOut {
  const W = puz.width, H = puz.height, N = W * H;
  const bestX = new Float64Array(N);
  const bestPa = new Float64Array(N);
  const bestPb = new Float64Array(N);
  if (initMode === 'given' && init) {
    for (let i = 0; i < N; i++) rrrX[i] = init[i];
  } else if (initMode === 'marginal') {
    marginalInit(puz, seed, rrrX);
  } else {
    rrrRng = (seed ^ 0x9e3779b1) >>> 0;
    for (let i = 0; i < N; i++) rrrX[i] = rrrRnd();
  }
  let T = T0;
  let bestDis = N;
  let sinceImprove = 0;
  let iters = 0;
  for (let iter = 0; iter < maxIter; iter++) {
    iters = iter + 1;
    softProject(puz, rrrX, rrrPb, T, false);
    for (let i = 0; i < N; i++) rrrRefl[i] = 2 * rrrPb[i] - rrrX[i];
    softProject(puz, rrrRefl, rrrPa, T, true);
    for (let i = 0; i < N; i++) rrrX[i] += beta * (rrrPa[i] - rrrPb[i]);
    budget.used += (W + H) * 4;
    T *= decay;
    if (iter % checkEvery === 0 || iter === maxIter - 1) {
      let dis = 0;
      for (let i = 0; i < N; i++) if ((rrrPa[i] > 0.5) !== (rrrPb[i] > 0.5)) dis++;
      if (dis < bestDis) {
        bestDis = dis;
        sinceImprove = 0;
        bestX.set(rrrX.subarray(0, N));
        bestPa.set(rrrPa.subarray(0, N));
        bestPb.set(rrrPb.subarray(0, N));
      } else {
        sinceImprove += checkEvery;
      }
      if (dis === 0) {
        const g = new Int8Array(N);
        for (let i = 0; i < N; i++) g[i] = rrrPa[i] > 0.5 ? FILLED : EMPTY;
        if (verify(puz, g)) return { sol: g, bestDis: 0, bestX, bestPa, bestPb, iters };
      }
      if (dis <= POLISH_MAX_K) {
        const sol = rrrPolish(puz, rrrPa, rrrPb, budget);
        if (sol) return { sol, bestDis: dis, bestX, bestPa, bestPb, iters };
      }
      // Early stop: no improvement in noImproveLimit iterations.
      if (sinceImprove >= noImproveLimit && iter > 150) break;
    }
  }
  return { sol: null, bestDis, bestX, bestPa, bestPb, iters };
}

// Extended polish: rrrPolish trusts agreed cells and only covers D<=10.
// This attacks "agreed cells are wrong" directly on a fully-assigned grid:
// try every single-cell flip, and every pair flip among the most suspicious
// agreed cells plus all disagreeing cells. Each trial is just a verify()
// (O(N)), so thousands of trials are cheap. Only used when D<=20.
export function extendedPolish(puz: Puzzle, pa: Float64Array, pb: Float64Array, budget: Budget): Int8Array | null {
  const W = puz.width, H = puz.height, N = W * H;
  const g = new Int8Array(N);
  for (let i = 0; i < N; i++) g[i] = pa[i] > 0.5 ? FILLED : EMPTY;
  if (verify(puz, g)) return g;
  const disagree: number[] = [];
  for (let i = 0; i < N; i++) if ((pa[i] > 0.5) !== (pb[i] > 0.5)) disagree.push(i);
  const D = disagree.length;
  if (D > 20) return null;
  // Single flips of every cell.
  for (let i = 0; i < N; i++) {
    g[i] = g[i] === FILLED ? EMPTY : FILLED;
    if (verify(puz, g)) return g;
    g[i] = g[i] === FILLED ? EMPTY : FILLED;
  }
  budget.used += N;
  // Pairs: disagreeing cells + most suspicious (least confident) agreed cells.
  const taintedR = new Uint8Array(H);
  const taintedC = new Uint8Array(W);
  for (const c of disagree) {
    taintedR[(c / W) | 0] = 1;
    taintedC[c % W] = 1;
  }
  const susp: { i: number; s: number }[] = [];
  for (let i = 0; i < N; i++) {
    if ((pa[i] > 0.5) === (pb[i] > 0.5)) {
      const conf = Math.min(Math.abs(pa[i] - 0.5), Math.abs(pb[i] - 0.5));
      const t = taintedR[(i / W) | 0] || taintedC[i % W] ? 1 : 0;
      susp.push({ i, s: t * 2 + (1 - 2 * conf) });
    }
  }
  susp.sort((a, b) => b.s - a.s || a.i - b.i);
  const pool = disagree.concat(susp.slice(0, 40).map((e) => e.i));
  for (let a = 0; a < pool.length; a++) {
    for (let b = a + 1; b < pool.length; b++) {
      const i = pool[a], j = pool[b];
      g[i] = g[i] === FILLED ? EMPTY : FILLED;
      g[j] = g[j] === FILLED ? EMPTY : FILLED;
      if (verify(puz, g)) return g;
      g[i] = g[i] === FILLED ? EMPTY : FILLED;
      g[j] = g[j] === FILLED ? EMPTY : FILLED;
    }
  }
  budget.used += pool.length * pool.length;
  return null;
}

// Near-miss flip repair (9router Design 2, work-budgeted): from the best
// stalled state, flip the K most suspicious AGREED cells in the continuous
// state (mirror around 0.5), reheat, and re-run soft-RRR. Suspicion =
// tainted row/col (contains a disagreeing cell) + least confident.
// K grows 3 -> 5 -> 8 across restarts; a restart that finds a lower
// disagreement becomes the new base. Returns a solved grid or null.
export function flipRepair(puz: Puzzle, base: RrrOut, budget: Budget, seedBase: number): Int8Array | null {
  const W = puz.width, H = puz.height, N = W * H;
  if (base.bestDis < 1 || base.bestDis > 20) return null;
  let cur = base;
  const T0s = [0.5, 0.8, 0.5];
  const Ks = [3, 5, 8];
  for (let attempt = 0; attempt < 3; attempt++) {
    if (budget.used > budget.limit) break;
    const pa = cur.bestPa, pb = cur.bestPb;
    const taintedR = new Uint8Array(H);
    const taintedC = new Uint8Array(W);
    for (let i = 0; i < N; i++) {
      if ((pa[i] > 0.5) !== (pb[i] > 0.5)) {
        taintedR[(i / W) | 0] = 1;
        taintedC[i % W] = 1;
      }
    }
    const susp: { i: number; s: number }[] = [];
    for (let i = 0; i < N; i++) {
      if ((pa[i] > 0.5) === (pb[i] > 0.5)) {
        const conf = Math.min(Math.abs(pa[i] - 0.5), Math.abs(pb[i] - 0.5));
        const t = taintedR[(i / W) | 0] || taintedC[i % W] ? 1 : 0;
        susp.push({ i, s: t * 2 + (1 - 2 * conf) });
      }
    }
    susp.sort((a, b) => b.s - a.s || a.i - b.i);
    const K = Ks[attempt];
    const init = new Float64Array(N);
    init.set(cur.bestX);
    for (let t = 0; t < K && t < susp.length; t++) {
      const i = susp[t].i;
      let nx = 1 - init[i];
      if (nx < -1) nx = -1;
      if (nx > 2) nx = 2;
      init[i] = nx;
    }
    // Small seeded jitter everywhere so trajectories diverge across attempts.
    rrrRng = (seedBase + attempt * 1013) >>> 0;
    for (let i = 0; i < N; i++) {
      const v = init[i] + (rrrRnd() - 0.5) * 0.06;
      init[i] = v < -1 ? -1 : v > 2 ? 2 : v;
    }
    const run = rrrRun(puz, 0.7, T0s[attempt], 0.999, 250, seedBase + attempt * 7919, budget, 'given', init, 120, 25);
    if (run.sol) return run.sol;
    if (run.bestDis < cur.bestDis) cur = run;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Round 4 (v5 prototype, GPT leg): (V,F)-ranked repair for the 3 v4 failures.
// - V = #violated lines, F = sum of per-line min-flip distances of the hard
//   grid. D (pa/pb disagreement) is NOT used for selection: D=0 false
//   consensuses exist (fresh3/i010: D=0 yet 496 cells wrong, V=91).
// - descendGrid: whole-line best-response descent (ICM). Each visit replaces
//   a line by its min-cost placement under per-cell costs from the
//   perpendicular lines' nearest-placement preferences + a stay cost, and
//   commits only on exact (F,V) improvement (strict) or F-neutral sideways
//   moves with a state-hash tabu. Deterministic, no temperature/sampling:
//   NOT row-placement SA and NOT single-cell min-conflicts (both dead).
// - loopRepair: RRR <-> descent alternation (reheat from the descended hard
//   grid), then window re-solve: unfreeze the bounding box of the violated
//   lines (pads 3/5/8) and run the exact v2 search on it, rest frozen.
//   Measured: fresh2/i008's V=6 grid -> box rows 22-56 x cols 24-63 solves
//   in ~1.6 s (30k work); core/halo intersection masks contradict at root
//   on the D=1 grid (only 29/141 wrong cells inside the core, 44 wrong cells
//   on valid rows AND valid cols) and are NOT used.
// - All work debited into the shared Budget; seeded RNG only; no wall clock.
// ---------------------------------------------------------------------------

// Min-cost line placement DP (min-plus, with backtrace). Same recurrence as
// solveLine; cost0[i]/cost1[i] = cost if cell i empty/filled. Returns the
// min cost; writes the placement (1=filled) into out when given.
// Validated vs brute force on 300 random small lines (exp-descent.mts).
const MC_W = 71;
const MC_K = 36;
const mcF = new Float64Array(MC_K * MC_W);
const mcCh = new Int16Array(MC_K * MC_W);
const mcPre0 = new Float64Array(MC_W);
const mcPre1 = new Float64Array(MC_W);

export function minCostLine(L: number, clue: number[], cost0: Float64Array, cost1: Float64Array, out: Uint8Array | null): number {
  const k = clue.length;
  mcPre0[0] = 0;
  mcPre1[0] = 0;
  for (let i = 0; i < L; i++) {
    mcPre0[i + 1] = mcPre0[i] + cost0[i];
    mcPre1[i + 1] = mcPre1[i] + cost1[i];
  }
  for (let i = 0; i <= L; i++) {
    mcF[i] = mcPre0[i];
    mcCh[i] = -1;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    mcF[j * MC_W] = Infinity;
    mcCh[j * MC_W] = -1;
    for (let i = 1; i <= L; i++) {
      let bestV = mcF[j * MC_W + i - 1] + cost0[i - 1];
      let ch = -1;
      const s = i - len;
      if (s >= 0) {
        const block = mcPre1[i] - mcPre1[s];
        let before: number;
        if (j === 1) before = mcPre0[s];
        else before = s >= 1 ? mcF[(j - 1) * MC_W + s - 1] + cost0[s - 1] : Infinity;
        const cand = before + block;
        if (cand < bestV) {
          bestV = cand;
          ch = s;
        }
      }
      mcF[j * MC_W + i] = bestV;
      mcCh[j * MC_W + i] = ch;
    }
  }
  const dist = mcF[k * MC_W + L];
  if (out) {
    out.fill(0);
    let j = k;
    let i = L;
    while (j > 0) {
      const s = mcCh[j * MC_W + i];
      if (s === -1) {
        i--;
        continue;
      }
      const len = clue[j - 1];
      for (let c = s; c < s + len; c++) out[c] = 1;
      i = s === 0 ? 0 : s - 1;
      j--;
    }
  }
  return dist;
}

export interface GridVF {
  V: number;
  F: number;
  badR: number[];
  badC: number[];
}

// (V,F) of a hard grid (Uint8Array 0/1) + violated line lists. Hamming costs.
const vfC0 = new Float64Array(70);
const vfC1 = new Float64Array(70);
const vfLine = new Uint8Array(70);

export function gridVF(puz: Puzzle, g: Uint8Array, b: Budget): GridVF {
  const W = puz.width;
  const H = puz.height;
  let V = 0;
  let F = 0;
  const badR: number[] = [];
  const badC: number[] = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) vfLine[x] = g[y * W + x];
    for (let i = 0; i < W; i++) {
      vfC0[i] = vfLine[i] === 1 ? 1 : 0;
      vfC1[i] = vfLine[i] === 1 ? 0 : 1;
    }
    const p = new Uint8Array(W);
    const d = minCostLine(W, puz.rows[y], vfC0, vfC1, p);
    b.used += 1;
    F += d;
    if (d > 0) {
      V++;
      badR.push(y);
    }
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) vfLine[y] = g[y * W + x];
    for (let i = 0; i < H; i++) {
      vfC0[i] = vfLine[i] === 1 ? 1 : 0;
      vfC1[i] = vfLine[i] === 1 ? 0 : 1;
    }
    const p = new Uint8Array(H);
    const d = minCostLine(H, puz.cols[x], vfC0, vfC1, p);
    b.used += 1;
    F += d;
    if (d > 0) {
      V++;
      badC.push(x);
    }
  }
  return { V, F, badR, badC };
}

export interface DescendOut {
  g: Uint8Array;
  V: number;
  F: number;
  moves: number;
  dpCalls: number;
}

// Whole-line best-response descent. g0: hard grid (Uint8Array 0/1).
// sideways: allow F-neutral (dF==0, dV<=0) moves up to maxSide, guarded by a
// state-hash tabu. sweeps: row-then-column sweeps. All minCostLine calls are
// debited into b (1 unit each) and capped by dpCap.
export function descendGrid(puz: Puzzle, g0: Uint8Array, b: Budget, sweeps: number, sideways: boolean, maxSide: number, dpCap: number): DescendOut {
  const W = puz.width;
  const H = puz.height;
  const N = W * H;
  const g = new Uint8Array(N);
  g.set(g0);
  let dpCalls = 0;
  const distR = new Int32Array(H);
  const distC = new Int32Array(W);
  const prefR: Uint8Array[] = [];
  const prefC: Uint8Array[] = [];
  const c0 = new Float64Array(70);
  const c1 = new Float64Array(70);
  const lineBuf = new Uint8Array(70);
  const ham = (cur: Uint8Array, len: number): void => {
    for (let i = 0; i < len; i++) {
      c0[i] = cur[i] === 1 ? 1 : 0;
      c1[i] = cur[i] === 1 ? 0 : 1;
    }
  };
  const colInto = (x: number): void => {
    for (let y = 0; y < H; y++) lineBuf[y] = g[y * W + x];
  };
  const rowInto = (y: number): void => {
    for (let x = 0; x < W; x++) lineBuf[x] = g[y * W + x];
  };
  for (let y = 0; y < H; y++) {
    rowInto(y);
    ham(lineBuf, W);
    const p = new Uint8Array(W);
    distR[y] = minCostLine(W, puz.rows[y], c0, c1, p);
    dpCalls++;
    prefR.push(p);
  }
  for (let x = 0; x < W; x++) {
    colInto(x);
    ham(lineBuf, H);
    const p = new Uint8Array(H);
    distC[x] = minCostLine(H, puz.cols[x], c0, c1, p);
    dpCalls++;
    prefC.push(p);
  }
  const V = (): number => {
    let v = 0;
    for (let y = 0; y < H; y++) if (distR[y] > 0) v++;
    for (let x = 0; x < W; x++) if (distC[x] > 0) v++;
    return v;
  };
  const F = (): number => {
    let f = 0;
    for (let y = 0; y < H; y++) f += distR[y];
    for (let x = 0; x < W; x++) f += distC[x];
    return f;
  };
  let moves = 0;
  let sideMoves = 0;
  const seen = new Set<number>();
  const hash = (): number => {
    let h = 2166136261;
    for (let i = 0; i < N; i++) {
      h ^= g[i] + 1;
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  };
  seen.add(hash());
  const propRow = new Uint8Array(70);
  const propCol = new Uint8Array(70);
  const visitRow = (y: number): boolean => {
    if (dpCalls >= dpCap) return false;
    for (let x = 0; x < W; x++) {
      const pref = prefC[x][y];
      const cur = g[y * W + x];
      c1[x] = 2 * (pref !== 1 ? 1 : 0) + (cur !== 1 ? 1 : 0);
      c0[x] = 2 * (pref !== 0 ? 1 : 0) + (cur !== 0 ? 1 : 0);
    }
    minCostLine(W, puz.rows[y], c0, c1, propRow);
    dpCalls++;
    let same = true;
    for (let x = 0; x < W; x++) if (propRow[x] !== g[y * W + x]) {
      same = false;
      break;
    }
    if (same) return false;
    let dF = -distR[y];
    let dV = distR[y] > 0 ? -1 : 0;
    const changed: number[] = [];
    for (let x = 0; x < W; x++) if (propRow[x] !== g[y * W + x]) changed.push(x);
    for (const x of changed) {
      colInto(x);
      for (let yy = 0; yy < H; yy++) if (yy === y) lineBuf[yy] = propRow[x];
      ham(lineBuf, H);
      const p = new Uint8Array(H);
      const nd = minCostLine(H, puz.cols[x], c0, c1, p);
      dpCalls++;
      if (dpCalls > dpCap) return false;
      dF += nd - distC[x];
      dV += (nd > 0 ? 1 : 0) - (distC[x] > 0 ? 1 : 0);
    }
    const strict = dF < 0 || (dF === 0 && dV < 0);
    const side = sideways && dF === 0 && dV <= 0 && sideMoves < maxSide;
    if (!strict && !side) return false;
    const saved = new Uint8Array(changed.length);
    for (let t = 0; t < changed.length; t++) {
      saved[t] = g[y * W + changed[t]];
      g[y * W + changed[t]] = propRow[changed[t]];
    }
    const h = hash();
    if (seen.has(h)) {
      for (let t = 0; t < changed.length; t++) g[y * W + changed[t]] = saved[t];
      return false;
    }
    seen.add(h);
    for (const x of changed) {
      colInto(x);
      ham(lineBuf, H);
      const p = new Uint8Array(H);
      distC[x] = minCostLine(H, puz.cols[x], c0, c1, p);
      dpCalls++;
      prefC[x] = p;
    }
    distR[y] = 0;
    prefR[y].set(propRow.subarray(0, W));
    moves++;
    if (side) sideMoves++;
    return true;
  };
  const visitCol = (x: number): boolean => {
    if (dpCalls >= dpCap) return false;
    for (let y = 0; y < H; y++) {
      const pref = prefR[y][x];
      const cur = g[y * W + x];
      c1[y] = 2 * (pref !== 1 ? 1 : 0) + (cur !== 1 ? 1 : 0);
      c0[y] = 2 * (pref !== 0 ? 1 : 0) + (cur !== 0 ? 1 : 0);
    }
    minCostLine(H, puz.cols[x], c0, c1, propCol);
    dpCalls++;
    let same = true;
    for (let y = 0; y < H; y++) if (propCol[y] !== g[y * W + x]) {
      same = false;
      break;
    }
    if (same) return false;
    let dF = -distC[x];
    let dV = distC[x] > 0 ? -1 : 0;
    const changed: number[] = [];
    for (let y = 0; y < H; y++) if (propCol[y] !== g[y * W + x]) changed.push(y);
    for (const y of changed) {
      rowInto(y);
      for (let xx = 0; xx < W; xx++) if (xx === x) lineBuf[xx] = propCol[y];
      ham(lineBuf, W);
      const p = new Uint8Array(W);
      const nd = minCostLine(W, puz.rows[y], c0, c1, p);
      dpCalls++;
      if (dpCalls > dpCap) return false;
      dF += nd - distR[y];
      dV += (nd > 0 ? 1 : 0) - (distR[y] > 0 ? 1 : 0);
    }
    const strict = dF < 0 || (dF === 0 && dV < 0);
    const side = sideways && dF === 0 && dV <= 0 && sideMoves < maxSide;
    if (!strict && !side) return false;
    const saved = new Uint8Array(changed.length);
    for (let t = 0; t < changed.length; t++) {
      saved[t] = g[changed[t] * W + x];
      g[changed[t] * W + x] = propCol[changed[t]];
    }
    const h = hash();
    if (seen.has(h)) {
      for (let t = 0; t < changed.length; t++) g[changed[t] * W + x] = saved[t];
      return false;
    }
    seen.add(h);
    for (const y of changed) {
      rowInto(y);
      ham(lineBuf, W);
      const p = new Uint8Array(W);
      distR[y] = minCostLine(W, puz.rows[y], c0, c1, p);
      dpCalls++;
      prefR[y] = p;
    }
    distC[x] = 0;
    prefC[x].set(propCol.subarray(0, H));
    moves++;
    if (side) sideMoves++;
    return true;
  };
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let accepted = 0;
    for (let y = 0; y < H; y++) if (visitRow(y)) accepted++;
    for (let x = 0; x < W; x++) if (visitCol(x)) accepted++;
    if (V() === 0) break;
    if (accepted === 0) break;
  }
  b.used += dpCalls;
  return { g, V: V(), F: F(), moves, dpCalls };
}

// Window re-solve: freeze g outside the box, unfreeze inside, exact search.
// Returns a verified solved grid (Int8Array FILLED/EMPTY) or null.
export function windowSearch(puz: Puzzle, g: Uint8Array, r0: number, r1: number, c0: number, c1: number, boxBudget: number, b: Budget): Int8Array | null {
  const W = puz.width;
  const H = puz.height;
  const N = W * H;
  const board = new Int8Array(N);
  for (let i = 0; i < N; i++) {
    const y = (i / W) | 0;
    const x = i % W;
    board[i] = y >= r0 && y <= r1 && x >= c0 && x <= c1 ? UNKNOWN : g[i] === 1 ? FILLED : EMPTY;
  }
  const pb: Budget = { used: 0, limit: 200000 };
  const s = propagate(puz, board, pb);
  b.used += pb.used;
  if (s === 'solved') {
    if (verify(puz, board)) return board.slice();
    return null;
  }
  if (s !== 'stuck') return null;
  const r = solvePuzzle(puz, boxBudget, board);
  b.used += r.work;
  if (r.solved && verify(puz, r.grid)) return r.grid.slice();
  return null;
}

// RRR <-> descent loop + window re-solve, from v4's attempt-best states.
// starts: per-attempt RrrOuts. Returns a verified solved grid or null.
// Deterministic: fixed seeds/jitter (same constants as the measured
// experiments, so fresh2/i008 reproduces its crack).
// RRR <-> descent loop + window re-solve, from v4's attempt-best states.
// starts: per-attempt RrrOuts. Returns a verified solved grid or null.
// Window search runs after the sideways descend and after each loop round
// whose descend strictly improves the best (V,F) grid, so a solve ends the
// loop early instead of burning the remaining reheat rounds (measured:
// fresh2/i008 solves in the window after round 0; rounds 1-2 were pure
// wall). Deterministic: fixed seeds/jitter (same constants as the measured
// experiments, so fresh2/i008 reproduces its crack).
export function loopRepair(puz: Puzzle, starts: RrrOut[], b: Budget, seedBase: number): Int8Array | null {
  const W = puz.width;
  const H = puz.height;
  const N = W * H;
  const L = W + H;
  // Best (V,F) start across attempts (ties: lower D, then first).
  let startG: Uint8Array | null = null;
  let startVF: GridVF | null = null;
  let startD = Infinity;
  for (const run of starts) {
    const g = new Uint8Array(N);
    for (let i = 0; i < N; i++) g[i] = run.bestPa[i] > 0.5 ? 1 : 0;
    const vf = gridVF(puz, g, b);
    if (!startVF || vf.V < startVF.V || (vf.V === startVF.V && vf.F < startVF.F) || (vf.V === startVF.V && vf.F === startVF.F && run.bestDis < startD)) {
      startG = g;
      startVF = vf;
      startD = run.bestDis;
    }
    if (b.used > b.limit) return null;
  }
  if (!startG || !startVF) return null;
  const toVerified = (g: Uint8Array): Int8Array | null => {
    const gg = new Int8Array(N);
    for (let i = 0; i < N; i++) gg[i] = g[i] === 1 ? FILLED : EMPTY;
    return verify(puz, gg) ? gg : null;
  };
  let bestG = startG;
  let bestV = startVF.V;
  let bestF = startVF.F;
  let windowBudget = 400000;
  let windowTriedV = Infinity;
  let windowTriedF = Infinity;
  // Window re-solve from the best (V,F) grid seen. Pads in order; per-box
  // budget caps one hopeless box; shared windowBudget caps the total.
  const tryWindow = (perBox: number): Int8Array | null => {
    if (bestV === windowTriedV && bestF === windowTriedF) return null;
    windowTriedV = bestV;
    windowTriedF = bestF;
    const vf = gridVF(puz, bestG, b);
    if (vf.badR.length === 0 && vf.badC.length === 0) return null;
    const r0 = Math.min(...vf.badR);
    const r1 = Math.max(...vf.badR);
    const c0 = Math.min(...vf.badC);
    const c1 = Math.max(...vf.badC);
    for (const pad of [3, 5, 8]) {
      if (windowBudget <= 0 || b.used > b.limit - 50000) break;
      const br0 = Math.max(0, r0 - pad);
      const br1 = Math.min(H - 1, r1 + pad);
      const bc0 = Math.max(0, c0 - pad);
      const bc1 = Math.min(W - 1, c1 + pad);
      const free = (br1 - br0 + 1) * (bc1 - bc0 + 1);
      if (free > 2600) continue;
      const boxBudget = Math.min(perBox, windowBudget);
      const before = b.used;
      const sol = windowSearch(puz, bestG, br0, br1, bc0, bc1, boxBudget, b);
      windowBudget -= b.used - before;
      if (sol) return sol;
    }
    return null;
  };
  const consider = (g: Uint8Array, V: number, F: number): void => {
    if (V < bestV || (V === bestV && F < bestF)) {
      bestG = g;
      bestV = V;
      bestF = F;
    }
  };
  // Sideways descent first.
  const ds = descendGrid(puz, startG, b, 6, true, 60, 12 * L);
  if (ds.V === 0) {
    const gg = toVerified(ds.g);
    if (gg) return gg;
  }
  consider(ds.g, ds.V, ds.F);
  let sol = tryWindow(100000);
  if (sol) return sol;
  // Loop rounds, gated on a promising (small-V) stall: measured i008
  // pre-loop V=17 -> V=6 and solved; fresh1/fresh3 pre-loop V>=45 stay
  // far from window size and only burn wall.
  let cur = ds.g;
  let rng = (424242 + seedBase) >>> 0;
  const rnd = (): number => {
    rng ^= rng << 13;
    rng ^= rng >>> 17;
    rng ^= rng << 5;
    return ((rng >>> 0) / 4294967296);
  };
  if (ds.V <= 30) {
    for (let round = 0; round < 2; round++) {
      if (b.used > b.limit - 200000) break;
      const init = new Float64Array(N);
      for (let i = 0; i < N; i++) init[i] = (cur[i] === 1 ? 0.98 : 0.02) + (rnd() - 0.5) * 0.1;
      const rr = rrrRun(puz, 0.7, 0.5, 0.999, 300, 5000 + round * 777 + seedBase, b, 'given', init, 120, 25);
      if (rr.sol) return rr.sol;
      const hg = new Uint8Array(N);
      for (let i = 0; i < N; i++) hg[i] = rr.bestPa[i] > 0.5 ? 1 : 0;
      const rd = descendGrid(puz, hg, b, 2, false, 0, 12 * L);
      if (rd.V === 0) {
        const gg = toVerified(rd.g);
        if (gg) return gg;
      }
      consider(rd.g, rd.V, rd.F);
      cur = rd.g;
      sol = tryWindow(100000);
      if (sol) return sol;
    }
  }
  // Final window attempt with the larger per-box budget, if the best grid
  // improved since the last window attempt.
  sol = tryWindow(200000);
  if (sol) return sol;
  return null;
}

// Per-puzzle solve (v3): soft-RRR attempts first, then v2 fallback.
export interface SolveResultV3 extends SolveResult {
  rrrSolved: boolean;
}

export function solvePuzzleV3(puz: Puzzle, budgetLimit: number, seedBase = 0, rescue = false): SolveResult {
  const b: Budget = { used: 0, limit: budgetLimit };
  const m = Math.max(puz.width, puz.height);
  // [beta, T0, decay, maxIter, seed, initMode]; small/medium keep v3's
  // exact attempts. Larges get marginal init + two diversified attempts,
  // and repair (extended polish + flip repair) after any near-miss stall.
  type Att = [number, number, number, number, number, 'random' | 'marginal'];
  const attempts: Att[] = rescue
    ? m > 50
      ? [[0.7, 0.8, 0.9995, 800, seedBase + 44, 'marginal']]
      : [[0.7, 0.8, 0.9995, 800, seedBase + 44, 'random']]
    : m <= 30
      ? [[0.7, 0.5, 0.999, 500, seedBase + 11, 'random']]
      : m <= 50
        ? [
            [0.7, 0.5, 0.999, 500, seedBase + 11, 'random'],
            [0.7, 0.8, 0.9995, 500, seedBase + 22, 'random'],
          ]
        : [
            [0.7, 0.5, 0.999, 600, seedBase + 11, 'marginal'],
            [0.7, 0.8, 0.9995, 800, seedBase + 22, 'marginal'],
            [0.9, 0.35, 0.9985, 500, seedBase + 33, 'random'],
            [0.5, 0.8, 0.999, 500, seedBase + 44, 'marginal'],
          ];
  let best: RrrOut | null = null;
  let bestNearMiss = Infinity; // best D in [1,20] that repair has run on
  let nearMissSeen = false;
  const attemptRuns: RrrOut[] = [];
  for (let ai = 0; ai < attempts.length; ai++) {
    const [beta, T0, decay, maxIter, seed, initMode] = attempts[ai];
    // Wall trim (measured on i010: cold-random attempt 3 reached D=297 and
    // attempt 4 reached D=16 after a failed repair — both futile): once a
    // near-miss exists, skip the remaining diversified attempts.
    if (m > 50 && !rescue && ai >= 2 && nearMissSeen) break;
    const run = rrrRun(puz, beta, T0, decay, maxIter, seed, b, initMode);
    attemptRuns.push(run);
    if (run.sol) return { grid: run.sol, solved: true, work: b.used, unknowns: 0 };
    if (!best || run.bestDis < best.bestDis) best = run;
    if (m > 50 && run.bestDis >= 1 && run.bestDis <= 20) {
      nearMissSeen = true;
      // Repair only on a strictly better near-miss (a worse stall re-running
      // the same repair is futile — measured on i010: D=11 repair failed,
      // D=16 repair failed again). Extended polish is cheap: always try it.
      const ep = extendedPolish(puz, run.bestPa, run.bestPb, b);
      if (ep) return { grid: ep, solved: true, work: b.used, unknowns: 0 };
      if (run.bestDis < bestNearMiss && !rescue) {
        bestNearMiss = run.bestDis;
        const rep = flipRepair(puz, run, b, seed + 1000);
        if (rep) return { grid: rep, solved: true, work: b.used, unknowns: 0 };
      }
    }
    if (b.used > budgetLimit) break;
  }
  // Round 4 (v5 prototype): (V,F)-ranked descent + RRR loop + window re-solve,
  // on unsolved larges in pass 1 only (after v4's flip repair has failed).
  if (m > 50 && !rescue && attemptRuns.length > 0) {
    const rep = loopRepair(puz, attemptRuns, b, seedBase);
    if (rep) return { grid: rep, solved: true, work: b.used, unknowns: 0 };
  }
  // Rescue mode: no flip repair (pass 1 already repaired the best stall and
  // failed — re-running it on a fresh seed is futile wall burn).
  // Fallback: v2 pipeline from scratch, capped at the v2 class budget.
  // (The class budget for larges is small on purpose: v2 cannot solve larges,
  // so the fallback there is only propagate, to emit a valid-format grid.)
  const r = solvePuzzle(puz, classBudget(puz));
  return { grid: r.grid, solved: r.solved, work: b.used + r.work, unknowns: r.unknowns };
}

// ---------------------------------------------------------------------------
// Per-puzzle solve: propagate -> probe -> DFS, all under one work budget.
// ---------------------------------------------------------------------------

export interface SolveResult {
  grid: Int8Array;
  solved: boolean;
  work: number;
  unknowns: number;
}

export function solvePuzzle(puz: Puzzle, budgetLimit: number, startGrid?: Int8Array): SolveResult {
  const b: Budget = { used: 0, limit: budgetLimit };
  const grid = startGrid ? startGrid.slice() : new Int8Array(puz.width * puz.height);
  const st: SearchState = { best: grid.slice(), bestUnk: countUnknown(grid), solved: null };
  let s = propagate(puz, grid, b);
  if (s === 'solved') return { grid: grid.slice(), solved: true, work: b.used, unknowns: 0 };
  if (s === 'stuck') {
    // Medium puzzles (40-50) get depth-2 probing: it cracks hard mediums
    // that depth-1 probing leaves stalled. Small and large puzzles use
    // depth-1 probing only (depth-2 is too costly there and rarely helps).
    const m = Math.max(puz.width, puz.height);
    const ps = m > 30 && m <= 50 ? probe2(puz, grid, b) : probe(puz, grid, b, 20);
    if (ps === 'solved') return { grid: grid.slice(), solved: true, work: b.used, unknowns: 0 };
    // Record the post-probe grid as the best so far even when probing was
    // cut off by the budget (otherwise the probe's progress is discarded).
    const unk = countUnknown(grid);
    if (unk < st.bestUnk) {
      st.bestUnk = unk;
      st.best.set(grid);
    }
    if (ps === 'stuck') {
      dfs(puz, grid, b, st, null, null);
    }
  }
  if (st.solved) return { grid: st.solved, solved: true, work: b.used, unknowns: 0 };
  return { grid: st.best, solved: false, work: b.used, unknowns: st.bestUnk };
}

// ---------------------------------------------------------------------------
// Main: budget the set. Pass 1 gives each puzzle its size-class budget;
// pass 2 (rescue) hands leftover global budget to unsolved puzzles,
// most-progress first. Always writes valid-format grids.
// ---------------------------------------------------------------------------

export const GLOBAL_LIMIT = 7000000;

export function classBudget(puz: Puzzle): number {
  const m = Math.max(puz.width, puz.height);
  if (m <= 30) return 40000;
  if (m <= 50) return 300000;
  return 5000;
}

function gridText(puz: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < puz.height; y++) {
    let line = '';
    for (let x = 0; x < puz.width; x++) {
      const v = grid[y * puz.width + x];
      line += v === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  return rows.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles = new Map<string, Puzzle>();
  for (const id of ids) {
    puzzles.set(id, parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));
  }
  const results = new Map<string, SolveResult>();
  let globalUsed = 0;
  for (const id of ids) {
    const puz = puzzles.get(id)!;
    const m = Math.max(puz.width, puz.height);
    const limit = m <= 30 ? 200000 : m <= 50 ? 600000 : 1800000;
    const r = solvePuzzleV3(puz, limit, 0, false);
    results.set(id, r);
    globalUsed += r.work;
  }
  const unsolved = ids
    .filter((id) => !results.get(id)!.solved)
    .sort((a, c2) => results.get(a)!.unknowns - results.get(c2)!.unknowns);
  for (const id of unsolved) {
    const room = GLOBAL_LIMIT - globalUsed;
    if (room <= 10000) break;
    const puz = puzzles.get(id)!;
    const prev = results.get(id)!;
    const m = Math.max(puz.width, puz.height);
    const limit = Math.min(m <= 30 ? 200000 : m <= 50 ? 600000 : 1800000, room - 5000);
    const r = solvePuzzleV3(puz, Math.max(limit, 5000), 100, true);
    if (r.solved || r.unknowns < prev.unknowns) results.set(id, r);
    globalUsed += r.work;
  }
  for (const id of ids) {
    const puz = puzzles.get(id)!;
    const r = results.get(id)!;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puz, r.grid));
  }
}

const isMain = !!process.argv[1] && /main\.(ts|js|mjs)$/.test(process.argv[1]);
if (isMain && process.argv.includes('--selfcheck')) {
  // Runtime gate: validate lineProbs (the soft-RRR core) against brute force
  // on random small lines. Exits non-zero on any mismatch.
  let rngS = 424242;
  const srnd = (): number => {
    rngS ^= rngS << 13; rngS ^= rngS >>> 17; rngS ^= rngS << 5;
    return ((rngS >>> 0) / 4294967296);
  };
  const testLine = new Int8Array(70);
  const testW = new Float64Array(70);
  const testOut = new Float64Array(70);
  let fails = 0;
  for (let t = 0; t < 200; t++) {
    const L = 4 + ((srnd() * 12) | 0);
    const k = (srnd() * 4) | 0;
    const clue: number[] = [];
    let rem = L;
    for (let j = 0; j < k; j++) {
      const len = 1 + ((srnd() * Math.max(1, Math.min(4, rem - (k - j - 1) * 2))) | 0);
      clue.push(len);
      rem -= len + 1;
      if (rem < 0) { clue.pop(); break; }
    }
    for (let c = 0; c < L; c++) { testLine[c] = 0; testW[c] = 0.05 + srnd() * 0.9; }
    // Brute force: choose block starts.
    let Z = 0;
    const marg = new Float64Array(L);
    const starts: number[] = new Array(clue.length).fill(0);
    const recB = (j: number, minStart: number): void => {
      if (j === clue.length) {
        const pat = new Uint8Array(L);
        for (let b2 = 0; b2 < clue.length; b2++) for (let c = starts[b2]; c < starts[b2] + clue[b2]; c++) pat[c] = 1;
        let wgt = 1;
        for (let q = 0; q < L; q++) wgt *= pat[q] === 1 ? testW[q] : 1 - testW[q];
        Z += wgt;
        for (let q = 0; q < L; q++) if (pat[q] === 1) marg[q] += wgt;
        return;
      }
      const len = clue[j];
      let remSpace = 0;
      for (let b2 = j + 1; b2 < clue.length; b2++) remSpace += clue[b2] + 1;
      for (let s = minStart; s + len + remSpace <= L; s++) {
        starts[j] = s;
        recB(j + 1, s + len + 1);
      }
    };
    recB(0, 0);
    const ok = lineProbs(testLine, L, clue, testW, testOut);
    if (Z === 0) {
      if (ok) { fails++; }
      continue;
    }
    if (!ok) { fails++; continue; }
    for (let c = 0; c < L; c++) {
      if (Math.abs(testOut[c] - marg[c] / Z) > 1e-6) { fails++; break; }
    }
    if (fails > 0) break;
  }
  if (fails > 0) {
    console.error(`selfcheck FAILED: ${fails} lineProbs mismatches`);
    process.exit(1);
  }
  console.log('selfcheck OK: lineProbs matches brute force on 200 random lines');
  process.exit(0);
}
if (isMain) main();
