// Nonogram solver v4 — DP line solving + belief-propagation decimation +
// BP-ordered DFS tail with binary-search backtracking over decimation checkpoints.
//
// Why this design (diagnosis): the big practice puzzles are LOOSE random
// nonograms (median row-pattern count 6e5..1e9, slack 11-17, ~16 blocks/line),
// so pattern enumeration (v1) and row-pattern DFS (v2/v3) both stall at
// 500.000 (5/10). Exact line consistency is instead computed by a
// forward/backward DP over a small block automaton: O(n * states) per line
// regardless of pattern count. Belief propagation over the row/column factor
// graph then gives sharp per-cell beliefs; decimation fixes the confident
// cells; a complete DFS (branching in BP-belief order) finishes the tail;
// if a BP fix was wrong, binary search over decimation checkpoints finds a
// satisfiable state again. All budgets are by WORK (line solves / BP message
// computations), never by the clock, so two runs are byte-identical.
//
// Plain JavaScript (no TypeScript syntax), Node builtins only, no network,
// no randomness, no clock. Deterministic.
const fs = require('node:fs');
const path = require('node:path');

// ---- tuned parameters (validated on the practice set) ----
const QUICK_DFS_BUDGET = 25000;   // line solves for the exact-DFS first try
const QUICK_DFS_MAX_SIDE = 50;    // ...only for puzzles with max(W,H) <= this
const BP_ITERS = 2;               // BP iterations per decimation round
const BP_DAMP = 0.5;              // message damping
const BP_CONF_FIX = 0.9999;       // batch-fix cells with belief >= this
const BP_MAX_PER_ROUND = 50;      // ...at most this many per round
const BP_CONF_STOP = 0.90;        // stop decimation when top belief < this
const BP_MAX_ROUNDS = 400;
const PROBE_BUDGET = 300000;      // line solves per DFS-tail probe
const GLOBAL_SOLVE_CAP = 500000;  // line solves across the whole set
const GLOBAL_MSG_CAP = 120000;    // BP line-message computations across the set

// ---- global work counters (bound the total wall time) ----
const G = { solves: 0, msgs: 0 };

// ---------- parsing ----------
function parsePuzzle(dir) {
  const text = fs.readFileSync(path.join(dir, 'puzzle.txt'), 'utf8');
  const lines = text.split('\n');
  const parts = lines[0].trim().split(/\s+/);
  const W = Number(parts[0]), H = Number(parts[1]);
  const rows = [], cols = [];
  for (let r = 0; r < H; r++) {
    const s = (lines[1 + r] || '').trim();
    rows.push(s ? s.split(/\s+/).map(Number) : []);
  }
  for (let c = 0; c < W; c++) {
    const s = (lines[1 + H + c] || '').trim();
    cols.push(s ? s.split(/\s+/).map(Number) : []);
  }
  return { W, H, rows, cols };
}

// ---------- line automaton ----------
// States: gap g(j) = j for j = 0..k (before block j; g(k) = after last block),
// run(j, r) = inside block j with run length r (1..clue[j]).
// Transitions are deterministic: on 0 a gap stays, a finished run closes to
// the next gap; on 1 a gap opens the next block, a run extends.
function makeLine(clue, n, cells) {
  const k = clue.length;
  const pref = [0];
  for (let j = 0; j < k; j++) pref.push(pref[j] + clue[j]);
  const S = (k + 1) + pref[k];
  const g = (j) => j;
  const run = (j, r) => (k + 1) + pref[j] + (r - 1);
  const n0 = new Int16Array(S).fill(-1);
  const n1 = new Int16Array(S).fill(-1);
  for (let j = 0; j <= k; j++) { n0[g(j)] = g(j); if (j < k) n1[g(j)] = run(j, 1); }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]; r++) {
      if (r < clue[j]) n1[run(j, r)] = run(j, r + 1);
      else n0[run(j, r)] = g(j + 1);
    }
  }
  const endStates = [k];
  if (k > 0) endStates.push(run(k - 1, clue[k - 1]));
  // transition lists (for the counting DP): l0[s] / l1[s] = [next] or []
  const l0 = [], l1 = [];
  for (let s = 0; s < S; s++) {
    l0.push(n0[s] >= 0 ? [n0[s]] : []);
    l1.push(n1[s] >= 0 ? [n1[s]] : []);
  }
  return { clue, n, cells, k, S, n0, n1, l0, l1, endStates };
}

function buildPuzzle(p) {
  const W = p.W, H = p.H;
  const lines = [];
  const rowLineOf = new Int32Array(H), colLineOf = new Int32Array(W);
  for (let r = 0; r < H; r++) {
    const cells = new Int32Array(W);
    for (let c = 0; c < W; c++) cells[c] = r * W + c;
    rowLineOf[r] = lines.length;
    lines.push(makeLine(p.rows[r], W, cells));
  }
  for (let c = 0; c < W; c++) {
    const cells = new Int32Array(H);
    for (let r = 0; r < H; r++) cells[r] = r * W + c;
    colLineOf[c] = lines.length;
    lines.push(makeLine(p.cols[c], H, cells));
  }
  let maxN = 0, maxS = 0;
  for (const L of lines) { if (L.n > maxN) maxN = L.n; if (L.S > maxS) maxS = L.S; }
  return {
    W, H, rows: p.rows, cols: p.cols, lines, rowLineOf, colLineOf,
    fwdBuf: new Uint8Array((maxN + 1) * maxS),
    bwdBuf: new Uint8Array((maxN + 1) * maxS),
    aBuf: new Int8Array(maxN),
  };
}

// ---------- exact line solving (forward/backward DP) ----------
// Returns { contra: true } or { fixes: [[cellIndex, value], ...] }.
// A cell is fixed iff exactly one of {0,1} can appear there in some completion
// of this line consistent with the current grid.
function solveLine(L, grid, stats, P) {
  stats.lineSolves++;
  G.solves++;
  const n = L.n, S = L.S, n0 = L.n0, n1 = L.n1;
  const fwd = P.fwdBuf, bwd = P.bwdBuf;
  fwd.fill(0, 0, (n + 1) * S);
  bwd.fill(0, 0, (n + 1) * S);
  const a = P.aBuf;
  for (let i = 0; i < n; i++) a[i] = grid[L.cells[i]];
  fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S, nb = base + S, ai = a[i];
    let any = 0;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (ai !== 1) { const t = n0[s]; if (t >= 0) { fwd[nb + t] = 1; any = 1; } }
      if (ai !== 0) { const t = n1[s]; if (t >= 0) { fwd[nb + t] = 1; any = 1; } }
    }
    if (!any) return { contra: true };
  }
  let ok = false;
  for (const e of L.endStates) if (fwd[n * S + e]) { ok = true; break; }
  if (!ok) return { contra: true };
  for (const e of L.endStates) bwd[n * S + e] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S, nb = base + S, ai = a[i];
    let any = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (ai !== 1) { const t = n0[s]; if (t >= 0 && bwd[nb + t]) v = 1; }
      if (!v && ai !== 0) { const t = n1[s]; if (t >= 0 && bwd[nb + t]) v = 1; }
      bwd[base + s] = v;
      if (v) any = 1;
    }
    if (!any) return { contra: true };
  }
  const fixes = [];
  for (let i = 0; i < n; i++) {
    if (a[i] !== -1) continue;
    const base = i * S, nb = base + S;
    let can0 = false, can1 = false;
    for (let s = 0; s < S; s++) {
      if (!fwd[base + s]) continue;
      if (!can0) { const t = n0[s]; if (t >= 0 && bwd[nb + t]) can0 = true; }
      if (!can1) { const t = n1[s]; if (t >= 0 && bwd[nb + t]) can1 = true; }
      if (can0 && can1) break;
    }
    if (!can0 && !can1) return { contra: true };
    if (can0 !== can1) fixes.push([L.cells[i], can1 ? 1 : 0]);
  }
  return { fixes };
}

// ---------- worklist propagation ----------
// seedLines: lines to (re)solve first; null = all lines. Returns false on
// contradiction, else the number of cells fixed in this call.
function propagate(P, grid, stats, seedLines) {
  const lines = P.lines, W = P.W, H = P.H;
  const nL = lines.length;
  const inQ = new Uint8Array(nL);
  const stack = [];
  if (seedLines) {
    for (const i of seedLines) { if (!inQ[i]) { stack.push(i); inQ[i] = 1; } }
  } else {
    for (let i = 0; i < nL; i++) { stack.push(i); inQ[i] = 1; }
  }
  let fixed = 0;
  while (stack.length) {
    const li = stack.pop();
    inQ[li] = 0;
    const res = solveLine(lines[li], grid, stats, P);
    if (res.contra) return false;
    for (let f = 0; f < res.fixes.length; f++) {
      const idx = res.fixes[f][0], val = res.fixes[f][1];
      if (grid[idx] !== -1) { if (grid[idx] !== val) return false; continue; }
      grid[idx] = val;
      fixed++;
      const r = Math.floor(idx / W), c = idx % W;
      const cross = li < H ? P.colLineOf[c] : P.rowLineOf[r];
      if (!inQ[cross]) { stack.push(cross); inQ[cross] = 1; }
    }
  }
  return fixed;
}

// ---------- counting DP (value ordering for the exact DFS) ----------
function countCell(L, grid, pos) {
  const n = L.n, S = L.S, a = new Int8Array(n);
  for (let i = 0; i < n; i++) a[i] = grid[L.cells[i]];
  const fwd = [], bwd = [];
  fwd[0] = new Float64Array(S); fwd[0][0] = 1;
  for (let i = 0; i < n; i++) {
    const cur = new Float64Array(S), f = fwd[i];
    for (let s = 0; s < S; s++) {
      const v = f[s]; if (!v) continue;
      if (a[i] !== 1) { const l = L.l0[s]; for (let q = 0; q < l.length; q++) cur[l[q]] += v; }
      if (a[i] !== 0) { const l = L.l1[s]; for (let q = 0; q < l.length; q++) cur[l[q]] += v; }
    }
    fwd[i + 1] = cur;
  }
  bwd[n] = new Float64Array(S);
  for (const s of L.endStates) bwd[n][s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cur = new Float64Array(S), bn = bwd[i + 1];
    for (let s = 0; s < S; s++) {
      let tot = 0;
      if (a[i] !== 1) { const l = L.l0[s]; for (let q = 0; q < l.length; q++) tot += bn[l[q]]; }
      if (a[i] !== 0) { const l = L.l1[s]; for (let q = 0; q < l.length; q++) tot += bn[l[q]]; }
      cur[s] = tot;
    }
    bwd[i] = cur;
  }
  let c0 = 0, c1 = 0;
  const f = fwd[pos], bn = bwd[pos + 1];
  for (let s = 0; s < S; s++) {
    const v = f[s]; if (!v) continue;
    if (a[pos] !== 1) { const l = L.l0[s]; let t = 0; for (let q = 0; q < l.length; q++) t += bn[l[q]]; c0 += v * t; }
    if (a[pos] !== 0) { const l = L.l1[s]; let t = 0; for (let q = 0; q < l.length; q++) t += bn[l[q]]; c1 += v * t; }
  }
  return [c0, c1];
}

// ---------- exact DFS (first try for smaller puzzles) ----------
function pickBranch(P, grid) {
  let bestLi = -1, bestUnk = 1000000000, bestPos = -1;
  for (let li = 0; li < P.lines.length; li++) {
    const L = P.lines[li];
    let unk = 0, first = -1;
    for (let i = 0; i < L.n; i++) {
      if (grid[L.cells[i]] === -1) { unk++; if (first === -1) first = i; }
    }
    if (unk > 0 && unk < bestUnk) { bestUnk = unk; bestLi = li; bestPos = first; if (unk === 1) break; }
  }
  if (bestLi < 0) return null;
  return { li: bestLi, pos: bestPos, cell: P.lines[bestLi].cells[bestPos] };
}

function search(P, grid, budget, stats, dirty) {
  stats.nodes++;
  if (stats.lineSolves > budget) { stats.aborted = true; return null; }
  if (propagate(P, grid, stats, dirty) === false) return null;
  if (stats.lineSolves > budget) { stats.aborted = true; return null; }
  let done = true;
  for (let i = 0; i < grid.length; i++) { if (grid[i] === -1) { done = false; break; } }
  if (done) return grid;
  const br = pickBranch(P, grid);
  if (!br) return null;
  const L = P.lines[br.li];
  const cc = countCell(L, grid, br.pos);
  const order = cc[1] >= cc[0] ? [1, 0] : [0, 1];
  for (let o = 0; o < 2; o++) {
    const v = order[o];
    const g2 = grid.slice();
    g2[br.cell] = v;
    const r = Math.floor(br.cell / P.W), c = br.cell % P.W;
    const res = search(P, g2, budget, stats, [P.rowLineOf[r], P.colLineOf[c]]);
    if (res) return res;
    if (stats.aborted) return null;
  }
  return null;
}

// ---------- belief propagation (flat buffers) ----------
// Weighted line messages: w0/w1 are per-position weights from the OTHER
// factor. Writes normalized [p0, p1] pairs into outFlat at outOff.
// Returns false if the weighted factor has no completion.
function lineMsgFlat(L, w0, w1, fwd, bwd, outFlat, outOff) {
  G.msgs++;
  const n = L.n, S = L.S, n0 = L.n0, n1 = L.n1;
  fwd.fill(0, 0, (n + 1) * S);
  bwd.fill(0, 0, (n + 1) * S);
  fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * S, nb = base + S, a0 = w0[i], a1 = w1[i];
    for (let s = 0; s < S; s++) {
      const v = fwd[base + s]; if (!v) continue;
      if (a0) { const t = n0[s]; if (t >= 0) fwd[nb + t] += v * a0; }
      if (a1) { const t = n1[s]; if (t >= 0) fwd[nb + t] += v * a1; }
    }
  }
  let tot = 0;
  for (const e of L.endStates) tot += fwd[n * S + e];
  if (tot <= 0) return false;
  for (const e of L.endStates) bwd[n * S + e] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * S, nb = base + S, a0 = w0[i], a1 = w1[i];
    for (let s = 0; s < S; s++) {
      let t = 0;
      if (a0) { const x = n0[s]; if (x >= 0) t += bwd[nb + x] * a0; }
      if (a1) { const x = n1[s]; if (x >= 0) t += bwd[nb + x] * a1; }
      bwd[base + s] = t;
    }
  }
  for (let i = 0; i < n; i++) {
    const base = i * S, nb = base + S;
    let c0 = 0, c1 = 0;
    for (let s = 0; s < S; s++) {
      const v = fwd[base + s]; if (!v) continue;
      const t0 = n0[s], t1 = n1[s];
      if (t0 >= 0) c0 += v * bwd[nb + t0];
      if (t1 >= 0) c1 += v * bwd[nb + t1];
    }
    const sum = c0 + c1;
    if (sum <= 0) return false;
    outFlat[outOff + 2 * i] = c0 / sum;
    outFlat[outOff + 2 * i + 1] = c1 / sum;
  }
  return true;
}

// ---------- BP-ordered DFS (tail solver) ----------
// Branches on the first unassigned cell in `order` (most confident first),
// likely value first. Complete: backtracking corrects wrong BP beliefs.
function searchOrder(P, grid, budget, stats, order, belief, dirty) {
  stats.nodes++;
  if (stats.lineSolves > budget) { stats.aborted = true; return null; }
  if (propagate(P, grid, stats, dirty) === false) return null;
  if (stats.lineSolves > budget) { stats.aborted = true; return null; }
  let cell = -1;
  for (let q = 0; q < order.length; q++) {
    const idx = order[q];
    if (grid[idx] === -1) { cell = idx; break; }
  }
  if (cell === -1) {
    for (let i = 0; i < grid.length; i++) { if (grid[i] === -1) { cell = i; break; } }
  }
  if (cell === -1) return grid;
  const likely = belief[cell] >= 0.5 ? 1 : 0;
  const vals = [likely, 1 - likely];
  for (let o = 0; o < 2; o++) {
    const g2 = grid.slice();
    g2[cell] = vals[o];
    const r = Math.floor(cell / P.W), c = cell % P.W;
    const res = searchOrder(P, g2, budget, stats, order, belief, [P.rowLineOf[r], P.colLineOf[c]]);
    if (res) return res;
    if (stats.aborted) return null;
  }
  return null;
}

// ---------- validation + fallback ----------
function gridIsValid(P, grid) {
  const W = P.W, H = P.H;
  const cluesOf = (arr) => {
    const out = [];
    let run = 0;
    for (let q = 0; q < arr.length; q++) {
      const v = arr[q];
      if (v === 1) run++;
      else if (run) { out.push(run); run = 0; }
    }
    if (run) out.push(run);
    return out;
  };
  const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  for (let r = 0; r < H; r++) {
    const row = [];
    for (let c = 0; c < W; c++) row.push(grid[r * W + c]);
    if (!eq(cluesOf(row), P.rows[r])) return false;
  }
  for (let c = 0; c < W; c++) {
    const col = [];
    for (let r = 0; r < H; r++) col.push(grid[r * W + c]);
    if (!eq(cluesOf(col), P.cols[c])) return false;
  }
  return true;
}

function isComplete(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return false;
  return true;
}

// Best-effort grid: every row filled leftmost-valid (columns ignored).
// Always well-formed; used only when all solving fails.
function fallbackGrid(P) {
  const W = P.W, H = P.H;
  const grid = new Int8Array(W * H).fill(0);
  for (let r = 0; r < H; r++) {
    let pos = 0;
    const clue = P.rows[r];
    for (let j = 0; j < clue.length; j++) {
      for (let q = 0; q < clue[j]; q++) grid[r * W + pos + q] = 1;
      pos += clue[j] + 1;
    }
  }
  return grid;
}

// ---------- per-puzzle pipeline ----------
function solvePuzzle(P) {
  const W = P.W, H = P.H;
  const stats = { lineSolves: 0, nodes: 0, aborted: false };
  const grid = new Int8Array(W * H).fill(-1);

  // 1. Exact propagation at the root.
  if (propagate(P, grid, stats, null) === false) return fallbackGrid(P);
  if (isComplete(grid)) return grid;

  // 2. Exact DFS first try (small puzzles).
  if (Math.max(W, H) <= QUICK_DFS_MAX_SIDE) {
    const remaining = GLOBAL_SOLVE_CAP - G.solves;
    if (remaining > 1000) {
      const st = { lineSolves: 0, nodes: 0, aborted: false };
      const sol = search(P, grid.slice(), Math.min(QUICK_DFS_BUDGET, remaining), st, null);
      if (sol) return sol;
    }
  }

  // 3. Belief-propagation decimation with checkpoints.
  const checkpoints = [];
  let stoppedWhy = '';
  let maxN = 0, maxS = 0;
  for (const L of P.lines) { if (L.n > maxN) maxN = L.n; if (L.S > maxS) maxS = L.S; }
  const fwd = new Float64Array((maxN + 1) * maxS);
  const bwd = new Float64Array((maxN + 1) * maxS);
  const w0 = new Float64Array(maxN), w1 = new Float64Array(maxN);
  const msgR = new Float64Array(H * W * 2).fill(0.5);
  const msgC = new Float64Array(W * H * 2).fill(0.5);
  const newR = new Float64Array(H * W * 2);
  const newC = new Float64Array(W * H * 2);

  for (let round = 0; round < BP_MAX_ROUNDS; round++) {
    if (G.msgs >= GLOBAL_MSG_CAP || G.solves >= GLOBAL_SOLVE_CAP) { stoppedWhy = 'global-cap'; break; }
    if (propagate(P, grid, stats, null) === false) { stoppedWhy = 'contra'; break; }
    if (isComplete(grid)) return grid;
    // BP iterations (Jacobi, damped, convergence early-exit).
    let bpOk = true;
    for (let it = 0; it < BP_ITERS; it++) {
      for (let r = 0; r < H; r++) {
        const L = P.lines[P.rowLineOf[r]];
        for (let c = 0; c < W; c++) {
          const gv = grid[r * W + c];
          w0[c] = gv === -1 ? msgC[(c * H + r) * 2] : (gv === 0 ? 1 : 0);
          w1[c] = gv === -1 ? msgC[(c * H + r) * 2 + 1] : (gv === 0 ? 0 : 1);
        }
        if (!lineMsgFlat(L, w0, w1, fwd, bwd, newR, r * W * 2)) { bpOk = false; break; }
      }
      if (!bpOk) break;
      for (let c = 0; c < W; c++) {
        const L = P.lines[P.colLineOf[c]];
        for (let r = 0; r < H; r++) {
          const gv = grid[r * W + c];
          w0[r] = gv === -1 ? msgR[(r * W + c) * 2] : (gv === 0 ? 1 : 0);
          w1[r] = gv === -1 ? msgR[(r * W + c) * 2 + 1] : (gv === 0 ? 0 : 1);
        }
        if (!lineMsgFlat(L, w0, w1, fwd, bwd, newC, c * H * 2)) { bpOk = false; break; }
      }
      if (!bpOk) break;
      let maxCh = 0;
      for (let i = 0; i < msgR.length; i++) {
        const nv = BP_DAMP * msgR[i] + (1 - BP_DAMP) * newR[i];
        const d = Math.abs(nv - msgR[i]);
        if (d > maxCh) maxCh = d;
        msgR[i] = nv;
      }
      for (let i = 0; i < msgC.length; i++) {
        const nv = BP_DAMP * msgC[i] + (1 - BP_DAMP) * newC[i];
        const d = Math.abs(nv - msgC[i]);
        if (d > maxCh) maxCh = d;
        msgC[i] = nv;
      }
      if (maxCh < 1e-6) break;
    }
    if (!bpOk) { stoppedWhy = 'bp-contra'; break; }
    // Beliefs + candidate list (most confident first, lowest index on ties).
    const cands = [];
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const idx = r * W + c;
        if (grid[idx] !== -1) continue;
        const b1 = msgR[idx * 2 + 1] * msgC[(c * H + r) * 2 + 1];
        const b0 = msgR[idx * 2] * msgC[(c * H + r) * 2];
        const s = b0 + b1;
        const p1 = s > 0 ? b1 / s : 0.5;
        cands.push([Math.max(p1, 1 - p1), idx, p1 >= 0.5 ? 1 : 0, p1]);
      }
    }
    cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const top = cands[0][0];
    if (top < BP_CONF_STOP) { stoppedWhy = 'low-conf'; break; }
    const fixList = [];
    for (let q = 0; q < cands.length && fixList.length < BP_MAX_PER_ROUND; q++) {
      if (cands[q][0] >= BP_CONF_FIX) fixList.push(cands[q]);
    }
    if (!fixList.length) fixList.push(cands[0]);
    const belief = new Float64Array(W * H).fill(0.5);
    const order = [];
    for (let q = 0; q < cands.length; q++) { belief[cands[q][1]] = cands[q][3]; order.push(cands[q][1]); }
    checkpoints.push({ grid: grid.slice(), order, belief });
    for (let q = 0; q < fixList.length; q++) grid[fixList[q][1]] = fixList[q][2];
  }
  if (isComplete(grid) && gridIsValid(P, grid)) return grid;
  if (stoppedWhy === 'global-cap') return fallbackGrid(P);

  // 4. DFS tail (BP-ordered branching) + binary-search backtracking.
  // SAT/UNSAT is monotone over checkpoints: a wrong BP fix poisons all later
  // states, so binary search finds a satisfiable checkpoint in O(log n) probes.
  function probe(state, budget) {
    const st = { lineSolves: 0, nodes: 0, aborted: false };
    const s = searchOrder(P, state.grid.slice(), budget, st, state.order, state.belief, null);
    return { sol: s, aborted: st.aborted };
  }
  function probeBudget() {
    const remaining = GLOBAL_SOLVE_CAP - G.solves;
    if (remaining < 2000) return 0;
    return Math.min(PROBE_BUDGET, remaining);
  }
  const lastCk = checkpoints.length ? checkpoints[checkpoints.length - 1] : null;
  const curState = {
    grid,
    order: lastCk ? lastCk.order : [],
    belief: lastCk ? lastCk.belief : new Float64Array(W * H).fill(0.5),
  };
  let budget = probeBudget();
  if (budget > 0) {
    const r0 = probe(curState, budget);
    if (r0.sol) return r0.sol;
    if (!r0.aborted && checkpoints.length) {
      let lo = -1, hi = checkpoints.length - 1, guard = 0;
      let solved = null;
      while (lo + 1 < hi && guard++ < 40 && !solved) {
        const mid = (lo + hi) >> 1;
        budget = probeBudget();
        if (budget <= 0) break;
        const rr = probe(checkpoints[mid], budget);
        if (rr.sol) { solved = rr.sol; break; }
        if (rr.aborted) {
          budget = probeBudget();
          if (budget <= 0) break;
          const r2 = probe(checkpoints[mid], Math.min(budget * 4, PROBE_BUDGET * 4));
          if (r2.sol) { solved = r2.sol; break; }
          if (r2.aborted) break;
          hi = mid;
        } else {
          hi = mid;
        }
      }
      if (solved) return solved;
    }
  }

  // 5. Best effort: row-valid fill (valid format, may score 0).
  return fallbackGrid(P);
}

// ---------- main ----------
function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const ids = fs.readdirSync(inputDir).filter((name) => {
    try { return fs.statSync(path.join(inputDir, name)).isDirectory(); } catch (e) { return false; }
  }).sort();
  for (const id of ids) {
    let grid = null;
    let P = null;
    try {
      const p = parsePuzzle(path.join(inputDir, id));
      P = buildPuzzle(p);
      grid = solvePuzzle(P);
    } catch (e) {
      grid = null;
    }
    const outDir = path.join(outputDir, id);
    fs.mkdirSync(outDir, { recursive: true });
    if (!grid && P) grid = fallbackGrid(P);
    if (grid && P) {
      const lines = [];
      for (let r = 0; r < P.H; r++) {
        let s = '';
        for (let c = 0; c < P.W; c++) s += grid[r * P.W + c] === 1 ? '#' : '.';
        lines.push(s);
      }
      fs.writeFileSync(path.join(outDir, 'solution.txt'), lines.join('\n') + '\n', 'utf8');
    }
  }
}

main();
