// Nonogram solver v8 (BP-guided) — v3's line DP + incremental propagation + probing
// for small/medium puzzles, plus loopy belief propagation + decimation for the
// big tier (60-70, ~4,000 unknowns after line-solving, where probing does nothing).
// Decimation attempts restore the snapshot on abort/stall, so a failed attempt
// can never hurt the v3 fallback. Deterministic: decimation is bounded by round
// counts, never the clock; the 40 s wall guard only stops work on a slow server.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const PROBE_BUDGET = 200000;
const DFS_BUDGET = 200000;
const DFS_UNK_MAX = 200;
// Wall-clock guard: the whole set has a 60 s wall on the server (slower than this VM).
// Stop expensive work (probing / DFS) once 40 s have elapsed so the run always finishes
// with format-valid grids instead of timing out (which would score 0 on every instance).
const T0 = Date.now();
const DEADLINE_MS = 40000;
function timeLeft() { return DEADLINE_MS - (Date.now() - T0); }

function parse(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  const ePre = new Int32Array(L + 1), fPre = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    ePre[i + 1] = ePre[i] + (line[i] === 2 ? 1 : 0);
    fPre[i + 1] = fPre[i] + (line[i] === 1 ? 1 : 0);
  }
  const noE = (a, b) => ePre[b] - ePre[a] === 0;
  const noF = (a, b) => fPre[b] - fPre[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== 1 && fwd[(j - 1) * W1 + s - 1] === 1;
        }
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== 1 && bwd[j * W2 + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
        }
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canE = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === 1) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canE[c] = 1; break; }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : (s >= 1 && line[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : (e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1);
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? 0 : f ? 1 : 2;
  }
  return true;
}

// Incremental propagation. (r0, c0) = the cell that changed (-1,-1 = all lines dirty, root call).
function propagate(p, grid, budget, work, r0, c0) {
  const { W, H, rows, cols } = p;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (r0 < 0) { rowDirty.fill(1); colDirty.fill(1); }
  else { rowDirty[r0] = 1; colDirty[c0] = 1; }
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === 0) unk++; }
      if (unk === 0) continue;
      if (++work.n > budget) return 'stuck';
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === 0) unk++; }
      if (unk === 0) continue;
      if (++work.n > budget) return 'stuck';
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === 1) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, grid) {
  const { W, H, rows, cols } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) n++;
  return n;
}

// Single-cell probing with incremental trials. Returns 'solved' | 'stuck' | 'contradiction'.
function probe(p, grid, budget, work) {
  const { W } = p;
  for (let pass = 0; pass < 10; pass++) {
    if (timeLeft() <= 0) return 'stuck';
    const before = countUnknown(grid);
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== 0) continue;
      if (work.n > budget) return 'stuck';
      const y = Math.floor(idx / W), x = idx % W;
      const t1 = grid.slice(); t1[idx] = 1;
      const s1 = propagate(p, t1, budget, work, y, x);
      if (s1 === 'contradiction') {
        grid[idx] = 2;
        const st = propagate(p, grid, budget, work, y, x);
        if (st !== 'stuck') return st;
        continue;
      }
      const t2 = grid.slice(); t2[idx] = 2;
      const s2 = propagate(p, t2, budget, work, y, x);
      if (s2 === 'contradiction') {
        grid[idx] = 1;
        const st = propagate(p, grid, budget, work, y, x);
        if (st !== 'stuck') return st;
        continue;
      }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === 0 && t1[i] !== 0 && t1[i] === t2[i]) grid[i] = t1[i];
      }
    }
    const st = propagate(p, grid, budget, work, -1, -1);
    if (st !== 'stuck') return st;
    if (countUnknown(grid) === before) return 'stuck';
  }
  return propagate(p, grid, budget, work, -1, -1);
}

function branchCell(p, grid) {
  const { W, H } = p;
  let best = -1, bestN = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === 0) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestN) { bestN = n; best = first; }
  }
  return best;
}

function dfs(p, grid, budget, work, r0, c0) {
  const { W } = p;
  if (timeLeft() <= 0) return null;
  const st = propagate(p, grid, budget, work, r0, c0);
  if (st === 'solved') return grid;
  if (st !== 'stuck' || work.n > budget) return null;
  const cell = branchCell(p, grid);
  const y = Math.floor(cell / W), x = cell % W;
  for (const v of [1, 2]) {
    const g = grid.slice();
    g[cell] = v;
    const r = dfs(p, g, budget, work, y, x);
    if (r) return r;
    if (work.n > budget) return null;
  }
  return null;
}

// ---- v8: loopy belief propagation + decimation (big puzzles only) ----
// Weighted line marginals via forward-backward DP over placements.
// w[c] = prior P(cell filled) from the other direction. Reusable buffers;
// F[j][0] and B[j][L] MUST be zeroed per call (shared-buffer correctness).
const ML = 71, MK = 41;
const _e = new Float64Array(ML), _f = new Float64Array(ML);
const _Pf = new Float64Array(ML + 1);
const _Zf = new Int32Array(ML + 1);
const _F = new Float64Array(MK * (ML + 1));
const _B = new Float64Array(MK * (ML + 1));
const _marg = new Float64Array(ML);
function lineMarginalsW(line, clue, w) {
  const L = line.length, k = clue.length;
  for (let c = 0; c < L; c++) {
    if (line[c] === 1) { _e[c] = 0; _f[c] = 1; }
    else if (line[c] === 2) { _e[c] = 1; _f[c] = 0; }
    else { const q = w[c] < 0.001 ? 0.001 : w[c] > 0.999 ? 0.999 : w[c]; _e[c] = 1 - q; _f[c] = q; }
  }
  _Pf[0] = 1; _Zf[0] = 0;
  for (let i = 0; i < L; i++) {
    if (_f[i] === 0) { _Pf[i + 1] = _Pf[i]; _Zf[i + 1] = _Zf[i] + 1; }
    else { _Pf[i + 1] = _Pf[i] * _f[i]; _Zf[i + 1] = _Zf[i]; }
  }
  const W1 = L + 1;
  _F[0] = 1;
  for (let i = 1; i <= L; i++) _F[i] = _F[i - 1] * _e[i - 1];
  for (let j = 1; j <= k; j++) _F[j * W1] = 0;
  for (let j = 0; j < k; j++) _B[j * W1 + L] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, pbase = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = _F[base + i - 1] * _e[i - 1];
      const s = i - len;
      if (s >= 0 && _Zf[i] - _Zf[s] === 0) {
        const bp = _Pf[i] / _Pf[s];
        if (j === 1) v += _F[s] * bp;
        else if (s >= 1) v += _F[pbase + s - 1] * _e[s - 1] * bp;
      }
      _F[base + i] = v;
    }
  }
  _B[k * W1 + L] = 1;
  for (let i = L - 1; i >= 0; i--) _B[k * W1 + i] = _B[k * W1 + i + 1] * _e[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W1, nbase = (j + 1) * W1;
    for (let i = L - 1; i >= 0; i--) {
      let v = _B[base + i + 1] * _e[i];
      const en = i + len;
      if (en <= L && _Zf[en] - _Zf[i] === 0) {
        const bp = _Pf[en] / _Pf[i];
        if (j === k - 1) v += _B[k * W1 + en] * bp;
        else if (en < L) v += _B[nbase + en + 1] * _e[en] * bp;
      }
      _B[base + i] = v;
    }
  }
  const T = _F[k * W1 + L];
  if (!(T > 0)) return null;
  for (let c = 0; c < L; c++) _marg[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * W1;
    for (let s = 0; s + len <= L; s++) {
      if (_Zf[s + len] - _Zf[s] > 0) continue;
      const bp = _Pf[s + len] / _Pf[s];
      let before;
      if (j === 0) before = _F[s];
      else if (s >= 1) before = _F[base + s - 1] * _e[s - 1];
      else continue;
      if (before === 0) continue;
      const en = s + len;
      let after;
      if (j === k - 1) after = _B[k * W1 + en];
      else if (en < L) after = _B[(j + 1) * W1 + en + 1] * _e[en];
      else continue;
      if (after === 0) continue;
      const wgt = before * bp * after;
      for (let c = s; c < en; c++) _marg[c] += wgt;
    }
  }
  for (let c = 0; c < L; c++) _marg[c] /= T;
  return _marg;
}

// BP with cavity correction: factor->variable messages divide out the target
// cell's own incoming message (odds space), so beliefs don't saturate from
// double-counted evidence. Returns per-cell belief array, or null if a line
// has no placements (grid unsatisfiable).
function bpBeliefs(p, grid, sweeps, rowMsg, colMsg) {
  const { W, H, rows, cols } = p;
  rowMsg.fill(0.5); colMsg.fill(0.5);
  const rowBuf = new Int8Array(Math.max(W, H));
  const colBuf = new Int8Array(Math.max(W, H));
  const wTmp = new Float64Array(Math.max(W, H));
  const odds = (q) => {
    const c = q < 1e-6 ? 1e-6 : q > 1 - 1e-6 ? 1 - 1e-6 : q;
    return c / (1 - c);
  };
  for (let s = 0; s < sweeps; s++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; wTmp[x] = colMsg[y * W + x]; }
      const m = lineMarginalsW(rowBuf.subarray(0, W), rows[y], wTmp);
      if (!m) return null;
      for (let x = 0; x < W; x++) {
        const o = odds(m[x]) / odds(colMsg[y * W + x]);
        rowMsg[y * W + x] = o / (1 + o);
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; wTmp[y] = rowMsg[y * W + x]; }
      const m = lineMarginalsW(colBuf.subarray(0, H), cols[x], wTmp);
      if (!m) return null;
      for (let y = 0; y < H; y++) {
        const o = odds(m[y]) / odds(rowMsg[y * W + x]);
        colMsg[y * W + x] = o / (1 + o);
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const r = rowMsg[i], c = colMsg[i];
    const num = r * c, den = num + (1 - r) * (1 - c);
    belief[i] = den > 0 ? num / den : 0.5;
  }
  return belief;
}

// Decimation: loop BP -> fix the most-confident cells (batch, propagation
// after each fix, flip on contradiction) -> repeat. Returns 'solved' |
// 'stuck' (no confident cells / round cap) | 'aborted' (double contradiction
// or BP failure: grid unsatisfiable, caller must restore the snapshot).
// Deterministic: bounded by maxRounds only (no clock inside). Uses its own
// propagate work counter with a huge budget (the round cap is the real bound).
function decimate(p, grid, sweeps, thresh, cap, maxRounds, rowMsg, colMsg) {
  const { W } = p;
  const work = { n: 0 };
  for (let round = 0; round < maxRounds; round++) {
    if (countUnknown(grid) === 0) return verify(p, grid) ? 'solved' : 'aborted';
    const belief = bpBeliefs(p, grid, sweeps, rowMsg, colMsg);
    if (!belief) return 'aborted';
    const cands = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== 0) continue;
      const conf = Math.max(belief[i], 1 - belief[i]);
      if (conf >= thresh) cands.push([conf, i, belief[i] > 0.5 ? 1 : 2]);
    }
    cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    const batch = cands.slice(0, cap);
    if (batch.length === 0) return 'stuck';
    const snap = grid.slice();
    for (const [conf, idx, val] of batch) {
      if (grid[idx] !== 0) continue;
      const y = Math.floor(idx / W), x = idx % W;
      grid[idx] = val;
      let st = propagate(p, grid, 1e9, work, y, x);
      if (st === 'contradiction') {
        grid[idx] = val === 1 ? 2 : 1;
        st = propagate(p, grid, 1e9, work, y, x);
        if (st === 'contradiction') { grid.set(snap); return 'aborted'; }
      }
      if (st === 'solved') return 'solved';
    }
  }
  return 'stuck';
}

const DEC_ATTEMPTS = [[3, 0.93, 64], [3, 0.93, 16], [1, 0.93, 64]];
const DEC_MAX_ROUNDS = 150;

function solveOne(p, id) {
  const work = { n: 0 };
  const grid = new Int8Array(p.W * p.H);
  const t0 = Date.now();
  const st0 = propagate(p, grid, PROBE_BUDGET, work, -1, -1);
  let solved = null;
  let probeUnk = -1;
  if (st0 === 'solved') solved = grid;
  else if (st0 === 'stuck') {
    // v3 path first (exact): probing collapses small/medium puzzles and
    // occasionally a big one (fresh test3 i009) — never skip it.
    const stp = probe(p, grid, PROBE_BUDGET, work);
    probeUnk = countUnknown(grid);
    if (stp === 'solved') solved = grid;
    else if (stp === 'stuck' && probeUnk <= DFS_UNK_MAX) {
      const w2 = { n: 0 };
      solved = dfs(p, grid, DFS_BUDGET, w2, -1, -1);
      work.n += w2.n;
    } else if (stp === 'stuck') {
      // Probing stalled with too many unknowns (the big tier): try BP
      // decimation. Each attempt restores the snapshot on abort/stall, so
      // a failed attempt can never hurt the (0-point) fallback.
      const rowMsg = new Float64Array(p.W * p.H);
      const colMsg = new Float64Array(p.W * p.H);
      const snap0 = grid.slice();
      for (const [sw, th, cap] of DEC_ATTEMPTS) {
        if (timeLeft() <= 0) break;
        const r = decimate(p, grid, sw, th, cap, DEC_MAX_ROUNDS, rowMsg, colMsg);
        if (r === 'solved') { solved = grid; break; }
        const decUnk = countUnknown(grid);
        if (r === 'stuck' && decUnk <= DFS_UNK_MAX) {
          const w2 = { n: 0 };
          solved = dfs(p, grid, DFS_BUDGET, w2, -1, -1);
          work.n += w2.n;
          if (solved) break;
        }
        grid.set(snap0);
      }
    }
  }
  const out = solved ?? grid;
  const text = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += out[y * p.W + x] === 1 ? '#' : '.';
    text.push(row);
  }
  return { text: text.join('\n') + '\n', solved: !!solved, work: work.n, probeUnk, ms: Date.now() - t0 };
}

for (const id of readdirSync(I).sort()) {
  const p = parse(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const r = solveOne(p, id);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), r.text);
  console.error(`${id} ${p.W}x${p.H} solved=${r.solved} work=${r.work} probeUnk=${r.probeUnk} ms=${r.ms}`);
}
