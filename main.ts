// Two-phase Rubik's Cube solver (Kociemba's algorithm) with a deterministic,
// node-budgeted deepening search for short solutions in the half-turn metric.
//
// The set's scrambles are 16-18 moves, so every cube can be solved in at most
// 18; the search first takes a quick two-phase solution, then spends a fixed
// work budget (counted search nodes, never the clock) trying to prove and
// find shorter ones, length by length downward. Identical inputs therefore
// always produce identical outputs.
//
// Layout: cubie model -> coordinates -> move tables -> pruning tables ->
// phase-1 / phase-2 IDA* -> the driver that answers every instance of a set.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cubie model. Corners URF UFL ULB UBR DFR DLF DBL DRB, edges UR UF UL UB DR
// DF DL DB FR FL BL BR (Kociemba's order, the same the checker replays).
// A move number is face * 3 + power: power 0 a clockwise quarter turn,
// 1 a half turn, 2 a counter-clockwise quarter turn (faces U R F D L B).
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
const BASIC_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const BASIC_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const BASIC_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// The 18 move cubes, built by composing the six basic turns.
const MV_CP = [], MV_CO = [], MV_EP = [], MV_EO = [];
for (let f = 0; f < 6; f++) {
  let cp = [0, 1, 2, 3, 4, 5, 6, 7], co = [0, 0, 0, 0, 0, 0, 0, 0];
  let ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let p = 0; p < 3; p++) {
    const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
    for (let i = 0; i < 8; i++) { const s = BASIC_CP[f][i]; ncp[i] = cp[s]; nco[i] = (co[s] + BASIC_CO[f][i]) % 3; }
    for (let i = 0; i < 12; i++) { const s = BASIC_EP[f][i]; nep[i] = ep[s]; neo[i] = (eo[s] + BASIC_EO[f][i]) % 2; }
    cp = ncp; co = nco; ep = nep; eo = neo;
    MV_CP.push(cp); MV_CO.push(co); MV_EP.push(ep); MV_EO.push(eo);
  }
}
// Inverse of move m (quarter <-> counter-quarter, half is its own inverse).
const INV_MOVE = [];
for (let m = 0; m < 18; m++) INV_MOVE.push(((m / 3) | 0) * 3 + [2, 1, 0][m % 3]);

// Facelet layout of the cubies (Kociemba's net, faces U R F D L B).
const cf = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [cf('U', 9), cf('R', 1), cf('F', 3)], [cf('U', 7), cf('F', 1), cf('L', 3)],
  [cf('U', 1), cf('L', 1), cf('B', 3)], [cf('U', 3), cf('B', 1), cf('R', 3)],
  [cf('D', 3), cf('F', 9), cf('R', 7)], [cf('D', 1), cf('L', 9), cf('F', 7)],
  [cf('D', 7), cf('B', 9), cf('L', 7)], [cf('D', 9), cf('R', 9), cf('B', 7)],
];
const EDGE_FACELET = [
  [cf('U', 6), cf('R', 2)], [cf('U', 8), cf('F', 2)], [cf('U', 4), cf('L', 2)], [cf('U', 2), cf('B', 2)],
  [cf('D', 6), cf('R', 8)], [cf('D', 2), cf('F', 8)], [cf('D', 4), cf('L', 8)], [cf('D', 8), cf('B', 8)],
  [cf('F', 6), cf('R', 4)], [cf('F', 4), cf('L', 6)], [cf('B', 6), cf('L', 4)], [cf('B', 4), cf('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

/** Parse a 54-letter facelet string into cubie arrays, or null if it names no cube. */
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELET[i][ori]], b = s[CORNER_FACELET[i][(ori + 1) % 3]], c = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === a && cc[1] === b && cc[2] === c);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b), o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// ---------------------------------------------------------------------------
// Coordinates. Phase 1: twist (3^7), flip (2^11), slice (which 4 of the 12
// edge slots hold the middle-slice edges, C(12,4) = 495). Phase 2: corner
// permutation (8!), the U/D edge permutation (8!), slice permutation (4!).
// ---------------------------------------------------------------------------
const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_PERM = 40320, N_SPERM = 24;
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function getTwist(co) { let t = 0; for (let i = 0; i < 7; i++) t = 3 * t + co[i]; return t; }
function getFlip(eo) { let f = 0; for (let i = 0; i < 11; i++) f = 2 * f + eo[i]; return f; }

const MASK_INDEX = new Int16Array(4096).fill(-1);
const MASK_BY_INDEX = new Uint16Array(N_SLICE);
{
  let idx = 0;
  for (let mask = 0; mask < 4096; mask++) {
    let bits = 0; for (let b = mask; b; b &= b - 1) bits++;
    if (bits === 4) { MASK_INDEX[mask] = idx; MASK_BY_INDEX[idx] = mask; idx++; }
  }
}
function getSlice(ep) {
  let mask = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) mask |= 1 << i;
  return MASK_INDEX[mask];
}
const SLICE_SOLVED = MASK_INDEX[0xf00]; // slice edges home: slots 8..11

function getPerm(p, n) {
  let idx = 0;
  for (let i = 0; i < n - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}
function setPerm(p, n, idx) {
  const used = new Array(n).fill(false);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    let c = (idx / f) | 0; idx -= c * f;
    let v = -1;
    while (c >= 0) { v++; if (!used[v]) c--; }
    used[v] = true; p[i] = v;
  }
}

// Representative cubies used to build the move tables by decode/apply/encode.
function repCube() {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}
function applyMove(c, m) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { const s = MV_CP[m][i]; cp[i] = c.cp[s]; co[i] = (c.co[s] + MV_CO[m][i]) % 3; }
  for (let i = 0; i < 12; i++) { const s = MV_EP[m][i]; ep[i] = c.ep[s]; eo[i] = (c.eo[s] + MV_EO[m][i]) % 2; }
  c.cp = cp; c.co = co; c.ep = ep; c.eo = eo;
}
function setTwistRep(c, t) {
  let sum = 0;
  for (let i = 6; i >= 0; i--) { c.co[i] = t % 3; sum += c.co[i]; t = (t / 3) | 0; }
  c.co[7] = (3 - (sum % 3)) % 3;
}
function setFlipRep(c, f) {
  let sum = 0;
  for (let i = 10; i >= 0; i--) { c.eo[i] = f % 2; sum += c.eo[i]; f >>= 1; }
  c.eo[11] = (2 - (sum % 2)) % 2;
}
function setSliceRep(c, s) {
  const mask = MASK_BY_INDEX[s];
  let si = 8, ni = 0;
  for (let i = 0; i < 12; i++) c.ep[i] = (mask >> i) & 1 ? si++ : ni++;
}

// Move tables over coordinates.
const twistMove = new Uint16Array(N_TWIST * 18);
const flipMove = new Uint16Array(N_FLIP * 18);
const sliceMove = new Uint16Array(N_SLICE * 18);
const cornMove = new Uint16Array(N_PERM * 18);
const edgeMove = new Uint16Array(N_PERM * 18);
const spermMove = new Uint8Array(N_SPERM * 18);

function buildMoveTables() {
  const c = repCube();
  for (let t = 0; t < N_TWIST; t++) {
    const save = repCube(); setTwistRep(save, t);
    for (let m = 0; m < 18; m++) {
      c.cp = save.cp.slice(); c.co = save.co.slice(); c.ep = save.ep.slice(); c.eo = save.eo.slice();
      applyMove(c, m); twistMove[t * 18 + m] = getTwist(c.co);
    }
  }
  for (let f = 0; f < N_FLIP; f++) {
    const save = repCube(); setFlipRep(save, f);
    for (let m = 0; m < 18; m++) {
      c.cp = save.cp.slice(); c.co = save.co.slice(); c.ep = save.ep.slice(); c.eo = save.eo.slice();
      applyMove(c, m); flipMove[f * 18 + m] = getFlip(c.eo);
    }
  }
  for (let s = 0; s < N_SLICE; s++) {
    const save = repCube(); setSliceRep(save, s);
    for (let m = 0; m < 18; m++) {
      c.cp = save.cp.slice(); c.co = save.co.slice(); c.ep = save.ep.slice(); c.eo = save.eo.slice();
      applyMove(c, m); sliceMove[s * 18 + m] = getSlice(c.ep);
    }
  }
  const p = new Array(8);
  for (let x = 0; x < N_PERM; x++) {
    const save = repCube(); setPerm(save.cp, 8, x);
    for (let m = 0; m < 18; m++) {
      c.cp = save.cp.slice(); c.co = save.co.slice(); c.ep = save.ep.slice(); c.eo = save.eo.slice();
      applyMove(c, m); cornMove[x * 18 + m] = getPerm(c.cp, 8);
    }
    const saveE = repCube(); setPerm(saveE.ep, 8, x); // first 8 slots hold edges 0..7
    for (let m = 0; m < 18; m++) {
      c.cp = saveE.cp.slice(); c.co = saveE.co.slice(); c.ep = saveE.ep.slice(); c.eo = saveE.eo.slice();
      applyMove(c, m);
      // Phase-2 edge coordinate only tracks the U/D edges; a phase-1 move can
      // carry a slice edge into those slots, in which case the value is unused.
      let ok = true;
      for (let i = 0; i < 8; i++) if (c.ep[i] >= 8) { ok = false; break; }
      edgeMove[x * 18 + m] = ok ? getPerm(c.ep, 8) : 0;
    }
  }
  const q = new Array(4);
  for (let x = 0; x < N_SPERM; x++) {
    const save = repCube(); setPerm(q, 4, x);
    for (let i = 0; i < 4; i++) save.ep[8 + i] = 8 + q[i];
    for (let m = 0; m < 18; m++) {
      c.cp = save.cp.slice(); c.co = save.co.slice(); c.ep = save.ep.slice(); c.eo = save.eo.slice();
      applyMove(c, m);
      let ok = true;
      for (let i = 8; i < 12; i++) if (c.ep[i] < 8) { ok = false; break; }
      spermMove[x * 18 + m] = ok ? getPerm(c.ep.slice(8).map((v) => v - 8), 4) : 0;
    }
  }
}

// Pruning tables: breadth-first distances from the solved coordinate pair.
// The root is passed explicitly: coordinate 0 is the solved value for every
// coordinate except slice, whose solved value is SLICE_SOLVED (the mask with
// the four slice slots occupied is the largest 4-bit mask, not the first).
function buildPrune(size, root, nMoves, stepA, stepB, bSize) {
  const dist = new Uint8Array(size).fill(255);
  dist[root] = 0;
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  queue[tail++] = root;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / bSize) | 0, b = cur % bSize;
    const d = dist[cur] + 1;
    for (let k = 0; k < nMoves; k++) {
      const m = stepA.moves[k];
      const nxt = stepA.tab[a * 18 + m] * bSize + stepB.tab[b * 18 + m];
      if (dist[nxt] === 255) { dist[nxt] = d; queue[tail++] = nxt; }
    }
  }
  return dist;
}

const ALL18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
// Phase-2 moves: U, U2, U', D, D2, D', R2, F2, L2, B2.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];

let pruneTS, pruneFS, pruneCS, pruneES;
function initTables() {
  buildMoveTables();
  pruneTS = buildPrune(N_TWIST * N_SLICE, SLICE_SOLVED, 18, { tab: twistMove, moves: ALL18 }, { tab: sliceMove, moves: ALL18 }, N_SLICE);
  pruneFS = buildPrune(N_FLIP * N_SLICE, SLICE_SOLVED, 18, { tab: flipMove, moves: ALL18 }, { tab: sliceMove, moves: ALL18 }, N_SLICE);
  pruneCS = buildPrune(N_PERM * N_SPERM, 0, 10, { tab: cornMove, moves: P2_MOVES }, { tab: spermMove, moves: P2_MOVES }, N_SPERM);
  pruneES = buildPrune(N_PERM * N_SPERM, 0, 10, { tab: edgeMove, moves: P2_MOVES }, { tab: spermMove, moves: P2_MOVES }, N_SPERM);
}

// ---------------------------------------------------------------------------
// Search. A shared node counter enforces the deterministic work budget: when
// it runs out, an ABORT sentinel unwinds the recursion and the best solution
// found so far stands. Nothing here reads the clock.
// ---------------------------------------------------------------------------
const ABORT = { abort: true };
const P2ABORT = { abort: 'phase2' };
const LABORT = { abort: 'length' };
let nodeCount = 0, nodeLimit = 0;
// While a phase-2 attempt runs, this is the node count at which that single
// attempt gives up (so one stubborn phase-1 goal cannot eat a cube's whole
// budget); it is infinite outside phase 2.
let p2Deadline = Infinity;
// While one target length of a deepening pass runs, this is the node count
// at which the attempt is abandoned (a proof that long is not worth what
// the remaining lengths and cubes could do with the same work).
let lDeadline = Infinity;
function tick() {
  ++nodeCount;
  if ((nodeCount & 1023) === 0) {
    if (nodeCount > nodeLimit) throw ABORT;
    if (nodeCount > p2Deadline) throw P2ABORT;
    if (nodeCount > lDeadline) throw LABORT;
  }
}

// Consecutive-move pruning shared by both phases: never turn the same face
// twice in a row (the pair merges into one move), and for two opposite faces
// in a row keep a fixed face order (the turns commute, so one order suffices).
function moveAllowed(m, lastFace) {
  const face = (m / 3) | 0;
  if (face === lastFace) return false;
  if (lastFace >= 0 && face % 3 === lastFace % 3 && face < lastFace) return false;
  return true;
}

// Phase 2: IDA* over the subgroup generated by P2_MOVES. Returns the move
// list (plain array of move numbers) or null when no solution fits the limit
// or this attempt's own node cap runs out. The recursion carries g (moves
// made) and bound (the f = g + h ceiling of this iteration) separately, and
// propagates the smallest exceeded f upward: folding the two together makes
// the bound stall and the search re-walk the same tree forever.
const p2path = new Int32Array(32);
let p2FoundLen = 0;
function phase2Search(cn, ed, sp, limit, nodeCap) {
  p2Deadline = nodeCount + nodeCap;
  let result = null;
  try {
    let bound = Math.max(pruneCS[cn * N_SPERM + sp], pruneES[ed * N_SPERM + sp]);
    while (bound <= limit) {
      const next = phase2Dfs(cn, ed, sp, 0, bound, -1, 0);
      if (next === -1) {
        result = Array.from(p2path.slice(0, p2FoundLen), (k) => P2_MOVES[k]);
        break;
      }
      bound = next;
    }
  } catch (e) {
    if (e !== P2ABORT) throw e;
  } finally {
    p2Deadline = Infinity;
  }
  return result;
}
function phase2Dfs(cn, ed, sp, g, bound, lastFace, len) {
  tick();
  const h = Math.max(pruneCS[cn * N_SPERM + sp], pruneES[ed * N_SPERM + sp]);
  const f = g + h;
  if (f > bound) return f;
  if (h === 0) { p2FoundLen = len; return -1; } // both tables are 0 only at the goal
  let next = Infinity;
  for (let k = 0; k < 10; k++) {
    const m = P2_MOVES[k];
    if (!moveAllowed(m, lastFace)) continue;
    p2path[len] = k;
    const r = phase2Dfs(
      cornMove[cn * 18 + m], edgeMove[ed * 18 + m], spermMove[sp * 18 + m],
      g + 1, bound, (m / 3) | 0, len + 1);
    if (r === -1) return -1;
    if (r < next) next = r;
  }
  return next;
}

// Phase 1: enumerate every sequence of exactly `depth` moves that lands in
// the phase-1 subgroup; at each, try to finish within `p2limit` phase-2
// moves. The cubie permutations along the path live in preallocated stacks
// (cpStack/epStack, one slot per depth) so the phase-2 coordinates of a
// reached state can be read off directly, and the hot loop allocates
// nothing: candidates are gathered into per-depth scratch buffers and
// insertion-sorted by their child heuristic.
const MAX_DEPTH = 40;
const p1path = new Int32Array(MAX_DEPTH);
const cpStack = new Int8Array(MAX_DEPTH * 8);
const epStack = new Int8Array(MAX_DEPTH * 12);
const candH = new Int32Array(MAX_DEPTH * 18);
const candM = new Int32Array(MAX_DEPTH * 18);
const candT = new Int32Array(MAX_DEPTH * 18);
const candF = new Int32Array(MAX_DEPTH * 18);
const candS = new Int32Array(MAX_DEPTH * 18);
const permTmp = new Int8Array(8);

function permCoordAt(stack, off, n) {
  for (let i = 0; i < n; i++) permTmp[i] = stack[off + i];
  let idx = 0;
  for (let i = 0; i < n - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (permTmp[j] < permTmp[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}

function phase1Enum(tw, fl, sl, hHere, depth, p2limit, p2Cap, lastFace, len) {
  tick();
  if (hHere > depth) return null;
  if (depth === 0) {
    if (tw !== 0 || fl !== 0 || sl !== SLICE_SOLVED) return null;
    const cn = permCoordAt(cpStack, len * 8, 8);
    const ed = permCoordAt(epStack, len * 12, 8);
    let sp = 0;
    {
      // slice permutation: Lehmer code of ep[8..11] shifted down by 8
      const a = epStack[len * 12 + 8] - 8, b = epStack[len * 12 + 9] - 8;
      const c = epStack[len * 12 + 10] - 8, d = epStack[len * 12 + 11] - 8;
      sp = ((a > b) + (a > c) + (a > d)) * 6 + ((b > c) + (b > d)) * 2 + (c > d);
    }
    const tail = phase2Search(cn, ed, sp, p2limit, p2Cap);
    if (tail === null) return null;
    return { moves: Array.from(p1path.slice(0, len)).concat(tail), split: len };
  }
  // Gather the allowed moves whose child can still reach the subgroup in
  // the remaining depth, closest-looking first.
  const base = len * 18;
  let n = 0;
  for (let m = 0; m < 18; m++) {
    if (!moveAllowed(m, lastFace)) continue;
    const ntw = twistMove[tw * 18 + m], nfl = flipMove[fl * 18 + m], nsl = sliceMove[sl * 18 + m];
    const hh = Math.max(pruneTS[ntw * N_SLICE + nsl], pruneFS[nfl * N_SLICE + nsl]);
    if (hh > depth - 1) continue;
    let k = n++;
    while (k > 0 && candH[base + k - 1] > hh) {
      candH[base + k] = candH[base + k - 1]; candM[base + k] = candM[base + k - 1];
      candT[base + k] = candT[base + k - 1]; candF[base + k] = candF[base + k - 1];
      candS[base + k] = candS[base + k - 1]; k--;
    }
    candH[base + k] = hh; candM[base + k] = m; candT[base + k] = ntw; candF[base + k] = nfl; candS[base + k] = nsl;
  }
  const cpOff = len * 8, epOff = len * 12, cpNext = cpOff + 8, epNext = epOff + 12;
  for (let k = 0; k < n; k++) {
    const m = candM[base + k];
    p1path[len] = m;
    const mcp = MV_CP[m], mep = MV_EP[m];
    for (let i = 0; i < 8; i++) cpStack[cpNext + i] = cpStack[cpOff + mcp[i]];
    for (let i = 0; i < 12; i++) epStack[epNext + i] = epStack[epOff + mep[i]];
    const r = phase1Enum(candT[base + k], candF[base + k], candS[base + k], candH[base + k],
      depth - 1, p2limit, p2Cap, (m / 3) | 0, len + 1);
    if (r !== null) return r;
  }
  return null;
}

function setRoot(cube) {
  for (let i = 0; i < 8; i++) cpStack[i] = cube.cp[i];
  for (let i = 0; i < 12; i++) epStack[i] = cube.ep[i];
}

/** Coordinates and phase-1 lower bound of a parsed cube. */
function cubeInfo(cube) {
  const tw = getTwist(cube.co), fl = getFlip(cube.eo), sl = getSlice(cube.ep);
  return {
    cube, tw, fl, sl,
    h1: Math.max(pruneTS[tw * N_SLICE + sl], pruneFS[fl * N_SLICE + sl]),
    solved: tw === 0 && fl === 0 && sl === SLICE_SOLVED
      && cube.cp.every((v, i) => v === i) && cube.ep.every((v, i) => v === i),
  };
}

/** A first solution for one cube, at most ~24 moves, within `budget` nodes. */
function quickSolve(info, budget) {
  if (info.solved) return { moves: [], split: 0 };
  nodeLimit = nodeCount + budget;
  try {
    // Aim for at most 21 total first, then 22, then 24, then widen as a fallback.
    for (const cap of [21, 22, 24]) {
      for (let d1 = info.h1; d1 <= Math.min(14, cap); d1++) {
        setRoot(info.cube);
        const r = phase1Enum(info.tw, info.fl, info.sl, info.h1, d1, cap - d1, 250000, -1, 0);
        if (r !== null) return r;
      }
    }
    setRoot(info.cube);
    return phase1Enum(info.tw, info.fl, info.sl, info.h1, info.h1, 30, 250000, -1, 0);
  } catch (e) {
    if (e !== ABORT) throw e;
    return null;
  }
}

/**
 * Try to beat `best` ({moves, split}) for one cube, one target length at a
 * time from best-1 downward, within `budget` nodes. Each length gets at
 * most L_COST_CAP nodes: a proof (or a stuck search) that costs more ends
 * this cube's deepening, since the next length down would cost more still
 * and other cubes are waiting for the shared budget. The incumbent's own
 * phase-1 split is tried first at each length: it is the split most likely
 * to succeed again one move shorter.
 */
const L_COST_CAP = 3500000;
function deepen(info, best, budget) {
  nodeLimit = nodeCount + budget;
  try {
    for (let L = best.moves.length - 1; L >= 12; L--) {
      lDeadline = nodeCount + L_COST_CAP;
      let found = null;
      try {
        const maxD1 = Math.min(L, 16);
        const order = [];
        if (best.split >= info.h1 && best.split <= maxD1) order.push(best.split);
        for (let d1 = info.h1; d1 <= maxD1; d1++) if (d1 !== best.split) order.push(d1);
        for (const d1 of order) {
          setRoot(info.cube);
          found = phase1Enum(info.tw, info.fl, info.sl, info.h1, d1, L - d1, 100000, -1, 0);
          if (found !== null) break;
        }
      } catch (e) {
        if (e !== LABORT) throw e;
      } finally {
        lDeadline = Infinity;
      }
      if (found !== null) { best = found; continue; }
      break; // a length that failed or ran out of its allowance ends it
    }
  } catch (e) {
    if (e !== ABORT) throw e;
  }
  return best;
}

// ---------------------------------------------------------------------------
// Driver: answer every instance of the set in one run. The work budget is a
// fixed total of search nodes: pass 1 gives every cube a solution, pass 2
// shares what is left among the cubes to shorten them. Budgeting by work,
// never by the clock, keeps the two grading executions byte-identical.
// ---------------------------------------------------------------------------
const TOTAL_NODES = 32000000;
const QUICK_BUDGET = 8000000;
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  initTables();
  // Only entries that are instance directories (holding a cube.txt) are
  // answered; anything else in the input directory is ignored.
  const ids = readdirSync(I).sort().filter((id) => existsSync(join(I, id, 'cube.txt')));
  const infos = ids.map((id) => {
    const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    return cube === null ? null : cubeInfo(cube);
  });
  const answers = new Array(ids.length).fill(null);
  infos.forEach((info, k) => {
    if (info !== null) answers[k] = quickSolve(info, QUICK_BUDGET);
  });
  // Insurance: an unanswered instance fails the whole entry's pass gate and
  // with it any reward, so a cube whose quick solve somehow ran out of
  // budget is retried with a much larger one before any deepening happens.
  infos.forEach((info, k) => {
    if (info !== null && answers[k] === null) answers[k] = quickSolve(info, 20000000);
  });
  // Pass 2: deepen in turn, each cube offered an equal share of what is
  // left (counting only cubes that still have an answer to improve).
  let remaining = TOTAL_NODES - nodeCount;
  const open = infos.map((info, k) => (info !== null && answers[k] !== null && answers[k].moves.length > 12 ? k : -1)).filter((k) => k >= 0);
  for (const k of open) {
    if (remaining <= 0) break;
    const share = Math.floor(remaining / (open.length - open.indexOf(k)));
    const before = nodeCount;
    answers[k] = deepen(infos[k], answers[k], share);
    remaining -= nodeCount - before;
  }
  ids.forEach((id, k) => {
    const ans = answers[k];
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), ans === null ? '\n' : ans.moves.map(moveName).join(' ') + '\n');
  });
}
main();
