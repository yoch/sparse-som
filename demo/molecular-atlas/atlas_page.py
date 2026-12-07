"""Data and HTML of the comparative atlas page (SOM, PCA-2D and UMAP-2D views).

The page is static: every number it shows was computed by build_atlas.py,
except the candidates and recall of the selected molecule, which the page
recomputes from the exported coordinates, SOM units and exact neighbor lists
with the rules of comparison.py. ``check`` holds the hits of every held-out
query computed in Python for the displayed views, so that the page can verify
that it agrees (``atlasSelfCheck()`` in the browser console).

Structure drawings are separate SVG files (``mol/<ChEMBL ID>.svg``) that the
page loads only for the molecules it shows.
"""

import json

import numpy as np

from retrieval_metrics import kth_thresholds


def neighbor_lists(sims: np.ndarray, ks, exclude_diagonal: bool = False):
    """For each row: the reference columns tied with or above its max(ks)-th
    best similarity, sorted by decreasing similarity then column; their
    similarity level (0 = the best distinct value); and the level of the
    k-th best similarity for each k.

    With ``exclude_diagonal`` (references inspected against the other
    references), row i never lists column i.
    """
    s_all = np.array(sims, dtype=np.float64, copy=True)
    if exclude_diagonal:
        np.fill_diagonal(s_all, -1.0)
    kmax = max(ks)
    kth = {k: kth_thresholds(s_all, k)[0] for k in ks}
    out = []
    for i, s in enumerate(s_all):
        idx = np.flatnonzero(s >= kth[kmax][i])
        idx = idx[np.lexsort((idx, -s[idx]))]
        vals = s[idx]
        levels = np.concatenate(([0], np.cumsum(vals[1:] != vals[:-1])))
        lvl_of = {v: int(l) for v, l in zip(vals, levels)}
        out.append({"idx": idx.tolist(), "sim": [round(float(v), 4) for v in vals],
                    "lvl": levels.astype(int).tolist(), "kl": [lvl_of[kth[k][i]] for k in ks]})
    return out


def _units_members(p):
    members = {}
    for j, u in enumerate(p["som_unit"][:p["n_ref"]]):
        members.setdefault(u, []).append(j)
    return members


def payload_candidates(p: dict, key: str, i: int, r: int, members=None, order_cache=None) -> np.ndarray:
    """Candidates of molecule ``i`` in view ``key`` at SOM radius ``r``, from the payload
    alone, by the rules the page applies (and comparison.py evaluates)."""
    H, W = p["grid"]["height"], p["grid"]["width"]
    members = _units_members(p) if members is None else members
    y, x = divmod(p["som_unit"][i], W)
    cells = {((y + dy) % H) * W + (x + dx) % W for dy in range(-r, r + 1) for dx in range(-r, r + 1)}
    som = np.array(sorted(j for c in cells for j in members.get(c, ()) if j != i), dtype=np.int64)
    if key == "som":
        return som
    ck = (key, i)
    if order_cache is None or ck not in order_cache:
        xy = np.asarray(next(v["xy"] for v in p["views"] if v["key"] == key), dtype=np.float64).reshape(-1, 2)
        ref = xy[:p["n_ref"]]
        dx, dy = ref[:, 0] - xy[i, 0], ref[:, 1] - xy[i, 1]
        d = dx * dx + dy * dy
        order = np.lexsort((np.arange(len(d)), d))
        order = order[order != i]
        if order_cache is not None:
            order_cache[ck] = order
    else:
        order = order_cache[ck]
    return order[:len(som)]


def payload_hits(p: dict, i: int, k: int, cands) -> int:
    """Tie-aware hits@k of molecule ``i`` from the exported neighbor list."""
    ki = p["ks"].index(k)
    kl, idx, lvl = p["nbr"]["kl"][i][ki], p["nbr"]["idx"][i], p["nbr"]["lvl"][i]
    c = set(int(j) for j in cands)
    above = [j for j, l in zip(idx, lvl) if l < kl]
    tied = [j for j, l in zip(idx, lvl) if l == kl]
    return sum(j in c for j in above) + min(sum(j in c for j in tied), k - len(above))


def verify_payload(p: dict) -> int:
    """Number of (view, radius, k, query) whose hits recomputed from the payload
    differ from ``check`` (computed by the build from its own arrays)."""
    members, cache, bad = _units_members(p), {}, 0
    n = len(p["mols"]["id"])
    for key, by_r in p["check"].items():
        for r in p["radii"]:
            for ki, k in enumerate(p["ks"]):
                ref = by_r[str(r)][ki]
                for q, i in enumerate(range(p["n_ref"], n)):
                    got = payload_hits(p, i, k, payload_candidates(p, key, i, r, members, cache))
                    bad += got != ref[q]
    return bad


def build_payload(*, meta, grid, ks, radii, mols, som_units, umat, views, nbrs, check, results):
    """The JSON object the page reads. ``mols`` lists the references first."""
    n = len(mols["id"])
    for v in views:
        if "xy" in v and len(v["xy"]) != 2 * n:
            raise ValueError(f"view {v['key']}: {len(v['xy'])} coordinates for {n} molecules")
    if len(som_units) != n or len(nbrs) != n:
        raise ValueError("SOM units and neighbor lists must cover every molecule")
    return {
        "meta": meta, "grid": grid, "ks": list(ks), "radii": list(radii),
        "n_ref": int(sum(1 for q in mols["query"] if not q)),
        "mols": mols, "som_unit": [int(u) for u in som_units], "umat": [round(float(x), 4) for x in umat],
        "views": views,
        "nbr": {"idx": [x["idx"] for x in nbrs], "sim": [x["sim"] for x in nbrs],
                "lvl": [x["lvl"] for x in nbrs], "kl": [x["kl"] for x in nbrs]},
        "check": check, "results": results,
    }


def build_html(payload: dict) -> str:
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    # a JSON string cannot end the script element early
    data = data.replace("</", "<\\/")
    return TEMPLATE.replace("/*__ATLAS_DATA__*/null", data)


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>sparse-som · Molecular atlas: SOM, PCA and UMAP compared (ChEMBL_37)</title>
<style>
  :root {
    --page: #f9f9f9; --surface: #ffffff; --border: #e2e2e2; --grid: #e7e7e7;
    --ink: #191919; --ink2: #666666; --accent: #257de0;
    --good: #0aac23; --bad: #dc3c3d; --tie: #8a8a8a; --cand: #f2a600;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--page); color: var(--ink); line-height: 1.45; font-size: 14px; }
  header { background: var(--surface); border-bottom: 1px solid var(--border); padding: 14px 22px; }
  header h1 { margin: 0 0 4px; font-size: 1.25rem; }
  header p { margin: 0; color: var(--ink2); font-size: 0.88rem; max-width: 1150px; }
  .wrap { max-width: 1440px; margin: 0 auto; padding: 14px 18px 30px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; margin-bottom: 12px; }
  .toolbar label { font-size: 0.8rem; color: var(--ink2); font-weight: 600; }
  select, input[type=search] { padding: 5px 8px; border: 1px solid var(--border); border-radius: 6px;
    font-size: 0.85rem; background: #fff; color: var(--ink); }
  input[type=search] { min-width: 240px; }
  .msg { font-size: 0.8rem; color: var(--ink2); min-height: 1.1em; }
  .panels { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 980px) { .panels { grid-template-columns: 1fr; } }
  .panel-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
  .panel-head .info { font-size: 0.78rem; color: var(--ink2); text-align: right; }
  canvas.view { width: 100%; height: 420px; display: block; cursor: crosshair; border-radius: 6px; background: #fff; }
  .legend { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; font-size: 0.78rem; color: var(--ink2); margin-top: 8px; }
  .legend .bar { width: 140px; height: 9px; border-radius: 4px; display: inline-block; vertical-align: middle; margin: 0 4px; }
  .sw { display: inline-block; width: 10px; height: 10px; border-radius: 50%; vertical-align: -1px; margin-right: 3px; }
  .ring { display: inline-block; width: 11px; height: 11px; border-radius: 50%; border: 2px solid; vertical-align: -2px; margin-right: 3px; }
  #tip { position: fixed; pointer-events: none; background: #191919; color: #efefef; font-size: 0.76rem;
         padding: 4px 7px; border-radius: 5px; display: none; z-index: 10; max-width: 320px; }
  .detail { margin-top: 14px; display: grid; grid-template-columns: 300px 1fr; gap: 16px; }
  @media (max-width: 980px) { .detail { grid-template-columns: 1fr; } }
  .structure { border: 1px solid var(--border); border-radius: 8px; min-height: 160px; display: flex;
               align-items: center; justify-content: center; background: #fcfcfc; }
  .structure img { max-width: 100%; }
  .props { font-size: 0.83rem; margin-top: 8px; }
  .props div { margin: 2px 0; }
  .tag { display: inline-block; font-size: 0.74rem; font-weight: 600; padding: 2px 8px; border-radius: 999px; }
  .tag.ref { background: #e8f1fc; color: #1b64be; }
  .tag.qry { background: #191919; color: #fff; }
  h2 { font-size: 1.05rem; margin: 0 0 6px; }
  h3 { font-size: 0.92rem; margin: 14px 0 6px; }
  table { border-collapse: collapse; width: 100%; font-size: 0.82rem; }
  th, td { padding: 5px 8px; border-bottom: 1px solid var(--grid); text-align: right; white-space: nowrap; }
  th:first-child, td:first-child, td.l, th.l { text-align: left; }
  th { background: #f3f3f3; font-weight: 600; }
  td.wrap { white-space: normal; min-width: 220px; text-align: left; }
  td.name { max-width: 230px; overflow: hidden; text-overflow: ellipsis; text-align: left; }
  .thumb { width: 84px; height: 60px; }
  .st { font-weight: 700; }
  .st.found { color: #006c10; } .st.missed { color: var(--bad); } .st.spare { color: var(--tie); }
  .pills { display: flex; flex-wrap: wrap; gap: 5px; }
  .pill { border: 1px solid var(--border); background: #fff; border-radius: 6px; padding: 3px 8px;
          font-size: 0.76rem; cursor: pointer; }
  .pill.q { border-color: #191919; }
  .pill.sel { background: #191919; color: #fff; }
  .note { font-size: 0.8rem; color: var(--ink2); margin: 6px 0; }
  details summary { cursor: pointer; font-size: 0.82rem; font-weight: 600; margin: 4px 0; }
  .results { margin-top: 16px; }
  .scroll { overflow-x: auto; }
  svg.chart text { font-size: 11px; fill: #666666; }
  a { color: var(--accent); }
  code { font-size: 0.8rem; }
</style>
</head>
<body>
<header>
  <h1>Molecular fingerprint atlas — SOM, PCA and UMAP views of the same molecules</h1>
  <p id="subtitle"></p>
</header>
<div class="wrap">
  <div class="card">
    <div class="toolbar">
      <input id="search" type="search" placeholder="Search a drug name or ChEMBL ID (references and queries)…" aria-label="Search">
      <label for="color">Color</label>
      <select id="color">
        <option value="mw">Molecular weight</option>
        <option value="phase">Max clinical phase</option>
        <option value="set">Reference / query</option>
      </select>
      <label for="radius">SOM radius r</label>
      <select id="radius"></select>
      <label for="kSel">Neighbors k</label>
      <select id="kSel"></select>
      <label for="somShade">SOM cells</label>
      <select id="somShade">
        <option value="none">plain</option>
        <option value="umat">U-matrix</option>
      </select>
    </div>
    <div class="msg" id="msg"></div>
    <div class="panels">
      <div><div class="panel-head"><select id="view0" aria-label="Left view"></select><span class="info" id="info0"></span></div>
        <canvas class="view" id="cv0"></canvas></div>
      <div><div class="panel-head"><select id="view1" aria-label="Right view"></select><span class="info" id="info1"></span></div>
        <canvas class="view" id="cv1"></canvas></div>
    </div>
    <div class="legend" id="legend"></div>
    <div class="detail">
      <div>
        <div class="structure" id="structure"></div>
        <div class="props" id="props"></div>
      </div>
      <div id="sel"></div>
    </div>
  </div>
  <div class="card results">
    <h2>Budget-matched retrieval on the held-out queries</h2>
    <p class="note" id="protocol"></p>
    <div class="toolbar"><label for="curveK">Curve</label><select id="curveK"></select></div>
    <div id="curve"></div>
    <div class="scroll"><table id="mainTable"></table></div>
    <h3>Cost</h3>
    <div class="scroll"><table id="costTable"></table></div>
    <p class="note" id="costNote"></p>
    <h3>Controls of the reference SOM (seed <span id="refSeed"></span>)</h3>
    <div class="scroll"><table id="ctlTable"></table></div>
    <p class="note" id="prov"></p>
  </div>
</div>
<div id="tip"></div>
<script>
const A = /*__ATLAS_DATA__*/null;
const M = A.mols, N = M.id.length, NR = A.n_ref, H = A.grid.height, W = A.grid.width;
const VIEWS = A.views, VK = Object.fromEntries(VIEWS.map(v => [v.key, v]));
const ESC = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"};
const esc = s => String(s).replace(/[&<>"']/g, c => ESC[c]);
const $ = id => document.getElementById(id);

// ---------- candidates and recall (the rules of comparison.py) ----------
const refsByUnit = Array.from({length: H * W}, () => []);
const allByUnit = Array.from({length: H * W}, () => []);
for (let i = 0; i < N; i++) { allByUnit[A.som_unit[i]].push(i); if (i < NR) refsByUnit[A.som_unit[i]].push(i); }

function torusCells(u, r) {
  const y = Math.floor(u / W), x = u % W, rows = new Set(), cols = new Set();
  for (let d = -r; d <= r; d++) { rows.add(((y + d) % H + H) % H); cols.add(((x + d) % W + W) % W); }
  const out = [];
  for (const ny of rows) for (const nx of cols) out.push(ny * W + nx);
  return out.sort((a, b) => a - b);
}
function somCands(i, r) {
  const out = [];
  for (const c of torusCells(A.som_unit[i], r)) for (const j of refsByUnit[c]) if (j !== i) out.push(j);
  return out.sort((a, b) => a - b);
}
const rankCache = new Map();
function rank2d(key, i) {
  const ck = key + ":" + i;
  if (rankCache.has(ck)) return rankCache.get(ck);
  const xy = VK[key].xy, zx = xy[2 * i], zy = xy[2 * i + 1], d = new Float64Array(NR), idx = [];
  for (let j = 0; j < NR; j++) { const dx = xy[2 * j] - zx, dy = xy[2 * j + 1] - zy; d[j] = dx * dx + dy * dy; if (j !== i) idx.push(j); }
  idx.sort((a, b) => d[a] - d[b] || a - b);
  if (rankCache.size > 4000) rankCache.clear();
  rankCache.set(ck, idx);
  return idx;
}
function candidates(key, i, r) {
  const som = somCands(i, r);
  return key === "som" ? som : rank2d(key, i).slice(0, som.length);
}
// true neighbors of molecule i at k: A = strictly above the k-th similarity, B = tied with it
function truth(i, k) {
  const ki = A.ks.indexOf(k), kl = A.nbr.kl[i][ki], idx = A.nbr.idx[i], lvl = A.nbr.lvl[i], sim = A.nbr.sim[i];
  const above = [], tied = [];
  for (let t = 0; t < idx.length; t++) {
    if (lvl[t] < kl) above.push({j: idx[t], sim: sim[t]});
    else if (lvl[t] === kl) tied.push({j: idx[t], sim: sim[t]});
  }
  return {above, tied};
}
function score(i, k, candSet) {
  const {above, tied} = truth(i, k), need = k - above.length;
  const a = above.filter(n => candSet.has(n.j)).length, b = tied.filter(n => candSet.has(n.j)).length;
  return {hits: a + Math.min(b, need), above, tied, need, foundTied: b};
}
window.atlasSelfCheck = function () {
  let compared = 0, mismatches = 0;
  for (const key of Object.keys(A.check)) for (const r of A.radii) A.ks.forEach((k, ki) => {
    const ref = A.check[key][String(r)][ki];
    for (let q = 0; q < N - NR; q++) {
      const i = NR + q, got = score(i, k, new Set(candidates(key, i, r))).hits;
      compared++; if (got !== ref[q]) mismatches++;
    }
  });
  return {compared, mismatches};
};

// ---------- colors (same scales in every view) ----------
const MW_LO = A.results.color_scales.mw[0], MW_HI = A.results.color_scales.mw[1];
const SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
function lerpHex(a, b, t) {
  const p = h => [1, 3, 5].map(o => parseInt(h.slice(o, o + 2), 16));
  const x = p(a), y = p(b);
  return "rgb(" + x.map((v, n) => Math.round(v + (y[n] - v) * t)).join(",") + ")";
}
function seqColor(t) {
  t = Math.max(0, Math.min(1, t)) * (SEQ.length - 1);
  const n = Math.min(SEQ.length - 2, Math.floor(t));
  return lerpHex(SEQ[n], SEQ[n + 1], t - n);
}
const PHASE = {3: "#f47230", 4: "#257de0"};
function molColor(i) {
  const mode = $("color").value;
  if (mode === "mw") return seqColor((M.mw[i] - MW_LO) / (MW_HI - MW_LO));
  if (mode === "phase") return PHASE[M.phase[i]] || "#999999";
  return M.query[i] ? "#191919" : "#84b9f3";
}
function renderLegend() {
  const mode = $("color").value;
  let h = "";
  if (mode === "mw") h += `<span>Molecular weight</span><span>${MW_LO}</span><span class="bar" style="background:linear-gradient(90deg,${SEQ.join(",")})"></span><span>${MW_HI} Da (clamped)</span>`;
  else if (mode === "phase") h += `<span><span class="sw" style="background:${PHASE[3]}"></span>phase 3</span><span><span class="sw" style="background:${PHASE[4]}"></span>phase 4 (approved)</span>`;
  else h += `<span><span class="sw" style="background:#84b9f3"></span>reference</span><span><span class="ring" style="border-color:#191919"></span>held-out query</span>`;
  h += `<span>· filled dot = reference, ring = held-out query</span>`;
  h += `<span>· selected: <span class="ring" style="border-color:#191919;border-width:3px"></span></span>`;
  h += `<span><span class="ring" style="border-color:var(--good)"></span>true neighbor found</span>`;
  h += `<span><span class="ring" style="border-color:var(--bad)"></span>missed</span>`;
  h += `<span><span class="ring" style="border-color:var(--tie)"></span>tied, not needed</span>`;
  h += `<span>· candidates: <span class="ring" style="border-color:var(--cand)"></span>SOM cells / 2D budget circle</span>`;
  $("legend").innerHTML = h;
}

// ---------- state ----------
let selected = -1;
const panels = [0, 1].map(p => ({p, cv: $("cv" + p), sel: $("view" + p), geom: null}));
const R = () => +$("radius").value, K = () => +$("kSel").value;

function statusMap(i, key) {
  // status of every true neighbor of i for the candidates of view key
  if (i < 0) return null;
  const set = new Set(candidates(key, i, R())), s = score(i, K(), set), m = new Map();
  for (const n of s.above) m.set(n.j, set.has(n.j) ? "found" : "missed");
  const short = s.need - Math.min(s.foundTied, s.need);
  // a tie only offers a choice when it has more members than places
  const choice = s.tied.length > s.need;
  for (const n of s.tied) m.set(n.j, set.has(n.j) ? "found" : (short === 0 ? "spare" : choice ? "short" : "missed"));
  return {set, m, s, short};
}
const STC = {found: "#0aac23", missed: "#dc3c3d", short: "#dc3c3d", spare: "#8a8a8a"};

// ---------- drawing ----------
function setupCanvas(cv) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return {ctx, w, h};
}
function dot(ctx, x, y, r, i, alpha) {
  ctx.globalAlpha = alpha;
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
  if (M.query[i]) { ctx.fillStyle = "#ffffff"; ctx.fill(); ctx.lineWidth = Math.max(1, r * 0.55); ctx.strokeStyle = molColor(i); ctx.stroke(); }
  else { ctx.fillStyle = molColor(i); ctx.fill(); }
  ctx.globalAlpha = 1;
}
function ring(ctx, x, y, r, color, lw) {
  ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.lineWidth = lw; ctx.strokeStyle = color; ctx.stroke();
}
function drawSom(P) {
  const {ctx, w, h} = setupCanvas(P.cv), cs = Math.min(w / W, h / H), ox = (w - cs * W) / 2, oy = (h - cs * H) / 2;
  const pos = new Float64Array(2 * N), umin = Math.min(...A.umat), umax = Math.max(...A.umat), shade = $("somShade").value;
  for (let u = 0; u < H * W; u++) {
    const y = Math.floor(u / W), x = u % W, mem = allByUnit[u], n = Math.max(1, Math.ceil(Math.sqrt(mem.length)));
    const t = (A.umat[u] - umin) / (umax - umin || 1);
    ctx.fillStyle = shade === "umat" ? lerpHex("#ffffff", "#9a9a9a", t) : (refsByUnit[u].length ? "#fafafa" : "#f0f0f0");
    ctx.fillRect(ox + x * cs + 1, oy + y * cs + 1, cs - 2, cs - 2);
    const pitch = (cs - 4) / n;
    mem.forEach((i, t2) => {
      pos[2 * i] = ox + x * cs + 2 + (t2 % n + 0.5) * pitch;
      pos[2 * i + 1] = oy + y * cs + 2 + (Math.floor(t2 / n) + 0.5) * pitch;
    });
  }
  P.geom = {pos, cs, ox, oy, rad: Math.max(1.4, Math.min(4, (cs - 4) / 8 * 0.42))};
  const st = statusMap(selected, "som");
  const candCells = selected >= 0 ? new Set(torusCells(A.som_unit[selected], R())) : null;
  for (let i = 0; i < N; i++) {
    const alpha = candCells && !candCells.has(A.som_unit[i]) ? 0.35 : 1;
    const pitchR = Math.max(1.2, Math.min(P.geom.rad, (cs - 4) / Math.ceil(Math.sqrt(allByUnit[A.som_unit[i]].length)) * 0.42));
    dot(ctx, pos[2 * i], pos[2 * i + 1], pitchR, i, alpha);
  }
  if (candCells) {
    ctx.strokeStyle = "#f2a600"; ctx.lineWidth = 2;
    for (const u of candCells) { const y = Math.floor(u / W), x = u % W; ctx.strokeRect(ox + x * cs + 1, oy + y * cs + 1, cs - 2, cs - 2); }
    for (const [j, s] of st.m) ring(ctx, pos[2 * j], pos[2 * j + 1], 4.5, STC[s], 2);
    const u = A.som_unit[selected], y = Math.floor(u / W), x = u % W;
    ctx.strokeStyle = "#191919"; ctx.lineWidth = 2.5; ctx.strokeRect(ox + x * cs, oy + y * cs, cs, cs);
    ring(ctx, pos[2 * selected], pos[2 * selected + 1], 6, "#191919", 3);
  }
  const nc = candCells ? st.set.size : null;
  $("info" + P.p).textContent = selected >= 0 ? `cell (${Math.floor(A.som_unit[selected] / W)}, ${A.som_unit[selected] % W}) · r=${R()}: ${candCells.size} cells, ${nc} candidates` : `${H}×${W} toroidal grid`;
}
function drawScatter(P, key) {
  const {ctx, w, h} = setupCanvas(P.cv), xy = VK[key].xy, pad = 12;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < N; i++) { x0 = Math.min(x0, xy[2 * i]); x1 = Math.max(x1, xy[2 * i]); y0 = Math.min(y0, xy[2 * i + 1]); y1 = Math.max(y1, xy[2 * i + 1]); }
  const s = Math.min((w - 2 * pad) / (x1 - x0), (h - 2 * pad) / (y1 - y0));
  const ox = (w - s * (x1 - x0)) / 2, oy = (h - s * (y1 - y0)) / 2;
  const pos = new Float64Array(2 * N);
  for (let i = 0; i < N; i++) { pos[2 * i] = ox + (xy[2 * i] - x0) * s; pos[2 * i + 1] = h - (oy + (xy[2 * i + 1] - y0) * s); }
  P.geom = {pos};
  const st = statusMap(selected, key);
  for (let i = 0; i < N; i++) dot(ctx, pos[2 * i], pos[2 * i + 1], 2.6, i, st && !st.set.has(i) && i !== selected ? 0.3 : 1);
  if (st) {
    const c = candidates(key, selected, R());
    if (c.length) {
      const last = c[c.length - 1], rr = Math.hypot(pos[2 * last] - pos[2 * selected], pos[2 * last + 1] - pos[2 * selected + 1]);
      ctx.setLineDash([5, 4]); ring(ctx, pos[2 * selected], pos[2 * selected + 1], rr + 3, "#f2a600", 2); ctx.setLineDash([]);
    }
    for (const [j, sx] of st.m) ring(ctx, pos[2 * j], pos[2 * j + 1], 5, STC[sx], 2);
    ring(ctx, pos[2 * selected], pos[2 * selected + 1], 7, "#191919", 3);
  }
  $("info" + P.p).textContent = selected >= 0 ? `${st.set.size} nearest references in 2D (SOM budget at r=${R()})` : VK[key].note || "";
}
function drawPanel(P) { const key = P.sel.value; if (key === "som") drawSom(P); else drawScatter(P, key); }
function drawAll() { panels.forEach(drawPanel); }

function nearestAt(P, mx, my) {
  if (!P.geom) return -1;
  let best = -1, bd = 64;
  for (let i = 0; i < N; i++) { const dx = P.geom.pos[2 * i] - mx, dy = P.geom.pos[2 * i + 1] - my, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = i; } }
  if (best < 0 && P.sel.value === "som") {
    const g = P.geom, x = Math.floor((mx - g.ox) / g.cs), y = Math.floor((my - g.oy) / g.cs);
    if (x >= 0 && x < W && y >= 0 && y < H && allByUnit[y * W + x].length) best = allByUnit[y * W + x][0];
  }
  return best;
}

// ---------- selection panel ----------
const fmtR = (h, k) => (100 * h / k).toFixed(0) + "%";
function img(i, cls) { return `<img ${cls ? `class="${cls}"` : ""} loading="lazy" alt="${esc(M.name[i])}" src="mol/${encodeURIComponent(M.id[i])}.svg">`; }
function selectMol(i, why) {
  selected = i;
  if (why) $("msg").textContent = why;
  drawAll(); renderSelection();
}
window.selectMol = selectMol;
function renderSelection() {
  const i = selected;
  if (i < 0) { $("sel").innerHTML = '<p class="note">Select a molecule in either view, or search one.</p>'; $("structure").innerHTML = ""; $("props").innerHTML = ""; return; }
  const isQ = !!M.query[i], u = A.som_unit[i], k = K(), r = R();
  $("structure").innerHTML = img(i);
  $("props").innerHTML = `
    <div><strong>${esc(M.name[i])}</strong></div>
    <div><a href="https://www.ebi.ac.uk/chembl/compound_report_card/${encodeURIComponent(M.id[i])}/" target="_blank" rel="noopener">${esc(M.id[i])}</a>
      · <span class="tag ${isQ ? "qry" : "ref"}">${isQ ? "held-out query" : "reference"}</span></div>
    <div>MW ${M.mw[i]} · logP ${M.logp[i]} · max phase ${M.phase[i]} · ${M.n_bits[i]} bits on</div>
    <div>SOM cell (${Math.floor(u / W)}, ${u % W}), ${refsByUnit[u].length} references${isQ ? "" : " including this one"}</div>`;
  const keys = VIEWS.map(v => v.key), maps = Object.fromEntries(keys.map(key => [key, statusMap(i, key)]));
  let h = isQ
    ? `<p class="note">Held-out query: never seen by the SOM, PCA or UMAP fits. Its scores below enter the evaluation.</p>`
    : `<p class="note"><strong>Descriptive inspection</strong>: this reference was used to fit every view. It is left out of its own neighbors and candidates; the evaluation uses the held-out queries only.</p>`;
  h += `<table><thead><tr><th class="l">View</th><th>Candidates</th>${A.ks.map(kk => `<th>Recall@${kk}</th>`).join("")}</tr></thead><tbody>`;
  for (const key of keys) {
    const set = maps[key].set;
    h += `<tr><td>${esc(VK[key].label)}</td><td>${set.size}</td>${A.ks.map(kk => `<td>${fmtR(score(i, kk, set).hits, kk)}</td>`).join("")}</tr>`;
  }
  h += `</tbody></table><p class="note">SOM: the references in the cells within distance r=${r} of this molecule's cell (wrapping around the torus). PCA and UMAP: as many references as the SOM gives, the nearest in that 2D view.</p>`;
  const s = maps.som.s;
  h += `<h3>The ${k} nearest references by exact Tanimoto</h3>`;
  if (s.tied.length > s.need) h += `<p class="note">${s.tied.length} references are tied with the ${k}-th similarity (${s.tied[0].sim}) for ${s.need} place${s.need > 1 ? "s" : ""}: any ${s.need} of them complete${s.need > 1 ? "" : "s"} the ${k} nearest, so an unchosen tied molecule is not a miss while enough of them are found.</p>`;
  h += `<div class="scroll"><table><thead><tr><th class="l">Structure</th><th class="l">Molecule</th><th>Tanimoto</th>${keys.map(key => `<th>${esc(VK[key].short)}</th>`).join("")}</tr></thead><tbody>`;
  const SYM = {found: "✓ found", missed: "✗ missed", spare: "– tied, not needed"};
  const label = (key, st) => st === "short" ? `✗ tied, ${maps[key].short} place${maps[key].short > 1 ? "s" : ""} unfilled` : SYM[st];
  for (const n of s.above.concat(s.tied)) {
    h += `<tr><td class="l">${img(n.j, "thumb")}</td><td class="name"><a href="#" onclick="selectMol(${n.j});return false">${esc(M.name[n.j])}</a><br><small>${esc(M.id[n.j])}${s.tied.includes(n) ? " · tied" : ""}</small></td><td>${n.sim.toFixed(3)}</td>` +
      keys.map(key => { const st = maps[key].m.get(n.j); return `<td><span class="st ${st === "short" ? "missed" : st}">${label(key, st)}</span></td>`; }).join("") + `</tr>`;
  }
  h += `</tbody></table></div>`;
  h += `<h3>Candidates of each view (most similar first)</h3>`;
  for (const key of keys) {
    const c = [...maps[key].set], simOf = new Map(A.nbr.idx[i].map((j, t) => [j, A.nbr.sim[i][t]]));
    c.sort((a, b) => (simOf.get(b) ?? -1) - (simOf.get(a) ?? -1) || a - b);
    h += `<details><summary>${esc(VK[key].label)} — ${c.length} candidates, ${maps[key].s.hits} of ${k} true neighbors</summary><div class="pills">` +
      c.slice(0, 60).map(j => `<span class="pill${M.query[j] ? " q" : ""}" onclick="selectMol(${j})">${esc(M.name[j])}${simOf.has(j) ? ` · <strong>${simOf.get(j).toFixed(2)}</strong>` : ""}</span>`).join("") +
      (c.length > 60 ? `<span class="note">… and ${c.length - 60} more (only true neighbors show their similarity)</span>` : "") + `</div></details>`;
  }
  h += `<h3>All molecules in SOM cell (${Math.floor(u / W)}, ${u % W})</h3><div class="pills">` +
    allByUnit[u].map(j => `<span class="pill${M.query[j] ? " q" : ""}${j === i ? " sel" : ""}" onclick="selectMol(${j})" title="${esc(M.id[j])}">${esc(M.name[j])}</span>`).join("") + `</div>`;
  $("sel").innerHTML = h;
}

// ---------- results ----------
function renderResults() {
  const res = A.results, ks = A.ks, ck = +$("curveK").value;
  $("protocol").innerHTML = res.protocol_html;
  // curve: recall@k against the candidate budget (share of the library, log scale)
  const w = Math.min(860, $("curve").clientWidth || 860), h = 300, ml = 46, mr = 150, mt = 10, mb = 38;
  const xs = v => Math.log10(v), X0 = xs(res.curve.x_min_pct), X1 = xs(100);
  const px = v => ml + (xs(v) - X0) / (X1 - X0) * (w - ml - mr), py = v => mt + (1 - v / 100) * (h - mt - mb);
  let g = `<svg class="chart" width="${w}" height="${h}" role="img" aria-label="Recall against candidate budget">`;
  for (const t of [0, 20, 40, 60, 80, 100]) g += `<line x1="${ml}" x2="${w - mr}" y1="${py(t)}" y2="${py(t)}" stroke="#e7e7e7"/><text x="${ml - 6}" y="${py(t) + 4}" text-anchor="end">${t}%</text>`;
  for (const t of [0.1, 0.3, 1, 3, 10, 30, 100]) if (t >= res.curve.x_min_pct) g += `<line x1="${px(t)}" x2="${px(t)}" y1="${mt}" y2="${h - mb}" stroke="#e7e7e7"/><text x="${px(t)}" y="${h - mb + 14}" text-anchor="middle">${t}%</text>`;
  g += `<text x="${(ml + w - mr) / 2}" y="${h - 6}" text-anchor="middle">candidates (share of the ${res.n_reference} references, log scale)</text>`;
  const series = res.curve.series;
  series.forEach(sr => {
    const pts = sr.points.filter(p => p.x_pct >= res.curve.x_min_pct).map(p => [px(p.x_pct), py(p["recall@" + ck])]);
    if (sr.line) g += `<polyline fill="none" stroke="${sr.color}" stroke-width="2" points="${pts.map(p => p.join(",")).join(" ")}"/>`;
    sr.points.forEach((p, n) => { if (p.x_pct < res.curve.x_min_pct) return;
      g += `<circle cx="${px(p.x_pct)}" cy="${py(p["recall@" + ck])}" r="${sr.marker ? 4.5 : 2.5}" fill="${sr.color}" stroke="#fff" stroke-width="1.5"><title>${esc(sr.label)}: ${p.label ? esc(p.label) + ", " : ""}${p.x_pct.toFixed(2)}% of the library, recall@${ck} ${p["recall@" + ck].toFixed(1)}%</title></circle>`; });
  });
  series.forEach((sr, n) => { g += `<circle cx="${w - mr + 14}" cy="${mt + 10 + n * 18}" r="5" fill="${sr.color}"/><text x="${w - mr + 24}" y="${mt + 14 + n * 18}" style="fill:#191919">${esc(sr.label)}</text>`; });
  g += `</svg>`;
  $("curve").innerHTML = g;
  // main table
  const cell = v => `${v.mean.toFixed(1)} <small style="color:#666">[${v.min.toFixed(1)}–${v.max.toFixed(1)}]</small>`;
  let t = `<thead><tr><th class="l">r</th><th class="l">View</th><th>Mean cands</th><th>Median</th><th>p10–p90</th>${ks.map(k => `<th>Recall@${k} (%)</th>`).join("")}<th class="l">Runs</th></tr></thead><tbody>`;
  for (const row of res.table) t += `<tr><td class="l">${row.radius}</td><td class="l">${esc(row.label)}</td><td>${row.candidates.mean.toFixed(1)}</td><td>${row.candidates.median}</td><td>${row.candidates.p10}–${row.candidates.p90}</td>${ks.map(k => `<td>${cell(row["recall@" + k])}</td>`).join("")}<td class="l"><small>${esc(row.runs)}</small></td></tr>`;
  $("mainTable").innerHTML = t + "</tbody>";
  let c = `<thead><tr><th class="l">View</th><th>Build</th><th>Queries (${res.n_queries})</th><th>First call / JIT</th><th>Peak RSS</th><th class="l">Scope</th></tr></thead><tbody>`;
  for (const row of res.cost) c += `<tr><td class="l">${esc(row.label)}</td><td>${esc(row.build)}</td><td>${esc(row.queries)}</td><td>${esc(row.first_call)}</td><td>${esc(row.rss)}</td><td class="wrap"><small>${esc(row.scope)}</small></td></tr>`;
  $("costTable").innerHTML = c + "</tbody>";
  $("costNote").innerHTML = res.cost_note_html;
  $("refSeed").textContent = res.reference_som_seed;
  let ct = `<thead><tr><th class="l">Strategy</th><th>Mean cands</th><th>Median</th>${ks.map(k => `<th>Recall@${k} (%)</th>`).join("")}</tr></thead><tbody>`;
  for (const row of res.controls) ct += `<tr><td class="l">${esc(row.label)}</td><td>${row.mean_candidates}</td><td>${row.median_candidates}</td>${ks.map(k => `<td>${row["recall@" + k]}</td>`).join("")}</tr>`;
  $("ctlTable").innerHTML = ct + "</tbody>";
  $("prov").innerHTML = res.provenance_html;
}

// ---------- wiring ----------
$("subtitle").textContent = A.meta.subtitle;
A.radii.forEach(r => $("radius").add(new Option(`${r} (${(2 * r + 1) ** 2} cells)`, r)));
$("radius").value = A.meta.default_radius;
A.ks.forEach(k => { $("kSel").add(new Option(k, k)); $("curveK").add(new Option(`recall@${k}`, k)); });
$("kSel").value = A.ks[A.ks.length - 1]; $("curveK").value = A.ks[A.ks.length - 1];
panels.forEach((P, p) => {
  VIEWS.forEach(v => P.sel.add(new Option(v.label, v.key)));
  P.sel.value = A.meta.default_views[p];
  P.sel.addEventListener("change", () => drawPanel(P));
  P.cv.addEventListener("click", e => { const b = P.cv.getBoundingClientRect(), i = nearestAt(P, e.clientX - b.left, e.clientY - b.top); if (i >= 0) selectMol(i, `Selected ${M.name[i]} (${M.id[i]}) in the ${VK[P.sel.value].short} view`); });
  P.cv.addEventListener("mousemove", e => {
    const b = P.cv.getBoundingClientRect(), i = nearestAt(P, e.clientX - b.left, e.clientY - b.top), tip = $("tip");
    if (i < 0) { tip.style.display = "none"; return; }
    tip.textContent = `${M.name[i]} (${M.id[i]}) · ${M.query[i] ? "query" : "reference"} · MW ${M.mw[i]} · phase ${M.phase[i]}`;
    tip.style.left = (e.clientX + 12) + "px"; tip.style.top = (e.clientY + 12) + "px"; tip.style.display = "block";
  });
  P.cv.addEventListener("mouseleave", () => { $("tip").style.display = "none"; });
});
for (const id of ["color", "somShade"]) $(id).addEventListener("change", () => { renderLegend(); drawAll(); });
for (const id of ["radius", "kSel"]) $(id).addEventListener("change", () => { drawAll(); renderSelection(); });
$("curveK").addEventListener("change", renderResults);
$("search").addEventListener("input", e => {
  const q = e.target.value.trim().toLowerCase();
  if (!q) { $("msg").textContent = ""; return; }
  const pick = f => { const out = []; for (let i = 0; i < N; i++) if (f(M.id[i].toLowerCase()) || f(M.name[i].toLowerCase())) out.push(i); return out; };
  let hits = pick(t => t === q);
  if (!hits.length) hits = pick(t => t.startsWith(q));
  if (!hits.length) hits = pick(t => t.includes(q));
  if (!hits.length) { $("msg").textContent = "No matching molecule."; return; }
  const i = hits[0];
  selectMol(i, `Found ${M.name[i]} (${M.id[i]}), ${M.query[i] ? "held-out query" : "reference"}` + (hits.length > 1 ? ` — first of ${hits.length} matches` : ""));
});
window.addEventListener("resize", drawAll);
renderLegend();
const start = M.id.indexOf(A.meta.default_molecule);
selectMol(start >= 0 ? start : NR, "");
renderResults();
</script>
</body>
</html>
"""
