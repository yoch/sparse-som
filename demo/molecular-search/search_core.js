// Exact similarity search over a catalogue of binary fingerprints.
//
// Used by the page (as the global SearchCore) and by the Node tests
// (require("./search_core.js")). No dependency, no index: every search
// compares the selected molecule with every other molecule of the catalogue.
//
// Contract of search(cat, q, {k, min}):
// - eligible: every molecule of the catalogue except the entry q itself;
//   molecules with fingerprints identical to q's are kept (score 1);
// - score: Tanimoto = |A ∩ B| / |A ∪ B| on the on-bits, compared unrounded
//   (0 when both fingerprints are empty);
// - order: decreasing score, then ChEMBL ID in increasing code-unit order;
// - min (optional) is a filter: only scores >= min are kept;
// - keep (optional) is a filter on the other molecule, j => true to keep it
//   (descriptor ranges, same computed scaffold): it narrows the eligible
//   molecules and never changes a score;
// - the first k of that order are returned; `tiedBeyond` counts the
//   molecules left out with a score equal to the last one returned, so the
//   page can say that the ID order decided between them.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.SearchCore = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

  function decodeBase64(b64) {
    if (typeof atob === "function") {
      const bin = atob(b64), out = new Uint8Array(bin.length);
      for (let t = 0; t < bin.length; t++) out[t] = bin.charCodeAt(t);
      return out;
    }
    return new Uint8Array(Buffer.from(b64, "base64"));
  }

  // data: {ids, n_bits, fp (base64 of the concatenated on-bits, uint16 little-endian), fp_bits}
  function makeCatalogue(data) {
    const errors = [];
    const ids = Array.isArray(data && data.ids) ? data.ids : null;
    const counts = Array.isArray(data && data.n_bits) ? data.n_bits : null;
    const nBits = data && Number.isInteger(data.fp_bits) && data.fp_bits > 0 ? data.fp_bits : 0;
    if (!ids || !counts || typeof data.fp !== "string" || !nBits) throw new Error("catalogue data is missing ids, n_bits, fp or fp_bits");
    if (ids.length !== counts.length) throw new Error(`${ids.length} IDs for ${counts.length} bit counts`);
    const index = new Map();
    ids.forEach((id, i) => {
      if (typeof id !== "string" || !id) errors.push(`entry ${i}: invalid ID`);
      else if (index.has(id)) errors.push(`duplicate ID ${id}`);
      else index.set(id, i);
    });
    const off = new Int32Array(ids.length + 1);
    counts.forEach((c, i) => {
      if (!Number.isInteger(c) || c < 0) errors.push(`entry ${i}: invalid bit count`);
      off[i + 1] = off[i] + (Number.isInteger(c) && c > 0 ? c : 0);
    });
    const raw = decodeBase64(data.fp);
    if (raw.length !== 2 * off[ids.length]) throw new Error(`fingerprint data holds ${raw.length >> 1} bits, the counts say ${off[ids.length]}`);
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength), bits = new Uint16Array(off[ids.length]);
    for (let t = 0; t < bits.length; t++) bits[t] = dv.getUint16(2 * t, true);
    for (let i = 0; i < ids.length; i++)
      for (let t = off[i]; t < off[i + 1]; t++)
        if (bits[t] >= nBits || (t > off[i] && bits[t] <= bits[t - 1])) { errors.push(`entry ${ids[i]}: on-bits not increasing within [0, ${nBits})`); break; }
    if (errors.length) throw new Error(errors.slice(0, 5).join("; ") + (errors.length > 5 ? ` (and ${errors.length - 5} more)` : ""));
    return { ids, index, off, bits, nBits, n: ids.length, count: i => off[i + 1] - off[i] };
  }

  // the size of the intersection of q's on-bits with every molecule's
  function intersections(cat, q) {
    const mark = new Uint8Array(cat.nBits), inter = new Int32Array(cat.n), { off, bits } = cat;
    for (let t = off[q]; t < off[q + 1]; t++) mark[bits[t]] = 1;
    for (let j = 0; j < cat.n; j++) {
      let c = 0;
      for (let t = off[j]; t < off[j + 1]; t++) c += mark[bits[t]];
      inter[j] = c;
    }
    return inter;
  }

  function tanimoto(cat, i, j) {
    let a = cat.off[i], b = cat.off[j], c = 0;
    const ae = cat.off[i + 1], be = cat.off[j + 1];
    while (a < ae && b < be) { const x = cat.bits[a], y = cat.bits[b]; if (x === y) { c++; a++; b++; } else if (x < y) a++; else b++; }
    const u = cat.count(i) + cat.count(j) - c;
    return u ? c / u : 0;
  }

  function search(cat, q, opts) {
    const k = opts && opts.k, min = opts && opts.min != null ? opts.min : null, keepFn = opts && opts.keep ? opts.keep : null;
    if (!Number.isInteger(q) || q < 0 || q >= cat.n) throw new Error("the selected molecule is not in the catalogue");
    if (!Number.isInteger(k) || k < 1) throw new Error("k must be a positive integer");
    if (min !== null && !(typeof min === "number" && min >= 0 && min <= 1)) throw new Error("the minimum score must be a number from 0 to 1");
    const t0 = now();
    const inter = intersections(cat, q), nq = cat.count(q), score = new Float64Array(cat.n);
    for (let j = 0; j < cat.n; j++) { const u = nq + cat.count(j) - inter[j]; score[j] = u ? inter[j] / u : 0; }
    const t1 = now();
    const keep = [];
    let best = -1, filtered = 0;
    for (let j = 0; j < cat.n; j++) {
      if (j === q) continue;
      if (keepFn && !keepFn(j)) continue;
      filtered++;
      if (score[j] > best) best = score[j];
      if (min === null || score[j] >= min) keep.push(j);
    }
    const ids = cat.ids;
    keep.sort((a, b) => score[b] - score[a] || (ids[a] < ids[b] ? -1 : ids[a] > ids[b] ? 1 : 0));
    const top = keep.slice(0, k);
    let tiedBeyond = 0;
    if (top.length === k) { const last = score[top[k - 1]]; for (let t = k; t < keep.length && score[keep[t]] === last; t++) tiedBeyond++; }
    const t2 = now();
    return {
      q, k, min, eligible: cat.n - 1, afterFilters: filtered, passing: keep.length, best: filtered ? best : null, tiedBeyond,
      results: top.map(j => ({ j, id: ids[j], score: score[j], inter: inter[j], union: nq + cat.count(j) - inter[j],
        identical: inter[j] === nq && nq === cat.count(j) })),
      ms: { scores: t1 - t0, select_sort: t2 - t1 },
    };
  }

  return { makeCatalogue, search, tanimoto, intersections };
});
