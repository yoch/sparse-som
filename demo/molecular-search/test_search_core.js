// Tests of search_core.js on small catalogues whose answers are written by hand.
//   node --test demo/molecular-search/test_search_core.js
const test = require("node:test");
const assert = require("node:assert/strict");
const core = require("./search_core.js");

function encode(lists) {
  const flat = lists.flat(), buf = Buffer.alloc(2 * flat.length);
  flat.forEach((b, t) => buf.writeUInt16LE(b, 2 * t));
  return buf.toString("base64");
}
function cat(entries, fpBits = 16) {
  return core.makeCatalogue({ ids: entries.map(e => e[0]), n_bits: entries.map(e => e[1].length), fp: encode(entries.map(e => e[1])), fp_bits: fpBits });
}

const C = cat([
  ["CHEMBL5", [1, 2, 3, 4]],   // 0: the query
  ["CHEMBL3", [1, 2, 3, 4]],   // 1: identical fingerprint, other molecule
  ["CHEMBL9", [1, 2, 3]],      // 2: 3/4
  ["CHEMBL10", [1, 2, 3, 9]],  // 3: 3/5
  ["CHEMBL2", [1, 2, 3, 8]],   // 4: 3/5, tied with 3; "CHEMBL10" < "CHEMBL2" in code-unit order
  ["CHEMBL7", [10, 11]],       // 5: 0
  ["CHEMBL8", [1, 12]],        // 6: 1/5
]);

test("scores, exclusion of the entry itself, identical fingerprints kept", () => {
  const r = core.search(C, 0, { k: 10 });
  assert.equal(r.eligible, 6);
  assert.deepEqual(r.results.map(x => x.id), ["CHEMBL3", "CHEMBL9", "CHEMBL10", "CHEMBL2", "CHEMBL8", "CHEMBL7"]);
  assert.deepEqual(r.results.map(x => x.score), [1, 3 / 4, 3 / 5, 3 / 5, 1 / 5, 0]);
  assert.deepEqual(r.results.map(x => [x.inter, x.union]), [[4, 4], [3, 4], [3, 5], [3, 5], [1, 5], [0, 6]]);
  assert.equal(r.results[0].identical, true);
  assert.equal(r.results.some(x => x.j === 0), false);
});

test("the top-k boundary reports the ties it cut", () => {
  const r = core.search(C, 0, { k: 3 });
  assert.deepEqual(r.results.map(x => x.id), ["CHEMBL3", "CHEMBL9", "CHEMBL10"]);
  assert.equal(r.tiedBeyond, 1);
  assert.equal(core.search(C, 0, { k: 4 }).tiedBeyond, 0);
});

test("ties are broken by ChEMBL ID, whatever the catalogue order", () => {
  const D = cat([["CHEMBL5", [1, 2, 3, 4]], ["CHEMBL2", [1, 2, 3, 8]], ["CHEMBL10", [1, 2, 3, 9]]]);
  assert.deepEqual(core.search(D, 0, { k: 2 }).results.map(x => x.id), ["CHEMBL10", "CHEMBL2"]);
});

test("unrounded comparison: close scores keep their order", () => {
  // X: 50/101 = 0.49505, Y: 99/200 = 0.495; both display as 0.495
  const a = Array.from({ length: 100 }, (_, t) => t), extra = Array.from({ length: 100 }, (_, t) => 100 + t);
  const D = cat([["Q", a], ["A_Y", a.slice(0, 99).concat(extra)], ["B_X", a.slice(0, 50).concat([100])]], 256);
  const r = core.search(D, 0, { k: 2 });
  assert.deepEqual(r.results.map(x => x.id), ["B_X", "A_Y"]);
  assert.deepEqual(r.results.map(x => x.score), [50 / 101, 99 / 200]);
  assert.deepEqual(r.results.map(x => x.score.toFixed(3)), ["0.495", "0.495"]);
});

test("the minimum score is a filter; no result is reported, not hidden", () => {
  const r = core.search(C, 0, { k: 10, min: 0.6 });
  assert.deepEqual(r.results.map(x => x.id), ["CHEMBL3", "CHEMBL9", "CHEMBL10", "CHEMBL2"]);
  assert.equal(r.passing, 4);
  const none = core.search(C, 5, { k: 10, min: 0.9 });
  assert.equal(none.results.length, 0);
  assert.equal(none.passing, 0);
  assert.equal(none.best, 0);
});

test("k larger than the catalogue returns every eligible molecule", () => {
  assert.equal(core.search(C, 2, { k: 100 }).results.length, 6);
});

test("catalogues too small to search", () => {
  const one = cat([["A", [1]]]);
  const r = core.search(one, 0, { k: 5 });
  assert.equal(r.eligible, 0);
  assert.deepEqual(r.results, []);
  assert.equal(r.best, null);
  assert.throws(() => core.search(cat([]), 0, { k: 5 }), /not in the catalogue/);
});

test("invalid queries and parameters are refused", () => {
  assert.throws(() => core.search(C, 7, { k: 5 }), /not in the catalogue/);
  assert.throws(() => core.search(C, 0, { k: 0 }), /positive integer/);
  assert.throws(() => core.search(C, 0, { k: 2.5 }), /positive integer/);
  assert.throws(() => core.search(C, 0, { k: 5, min: 1.5 }), /from 0 to 1/);
  assert.throws(() => core.search(C, 0, { k: 5, min: NaN }), /from 0 to 1/);
});

test("missing or invalid catalogue data is refused", () => {
  assert.throws(() => core.makeCatalogue({}), /missing/);
  assert.throws(() => core.makeCatalogue({ ids: ["A", "B"], n_bits: [1], fp: encode([[1]]), fp_bits: 16 }), /IDs for/);
  assert.throws(() => core.makeCatalogue({ ids: ["A", "A"], n_bits: [1, 1], fp: encode([[1], [2]]), fp_bits: 16 }), /duplicate ID/);
  assert.throws(() => core.makeCatalogue({ ids: ["A"], n_bits: [2], fp: encode([[1]]), fp_bits: 16 }), /holds 1 bits/);
  assert.throws(() => core.makeCatalogue({ ids: ["A"], n_bits: [2], fp: encode([[3, 1]]), fp_bits: 16 }), /not increasing/);
  assert.throws(() => core.makeCatalogue({ ids: ["A"], n_bits: [1], fp: encode([[20]]), fp_bits: 16 }), /not increasing within/);
});

test("empty fingerprints score 0 and do not break the search", () => {
  const D = cat([["A", []], ["B", []], ["C", [1]]]);
  const r = core.search(D, 0, { k: 5 });
  assert.deepEqual(r.results.map(x => [x.id, x.score]), [["B", 0], ["C", 0]]);
  assert.equal(core.tanimoto(D, 0, 1), 0);
});

test("the merge-based tanimoto agrees with the search scores", () => {
  for (let q = 0; q < C.n; q++)
    for (const x of core.search(C, q, { k: 100 }).results) assert.equal(core.tanimoto(C, q, x.j), x.score);
});

test("a filter on the other molecule narrows the eligible set, not the scores", () => {
  const even = j => j % 2 === 0;
  const r = core.search(C, 0, { k: 10, keep: even });
  assert.deepEqual(r.results.map(x => x.id), ["CHEMBL9", "CHEMBL2", "CHEMBL8"]);
  assert.equal(r.eligible, 6);
  assert.equal(r.afterFilters, 3);
  const all = core.search(C, 0, { k: 10 });
  for (const x of r.results) assert.equal(x.score, all.results.find(y => y.j === x.j).score);
  const none = core.search(C, 0, { k: 10, keep: () => false });
  assert.equal(none.results.length, 0);
  assert.equal(none.afterFilters, 0);
  assert.equal(none.best, null);
});
