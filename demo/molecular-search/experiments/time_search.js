// Times the page's search engine (search_core.js) on a built catalogue, in Node.
//
//     node demo/molecular-search/experiments/time_search.js <site dir> [k]
//
// Every molecule of the catalogue is searched once (k = 10 by default); prints
// JSON: the molecule count, the decode time and the per-search times.
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const SearchCore = require(path.join(__dirname, "..", "search_core.js"));

const dir = process.argv[2];
const k = +(process.argv[3] || 10);
const ctx = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(dir, "catalogue.js"), "utf8"), ctx);
const data = ctx.window.SEARCH_CATALOGUE;
let t = process.hrtime.bigint();
const cat = SearchCore.makeCatalogue(data);
const decodeMs = Number(process.hrtime.bigint() - t) / 1e6;
for (let q = 0; q < Math.min(cat.n, 200); q++) SearchCore.search(cat, q, { k }); // warm-up
const times = [];
let checksum = 0;
for (let q = 0; q < cat.n; q++) {
  t = process.hrtime.bigint();
  const r = SearchCore.search(cat, q, { k });
  times.push(Number(process.hrtime.bigint() - t) / 1e6);
  checksum += r.results.length;
}
times.sort((a, b) => a - b);
const at = p => +times[Math.min(times.length - 1, Math.floor(p * times.length))].toFixed(3);
console.log(JSON.stringify({ molecules: cat.n, k, decode_ms: +decodeMs.toFixed(1), results: checksum,
  search_ms: { median: at(0.5), p90: at(0.9), max: +times[times.length - 1].toFixed(3),
               mean: +(times.reduce((a, b) => a + b, 0) / times.length).toFixed(3) },
  node: process.version }));
