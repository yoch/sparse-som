// Browser check of the exact search page (Playwright, Chromium).
//
//   node browser_check.js <base URL> <output directory>
//
// <base URL> serves molecular-search/ and, for the links between the demos,
// molecular-atlas/ next to it (the layout of the Pages site). The check fails
// on any console error or violated rule, and writes
// <output directory>/search_check.json for search_oracle.py: the top 10 of
// every molecule of the catalogue as the page computes it, and timings.
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

const base = (process.argv[2] || "http://localhost:8766/").replace(/\/?$/, "/");
const outDir = process.argv[3] || ".";
const page_url = base + "molecular-search/index.html";
const failures = [];
const check = (ok, what) => { if (!ok) failures.push(what); console.log(`${ok ? "ok  " : "FAIL"} ${what}`); };

async function open(browser, url, viewport) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const errors = [];
  page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", e => errors.push(String(e)));
  page.on("requestfailed", r => errors.push("request failed: " + r.url()));
  await page.goto(url, { waitUntil: "load" });
  return { page, errors };
}
const rows = page => page.evaluate(() => document.querySelector("#resCard").hidden ? [] : [...document.querySelectorAll("#results tbody tr")].map(tr => ({
  j: +tr.dataset.mol, score: +tr.dataset.score, rank: +tr.cells[0].textContent, shown: tr.cells[3].textContent,
  bits: tr.cells[4].textContent, id: tr.cells[2].querySelector("small").textContent,
  identical: !!tr.querySelector(".badge"), links: [...tr.querySelectorAll(".actions a")].map(a => [a.textContent, a.getAttribute("href")]) })));
// wait until the page has rendered the search of this ID
const rendered = (page, id) => page.waitForFunction(id => location.hash.startsWith("#q=" + encodeURIComponent(id)) &&
  window.searchStats.last && window.searchStats.last.q === id, id);
const state = page => page.evaluate(() => ({ hash: location.hash, msg: document.querySelector("#msg").textContent,
  note: document.querySelector("#resNote").textContent, title: document.querySelector("#resTitle").textContent }));

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch();
  const report = {};
  const { page, errors } = await open(browser, page_url, { width: 1280, height: 900 });
  report.load = await page.evaluate(() => ({ ...window.searchStats, nav: performance.getEntriesByType("navigation")[0].toJSON() }));
  check(report.load.decode_ms >= 0, "catalogue decoded");

  // every molecule as a query, k = 10, in the page's own engine
  report.all = await page.evaluate(() => {
    const out = [], ms = { scores: 0, select_sort: 0 };
    for (let q = 0; q < cat.n; q++) {
      const r = SearchCore.search(cat, q, { k: 10 });
      ms.scores += r.ms.scores; ms.select_sort += r.ms.select_sort;
      out.push({ q, ids: r.results.map(x => x.id), scores: r.results.map(x => x.score), tiedBeyond: r.tiedBeyond });
    }
    return { results: out, ms_total: ms, n: out.length };
  });
  check(report.all.n === 3073, `the page searched with each of the ${report.all.n} molecules`);
  console.log(`     mean per search: scores ${(report.all.ms_total.scores / report.all.n).toFixed(3)} ms, selection and sort ${(report.all.ms_total.select_sort / report.all.n).toFixed(3)} ms`);

  // locate by name, keyboard
  await page.fill("#query", "imatinib");
  await page.keyboard.press("Enter");
  await rendered(page, "CHEMBL1642");
  let st = await state(page), r = await rows(page);
  check(st.hash === "#q=CHEMBL1642&k=10", "a name selects the molecule; the state is in the URL");
  check(/CHEMBL941 has the same standardized structure as CHEMBL1642/.test(st.msg), "a name merged by the deduplication leads to the kept entry, and says so");
  check(r.length === 10 && r.every((x, t) => t === 0 || r[t - 1].score >= x.score), "10 results by decreasing score");
  check(!r.some(x => x.id === "CHEMBL1642"), "the selected entry is not among its results");
  check(/all 3,072 other molecules/.test(st.note), "the note states the whole catalogue was compared");
  check(r.every(x => x.shown === x.score.toFixed(3)), "scores shown are the exact scores rounded to 3 decimals");
  check(r.every(x => x.links.some(l => l[0] === "Locate on the atlas" && l[1] === "../molecular-atlas/index.html#mol=" + x.id)), "each result links to its place on the atlas");
  const imatinib = r;
  await page.screenshot({ path: path.join(outDir, "search_desktop.png") });

  // results do not depend on how the molecule was reached
  const viaId = await open(browser, page_url + "#q=CHEMBL941&k=10", { width: 1280, height: 900 });
  check(await viaId.page.evaluate(() => location.hash) === "#q=CHEMBL1642&k=10", "a link with a merged ID is redirected to the kept entry");
  check(JSON.stringify(await rows(viaId.page)) === JSON.stringify(imatinib), "same ranking from a direct link");
  await viaId.page.close();

  // find the neighbors of a result, then go back
  const third = imatinib[2];
  await page.click(`tr[data-mol="${third.j}"] .actions a:first-child`);
  await rendered(page, third.id);
  r = await rows(page);
  check((await state(page)).title.includes(await page.evaluate(j => D.names[j], third.j)), "a result becomes the selected molecule");
  check(!r.some(x => x.id === third.id), "and is excluded from its own results");
  await page.goBack();
  await rendered(page, "CHEMBL1642");
  check(JSON.stringify(await rows(page)) === JSON.stringify(imatinib), "back returns to the same ranking");

  // k, the filter and its empty result
  await page.selectOption("#k", "50");
  r = await rows(page);
  check(r.length === 50 && (await state(page)).hash === "#q=CHEMBL1642&k=50", "k = 50 shows 50 results");
  const key = list => JSON.stringify(list.map(x => [x.j, x.score, x.rank]));
  check(key(r.slice(0, 10)) === key(imatinib), "the first 10 do not change with k");
  await page.fill("#min", "0.5"); await page.dispatchEvent("#min", "change");
  r = await rows(page);
  st = await state(page);
  check(r.every(x => x.score >= 0.5) && /Filter: score ≥ 0.5/.test(st.note), "the minimum score filters the results and says so");
  await page.fill("#min", "1"); await page.dispatchEvent("#min", "change");
  st = await state(page);
  check((await rows(page)).length === 0 && /No molecule reaches this score; the highest is/.test(st.note), "a filter with no result says so, with the highest score");
  await page.fill("#min", "2"); await page.dispatchEvent("#min", "change");
  check(/from 0 to 1/.test((await state(page)).msg), "an invalid filter is refused");
  await page.fill("#min", ""); await page.dispatchEvent("#min", "change");

  // identical fingerprints and ties at the boundary
  const special = await page.evaluate(() => {
    let ident = null, tie = null;
    for (let q = 0; q < cat.n && (!ident || !tie); q++) {
      const r = SearchCore.search(cat, q, { k: 10 });
      if (!ident && r.results.some(x => x.identical)) ident = q;
      if (!tie && r.tiedBeyond > 0) tie = q;
    }
    return { ident: D.ids[ident], tie: D.ids[tie] };
  });
  await page.evaluate(id => { location.hash = "#q=" + id + "&k=10"; }, special.ident);
  await rendered(page, special.ident);
  r = await rows(page);
  check(r.some(x => x.identical && x.score === 1 && x.shown === "1.000"), `identical fingerprints are listed with score 1 (${special.ident})`);
  await page.evaluate(id => { location.hash = "#q=" + id + "&k=10"; }, special.tie);
  await rendered(page, special.tie);
  st = await state(page);
  check(/the same score as the last one shown/.test(st.note) && /ChEMBL ID order decided/.test(st.note), `the top-k boundary tie is reported (${special.tie})`);
  report.special = special;
  await page.screenshot({ path: path.join(outDir, "search_tie.png"), fullPage: true });

  // an unknown ID
  await page.evaluate(() => { location.hash = "#q=NOT_AN_ID"; });
  await page.waitForTimeout(100);
  check(/not in this catalogue/.test((await state(page)).msg) && await page.evaluate(() => document.querySelector("#resCard").hidden), "an unknown ID is reported, and no result shown");

  // observable update time for one search
  await page.evaluate(() => { location.hash = "#q=CHEMBL1642&k=10"; });
  await page.waitForFunction(() => window.searchStats.last && window.searchStats.last.q === "CHEMBL1642");
  report.update = await page.evaluate(() => window.searchStats.last);
  check(errors.length === 0, "no console error on the search page: " + JSON.stringify(errors));
  await page.close();

  // ---- navigation between the demos ----
  const nav = await open(browser, page_url + "#q=CHEMBL1642&k=10", { width: 1280, height: 900 });
  await nav.page.click(`tr[data-mol="${imatinib[0].j}"] .actions a:nth-child(2)`);
  await nav.page.waitForURL(/molecular-atlas/);
  await nav.page.waitForFunction(() => typeof selected !== "undefined" && selected >= 0);
  check(await nav.page.evaluate(() => M.id[selected]) === imatinib[0].id, "Locate on the atlas opens the atlas on that molecule");
  const back = await nav.page.evaluate(() => { const a = [...document.querySelectorAll("#props a")].find(a => /neighbors/i.test(a.textContent)); return a && a.getAttribute("href"); });
  check(back === "../molecular-search/index.html#q=" + encodeURIComponent(imatinib[0].id), "the atlas links back to the search for that molecule");
  await nav.page.click("#props a[href^='../molecular-search/']");
  await nav.page.waitForURL(/molecular-search/);
  await nav.page.waitForSelector("#results tbody tr");
  check((await nav.page.evaluate(() => location.hash)).startsWith("#q=" + imatinib[0].id), "and the search opens on it");
  check(nav.errors.length === 0, "no console error across the two demos: " + JSON.stringify(nav.errors));
  await nav.page.close();

  // ---- small screen ----
  const m = await open(browser, page_url + "#q=CHEMBL1642&k=10", { width: 390, height: 844 });
  const overflow = await m.page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  check(overflow <= 0, `no horizontal page overflow on a 390 px screen (${overflow} px)`);
  await m.page.screenshot({ path: path.join(outDir, "search_mobile.png") });
  check(m.errors.length === 0, "no console error on a small screen");
  await m.page.close();

  await browser.close();
  report.failures = failures;
  fs.writeFileSync(path.join(outDir, "search_check.json"), JSON.stringify(report));
  console.log(failures.length ? `${failures.length} FAILED` : "all browser checks passed");
  process.exit(failures.length ? 1 : 0);
})();
