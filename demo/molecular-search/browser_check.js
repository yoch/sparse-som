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

  // ---- descriptor and scaffold filters (they narrow the molecules compared, never change a score) ----
  report.descriptors = await page.evaluate(() => ({ ids: D.ids, smiles_loaded: !!window.SEARCH_SMILES,
    tpsa: D.tpsa, hbd: D.hbd, hba: D.hba, scaffold: D.scaffold }));
  const cells = page => page.evaluate(() => [...document.querySelectorAll("#results tbody tr")].map(tr => ({
    id: tr.cells[2].querySelector("small").textContent, score: +tr.dataset.score,
    tpsa: +tr.cells[5].textContent, hbd: +tr.cells[6].textContent, hba: +tr.cells[7].textContent, scaf: tr.cells[8].textContent })));
  const inputs = page => page.evaluate(() => ({ tpsa: $("tpsa").value, hbd: $("hbd").value, hba: $("hba").value, scaf: $("scaf").checked, k: $("k").value }));
  const picks = await page.evaluate(() => {
    let scaf = null, acyclic = null;
    for (let q = 0; q < cat.n && (scaf === null || acyclic === null); q++) {
      if (scaf === null && D.scaffold[q] >= 0 && SCAF_COUNT.get(D.scaffold[q]) >= 15) scaf = q;
      if (acyclic === null && D.scaffold[q] < 0) acyclic = q;
    }
    return { scaf: D.ids[scaf], scafOthers: SCAF_COUNT.get(D.scaffold[scaf]) - 1, acyclic: D.ids[acyclic] };
  });
  report.filtered = [];
  const filtered = async (id, hash) => {
    await page.evaluate(h => { location.hash = h; }, `#q=${id}&k=10${hash}`);
    await rendered(page, id);
    const got = await cells(page);
    const st = await state(page);
    report.filtered.push({ q: id, hash, ids: got.map(x => x.id), scores: got.map(x => x.score), note: st.note });
    return { got, st };
  };
  let f = await filtered("CHEMBL1642", "&tpsa=60");
  check(f.got.length === 10 && f.got.every(x => x.tpsa <= 60) && /Filters: TPSA ≤ 60 Å²; [\d,]+ of them remain/.test(f.st.note),
    "the TPSA filter keeps molecules with TPSA ≤ 60 Å² and says how many remain");
  check(JSON.stringify(await inputs(page)) === JSON.stringify({ tpsa: "60", hbd: "", hba: "", scaf: false, k: "10" }), "the filter is restored from the URL");
  const unfiltered = Object.fromEntries(imatinib.map(x => [x.id, x.score]));
  check(f.got.every(x => !(x.id in unfiltered) || unfiltered[x.id] === x.score), "a filter does not change a score");
  f = await filtered("CHEMBL1642", "&hbd=1&hba=5");
  check(f.got.every(x => x.hbd <= 1 && x.hba <= 5) && /H-bond donors ≤ 1, H-bond acceptors ≤ 5/.test(f.st.note), "the H-bond donor and acceptor filters combine");
  f = await filtered(picks.scaf, "&scaf=1");
  check(f.got.length === 10 && f.got.every(x => x.scaf === "same as selected") &&
    new RegExp(`same computed scaffold; ${picks.scafOthers.toLocaleString("en")} of them remain`).test(f.st.note),
    `the same-scaffold filter keeps the ${picks.scafOthers} other molecules with the scaffold of ${picks.scaf}`);
  f = await filtered(picks.acyclic, "&scaf=1");
  check(/no ring, so no computed scaffold: the same-scaffold filter is not applied/.test((await state(page)).msg) && !/Filters:/.test(f.st.note) && f.got.length === 10,
    `an acyclic molecule (${picks.acyclic}) shares no empty scaffold: the filter is not applied, and the page says so`);
  f = await filtered("CHEMBL1642", "&tpsa=0&hbd=0");
  check(f.got.length === 0 ? /No molecule passes these filters/.test(f.st.note) : f.got.every(x => x.tpsa === 0 && x.hbd === 0), "very narrow filters give a stated result");
  await page.evaluate(() => { location.hash = "#q=CHEMBL1642&k=10&tpsa=-1"; });
  await page.waitForTimeout(100);
  check(/at least 0/.test((await state(page)).msg), "a negative descriptor filter is refused");
  report.filter_picks = picks;

  // ---- source and compared structures, loaded on demand ----
  await page.evaluate(() => { location.hash = "#q=CHEMBL1642&k=10"; });
  await rendered(page, "CHEMBL1642");
  check(!(await page.evaluate(() => !!window.SEARCH_SMILES)), "the structures are not loaded before they are asked for");
  await page.click("#structs summary");
  await page.waitForFunction(() => /Source \(ChEMBL/.test(document.querySelector("#structsBody").textContent));
  const sm = await page.evaluate(() => ({ text: document.querySelector("#structsBody").textContent, src: SEARCH_SMILES.source[cat.index.get("CHEMBL1642")],
    std: SEARCH_SMILES.standardized[cat.index.get("CHEMBL1642")], n: SEARCH_SMILES.source.length }));
  check(sm.n === 3073 && sm.text.includes(sm.src) && sm.text.includes(sm.std), "the card shows the source and the compared SMILES of the selected entry");
  check(sm.src !== sm.std ? /changed the structure or its writing/.test(sm.text) : /written identically/.test(sm.text), "and says whether the standardization changed them");
  report.structures = { CHEMBL1642: { source: sm.src, standardized: sm.std } };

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

  // ---- exploratory profile, when built next to the historical one ----
  const expUrl = base + "molecular-search/exploratory/index.html";
  const head = await (await browser.newContext()).request.get(expUrl).catch(() => null);
  if (head && head.ok()) {
    const ex = await open(browser, expUrl, { width: 1280, height: 900 });
    const info = await ex.page.evaluate(() => {
      const withActs = D.ids.findIndex((id, i) => D.series[i].length && !D.on_atlas[i]);
      const histSeries = D.ids.findIndex((id, i) => D.series[i].length && D.on_atlas[i]);
      return { n: cat.n, profile: D.meta.profile, withActs: D.ids[withActs], histSeries: histSeries >= 0 ? D.ids[histSeries] : null,
               newCount: D.on_atlas.filter(x => !x).length };
    });
    check(info.profile === "exploratory-v1" && info.n > 3073, `the exploratory profile loads (${info.n} molecules, ${info.newCount} new)`);
    await ex.page.evaluate(id => { location.hash = "#q=" + id + "&k=10"; }, info.withActs);
    await rendered(ex.page, info.withActs);
    const props = await ex.page.evaluate(() => document.querySelector("#props").textContent);
    check(/Series: (ABL1|BACE1|HMGCR)/.test(props) && /not in the atlas catalogue/.test(props), `a series molecule (${info.withActs}) shows its series and has no atlas position`);
    check(!(await ex.page.evaluate(() => !!window.SEARCH_ACTIVITIES)), "the activities are not loaded before they are asked for");
    await ex.page.click("#acts summary");
    await ex.page.waitForFunction(() => /each in its own assay context/.test(document.querySelector("#actsBody").textContent));
    const acts = await ex.page.evaluate(id => ({ rows: document.querySelectorAll("#actsBody tbody tr").length, cols: document.querySelectorAll("#actsBody thead th").length,
      want: (SEARCH_ACTIVITIES[id] || []).length }), info.withActs);
    check(acts.rows === acts.want && acts.rows > 0 && acts.cols === 9, `its ${acts.rows} activity rows are listed one by one, with their context`);
    const img = await ex.page.evaluate(() => [...document.querySelectorAll("#results img")].map(i => i.complete && i.naturalWidth > 0));
    check(img.length === 10 && img.every(Boolean), "the drawings of the results load, historical and new");
    const atlasLinks = await ex.page.evaluate(() => [...document.querySelectorAll("#results .actions a")].filter(a => /atlas/.test(a.textContent)).map(a => a.getAttribute("href")));
    check(atlasLinks.every(h => h.startsWith("../../molecular-atlas/index.html#mol=")), "its atlas links lead to the atlas");
    if (info.histSeries) {
      await ex.page.evaluate(id => { location.hash = "#q=" + id + "&k=10"; }, info.histSeries);
      await rendered(ex.page, info.histSeries);
      check(/Series:/.test(await ex.page.evaluate(() => document.querySelector("#props").textContent)), `a historical molecule in a series (${info.histSeries}) shows it`);
    }
    report.exploratory = info;
    await ex.page.screenshot({ path: path.join(outDir, "search_exploratory.png"), fullPage: true });
    check(ex.errors.length === 0, "no console error on the exploratory profile: " + JSON.stringify(ex.errors));
    await ex.page.close();
  } else console.log("     (no exploratory profile next to this page: not checked)");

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
