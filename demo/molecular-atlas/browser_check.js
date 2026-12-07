// Browser check of the atlas page (Playwright, Chromium).
//
//   node browser_check.js <base URL of the built page> <output directory>
//
// Serve the build output first, e.g. `python -m http.server -d <out> 8765`.
// It fails on any console error and on any violated rule below, and writes
// <output directory>/browser_check.json for the RDKit oracle (check_oracle.py)
// plus screenshots. The page's own numbers are read from the DOM where the
// user sees them, not only from its functions.
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

const base = (process.argv[2] || "http://localhost:8765/").replace(/\/?$/, "/");
const outDir = process.argv[3] || ".";
const failures = [];
const check = (ok, what) => { if (!ok) failures.push(what); console.log(`${ok ? "ok  " : "FAIL"} ${what}`); };
const nonIncreasing = a => a.every((v, t) => t === 0 || a[t - 1] >= v);
const nonDecreasing = a => a.every((v, t) => t === 0 || a[t - 1] <= v);

async function openPage(browser, url, viewport) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: 1 });
  const errors = [];
  page.on("console", m => { if (m.type() === "error") errors.push(m.text()); });
  page.on("pageerror", e => errors.push(String(e)));
  page.on("requestfailed", r => errors.push("request failed: " + r.url()));
  const t0 = Date.now();
  await page.goto(url, { waitUntil: "load" });
  return { page, errors, loadMs: Date.now() - t0 };
}

// what the user sees of the selection
const readSelection = page => page.evaluate(() => {
  const num = s => parseFloat(s);
  const reps = [...document.querySelectorAll("#cell .rep")].map(d => ({
    mol: +d.querySelector("[data-mol]").dataset.mol, dist: num(d.querySelector("strong").textContent) }));
  const members = [...document.querySelectorAll("#members tbody tr")].map(tr => ({
    mol: +tr.querySelector("[data-mol]").dataset.mol, dist: num(tr.lastElementChild.textContent), sel: tr.classList.contains("sel") }));
  const similar = [...document.querySelectorAll("#similar tbody tr")].map(tr => ({
    rank: +tr.cells[0].textContent, mol: +tr.querySelector("[data-mol]").dataset.mol, sim: num(tr.cells[3].textContent), cell: tr.cells[4].textContent }));
  const cands = {};
  for (const d of document.querySelectorAll("#evaluation details[data-view]"))
    cands[d.dataset.view] = [...d.querySelectorAll(".pill")].map(p => ({ mol: +p.dataset.mol, sim: +p.dataset.sim, shown: num(p.querySelector("strong").textContent) }));
  return { selected, id: M.id[selected], unit: A.som_unit[selected], title: document.querySelector("#cellTitle").textContent,
    members_in_unit: allByUnit[A.som_unit[selected]].length, reps, members, similar, cands,
    info: [document.querySelector("#info0").textContent, document.querySelector("#info1").textContent], hash: location.hash };
});

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch();
  const report = { base, checks: {} };

  // ---- desktop ----
  const { page, errors, loadMs } = await openPage(browser, base + "index.html", { width: 1366, height: 900 });
  report.load_ms = loadMs;
  const self = await page.evaluate(() => atlasSelfCheck());
  report.self_check = self;
  check(self.compared > 0 && self.mismatches === 0, `page recall = Python recall on ${self.compared} (view, r, k, query)`);
  check(self.simCompared > 0 && self.simMismatches === 0, `page Tanimoto = exported similarity on ${self.simCompared} pairs`);

  // locate a molecule by name
  await page.fill("#search", "imatinib");
  await page.waitForTimeout(200);
  let s = await readSelection(page);
  check(/imatinib/i.test(await page.textContent("#msg")), "search by name selects the molecule");
  check(s.hash === "#mol=" + encodeURIComponent(s.id), "selection is in the URL fragment");
  check(s.title.includes(`(${Math.floor(s.unit / 15)}, ${s.unit % 15})`), "the cell box names the cell of the selected molecule");
  check(s.reps.length >= 1 && s.reps.length <= 3 && nonDecreasing(s.reps.map(r => r.dist)), "representatives sorted by increasing distance to the prototype");
  check(s.members.length === s.members_in_unit && nonDecreasing(s.members.map(r => r.dist)), "every member of the cell is listed, by increasing distance");
  check(s.members.filter(m => m.sel).length === 1 && s.members.find(m => m.sel).mol === s.selected, "the selected molecule is marked among the members");
  const refMembers = await page.evaluate(() => allByUnit[A.som_unit[selected]].filter(j => !M.query[j]).sort((a, b) => M.proto_dist[a] - M.proto_dist[b] || a - b).slice(0, 3));
  check(JSON.stringify(refMembers) === JSON.stringify(s.reps.map(r => r.mol)), "representatives = the references nearest to the prototype");
  check(s.similar.length >= 10 && nonIncreasing(s.similar.map(r => r.sim)), "most similar references by decreasing Tanimoto");
  check(!s.similar.some(r => r.mol === s.selected), "the molecule is not listed as its own neighbor");
  report.checks.imatinib = s;
  await page.screenshot({ path: path.join(outDir, "desktop_selection.png") });

  // a member of the cell selected from the cell box: both panels and the cell follow
  const other = s.members.find(m => !m.sel);
  if (other) {
    await page.click("#members > summary");
    await page.click(`#members [data-mol="${other.mol}"]`);
    const s2 = await readSelection(page);
    check(s2.selected === other.mol && s2.unit === s.unit, "a cell member can be selected from the cell box");
    check(await page.evaluate(() => document.querySelector("#members").open), "the member list stays open after the selection");
    const syn = await page.evaluate(() => panels.map(P => { const g = P.geom.pos; return [g[2 * selected], g[2 * selected + 1]]; }));
    check(s2.hash === "#mol=" + encodeURIComponent(s2.id) && syn.every(p => p[0] > 0 && p[1] > 0), "both panels and the URL follow the selection");
  }

  // a held-out query on the border of the torus: its candidate cells wrap around
  const edge = await page.evaluate(() => {
    for (let i = NR; i < N; i++) { const u = A.som_unit[i]; if (Math.floor(u / W) === 0 && u % W === 0) return i; }
    for (let i = NR; i < N; i++) { const u = A.som_unit[i]; if (Math.floor(u / W) === 0 || u % W === 0) return i; }
    return -1; });
  await page.evaluate(i => selectMol(i, "edge"), edge);
  const wrap = await page.evaluate(() => { const u = A.som_unit[selected]; return torusCells(u, 1).map(v => [Math.floor(v / W), v % W]); });
  check(wrap.length === 9 && (wrap.some(c => c[0] === 11) || wrap.some(c => c[1] === 14)), "candidate cells wrap around the torus border");
  report.checks.edge = { mol: edge, cells: wrap };
  await page.screenshot({ path: path.join(outDir, "desktop_torus_edge.png") });

  // candidate order: two candidates outside the 10 most similar whose scores differ,
  // the more similar one later in catalogue order (index order would rank it second)
  await page.click("#evalBox > summary");
  const pick = await page.evaluate(() => {
    for (let i = NR; i < N; i++) {
      const top = new Set(A.nbr.idx[i]), c = atlasCandidateOrder("som", i, 1).filter(x => !top.has(x.j));
      for (let a = 0; a < c.length; a++) for (let b = a + 1; b < c.length; b++)
        if (c[a].s > c[b].s && c[a].j > c[b].j && a < 50 && b < 60) return { i, hi: c[a].j, lo: c[b].j };
    }
    return null; });
  check(pick !== null, "found a query with two such candidates");
  await page.evaluate(i => selectMol(i, "order"), pick.i);
  await page.click('#evaluation details[data-view="som"] > summary');
  s = await readSelection(page);
  const som = s.cands.som, pos = m => som.findIndex(x => x.mol === m);
  check(pos(pick.hi) >= 0 && pos(pick.lo) >= 0 && pos(pick.hi) < pos(pick.lo), "the more similar of the two is listed first");
  for (const [key, list] of Object.entries(s.cands)) {
    check(list.every((x, t) => t === 0 || list[t - 1].sim > x.sim || (list[t - 1].sim === x.sim && list[t - 1].mol < x.mol)),
      `${key}: candidates by decreasing unrounded Tanimoto, ties in catalogue order`);
    check(list.every(x => Math.abs(x.shown - x.sim) <= 0.0005 + 1e-12), `${key}: displayed scores are the scores rounded`);
  }
  report.checks.order = { pick, query: s.id, candidates: Object.fromEntries(Object.entries(s.cands).map(([k, v]) => [k, v.map(x => [x.mol, x.sim])])),
    full: await page.evaluate(i => Object.fromEntries(VIEWS.map(v => [v.key, atlasCandidateOrder(v.key, i, 1).map(x => [x.j, x.s])])), pick.i),
    similar: s.similar };
  await page.screenshot({ path: path.join(outDir, "desktop_evaluation.png"), fullPage: true });

  // k and r change the lists, not the selection
  await page.selectOption("#kSel", "1"); await page.selectOption("#radius", "0");
  const s3 = await readSelection(page);
  check(s3.selected === pick.i && s3.similar.length >= 1, "changing k and r keeps the selection");
  check(errors.length === 0, "no console error on desktop: " + JSON.stringify(errors));
  report.ids = await page.evaluate(() => M.id);
  report.n_ref = await page.evaluate(() => NR);
  await page.close();

  // ---- deep links ----
  const d = await openPage(browser, base + "index.html#mol=" + encodeURIComponent(report.ids[report.n_ref + 3]), { width: 1366, height: 900 });
  check(await d.page.evaluate(() => M.id[selected]) === report.ids[report.n_ref + 3], "#mol=<ID> opens on that molecule");
  await d.page.evaluate(() => { location.hash = "#mol=NOT_AN_ID"; });
  await d.page.waitForTimeout(100);
  check(/not in this catalogue/.test(await d.page.textContent("#msg")), "an unknown ID is reported, the selection kept");
  // an ID removed as a duplicate leads to the entry that was kept
  await d.page.evaluate(() => { location.hash = "#mol=CHEMBL941"; });
  await d.page.waitForFunction(() => M.id[selected] === "CHEMBL1642");
  check(/CHEMBL941 has the same standardized structure and was merged into it/.test(await d.page.textContent("#msg")) &&
    /merged into this one/.test(await d.page.textContent("#props")), "a merged ID (CHEMBL941) opens the kept entry (CHEMBL1642), and both the message and the card say so");
  // the kept entry still selected: an unknown ID, then the merged ID again, must not leave the error message
  await d.page.evaluate(() => { location.hash = "#mol=NOT_AN_ID"; });
  await d.page.waitForTimeout(100);
  await d.page.evaluate(() => { location.hash = "#mol=CHEMBL941"; });
  await d.page.waitForTimeout(100);
  const backAlias = await d.page.evaluate(() => ({ id: M.id[selected], msg: document.querySelector("#msg").textContent }));
  check(backAlias.id === "CHEMBL1642" && /CHEMBL941 has the same standardized structure and was merged into it/.test(backAlias.msg) && !/not in this catalogue/.test(backAlias.msg),
    `going back to a merged ID of the selected entry replaces the error message ("${backAlias.msg}")`);
  // descriptors: on the card and as a coloring, with their units
  const desc = await d.page.evaluate(() => ({ props: document.querySelector("#props").textContent, tpsa: M.tpsa[selected], hbd: M.hbd[selected], hba: M.hba[selected] }));
  check(desc.props.includes(`TPSA ${desc.tpsa} Å²`) && desc.props.includes(`H-bond donors ${desc.hbd}`) && desc.props.includes(`acceptors ${desc.hba}`), "the card shows TPSA (Å²) and the H-bond donor and acceptor counts");
  for (const mode of ["tpsa", "hbd", "hba"]) {
    await d.page.selectOption("#color", mode);
    const leg = await d.page.textContent("#legend");
    check(/not part of the fingerprint/.test(leg) && (mode !== "tpsa" || /Å²/.test(leg)), `coloring by ${mode}: the legend names it, its range and unit, and says it is not in the fingerprint`);
  }
  await d.page.screenshot({ path: path.join(outDir, "color_tpsa.png") });
  report.descriptors = await d.page.evaluate(() => ({ tpsa: M.tpsa, hbd: M.hbd, hba: M.hba }));
  check(d.errors.length === 0, "no console error with a deep link");
  await d.page.close();

  // ---- opening a new page directly on an address ----
  const opening = async (hash, want) => {
    const o = await openPage(browser, base + "index.html" + hash, { width: 1366, height: 900 });
    const got = await o.page.evaluate(() => ({ id: M.id[selected], msg: document.querySelector("#msg").textContent, hash: location.hash,
      default_id: M.id[ID_INDEX.has(A.meta.default_molecule) ? ID_INDEX.get(A.meta.default_molecule) : NR] }));
    await o.page.close();
    check(o.errors.length === 0, `no console error opening "${hash || "(no hash)"}"`);
    return got;
  };
  let o = await opening("", null);
  check(o.id === o.default_id && o.msg === "" && o.hash === "#mol=" + encodeURIComponent(o.default_id), "no selection in the address: the default molecule, no message");
  const valid = report.ids[report.n_ref + 7];
  o = await opening("#mol=" + encodeURIComponent(valid));
  check(o.id === valid && /^Located /.test(o.msg) && o.hash === "#mol=" + encodeURIComponent(valid), "a valid ID in the address opens on it");
  o = await opening("#mol=CHEMBL941");
  check(o.id === "CHEMBL1642" && /CHEMBL941 has the same standardized structure and was merged into it/.test(o.msg) && o.hash === "#mol=CHEMBL1642",
    "a merged ID in the address (CHEMBL941) opens the kept entry (CHEMBL1642), says so, and the address names the kept entry");
  o = await opening("#mol=CHEMBL_NOT_THERE");
  check(o.id === o.default_id && /CHEMBL_NOT_THERE is not in this catalogue/.test(o.msg) && /showing .* instead/.test(o.msg) && o.hash === "#mol=CHEMBL_NOT_THERE",
    "an unknown ID in the address is reported on opening; the default molecule is shown and the address keeps what was asked");
  report.opening_unknown = o;
  // after an unknown link, a valid change of address still selects
  const d2 = await openPage(browser, base + "index.html#mol=CHEMBL_NOT_THERE", { width: 1366, height: 900 });
  await d2.page.evaluate(id => { location.hash = "#mol=" + encodeURIComponent(id); }, valid);
  await d2.page.waitForFunction(id => M.id[selected] === id, valid);
  check(/^Located /.test(await d2.page.textContent("#msg")), "after it, a change of address to a valid ID selects it");
  await d2.page.evaluate(() => { location.hash = "#mol=NOT_AN_ID_EITHER"; });
  await d2.page.waitForTimeout(100);
  check(await d2.page.evaluate(id => M.id[selected] === id, valid) && /NOT_AN_ID_EITHER is not in this catalogue/.test(await d2.page.textContent("#msg")),
    "a later change to an unknown ID is reported and keeps the selection");
  // back to the address of the molecule still selected: the error message must not stay
  await d2.page.evaluate(id => { location.hash = "#mol=" + encodeURIComponent(id); }, valid);
  await d2.page.waitForTimeout(100);
  const back = await d2.page.evaluate(() => ({ id: M.id[selected], msg: document.querySelector("#msg").textContent }));
  check(back.id === valid && /^Located /.test(back.msg) && back.msg.includes(valid) && !/not in this catalogue/.test(back.msg),
    `going back to the address of the selected molecule replaces the error message ("${back.msg}")`);
  check(d2.errors.length === 0, "no console error across these changes");
  await d2.page.close();

  // ---- small screen ----
  const m = await openPage(browser, base + "index.html", { width: 390, height: 844 });
  const overflow = await m.page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  check(overflow <= 0, `no horizontal page overflow on a 390 px screen (${overflow} px)`);
  await m.page.fill("#search", "CHEMBL");
  await m.page.screenshot({ path: path.join(outDir, "mobile_top.png") });
  await m.page.locator("#cellBox").scrollIntoViewIfNeeded();
  await m.page.screenshot({ path: path.join(outDir, "mobile_cell.png") });
  check(m.errors.length === 0, "no console error on a small screen");
  await m.page.close();

  await browser.close();
  report.failures = failures;
  fs.writeFileSync(path.join(outDir, "browser_check.json"), JSON.stringify(report));
  console.log(failures.length ? `${failures.length} FAILED` : "all browser checks passed");
  process.exit(failures.length ? 1 : 0);
})();
