// Browser regression check: data loaded on demand (smiles.js, activities.js)
// must only ever fill the card of the molecule that is selected when it arrives.
//
//   node browser_check_lazy.js <base URL> [profile path]
//
// <base URL> serves molecular-search/ and, for the activities, its exploratory
// profile at molecular-search/exploratory/ (Playwright, Chromium). Network
// responses are held and released in a chosen order: a change of molecule
// while the structures load, responses arriving in another order than the
// selections, a change to a molecule without activities, and a load error
// arriving after a change of selection. Fails on any console error, page error
// or unhandled promise rejection.
const { chromium } = require("playwright");

const base = (process.argv[2] || "http://localhost:8766/").replace(/\/?$/, "/");
const failures = [];
const check = (ok, what) => { if (!ok) failures.push(what); console.log(`${ok ? "ok  " : "FAIL"} ${what}`); };

async function open(browser, url) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on("console", m => { if (m.type() === "error" && !/Failed to load resource/.test(m.text())) errors.push(m.text()); });
  page.on("pageerror", e => errors.push(String(e)));
  // held responses of one file, released by the test
  const held = { "smiles.js": [], "activities.js": [] };
  await page.route(/\/(smiles|activities)\.js$/, route => held[route.request().url().split("/").pop()].push(route));
  await page.addInitScript(() => {
    window.__rejections = [];
    window.addEventListener("unhandledrejection", e => window.__rejections.push(String(e.reason)));
  });
  await page.goto(url, { waitUntil: "load" });
  return { page, errors, held };
}
const waitHeld = (h, file, n) => (async () => { for (let t = 0; t < 200 && h[file].length < n; t++) await new Promise(r => setTimeout(r, 25)); return h[file].length >= n; })();
const select = async (page, id) => {
  await page.evaluate(id => { location.hash = "#q=" + id + "&k=10"; }, id);
  await page.waitForFunction(id => window.searchStats.last && window.searchStats.last.q === id, id);
};
const card = page => page.evaluate(() => ({
  q: window.searchStats.last.q,
  structs: document.querySelector("#structsBody") && document.querySelector("#structsBody").textContent,
  acts: document.querySelector("#actsBody") && document.querySelector("#actsBody").textContent,
  hasActs: !!document.querySelector("#acts"),
  smiles: window.SEARCH_SMILES ? { src: SEARCH_SMILES.source[cat.index.get(window.searchStats.last.q)], std: SEARCH_SMILES.standardized[cat.index.get(window.searchStats.last.q)] } : null,
  rejections: window.__rejections,
}));
const settle = page => page.waitForTimeout(150);
// release a held request and wait until the browser has finished (or failed) it and run its script
async function release(page, route, how) {
  const done = how === "abort"
    ? page.waitForEvent("requestfailed", r => r === route.request())
    : page.waitForEvent("requestfinished", r => r === route.request());
  await (how === "abort" ? route.abort("failed") : route.continue());
  await done;
  await page.waitForTimeout(300);
}

(async () => {
  const browser = await chromium.launch();

  // ---- structures: A asked, B asked, B answered, then A answered ----
  {
    const { page, errors, held } = await open(browser, base + "molecular-search/index.html#q=CHEMBL1642&k=10");
    await page.waitForFunction(() => window.searchStats.last);
    await page.click("#structs summary");
    check(await waitHeld(held, "smiles.js", 1), "structures of A requested and held");
    await select(page, "CHEMBL1201752");
    await page.click("#structs summary");
    await waitHeld(held, "smiles.js", 2);   // a second request may or may not be made: both are allowed
    const pending = held["smiles.js"].splice(0);
    console.log(`     structures requests held: ${pending.length}, released newest first`);
    // release the most recent request first, then the older ones
    for (const r of pending.slice().reverse()) await release(page, r);
    let c = await card(page);
    check(c.q === "CHEMBL1201752" && c.smiles && c.structs.includes(c.smiles.src) && c.structs.includes(c.smiles.std),
      "after both answers, B's card shows B's structures");
    const a = await page.evaluate(() => ({ src: SEARCH_SMILES.source[cat.index.get("CHEMBL1642")], std: SEARCH_SMILES.standardized[cat.index.get("CHEMBL1642")] }));
    check(!c.structs.includes(a.src) && !c.structs.includes(a.std), "and never A's (an answer that arrives late for A is ignored)");
    check(c.rejections.length === 0 && errors.length === 0, "no error, no unhandled rejection: " + JSON.stringify([c.rejections, errors]));
    await page.close();
  }

  // ---- structures: a load error arriving after a change of selection, then a retry ----
  {
    const { page, errors, held } = await open(browser, base + "molecular-search/index.html#q=CHEMBL1642&k=10");
    await page.waitForFunction(() => window.searchStats.last);
    await page.click("#structs summary");
    await waitHeld(held, "smiles.js", 1);
    await select(page, "CHEMBL1201752");
    await release(page, held["smiles.js"].shift(), "abort");
    let c = await card(page);
    check(c.q === "CHEMBL1201752" && (c.structs === "" || /Loading/.test(c.structs) || c.structs === null) && !/could not be loaded/.test(c.structs || ""),
      "an error for A, arriving after B is selected, does not touch B's card");
    // B asks: the failed load is not remembered, a new request is made and succeeds
    await page.click("#structs summary");
    check(await waitHeld(held, "smiles.js", 1), "after a failure, opening the structures again makes a new request");
    await release(page, held["smiles.js"].shift());
    await page.waitForFunction(() => /Source \(ChEMBL/.test(document.querySelector("#structsBody").textContent));
    c = await card(page);
    check(c.structs.includes(c.smiles.src), "and B's card shows B's structures");
    check(c.rejections.length === 0 && errors.length === 0, "no error, no unhandled rejection: " + JSON.stringify([c.rejections, errors]));
    await page.close();
  }

  // ---- activities (exploratory profile) ----
  const exp = base + "molecular-search/exploratory/index.html";
  const probe = await (await browser.newContext()).request.get(exp).catch(() => null);
  if (probe && probe.ok()) {
    const ctx = await browser.newPage();
    await ctx.goto(exp, { waitUntil: "load" });
    const ids = await ctx.evaluate(() => {
      const withActs = [], without = [];
      for (let i = 0; i < cat.n && (withActs.length < 2 || !without.length); i++) {
        if (D.series[i].length) withActs.push(D.ids[i]); else without.push(D.ids[i]);
      }
      return { A: withActs[0], C: withActs[1], B: without[0] };
    });
    await ctx.close();

    // A (with activities) asked, then B (without the section) selected, then A answered
    let { page, errors, held } = await open(browser, exp + "#q=" + ids.A + "&k=10");
    await page.waitForFunction(() => window.searchStats.last);
    await page.click("#acts summary");
    await waitHeld(held, "activities.js", 1);
    await select(page, ids.B);
    await release(page, held["activities.js"].shift());
    let c = await card(page);
    check(c.q === ids.B && !c.hasActs && c.acts === null, `A's activities arriving after ${ids.B} (no activity section) is selected change nothing`);
    check(c.rejections.length === 0 && errors.length === 0, "no error (no write into a missing section), no unhandled rejection: " + JSON.stringify([c.rejections, errors]));
    await page.close();

    // A asked, C asked, C answered, A answered: C's card shows C's rows only
    ({ page, errors, held } = await open(browser, exp + "#q=" + ids.A + "&k=10"));
    await page.waitForFunction(() => window.searchStats.last);
    await page.click("#acts summary");
    await waitHeld(held, "activities.js", 1);
    await select(page, ids.C);
    await page.click("#acts summary");
    await waitHeld(held, "activities.js", 2);
    const pending = held["activities.js"].splice(0);
    console.log(`     activities requests held: ${pending.length}, released newest first`);
    for (const r of pending.slice().reverse()) await release(page, r);
    c = await card(page);
    const want = await page.evaluate(id => (SEARCH_ACTIVITIES[id] || []).length, ids.C);
    const rowsShown = await page.evaluate(() => [...document.querySelectorAll("#actsBody tbody tr")].map(tr => tr.cells[0].textContent));
    const merged = await page.evaluate(id => [id].concat((D.merged[id] || []).map(m => m[0])), ids.C);
    check(c.q === ids.C && rowsShown.length === want && rowsShown.every(m => merged.includes(m)), `${ids.C}'s card lists its ${want} activity rows only`);
    check(c.rejections.length === 0 && errors.length === 0, "no error, no unhandled rejection: " + JSON.stringify([c.rejections, errors]));
    await page.close();

    // an activities load error arriving after a change to a molecule without activities
    ({ page, errors, held } = await open(browser, exp + "#q=" + ids.A + "&k=10"));
    await page.waitForFunction(() => window.searchStats.last);
    await page.click("#acts summary");
    await waitHeld(held, "activities.js", 1);
    await select(page, ids.B);
    await release(page, held["activities.js"].shift(), "abort");
    c = await card(page);
    check(c.q === ids.B && c.rejections.length === 0 && errors.length === 0, "an activities error arriving after the change is ignored, without error: " + JSON.stringify([c.rejections, errors]));
    await page.close();
  } else console.log("     (no exploratory profile next to this page: activity scenarios not run)");

  await browser.close();
  console.log(failures.length ? `${failures.length} FAILED` : "all lazy-loading checks passed");
  process.exit(failures.length ? 1 : 0);
})();
