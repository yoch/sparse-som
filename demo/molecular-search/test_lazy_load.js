// Tests of lazy_load.js with controlled promises: answers that arrive late, in
// another order than the selections, or as errors, only reach the selection
// that is current when they arrive.   node --test test_lazy_load.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const LazyLoad = require("./lazy_load.js");

function deferred() {
  let resolve, reject;
  const promise = new Promise((a, b) => { resolve = a; reject = b; });
  return { promise, resolve, reject };
}
const tick = () => new Promise(r => setImmediate(r));
// a "card": what a rendered selection would show, and whether it is still on the page
const card = () => ({ text: "Loading…", connected: true });

let unhandled = [];
process.on("unhandledRejection", e => unhandled.push(e));
test.beforeEach(() => { unhandled = []; });
test.afterEach(async () => { await tick(); assert.deepStrictEqual(unhandled, []); });

test("one shared load per file; a late answer for A does not fill B's card", async () => {
  const fetches = [];
  const load = LazyLoad.makeLoader(name => { const d = deferred(); fetches.push(d); return d.promise; });
  const sel = LazyLoad.makeSelection();
  const a = sel.next(), cardA = card();
  LazyLoad.deliver(load("SMILES"), () => a.current() && cardA.connected, S => { cardA.text = S.A; }, e => { cardA.text = e.message; });
  cardA.connected = false;                              // B replaces A's card
  const b = sel.next(), cardB = card();
  LazyLoad.deliver(load("SMILES"), () => b.current() && cardB.connected, S => { cardB.text = S.B; }, e => { cardB.text = e.message; });
  await tick();
  assert.strictEqual(fetches.length, 1);
  fetches[0].resolve({ A: "structures of A", B: "structures of B" });
  await tick();
  assert.strictEqual(cardB.text, "structures of B");
  assert.strictEqual(cardA.text, "Loading…");
});

test("answers in another order than the selections: B answered first, then A", async () => {
  const sel = LazyLoad.makeSelection();
  const forA = deferred(), forB = deferred();
  const shown = [];
  const a = sel.next();
  LazyLoad.deliver(forA.promise, a.current, v => shown.push(v), e => shown.push("error " + e.message));
  const b = sel.next();
  LazyLoad.deliver(forB.promise, b.current, v => shown.push(v), e => shown.push("error " + e.message));
  forB.resolve("B");
  await tick();
  forA.resolve("A");
  await tick();
  assert.deepStrictEqual(shown, ["B"]);
});

test("a change to a selection without the section: the old answer writes nothing and throws nothing", async () => {
  const sel = LazyLoad.makeSelection();
  const d = deferred();
  const a = sel.next();
  let section = { innerHTML: "" };
  LazyLoad.deliver(d.promise, () => a.current() && section !== null, v => { section.innerHTML = v; }, e => { section.textContent = e.message; });
  sel.next();                                            // B has no activities section
  section = null;
  d.resolve("rows of A");
  await tick();
  assert.strictEqual(section, null);
});

test("an error arriving after a change of selection is ignored, and the load can be retried", async () => {
  const fetches = [];
  const load = LazyLoad.makeLoader(name => { const d = deferred(); fetches.push(d); return d.promise; });
  const sel = LazyLoad.makeSelection();
  const a = sel.next(), cardA = card();
  LazyLoad.deliver(load("ACT"), () => a.current() && cardA.connected, v => { cardA.text = v; }, e => { cardA.text = e.message; });
  cardA.connected = false;
  const b = sel.next(), cardB = card();
  await tick();
  fetches[0].reject(new Error("activities.js could not be loaded"));
  await tick();
  assert.strictEqual(cardA.text, "Loading…");
  assert.strictEqual(cardB.text, "Loading…");
  // B asks after the failure: a new fetch is made
  LazyLoad.deliver(load("ACT"), () => b.current() && cardB.connected, v => { cardB.text = v; }, e => { cardB.text = e.message; });
  await tick();
  assert.strictEqual(fetches.length, 2);
  fetches[1].resolve("rows of B");
  await tick();
  assert.strictEqual(cardB.text, "rows of B");
});

test("an error for the current selection is shown on its card", async () => {
  const load = LazyLoad.makeLoader(() => Promise.reject(new Error("smiles.js could not be loaded")));
  const sel = LazyLoad.makeSelection();
  const a = sel.next(), cardA = card();
  await LazyLoad.deliver(load("SMILES"), a.current, v => { cardA.text = v; }, e => { cardA.text = e.message; });
  assert.strictEqual(cardA.text, "smiles.js could not be loaded");
});

test("an exception while filling the card does not become an unhandled rejection", async () => {
  const sel = LazyLoad.makeSelection();
  const a = sel.next();
  const seen = [];
  await LazyLoad.deliver(Promise.resolve(1), a.current, () => { throw new Error("render failed"); }, e => seen.push(e.message));
  assert.deepStrictEqual(seen, ["render failed"]);
});
