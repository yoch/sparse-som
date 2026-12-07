// Data loaded on demand by the search page (smiles.js, activities.js), tied to
// the selection that asked for it. Works in the browser (window.LazyLoad) and
// in Node (require), where test_lazy_load.js tests it with controlled promises.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.LazyLoad = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // One shared load per name while it is pending or done. A failed load is
  // forgotten, so that the next request tries again.
  function makeLoader(fetchOnce) {
    const loads = new Map();
    return function load(name) {
      if (!loads.has(name)) {
        const p = Promise.resolve().then(() => fetchOnce(name));
        loads.set(name, p);
        p.catch(() => { if (loads.get(name) === p) loads.delete(name); });
      }
      return loads.get(name);
    };
  }

  // A selection counter: each rendered selection takes a token; only the token
  // of the latest selection is current.
  function makeSelection() {
    let latest = 0;
    return {
      next() {
        const mine = ++latest;
        return { current: () => mine === latest };
      },
    };
  }

  // Runs onData or onError only if live() still holds when the answer arrives,
  // for a success and for a failure alike. The returned promise never rejects,
  // and an exception in onData or onError is reported to onError or the console,
  // never left as an unhandled rejection.
  function deliver(promise, live, onData, onError) {
    return Promise.resolve(promise).then(
      value => { if (live()) onData(value); },
      error => { if (live()) onError(error); },
    ).catch(error => {
      try { if (live()) onError(error); } catch (e) { if (typeof console !== "undefined") console.error(e); }
    });
  }

  return { makeLoader, makeSelection, deliver };
});
