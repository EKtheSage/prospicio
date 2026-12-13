// Occurrence ids as a JavaScript program sees them (#1383): `cargo xtask
// wasm` runs this under Node on target/wasm/pkg. The Rust tests in
// ../tests/aggregate_occurrence_ids.rs check the tower against the core bit
// for bit; this checks the names, the types and the thrown errors.

import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..", "..");
const pkg = process.env.PROSPICIO_WASM_PKG ?? join(root, "target", "wasm", "pkg");
const require = createRequire(import.meta.url);
const p = require(pkg);

/** One component's draws, by its key. */
function column(pd, ...key) {
  const j = pd.components.findIndex((c) => c.length === key.length && c.every((k, i) => k === key[i]));
  assert.ok(j >= 0, `no component ${key}`);
  const all = pd.draws();
  return Array.from({ length: pd.nSims }, (_, i) => all[i * pd.nComponents + j]);
}

const layer = {
  aggregate_deductible: 0, aggregate_limit: "inf", attachment: 50, basis: "loss", limit: 50,
  name: "50x50", premium: 0, pro_rata_time: false, reinstatement_rates: [], share: 1,
};
const tower = p.Tower.fromJson({ format: "risk_rs.tower", format_version: 1, stages: [[layer]] });

test("a storm across two classes is one occurrence of a tower's layer", () => {
  // Year 1: a storm (id 7) hits property for 60 and marine for 40, and a
  // fire of 30 is a loss of its own. Year 2: marine 80 alone.
  const plain = p.EventSet.fromYears([[60, 40, 30], [80]]).withLabels({
    class: ["property", "marine", "property", "marine"],
  });
  assert.equal(plain.hasOccurrenceIds, false);
  assert.equal(plain.occurrenceIds(0), undefined);
  const events = plain.withOccurrenceIds([7, 7, null, undefined]);
  assert.equal(events.hasOccurrenceIds, true);
  assert.deepEqual(Array.from(events.occurrenceCounts()), [2, 1]);
  assert.deepEqual(Array.from(plain.occurrenceCounts()), [3, 1]);
  const ids = events.occurrenceIds(0);
  assert.ok(Array.isArray(ids));
  assert.deepEqual(ids, [7, 7, null]);
  assert.equal(typeof ids[0], "number");
  assert.deepEqual(events.occurrenceIds(1), [null]);
  assert.throws(() => events.occurrenceIds(2), /2 years/);
  // The storm's 100 cedes 50, split 30 and 20; each loss alone, 10 and 0.
  const ceded = tower.apply(events);
  assert.deepEqual(column(ceded, "ceded", "50x50", "property"), [30, 0]);
  assert.deepEqual(column(ceded, "ceded", "50x50", "marine"), [20, 30]);
  const alone = tower.apply(plain);
  assert.deepEqual(column(alone, "ceded", "50x50", "property"), [10, 0]);
  // Labels after ids keep the ids.
  const later = p.EventSet.fromYears([[60, 40, 30], [80]])
    .withOccurrenceIds(new Float64Array([7, 7, 1, 2]))
    .withLabels({ class: ["property", "marine", "property", "marine"] });
  assert.equal(later.hasOccurrenceIds, true);
  assert.deepEqual(Array.from(tower.apply(later).draws()), Array.from(ceded.draws()));
});

test("an id is a whole number from 0 to 2^53 - 1: anything else throws, never converted", () => {
  const set = p.EventSet.fromYears([[1, 2]]);
  const top = Number.MAX_SAFE_INTEGER;
  assert.deepEqual(set.withOccurrenceIds([top, 0]).occurrenceIds(0), [top, 0]);
  for (const bad of [top + 1, 1.5, -1, NaN, Infinity]) {
    assert.throws(
      () => set.withOccurrenceIds([1, bad]),
      (e) => !(e instanceof TypeError) && e instanceof Error && /ids\[1\] must be a whole number/.test(e.message),
      String(bad),
    );
  }
  for (const bad of ["2", true, 1n, {}, [1]]) {
    assert.throws(
      () => set.withOccurrenceIds([1, bad]),
      (e) => e instanceof TypeError && /ids\[1\] must be a number/.test(e.message),
      String(bad),
    );
  }
  for (const bad of [undefined, null, "1,2", 7, { 0: 1, 1: 2 }]) {
    assert.throws(() => set.withOccurrenceIds(bad), TypeError, String(bad));
  }
  assert.throws(() => set.withOccurrenceIds([1]), /1 occurrence ids for 2 losses/);
});
