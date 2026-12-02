// The completed triangle of a fit as a JavaScript program sees it (#1274):
// `cargo xtask wasm` runs this under Node on target/wasm/pkg. The Rust
// tests in ../tests/reserving_completed.rs check every number against the
// core; this checks the names, the types, the thrown errors and that the
// package's example runs.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "..", "..");
const pkg = process.env.PROSPICIO_WASM_PKG ?? join(root, "target", "wasm", "pkg");
const p = createRequire(import.meta.url)(pkg);

/** GenIns as columns, with a premium of 5,000,000 a year. */
function genins() {
  const rows = readFileSync(join(root, "validation", "data", "genins.csv"), "utf8")
    .split("\n")
    .filter((l) => l && !l.startsWith("#"))
    .slice(1)
    .map((l) => l.split(",").map(Number));
  return {
    origin: rows.map((r) => r[0]),
    development: rows.map((r) => r[1]),
    values: { paid: rows.map((r) => r[2]), premium: rows.map(() => 5e6) },
  };
}

const near = (got, want, rel = 1e-9) =>
  assert.ok(Math.abs(got - want) <= rel * Math.abs(want), `got ${got}, want ${want}`);

const FIELDS = [
  "keys", "column", "shape", "origins", "development", "hasTailAge", "latestPosition",
  "values", "status", "incremental", "ultimate", "reserves",
  "levels", "nSims", "stdDev", "percentiles", "predictionError",
];

test("the chain ladder's completed triangle: a grid of typed arrays ending at the fit's ultimates", () => {
  const tri = p.Triangle.fromLong(genins());
  const full = p.completedChainLadder(tri, "paid");
  assert.equal(full.segments.length, 1);
  const s = full.segments[0];
  assert.deepEqual(Object.keys(s), FIELDS);
  assert.deepEqual(s.keys, {});
  assert.equal(s.column, "paid");
  assert.deepEqual([...s.shape], [10, 10]);
  assert.equal(s.origins[0], "2001");
  assert.deepEqual([...s.development.slice(0, 2)], [12, 24]);
  assert.equal(s.hasTailAge, false);
  for (const name of ["shape", "development", "latestPosition", "values", "incremental", "ultimate", "reserves"]) {
    assert.ok(s[name] instanceof Float64Array, name);
  }
  assert.equal(s.values.length, 100);
  assert.equal(s.status.filter((x) => x === "observed").length, 55);
  assert.equal(s.status.filter((x) => x === "projected").length, 45);
  // A point estimate has no spread and no prediction error.
  for (const name of ["levels", "nSims", "stdDev", "percentiles", "predictionError"]) {
    assert.equal(s[name], null, name);
  }
  // Each row's last cell is the fit's ultimate, and the reserves agree with chainLadder.
  const cl = p.chainLadder(tri, "paid");
  for (let o = 0; o < 10; o++) {
    near(s.values[o * 10 + 9], cl.byOrigin.ultimate[o]);
    near(s.reserves[o], cl.byOrigin.reserve[o]);
  }
  // A tail adds the tail's age.
  const tailed = p.completedChainLadder(tri, "paid", { tail: 1.05 }).segments[0];
  assert.equal(tailed.hasTailAge, true);
  assert.deepEqual([...tailed.shape], [10, 11]);
  // The long table lists every cell that has a value.
  assert.deepEqual(Object.keys(full.cells), ["origin", "age", "value", "incremental", "projected"]);
  assert.equal(full.cells.value.length, 100);
  // An incremental triangle gives the same cumulative grid.
  const incremental = tri.toIncremental();
  assert.deepEqual(p.completedChainLadder(incremental, "paid").segments[0].values, s.values);
  incremental.free();
  tri.free();
});

test("Mack's completed triangle carries a prediction error on each projected cell", () => {
  const tri = p.Triangle.fromLong(genins());
  const s = p.completedMack(tri, "paid").segments[0];
  assert.ok(s.predictionError instanceof Float64Array);
  s.status.forEach((status, i) => assert.equal(Number.isFinite(s.predictionError[i]), status === "projected", `cell ${i}`));
  // The last cell of each row carries the origin's standard error.
  const mack = p.mack(tri, "paid");
  near(s.predictionError[9 * 10 + 9], mack.byOrigin.standard_error[9]);
  assert.equal(s.percentiles, null);
  tri.free();
});

test("Bornhuetter-Ferguson's completed triangle ends at its own ultimates", () => {
  const tri = p.Triangle.fromLong(genins());
  const options = { exposure: "premium", apriori: 0.9 };
  const s = p.completedBornhuetterFerguson(tri, "paid", options).segments[0];
  const bf = p.bornhuetterFerguson(tri, "paid", options);
  for (let o = 0; o < 10; o++) near(s.ultimate[o], bf.byOrigin.ultimate[o]);
  tri.free();
});

test("the bootstrap's completed triangle: reproducible by seed, its spread at the levels asked for", () => {
  const tri = p.Triangle.fromLong(genins());
  const options = { nSims: 500, seed: 11, levels: [0.25, 0.75] };
  const a = p.completedOdpBootstrap(tri, "paid", options).segments[0];
  const b = p.completedOdpBootstrap(tri, "paid", options).segments[0];
  assert.deepEqual(a.values, b.values);
  assert.deepEqual(a.percentiles, b.percentiles);
  assert.deepEqual([...a.levels], [0.25, 0.75]);
  assert.equal(a.nSims, 500);
  assert.equal(a.percentiles.length, 100 * 2);
  assert.equal(a.predictionError, null);
  // Within a projected cell, the 25th percentile is at most the 75th.
  const i = 9 * 10 + 9;
  assert.equal(a.status[i], "projected");
  assert.ok(a.stdDev[i] > 0);
  assert.ok(a.percentiles[i * 2] <= a.percentiles[i * 2 + 1]);
  // The default levels are 5%, 50% and 95%; a typed array of levels goes in.
  const d = p.completedOdpBootstrap(tri, "paid", { nSims: 200, seed: 1 }).segments[0];
  assert.deepEqual([...d.levels], [0.05, 0.5, 0.95]);
  const typed = p.completedOdpBootstrap(tri, "paid", { nSims: 200, seed: 1, levels: Float64Array.from([0.05, 0.5, 0.95]) });
  assert.deepEqual(typed.segments[0].percentiles, d.percentiles);
  assert.deepEqual(Object.keys(typed.cells).slice(-4), ["std_dev", "q05", "q50", "q95"]);
  tri.free();
});

test("segments keep their labels, a hole stays missing", () => {
  const g = genins();
  const n = g.origin.length;
  const tri = p.Triangle.fromLong({
    origin: [...g.origin, ...g.origin],
    development: [...g.development, ...g.development],
    value: [...g.values.paid, ...g.values.paid.map((v, i) => (g.origin[i] === 2002 && g.development[i] === 24 ? null : v))],
    keys: { lob: [...Array(n).fill("Auto"), ...Array(n).fill("Home")] },
  });
  const full = p.completedChainLadder(tri, "value");
  assert.deepEqual(full.segments.map((s) => s.keys), [{ lob: "Auto" }, { lob: "Home" }]);
  const home = full.segments[1];
  assert.equal(home.status[1 * 10 + 1], "missing");
  assert.ok(Number.isNaN(home.values[1 * 10 + 1]));
  assert.equal(full.segments[0].status.includes("missing"), false);
  assert.deepEqual([...new Set(full.cells.lob)], ["Auto", "Home"]);
  tri.free();
});

test("bad input to a completed triangle is a thrown Error", () => {
  const tri = p.Triangle.fromLong(genins());
  const error = (re) => (e) => e instanceof Error && re.test(e.message);
  assert.throws(() => p.completedChainLadder(tri, "incurred"), error(/incurred/));
  assert.throws(() => p.completedMack(tri, "paid", { tails: 1.05 }), error(/unknown field "tails"/));
  assert.throws(() => p.completedOdpBootstrap(tri, "paid", { levels: [1.5] }), error(/1\.5/));
  assert.throws(() => p.completedBornhuetterFerguson(tri, "paid", { apriori: 0.9 }), error(/exposure/));
  assert.throws(() => p.completedBornhuetterFerguson(tri, "paid"), error(/expected an object/));
  tri.free();
});

test("the package's completed-triangle example runs", () => {
  const out = execFileSync(process.execPath, [join(here, "completed.example.mjs")], {
    env: { ...process.env, PROSPICIO_WASM_PKG: pkg },
    encoding: "utf8",
  });
  assert.match(out, /Chain ladder, cumulative \(last age is the tail's\)/);
  assert.match(out, /Mack, standard error of each projected cell/);
  assert.match(out, /2022's ultimate: mean [\d.]+, sd [\d.]+, 95% [\d.]+ \(2000 simulations\)/);
  assert.match(out, /long table columns: origin, age, value, incremental, projected, std_dev, q05, q50, q95/);
});

/** A small triangle with one key column of the given name over two segments. */
function keyed(keyName) {
  const origin = [2019, 2019, 2019, 2019, 2020, 2020, 2020, 2021, 2021, 2022];
  const development = [12, 24, 36, 48, 12, 24, 36, 12, 24, 12];
  const value = [100, 150, 165, 170, 110, 172, 186, 120, 175, 130];
  return p.Triangle.fromLong({
    origin: [...origin, ...origin],
    development: [...development, ...development],
    values: { paid: [...value, ...value.map((v) => 2 * v)] },
    keys: { [keyName]: [...origin.map(() => "A"), ...origin.map(() => "B")] },
  });
}

test("a key named as a column of the long table is an error, never an overwritten column", () => {
  const error = (key) => (e) => e instanceof Error && new RegExp(`key column "${key}" has the name of a column`).test(e.message);
  for (const key of ["origin", "age", "value", "incremental", "projected"]) {
    const tri = keyed(key);
    assert.throws(() => p.completedChainLadder(tri, "paid"), error(key), key);
    tri.free();
  }
  const rmsep = keyed("rmsep");
  assert.throws(() => p.completedMack(rmsep, "paid"), error("rmsep"));
  // Mack's table has rmsep; the chain ladder's does not, so there the key is a key.
  assert.deepEqual([...new Set(p.completedChainLadder(rmsep, "paid").cells.rmsep)], ["A", "B"]);
  rmsep.free();
  // The percentile columns are named from the levels asked for.
  const q50 = keyed("q50");
  assert.throws(() => p.completedOdpBootstrap(q50, "paid", { nSims: 100, seed: 1 }), error("q50"));
  const other = p.completedOdpBootstrap(q50, "paid", { nSims: 100, seed: 1, levels: [0.25, 0.75] });
  assert.deepEqual([...new Set(other.cells.q50)], ["A", "B"]);
  assert.ok(other.cells.q25 instanceof Float64Array && other.cells.q75 instanceof Float64Array);
  q50.free();
  for (const key of ["std_dev", "q05"]) {
    const tri = keyed(key);
    assert.throws(() => p.completedOdpBootstrap(tri, "paid", { nSims: 100, seed: 1 }), error(key), key);
    tri.free();
  }
  // Names that differ from a column, by case or otherwise, are keys like any other.
  for (const key of ["Age", "projected_", "lob"]) {
    const tri = keyed(key);
    const full = p.completedChainLadder(tri, "paid");
    assert.deepEqual(full.segments.map((s) => s.keys[key]), ["A", "B"], key);
    assert.equal(full.cells[key].length, full.cells.value.length, key);
    assert.deepEqual([...full.cells.projected].filter((x) => x !== 0 && x !== 1), [], key);
    tri.free();
  }
});

test("a key named __proto__ is an own property of keys and of the long table", () => {
  const tri = keyed("__proto__");
  assert.deepEqual(tri.keyNames, ["__proto__"]);
  for (const full of [p.completedChainLadder(tri, "paid"), p.completedMack(tri, "paid", { tail: 1.05 })]) {
    for (const [i, label] of ["A", "B"].entries()) {
      const keys = full.segments[i].keys;
      assert.ok(Object.hasOwn(keys, "__proto__"));
      assert.equal(keys["__proto__"], label);
      assert.deepEqual(Object.keys(keys), ["__proto__"]);
      assert.equal(Object.getPrototypeOf(keys), Object.prototype);
    }
    assert.ok(Object.hasOwn(full.cells, "__proto__"));
    assert.ok(Array.isArray(full.cells["__proto__"]));
    assert.equal(full.cells["__proto__"].length, full.cells.value.length);
    assert.deepEqual([...new Set(full.cells["__proto__"])], ["A", "B"]);
    assert.equal(Object.keys(full.cells)[0], "__proto__");
    assert.equal(Object.getPrototypeOf(full.cells), Object.prototype);
  }
  // The fits' own tables keep the key too.
  const cl = p.chainLadder(tri, "paid");
  assert.ok(Object.hasOwn(cl.byOrigin, "__proto__"));
  assert.deepEqual([...new Set(cl.byOrigin["__proto__"])], ["A", "B"]);
  assert.deepEqual(cl.totals["__proto__"], ["A", "B"]);
  tri.free();
});

test("percentile levels: each column one level's, in either order; colliding names and no levels are errors", () => {
  const tri = keyed("lob");
  const at = (full, levels, level) => {
    const s = full.segments[1];
    const i = s.status.lastIndexOf("projected");
    return s.percentiles[i * levels.length + levels.indexOf(level)];
  };
  const up = p.completedOdpBootstrap(tri, "paid", { nSims: 200, seed: 2, levels: [0.1, 0.9] });
  const down = p.completedOdpBootstrap(tri, "paid", { nSims: 200, seed: 2, levels: [0.9, 0.1] });
  assert.deepEqual([...down.segments[1].levels], [0.9, 0.1]);
  assert.equal(at(up, [0.1, 0.9], 0.1), at(down, [0.9, 0.1], 0.1));
  assert.equal(at(up, [0.1, 0.9], 0.9), at(down, [0.9, 0.1], 0.9));
  assert.ok(at(up, [0.1, 0.9], 0.1) < at(up, [0.1, 0.9], 0.9));
  assert.deepEqual(up.cells.q10, down.cells.q10);
  assert.deepEqual(up.cells.q90, down.cells.q90);
  // Two levels with one column name (six decimals of a percent) are refused before any fit.
  const collide = (e) => e instanceof Error && /levels 0\.500000001 and 0\.5 both have the column name "q50"/.test(e.message);
  assert.throws(() => p.completedOdpBootstrap(tri, "paid", { nSims: 200, seed: 2, levels: [0.500000001, 0.5] }), collide);
  assert.throws(
    () => p.completedOdpBootstrap(tri, "paid", { nSims: 200, seed: 2, levels: [0.5, 0.5] }),
    (e) => e instanceof Error && /both have the column name "q50"/.test(e.message),
  );
  // Levels a little apart keep both columns.
  const near50 = p.completedOdpBootstrap(tri, "paid", { nSims: 200, seed: 2, levels: [0.50001, 0.5] });
  assert.deepEqual(Object.keys(near50.cells).slice(-2), ["q50.001", "q50"]);
  assert.throws(
    () => p.completedOdpBootstrap(tri, "paid", { levels: [] }),
    (e) => e instanceof Error && /levels is empty; give at least one level/.test(e.message),
  );
  tri.free();
});

test("the TypeScript signatures: options optional where they have defaults, required for Bornhuetter-Ferguson", () => {
  for (const dir of ["bundler", "node", "web"]) {
    const dts = readFileSync(join(pkg, dir, "prospicio.d.ts"), "utf8");
    for (const name of ["completedChainLadder", "completedMack", "completedOdpBootstrap"]) {
      assert.ok(dts.includes(`export function ${name}(triangle: Triangle, column: string, options?: any): any;`), `${dir} ${name}`);
    }
    assert.ok(
      dts.includes("export function completedBornhuetterFerguson(triangle: Triangle, column: string, options: any): any;"),
      `${dir} completedBornhuetterFerguson`,
    );
  }
});

test("many distinct levels: every column, in the order given; a late repeat names its first level", () => {
  const tri = keyed("lob");
  const levels = Array.from({ length: 999 }, (_, i) => (999 - i) / 1000);
  const full = p.completedOdpBootstrap(tri, "paid", { nSims: 50, seed: 3, levels });
  assert.deepEqual([...full.segments[0].levels], levels);
  const names = Object.keys(full.cells).slice(-999);
  assert.equal(names[0], "q99.9");
  assert.equal(names[998], "q00.1");
  assert.equal(new Set(names).size, 999);
  assert.throws(
    () => p.completedOdpBootstrap(tri, "paid", { nSims: 50, seed: 3, levels: [...levels, 0.5000000001] }),
    (e) => e instanceof Error && /levels 0\.5 and 0\.5000000001 both have the column name "q50"/.test(e.message),
  );
  // A level out of range is the core's error when no names collide.
  assert.throws(() => p.completedOdpBootstrap(tri, "paid", { levels: [0.5, 1.5] }), (e) => e instanceof Error && /1\.5/.test(e.message));
  tri.free();
});
