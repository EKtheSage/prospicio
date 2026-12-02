// The completed triangle of a fit, from the npm package (#1274). Run it on
// the built package (`cargo xtask wasm` builds target/wasm/pkg):
//
//   node crates/prospicio-wasm/js/completed.example.mjs
//
// In your own code, import from "prospicio" instead of the path below.

import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const pkg = process.env.PROSPICIO_WASM_PKG ?? join(here, "..", "..", "..", "target", "wasm", "pkg");
const { Triangle, completedChainLadder, completedMack, completedOdpBootstrap } = createRequire(import.meta.url)(pkg);

// A small paid triangle, cumulative, one row per observed cell.
const tri = Triangle.fromLong({
  origin: [2019, 2019, 2019, 2019, 2020, 2020, 2020, 2021, 2021, 2022],
  development: [12, 24, 36, 48, 12, 24, 36, 12, 24, 12],
  value: [100, 150, 165, 170, 110, 172, 186, 120, 175, 130],
});

/** Prints one segment's grid: origins down, ages across, `*` after a projected value. */
function show(title, s, cell = (i) => s.values[i]) {
  const [nOrigins, nAges] = s.shape;
  console.log(`${title}${s.hasTailAge ? " (last age is the tail's)" : ""}`);
  console.log(["origin", ...s.development].map((x) => String(x).padStart(10)).join(""));
  for (let o = 0; o < nOrigins; o++) {
    const row = [];
    for (let d = 0; d < nAges; d++) {
      const i = o * nAges + d;
      const v = cell(i);
      const mark = s.status[i] === "projected" ? "*" : " ";
      row.push((Number.isNaN(v) ? "" : v.toFixed(1) + mark).padStart(10));
    }
    console.log(s.origins[o].padStart(10) + row.join(""));
  }
}

// The chain ladder, with a 5% tail: one more age, where every row is at its ultimate.
const cl = completedChainLadder(tri, "value", { tail: 1.05 }).segments[0];
show("Chain ladder, cumulative", cl);
console.log("reserves by origin:", [...cl.reserves].map((r) => r.toFixed(1)).join(", "));

// Mack: the same cells, with each projected cell's standard error.
const mack = completedMack(tri, "value").segments[0];
show("Mack, standard error of each projected cell", mack, (i) => mack.predictionError[i]);

// The ODP bootstrap: each projected cell's mean, standard deviation and percentiles.
const boot = completedOdpBootstrap(tri, "value", { nSims: 2000, seed: 1, levels: [0.5, 0.95] }).segments[0];
const [, nAges] = boot.shape;
const last = (o) => o * nAges + nAges - 1;
const level = boot.levels.indexOf(0.95);
show("ODP bootstrap, mean of each cell", boot);
show("ODP bootstrap, 95th percentile of each cell", boot, (i) => boot.percentiles[i * boot.levels.length + level]);
console.log(
  `2022's ultimate: mean ${boot.values[last(3)].toFixed(1)}, sd ${boot.stdDev[last(3)].toFixed(1)}, ` +
    `95% ${boot.percentiles[last(3) * boot.levels.length + level].toFixed(1)} (${boot.nSims} simulations)`,
);

// The same cells as one long table, for a chart or a data frame.
const cells = completedOdpBootstrap(tri, "value", { nSims: 2000, seed: 1 }).cells;
console.log("long table columns:", Object.keys(cells).join(", "));

tri.free();
