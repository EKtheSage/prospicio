---
type: Finding
title: serde_json reads 127 levels of nesting, so a nested copula document holds a tree of at most 63 levels
description: serde_json's parser refuses text nested more than 127 levels deep while its writer has no limit, so a writer of a recursive document can produce text its own reader refuses; the risk_rs.copula document takes two levels per level of a nested Archimedean tree, reads 63 levels and not 64, and to_json refuses a deeper tree.
tags: [serialisation, serde-json, copula, nesting, limits]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-08T12:00:00Z }
verified: { by: process:ci, at: 2026-12-08T12:00:00Z }
sources:
  - id: test
    resource: ../crates/prospicio-prob/src/copula_serial.rs
    title: Unit test a_tree_is_saved_to_the_depth_the_reader_takes, run in every cargo test
  - id: note
    resource: ../docs/design/risk.md
    title: Design note, the copulas and their saved document
  - id: count-test
    resource: ../crates/prospicio-prob/src/count_serial.rs
    title: Unit test a_chain_is_saved_to_the_depth_the_reader_takes, run in every cargo test
---

# What was found

`serde_json::from_str` stops with "recursion limit exceeded" when the text
opens more than 127 objects and lists inside one another (serde_json 1.0,
without its `unbounded_depth` feature). `serde_json::to_string` has no such
limit. A document that nests a value inside itself can therefore be written
and then refused by the reader of the same build.[^test]

In the `risk_rs.copula` document the top object is level 1, the object of
the node at level `k` of a nested Archimedean tree is level `2k`, and its
`leaves` and `children` lists are level `2k + 1`. A tree of 63 levels (the
nodes on the path from the root to the deepest node) reloads; one of 64
does not. `NestedArchimedeanCopula::new` builds either.

# What the document does

`AnyCopula::to_json` and `NestedArchimedeanCopula::to_json` return an error
for a tree of more than 63 levels, so every document written reloads.[^note]
Lifting the reader's limit was not taken: it needs `unbounded_depth` and a
guard against stack overflow on hostile text, and the constructor, the
sampler and the cdf recurse over the tree as well.

# Where else it applies

Any reader built on `serde_json::from_str` has the same limit. The count
document (`risk_rs.count_distribution`) nests a count inside a
zero-modified or compound Poisson count, one level of JSON for each count
on the chain, the outermost included, and one more for a mixed Poisson
count's `mixing` object or an empirical count's `probs` list. A chain of
127 counts, the innermost included, reloads when the innermost is a
Poisson, negative binomial, binomial or logarithmic count and one of 128
does not; when the innermost is a mixed Poisson or empirical count a chain
of 126 counts reloads and one of 127 does not. `CountDist::to_json` returns
an error for a document that would nest more than 127 levels
(#1316).[^count-test]

[^test]: `crates/prospicio-prob/src/copula_serial.rs`, the test `a_tree_is_saved_to_the_depth_the_reader_takes`.
[^note]: `docs/design/risk.md`, "What exists", the copulas' saved document.
[^count-test]: `crates/prospicio-prob/src/count_serial.rs`, the test `a_chain_is_saved_to_the_depth_the_reader_takes`.
