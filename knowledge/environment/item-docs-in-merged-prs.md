---
type: Environment Fact
title: How often a merged pull request that changes library code carries its Done bullet and its knowledge entry
description: Of 150 merged pull requests, 107 change a crate's src/; 105 of them append a Done bullet and the other two had a reason, while 51 add no knowledge entry and 43 of those had nothing to record. The Done bullet became a rule of check_pr_diff.py with a waiver file; the knowledge entry did not.
tags: [environment, agents, process, ci, evaluation]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T00:00:00Z }
stale_after: 2027-06-09T00:00:00Z
sources:
  - id: replay
    resource: process:local-session, a replay over the first-parent merges of main from pull request 1093 to 1350 (2026-11-25 to 2026-12-09), with the 51 pull requests that lack a knowledge entry read one at a time
    title: The replay of 150 merged pull requests
  - id: script
    resource: ../validation/scripts/check_pr_diff.py
    title: check_pr_diff.py, the rule 'done bullet'
  - id: readme
    resource: ../changes/README.md
    title: changes/README.md, the waiver file
  - id: ablation
    resource: agents-md-ablation.md
    title: Which sections of AGENTS.md change what an agent delivers
---

# Why it was measured

`AGENTS.md` asks the pull request that finishes an item to append a Done
bullet and to add what the item taught to `knowledge/`. With the full file
a headless run wrote the Done bullet in 5 runs of 6, not 6.[^ablation] A
check can hold a rule on every pull request, but only if few honest pull
requests break it. The pass mark was set before the count: a rule goes
into `check_pr_diff.py` when at most 10 percent of the pull requests it
covers are honest exceptions.

# Facts (2026-12-09)

The last 150 merged pull requests, each read as the diff from its merge
base to its head.[^replay]

| Of the 107 that change a file under `crates/<crate>/src/` | Done bullet | Knowledge fragment or concept |
|---|---|---|
| Have it | 105 | 56 |
| Lack it | 2 | 51 |
| Lack it with a reason | 2 | 43 |
| Should have had it | 0 | 8 |

* **The Done bullet is nearly always there.** The two without one are a
  purge of comments across eight crates (pull request 1311) and the lower
  pull request of a stack whose bullet came with the pull request above it
  (1123). That is 2 percent of the 107.
* **A knowledge entry is often rightly absent.** 43 of the 51 without one
  taught nothing to record: a binding of an existing function, a rename, a
  refactor, a small fix. That is 40 percent of the 107, four times the
  pass mark. 40 of the 51 descriptions say why there is none.
* **"Nothing new" is not a reliable statement.** Of the 8 that should have
  had an entry, 6 said in their description that the item taught nothing
  new. A forced line "no knowledge entry because ..." would have been
  written in those 6 too.
* **The 43 pull requests that change no library code** append a Done
  bullet in 17 cases and add a knowledge entry in 20, so neither is tied
  to library code alone.
* **Squash merges** in the same window (26, of which 21 change library
  code): none lacks a Done bullet, 11 lack a knowledge entry.

# What was done

* `check_pr_diff.py` has a fourth rule, "done bullet": a diff that changes
  a file under `crates/<crate>/src/` appends a bullet to `## Done` of a
  `docs/lanes/done/*.md` file, or adds `changes/waivers/<slug>.md` with a
  line `done-bullet: <reason>`.[^script][^readme] The fold deletes the
  waiver files. A pull request from a fork is exempt.
* Replayed over the same 150 merges, the rule fails pull requests 1311 and
  1123 and no other, and the three older rules give what they gave before.
  None of the 6 folds among them changes library code, so a fold is not
  exempt. Neither of the 2 pull requests open on 2026-12-09 fails it.
* No rule was made for the knowledge entry. It stays in prose in
  `AGENTS.md`, where the sessions and lanes sections get it written in 6
  runs of 6.[^ablation]

# Limits

* The 51 verdicts on a missing knowledge entry are a model's reading of
  each diff and description, not a script's.
* The rule does not check that the bullet is in the done file of the lane
  that owns the crate, that it repeats an id, or that it describes the
  change. A stacked pull request checked against `main` passes on its
  parent's bullet.
* The window is two weeks of one project's history under one version of
  `AGENTS.md`.
* One read of a diff takes about 7 s on the Windows machine (36 git
  processes), the same as before the rule. The self-test's cases each
  build a repository; run eight at a time they took about 2 minutes
  there. One after another they took about 8 minutes, measured while
  other builds loaded the machine, so the two times do not compare.

[^replay]: Local session, 2026-12-09: 150 merges read by script, 51 of
    them then read one at a time.
[^script]: `validation/scripts/check_pr_diff.py` and its self-test
    `test_check_pr_diff.py`.
[^readme]: `changes/README.md`, the section on `changes/waivers/`.
[^ablation]: The 18 runs of 2026-12-08 and 2026-12-09.
