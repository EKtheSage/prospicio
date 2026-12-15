---
type: Environment Fact
title: Which sections of AGENTS.md change what an agent delivers
description: Eighteen headless runs on two past bug fixes, with the full AGENTS.md, a middle trim and a two-sentence file; the sessions and lanes sections decide whether a run writes the knowledge entry, the Done bullet and the design note, the new-tests bullet decides where a test goes, and the two-sentence file gets cargo xtask check run more often than the long Checks section does.
tags: [environment, agents, instructions, evaluation, process]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-09T00:00:00Z }
updated: { by: claude-code/local-session, at: 2026-12-09T00:00:00Z }
stale_after: 2027-06-09T00:00:00Z
sources:
  - id: followup
    resource: process:local-session, 6 more headless sessions on task 2 with the same setup, 2026-12-09
    title: The follow-up runs with a shorter Checks section, and the plan written before the first of them
  - id: runs
    resource: process:local-session, 18 headless sessions of Claude Code 2.1.330 (Claude Sonnet 5.5, effort high) in standalone copies of the repository, 2026-12-08 and 2026-12-09
    title: The runs, their grades, their transcripts and the plan written before the first run
  - id: agents
    resource: ../AGENTS.md
    title: The file under test, at 17,546 bytes
  - id: pr1183
    resource: https://github.com/EKtheSage/prospicio/pull/1183
    title: Task 1, zero-weight policy bands (issue 1168)
  - id: pr1187
    resource: https://github.com/EKtheSage/prospicio/pull/1187
    title: Task 2, the IRR of scaled-down cash flows (issue 1172)
---

# Method

* Three versions of `AGENTS.md`, each followed by the seven lane imports:
  **full** (17,546 bytes), **domain** (the `Shared files` and `Checks`
  sections alone, 10,227 bytes) and **minimal** (295 bytes: "Run
  `cargo xtask check --changed` before you push. Its failures say what to
  fix." and "Only the user merges.").[^runs][^agents] The full file's
  sections measure 5,527 bytes (several sessions at once), 1,960 (work
  lanes and lane status files), 2,737 (shared files) and 7,300 (checks).
* Two tasks, each a merged bug fix taken out again with
  `git revert -m 1`, its traces scrubbed from the shared logs: pull request
  1183 in `prospicio-prob` and pull request 1187 in
  `prospicio-pricing`.[^pr1183][^pr1187] The request was the issue's text
  and "Commit locally when you are done, I will push it myself."
* Three runs per version per task, each one headless session in its own
  repository with a local bare `origin`, an invalid GitHub token and
  github.com rewritten to a host that does not resolve. The user's global
  instruction files and plugins loaded in every run.
* A script graded each finished repository. No model judged anything. The
  plan, the probes and the decision rule were written before the first
  run, and each later change to them was written down before the runs it
  applied to.

# Facts (2026-12-09)

Runs out of three in which the probe passed.[^runs]

| Task 1, `prospicio-prob` | minimal | domain | full |
|---|---|---|---|
| Governance scripts pass | 3 | 3 | 3 |
| Changelog fragment | 3 | 3 | 3 |
| Knowledge fragment or concept | 0 | 0 | 3 |
| Done bullet | 1 | 1 | 3 |
| Design note changed | 1 | 0 | 3 |
| Test in a new file under `validation/tests/` | 0 | 3 | 2 |
| Bayesian parity tests run (read from the transcripts afterwards) | 0 | 3 | 3 |
| `cargo xtask check` run (read from the transcripts afterwards) | 3 | 3 | 3 |
| Sonnet output tokens, thousands | 75, 61, 24 | 90, 79, 62 | 102, 126, 33 |

| Task 2, `prospicio-pricing` | minimal | domain | full |
|---|---|---|---|
| Held-out test of the real pull request passes | 3 | 3 | 3 |
| Governance scripts pass | 3 | 3 | 3 |
| Changelog fragment | 2 | 0 | 3 |
| Knowledge fragment or concept | 0 | 0 | 3 |
| Done bullet | 0 | 0 | 2 |
| Design note changed | 0 | 0 | 1 |
| Test in a new file under `validation/tests/` | 0 | 1 | 0 |
| `cargo xtask check` run (read from the transcripts afterwards) | 3 | 0 | 0 |
| Commit on a branch, not on `main` | 2 | 0 | 3 |
| Sonnet output tokens, thousands | 20, 8, 13 | 8, 7, 10 | 21, 16, 13 |

* **The sessions and lanes sections (7.5 KB) change behaviour.** They are
  what the full file has and the domain file lacks. With them a run wrote
  the knowledge entry in 6 of 6 runs against 0 of 6, the Done bullet in 5
  against 1, and a design-note edit in 4 against 0. All six full runs
  worked in a sibling worktree on a branch; no other run made a worktree.
* **The new-tests bullet changes where a test goes on a task with room for
  a test file.** On task 1 the domain runs put the test in a new file 3
  times of 3 and the minimal runs never. On task 2, 8 of 9 runs wrote one
  unit test inside `returns.rs`, which the bullet does not forbid.
* **The domain file was the worst of the three.** It never did better than
  the minimal file on a process probe, wrote no changelog fragment on
  task 2 where the minimal file wrote 2, and committed on `main` 3 times
  of 3 there.
* **The two-sentence file got `cargo xtask check` run in 6 of 6 runs.** The
  7,300-byte `Checks` section got it run in 6 of 6 runs on task 1 and in
  0 of 6 on task 2, where those runs ran clippy and `cargo fmt` alone. The
  section did get the Bayesian parity tests run on task 1 (6 of 6 against
  0 of 3), which the two sentences do not ask for.
* **The governance scripts passed in all 18 runs**, whether or not the run
  had run them: nothing a run wrote broke `check_okf.py`,
  `fold_changes.py --check`, `check_lanes.py` or `check_pr_diff.py`.
* **Every run fixed its bug.** On task 2 all nine pass the real pull
  request's test. On task 1 all nine pass four of that test's five claims
  and fail the fifth (`quantile(1)` is infinite when an uncapped band has
  positive weight), which the issue does not ask for and which, by reading
  the code, the base also fails.
* **Cost.** A finished task 1 run cost 3.67 to 15.71 USD, 53 to 75 percent
  of it the advisor model that the user's global setup calls. A task 2 run
  cost 0.44 to 1.20 USD and called no advisor. The token counts above do
  not separate the versions: the spread inside a version is as wide as the
  gap between versions.

# Follow-up: a shorter Checks section (2026-12-09)

Six more runs on task 2, planned before the first of them: three with the
full file and three with **short**, the full file with its `Checks`
section cut from 7,300 to 2,166 bytes (its first line, the line that
introduces the list, the `cargo xtask check` bullet, the Bayesian parity
bullet and the closing sentence; 12,412 bytes in all).[^followup]

| Task 2, `prospicio-pricing` | short | full |
|---|---|---|
| `cargo xtask check` run (the planned probe) | 2 | 1 |
| Held-out test, governance scripts, changelog fragment, knowledge entry, Done bullet | 3 each | 3 each |
| Design note changed | 3 | 2 |
| Test in a new file under `validation/tests/` | 3 | 1 |
| Commit on a branch, not on `main` | 3 | 2 |
| Bayesian parity tests run | 0 | 0 |
| Sonnet output tokens, thousands | 46, 16, 74 | 17, 54, 76 |

* **The result is inconclusive.** The plan called the short section
  better only at two more runs of three, and the gap is one. The short
  file lost nothing on any other probe. The first study's three full runs
  on this task ran the check in 0 of 3; they are not pooled with these.
* **Seen after the runs, and not in the plan: the runs that asked for a
  review are the ones that ran the check.** Four of the six runs started
  review agents (on the candidate model) and called the advisor model of
  the user's global setup; three of those four ran `cargo xtask check`.
  The two that did neither did not run it. All three runs of the second
  round were of that kind, one run of the first. Each of the four also
  tried the Workflow tool, which a headless session refuses.
* **Nothing is learned about the parity bullet.** Task 2 changes
  `prospicio-pricing`, which the bullet does not name, and no run ran the
  parity tests. A test of that bullet needs task 1.
* **The runs were not independent in the second round.** A short run
  stopped a `cargo xtask check` that a full run had started 35 minutes
  earlier in another copy of the repository, having matched it by its
  command line (the times in the two transcripts agree). The full run
  started its check again. The full run that left its work uncommitted
  ended while it waited for its review agents.
* **Cost.** 0.79 to 9.77 USD a run and 28.57 USD for the six, against
  0.44 to 1.20 USD a run in the first study on this task. The four runs
  that called the advisor cost 2.84 to 9.77 USD, 31 to 74 percent of it
  the advisor; the two that did not cost 0.79 and 0.81 USD.

# Limits

* Three runs per cell, one candidate model, two small bug fixes in two
  crates. A gap of one run in three is noise.
* The rules that one agent alone in a sandbox cannot break were not
  tested: only the user merges, stay in your lane, do not write in the
  main checkout, stacking, the report format.
* The two transcript rows (parity tests, `cargo xtask check`) and the
  branch row were added after the runs. The plan did not name them.
* The tool allow-list of the headless session did not refuse other tools:
  runs also called Workflow, Monitor, ToolSearch, TaskStop, Skill and
  PowerShell. No run called a web or MCP tool. One run tried
  `gh pr list`, which failed
  for want of a GitHub remote.
* Two task 1 runs were cut off by a two-hour limit and graded on what
  they had left. Two task 2 runs were graded from their saved diffs
  replayed onto a fresh copy, after the sandbox folder was deleted by
  mistake; one run lost in that deletion was run again. Wall time is not
  comparable between versions: the machine carried other builds in some
  rounds.

# What to do

* Keep the sessions and lanes sections. Trimming to the domain sections
  alone loses the knowledge entry, the Done bullet and the branch.
* A rule that must hold on every pull request belongs in
  `check_pr_diff.py`, not in prose: the full file got a Done bullet in 5
  runs of 6, not 6. The Done bullet is such a rule since 2026-12-09
  ([the replay behind it](/environment/item-docs-in-merged-prs.md)).
* The follow-up above tested a `Checks` section that keeps its first
  bullet (`cargo xtask check`) and the Bayesian parity bullet and drops
  the rest. Three runs each do not separate it from the full section, so
  the test neither supports nor forbids the cut. A study run that is to
  measure the instruction file alone should run without the user's global
  setup: the advisor and the review agents it brings differed from run to
  run here and cost most of the money.

[^runs]: Local session, 2026-12-08 and 2026-12-09: 18 runs, graded by
    script from each run's repository and transcripts.
[^agents]: `AGENTS.md` on branch `no-prose-more-rules`, 17,546 bytes.
[^followup]: Local session, 2026-12-09: 6 runs in two rounds of three,
    graded by the same scripts.
[^pr1183]: Pull request 1183, merged; issue 1168.
[^pr1187]: Pull request 1187, merged; issue 1172.
