---
type: Environment Fact
title: Reverting a merge whose fragments were folded
description: git revert of a merged pull request whose change fragments a later fold consumed applies cleanly but leaves the pull request described in CHANGELOG.md, knowledge/log.md, the knowledge index and the lane's done file, and leaves the knowledge index pointing at a deleted concept.
tags: [environment, git, changelog, knowledge, lanes]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-08T00:00:00Z }
stale_after: 2027-06-08T00:00:00Z
sources:
  - id: run
    resource: process:local-session, git revert -m 1 of the merge of pull request 1183 on a scratch worktree, 2026-12-08
    title: What the revert removed and what it left
  - id: fold
    resource: ../validation/scripts/fold_changes.py
    title: The fold deletes the fragments and writes their lines into the shared logs
---

# Facts (2026-12-08)

* `git revert -m 1` of pull request 1183's merge applied with no conflict
  and changed four files: the code, the design note, the knowledge concept
  and the test file.[^run]
* The fold had already deleted that pull request's two fragments and
  written their lines into `CHANGELOG.md` and `knowledge/log.md`, so the
  revert left both lines in place.[^fold] It also left the concept's line
  in `knowledge/findings/index.md` and the Done bullet in
  `docs/lanes/done/probability.md`, since both files merge by union, which keeps a line that one side removes.[^run]
* `check_okf.py knowledge` then fails: the index links to a concept file
  that no longer exists.[^run]

# What to do

* After such a revert, delete the pull request's line from the four files
  by hand and run `check_okf.py knowledge`.

[^run]: Local session, scratch worktree, 2026-12-08.
[^fold]: `validation/scripts/fold_changes.py`.
