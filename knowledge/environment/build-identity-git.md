---
type: Environment Fact
title: Finding the commit a binding crate is built from
description: The binding crates' build scripts ask git for the commit, the working tree's top level and the paths of HEAD and the ref files; in a git worktree those paths lie in the main repository's .git, and a crate copied into a source tarball can sit inside another repository, so the top level must be compared with the workspace root.
tags: [environment, bindings, git, build]
status: stable
generated: { by: claude-code/local-session, at: 2026-12-10T12:00:00Z }
stale_after: 2027-06-10T00:00:00Z
sources:
  - id: script
    resource: ../../crates/prospicio-python/build_identity.rs
    title: The build identity rules and build script (#1323)
  - id: run
    resource: process:local-session, branch t3/build-identity-1323, git 2.54.0 on Windows
    title: The build script's output in a git worktree, 2026-12-10
---

# What git gives a build script

Seen with git 2.54.0 on Windows on 2026-12-10, running in a crate
directory (`crates/prospicio-r`):

- `git rev-parse --show-toplevel HEAD` prints the working tree's top level
  (with forward slashes, `C:/Users/...`) and then the commit. In a git
  worktree the top level is the worktree, so it matches the workspace root
  two levels above `CARGO_MANIFEST_DIR` after both are canonicalised
  (`std::fs::canonicalize` gives `\\?\C:\...` on Windows for both).
- In a worktree `.git` is a file, so the HEAD file is not
  `<root>/.git/HEAD`. `git rev-parse --git-path HEAD` gives
  `<main repository>/.git/worktrees/<name>/HEAD`, and `--git-path
  refs/heads/<branch>` and `--git-path packed-refs` give paths in the main
  repository's `.git` (shared by every worktree). Both came back absolute.
- In a plain repository, run from a subdirectory, the same command gives
  paths relative to the current directory (`../../.git/HEAD`), so the
  script joins them to the directory it ran git in.
- `git symbolic-ref -q HEAD` fails on a detached HEAD (as CI checks out a
  pull request's merge commit); then HEAD's file alone says when it moves.

# Why the top level is compared

`R/prospicio/bootstrap.R` copies `prospicio-r` and the crates it depends on
into `src/rust/` of the R package's source tarball. Unpacked inside some
other git repository, git run in the copy answers for that repository, and
the build would record its commit. The build script therefore takes a
commit only when git's top level is the workspace root; in the tarball the
root is `src/rust`, never a top level, so such a build has none.

# Rerunning

Cargo treats a `rerun-if-changed` path that does not exist as changed on
every build, so the script names only the files that exist. A branch whose
ref is only in `packed-refs` (after `git pack-refs`) gains a loose ref
file on its next commit without HEAD or `packed-refs` changing. In a
reftable repository (`git init --ref-format=reftable`, git 2.54)
`.git/HEAD` always holds `ref: refs/heads/.invalid`, and neither
`packed-refs` nor the branch's loose ref exists. Watching those three
alone keeps the old id in both cases, so the script also watches
`--git-path logs/HEAD`, HEAD's reflog, which git appends to on every move
of HEAD, commits included, and `--git-path reftable/tables.list`, which a
reftable repository rewrites on every ref update. Only a packed branch ref
without a reflog (`core.logAllRefUpdates` off) is still missed.
`a_commit_changes_a_watched_file` in
`validation/tests/probability_build_identity.rs` commits in a packed and
a reftable repository and checks that a watched file changes.
