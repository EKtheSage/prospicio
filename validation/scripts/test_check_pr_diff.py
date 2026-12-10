"""Self-test of check_pr_diff.py on throwaway git repositories.

    python3 validation/scripts/test_check_pr_diff.py

CI runs it before check_pr_diff.py on the real diff. Each case costs a dozen
git processes, so the cases run side by side: run() starts one and returns
at once, the expect helpers queue their check on it, and settle() waits and
counts the failures.
"""

import concurrent.futures
import contextlib
import io
import os
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import check_pr_diff  # noqa: E402

BASE = {
    "knowledge/log.md": "# Log\n\n## 2026-01-01\n\n* **Note**: old.\n",
    "CHANGELOG.md": "# Changelog\n\n## Unreleased\n\n- old (#1).\n\n## 0.1.0 (2026-01-01)\n\n- released.\n",
    "changes/knowledge/2026-01-02-old-branch.md": "* **Note**: pending.\n",
    "changes/changelog/old-branch.md": "### Pricing\n\n- pending.\n",
    "docs/lanes/lane.md": (
        "# Lane\n\n**Owns:** a\n\n## Next\n\n- #5 finished item\n- [open] open item\n"
        "- #7 finished in another lane\n"
    ),
    "docs/lanes/done/lane.md": "# Lane\n\n## Done\n\n- Did the first one (#5).\n",
    "docs/lanes/other.md": "# Other\n\n## Next\n\n- [other-item] other item\n",
    "docs/lanes/done/other.md": "# Other\n\n## Done\n\n- Did a thing from another lane (#7).\n",
    # Library code for the Done bullet rule. The base has no changes/waivers/
    # folder, as a base from before the folder existed.
    "crates/x/src/lib.rs": "pub fn x() {}\n",
}


def git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    )


def write(repo, files):
    for name, text in files.items():
        path = repo / name
        if text is None:
            path.unlink()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            path.write_bytes(text)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")


def make_base(repo, base_branch="main", base=None):
    git(repo, "init", "-q", "-b", base_branch)
    write(repo, base or BASE)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")


POOL = concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1))
PENDING = []  # (case still running, check, the check's other arguments)


def run(*args, **kwargs):
    """Start one case of run_now() and return it while it runs."""
    return POOL.submit(run_now, *args, **kwargs)


def later(check):
    """Queue `check(errors, ...)` on a case that run() started. The queued
    form returns 0, so `failures += expect(run(...), ...)` reads as before."""

    def queue(case, *args):
        PENDING.append((case, check, args))
        return 0

    return queue


def settle():
    """Wait for every queued case and count the checks that fail."""
    failures = sum(check(case.result(), *args) for case, check, args in PENDING)
    PENDING.clear()
    return failures


def run_now(edits, branch="feature/x", uncommitted=False, fork=False, base=None, stacked=(), ref=False):
    """The errors check_pr_diff reports for `edits` ({path: text, or None to
    delete}) made on top of BASE, committed or left in the working tree. The
    head read is the working tree, as main() reads it; ref=True reads the
    commit instead, as a replay over history does."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = pathlib.Path(tmp)
        make_base(repo, base=base)
        git(repo, "checkout", "-q", "-b", "work")
        write(repo, edits)
        if not uncommitted:
            git(repo, "add", "-A")
            git(repo, "commit", "-q", "-m", "work")
        head = "work" if ref and not uncommitted else None
        base_side, head_side = check_pr_diff.read_diff(repo, "main", head)
        return check_pr_diff.problems(base_side, head_side, branch, fork, stacked)


@later
def expect(errors, fragment, case):
    if not any(fragment in e for e in errors):
        print(f"FAIL {case}: expected an error containing {fragment!r}, got {errors}")
        return 1
    return 0


@later
def expect_clean(errors, case):
    if errors:
        print(f"FAIL {case}: expected no error, got {errors}")
        return 1
    return 0


@later
def expect_one(errors, fragments, case):
    """One error, which contains every one of `fragments`."""
    if len(errors) != 1 or not all(f in errors[0] for f in fragments):
        print(f"FAIL {case}: expected one error containing each of {fragments!r}, got {errors}")
        return 1
    return 0


def call_main(repo, *args, **env):
    """(exit code, printed lines) of check_pr_diff.main run in `repo`: with
    no argument against origin/main, as a local run outside CI. `env` sets
    the variables that a CI run sets."""
    names = ("GITHUB_EVENT_NAME", "GITHUB_HEAD_REF", "PR_FROM_FORK")
    old = os.getcwd()
    os.chdir(repo)
    for name in names:
        os.environ.pop(name, None)
    os.environ.update(env)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            code = check_pr_diff.main(["check_pr_diff.py", *args])
    finally:
        os.chdir(old)
        for name in names:
            os.environ.pop(name, None)
    return code, buf.getvalue().strip().splitlines()


def stale_base_line():
    """A failure against origin/main ends with the line about git fetch."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = pathlib.Path(tmp)
        make_base(repo)
        git(repo, "branch", "origin/main")
        git(repo, "checkout", "-q", "-b", "feature/x")
        write(repo, {"knowledge/log.md": "# Log\n\nhand edit\n"})
        git(repo, "add", "-A")
        git(repo, "commit", "-q", "-m", "work")
        code, lines = call_main(repo)
    last = lines[-1]
    if code != 1 or "git fetch origin" not in last:
        print(f"FAIL stale base: exit {code}, last line {last!r}")
        return 1
    return 0


def done_bullet_from_main():
    """The whole script on a working tree: a new file under a crate's src/
    that git does not track yet fails with the branch's own waiver path, and
    that waiver file, also untracked, lets the diff pass."""
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        repo = pathlib.Path(tmp)
        make_base(repo)
        git(repo, "branch", "origin/main")
        git(repo, "checkout", "-q", "-b", "feature/x")
        write(repo, {"crates/x/src/new.rs": "pub fn y() {}\n"})
        code, lines = call_main(repo)
        text = "\n".join(lines)
        if code != 1 or "rule 'done bullet'" not in text or "changes/waivers/feature-x.md" not in text:
            print(f"FAIL done bullet from main: exit {code}, printed {lines}")
            failures += 1
        write(repo, {"changes/waivers/feature-x.md": "done-bullet: a file moved, nothing finished.\n"})
        code, lines = call_main(repo)
        if code != 0 or not lines[-1].startswith("ok:") or "Done bullet" not in lines[-1]:
            print(f"FAIL waiver from main: exit {code}, printed {lines}")
            failures += 1
    return failures


def done_bullet_in_ci():
    """The whole script as ci.yml runs it: a depth 2 checkout of the merge
    commit of a pull request, read against HEAD^1, with the three variables.
    The base branch has moved on with library code and a Done bullet of its
    own, which do not count for the pull request."""
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        origin = pathlib.Path(tmp) / "origin"
        origin.mkdir()
        make_base(origin)
        git(origin, "checkout", "-q", "-b", "feature/x")
        write(origin, {"crates/x/src/new.rs": "pub fn y() {}\n"})
        git(origin, "add", "-A")
        git(origin, "commit", "-q", "-m", "work")
        git(origin, "checkout", "-q", "main")
        write(
            origin,
            {
                "crates/x/src/other.rs": "pub fn z() {}\n",
                "docs/lanes/done/lane.md": BASE["docs/lanes/done/lane.md"] + "- Main's own (#9).\n",
            },
        )
        git(origin, "add", "-A")
        git(origin, "commit", "-q", "-m", "main moves")
        git(origin, "checkout", "-q", "--detach", "main")
        git(origin, "merge", "-q", "--no-ff", "-m", "merge", "feature/x")
        git(origin, "branch", "pull", "HEAD")
        clone = pathlib.Path(tmp) / "clone"
        git(tmp, "clone", "-q", "--depth", "2", "--branch", "pull", origin.as_uri(), "clone")
        git(clone, "checkout", "-q", "--detach", "HEAD")
        ci = {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_HEAD_REF": "feature/x"}
        code, lines = call_main(clone, "HEAD^1", PR_FROM_FORK="false", **ci)
        text = "\n".join(lines)
        if (
            code != 1
            or "rule 'done bullet'" not in text
            or "(crates/x/src/new.rs)" not in text
            or "changes/waivers/feature-x.md" not in text
        ):
            print(f"FAIL done bullet in CI: exit {code}, printed {lines}")
            failures += 1
        code, lines = call_main(clone, "HEAD^1", PR_FROM_FORK="true", **ci)
        if code != 0:
            print(f"FAIL done bullet in CI, from a fork: exit {code}, printed {lines}")
            failures += 1
        code, lines = call_main(clone, "HEAD^1", GITHUB_EVENT_NAME="push")
        if code != 0 or "skipped" not in lines[-1]:
            print(f"FAIL done bullet in CI, on a push: exit {code}, printed {lines}")
            failures += 1
    return failures


def main():
    failures = 0
    log = BASE["knowledge/log.md"] + "* **Note**: new.\n"
    changelog = BASE["CHANGELOG.md"].replace("- old (#1).\n", "- old (#1).\n- new (#2).\n")
    fold = {
        "knowledge/log.md": log,
        "CHANGELOG.md": changelog,
        "changes/knowledge/2026-01-02-old-branch.md": None,
        "changes/changelog/old-branch.md": None,
    }
    lane = BASE["docs/lanes/lane.md"]
    done = BASE["docs/lanes/done/lane.md"]

    # The shared logs and what a fold is.
    failures += expect(run({"knowledge/log.md": log}), "shared logs", "log edited by hand")
    failures += expect(run({"CHANGELOG.md": changelog}), "shared logs", "changelog edited by hand")
    failures += expect(
        run({"CHANGELOG.md": changelog}, uncommitted=True), "shared logs", "changelog edited, uncommitted"
    )
    failures += expect_clean(run(fold, branch="fold"), "a fold")
    failures += expect(
        run({"knowledge/log.md": log, "changes/knowledge/2026-01-02-old-branch.md": None}),
        "shared logs",
        "a log edit next to one deleted fragment",
    )
    failures += expect(
        run(
            {
                **fold,
                "changes/changelog/new-name.md": BASE["changes/changelog/old-branch.md"],
            },
            branch="fold",
        ),
        "shared logs",
        "a log edit next to a renamed fragment",
    )
    failures += expect(
        run({**fold, "changes/knowledge/2026-01-03-fold.md": "* **Note**: x.\n"}, branch="fold"),
        "shared logs",
        "a log edit with a fragment added",
    )
    failures += expect_clean(
        run({"changes/changelog/feature-x.md": "### Pricing\n\n- new.\n"}), "a fragment added"
    )

    # Corrections to released notes: the Unreleased section stays, the log is fold-only.
    failures += expect_clean(
        run({"CHANGELOG.md": BASE["CHANGELOG.md"].replace("- released.", "- released, corrected.")}),
        "a correction below the first release heading",
    )
    failures += expect(
        run({"CHANGELOG.md": BASE["CHANGELOG.md"].replace("- old (#1).", "- old, edited (#1).")}),
        "Unreleased",
        "the Unreleased section edited",
    )
    failures += expect(
        run({"knowledge/log.md": BASE["knowledge/log.md"].replace("old.", "old, corrected.")}),
        "shared logs",
        "the knowledge log corrected by hand",
    )

    # Lane files: only bullets are append-only.
    pruned = lane.replace("- #5 finished item\n", "").replace("- #7 finished in another lane\n", "")
    failures += expect_clean(run({"docs/lanes/lane.md": pruned}), "a prune")
    failures += expect_clean(
        run({"docs/lanes/lane.md": lane.replace("- #7 finished in another lane\n", "")}),
        "a prune excused by another lane's Done bullet",
    )
    failures += expect_clean(
        run(
            {
                "docs/lanes/lane.md": lane.replace("**Owns:** a", "**Owns:** a and b").replace(
                    "# Lane", "# Lane title"
                )
            }
        ),
        "a header, title and prose edit",
    )
    failures += expect_clean(
        run({"docs/lanes/done/lane.md": done + "- Another (#6).\n"}), "an append to the done file"
    )
    failures += expect_clean(
        run({"docs/lanes/lane.md": lane + "- [new-item] new item\n"}), "an append to the lane file"
    )
    blank_to_bullet = lane.replace("## Next\n\n", "## Next\n") + "- [new-item] x\n"
    failures += expect_clean(
        run({"docs/lanes/lane.md": blank_to_bullet}), "a blank line replaced by a bullet"
    )
    failures += expect(
        run({"docs/lanes/lane.md": lane.replace("- [open] open item\n", "")}),
        "the fold prunes the Next bullet once a Done bullet repeats its id",
        "an open Next bullet removed",
    )
    failures += expect(
        run(
            {
                "docs/lanes/lane.md": lane.replace("- [open] open item\n", ""),
                "docs/lanes/done/lane.md": done + "- Did it ([open]).\n",
            }
        ),
        "the fold prunes the Next bullet once a Done bullet repeats its id",
        "a feature PR appends its Done bullet and deletes its Next bullet",
    )
    failures += expect(
        run({"docs/lanes/done/lane.md": done.replace("- Did the first one (#5).\n", "")}),
        "Done bullets are never edited",
        "a Done bullet removed",
    )
    first, second = "- Did the first one (#5).\n", "- Did the second one (#6).\n"
    failures += expect(
        run(
            {"docs/lanes/done/lane.md": "# Lane\n\n## Done\n\n" + second + first},
            base={**BASE, "docs/lanes/done/lane.md": done + second},
        ),
        "reordered",
        "the Done bullets reordered",
    )
    failures += expect(
        run({"docs/lanes/done/lane.md": done.replace("first", "second")}),
        "Done bullets are never edited",
        "a Done bullet edited",
    )
    failures += expect(
        run({"docs/lanes/lane.md": pruned, "docs/lanes/done/lane.md": "# Lane\n\n## Done\n\n"}),
        "append-only",
        "a Next bullet removed whose Done bullet is gone",
    )
    failures += expect(
        run({"docs/lanes/lane.md": lane.replace("open item", "open item, reworded")}),
        "the fold prunes the Next bullet once a Done bullet repeats its id",
        "a Next bullet reworded",
    )

    # Fragment names, and a fork's own branch name.
    failures += expect(
        run({"changes/knowledge/2026-02-01-other.md": "* **Note**: x.\n"}), "fragment names", "knowledge name"
    )
    failures += expect(
        run({"changes/changelog/other.md": "### Pricing\n\n- x.\n"}), "fragment names", "changelog name"
    )
    failures += expect(
        run({"changes/knowledge/feature-x.md": "* **Note**: x.\n"}), "fragment names", "knowledge name without a date"
    )
    failures += expect(
        run({"changes/changelog/other.md": "### Pricing\n\n- x.\n"}, uncommitted=True),
        "fragment names",
        "a fragment not yet added to git",
    )
    failures += expect_clean(
        run(
            {
                "changes/knowledge/2026-02-01-feature-x.md": "* **Note**: x.\n",
                "changes/changelog/feature-x.md": "### Pricing\n\n- x.\n",
            }
        ),
        "fragments named for the branch",
    )
    failures += expect_clean(
        run({"changes/changelog/other.md": "### Pricing\n\n- x.\n"}, fork=True), "a fragment from a fork"
    )

    # A stacked pull request carries its parent's fragments.
    parents = {"changes/changelog/claude-parent.md": "### Pricing\n\n- x.\n"}
    failures += expect_clean(run(parents, stacked={"claude-parent"}), "a stacked parent's fragment")
    failures += expect(run(parents), "fragment names", "another branch's fragment, not merged in")

    # A release with nothing pending moves the Unreleased section under its heading.
    released = {k: v for k, v in BASE.items() if not k.startswith("changes/")}
    moved = released["CHANGELOG.md"].replace(
        "## Unreleased\n\n- old (#1).\n", "## Unreleased\n\n## 0.2.0 (2026-02-01)\n\n- old (#1).\n"
    )
    failures += expect_clean(run({"CHANGELOG.md": moved}, base=released), "a release with no pending fragment")
    failures += expect(
        run({"CHANGELOG.md": moved.replace("## Unreleased\n", "## Unreleased\n\n- new (#3).\n")}, base=released),
        "shared logs",
        "a release that also adds an Unreleased line",
    )

    # The Done bullet rule: a diff that changes a crate's src/ appends a Done
    # bullet or adds a waiver.
    src = {"crates/x/src/lib.rs": "pub fn x() -> u8 {\n    1\n}\n"}
    appended = {"docs/lanes/done/lane.md": done + "- Another (#6).\n"}
    waiver = {"changes/waivers/feature-x.md": "done-bullet: a mechanical rename across lanes.\n"}
    failures += expect(run(src), "done bullet", "src changed, no Done bullet")
    failures += expect_clean(run({**src, **appended}), "src changed, a Done bullet appended")
    failures += expect_clean(
        run({**src, "docs/lanes/done/other.md": BASE["docs/lanes/done/other.md"] + "- More (#8).\n"}),
        "src changed, a Done bullet appended in another lane's done file",
    )
    failures += expect_clean(run({**src, **waiver}), "src changed, a waiver")
    failures += expect_clean(
        run({**src, "changes/waivers/feature-x.md": "\ndone-bullet: a revert.\n\n"}),
        "src changed, a waiver with blank lines",
    )
    failures += expect_clean(run(waiver), "a waiver that nothing needs")
    # A malformed waiver file waives nothing. This script only says so in the
    # Done bullet error; fold_changes.py --check is the one that reports the
    # malformed file and its lines (its own self-test covers them).
    for case, text in (
        ("an unknown rule", "no-such-rule: a reason.\n"),
        ("an empty reason", "done-bullet:\n"),
        ("a blank reason", "done-bullet:   \n"),
        ("no rule line", "this pull request finishes no item\n"),
        ("only blank lines", "\n\n"),
        ("bytes that are not UTF-8", "done-bullet: caf\xe9\n".encode("latin-1")),
    ):
        failures += expect_one(
            run({**src, "changes/waivers/feature-x.md": text}),
            ["done bullet", "changes/waivers/feature-x.md) holds a line", "fold_changes.py --check"],
            f"src changed, a waiver with {case}",
        )

    # The working tree counts, with the files git does not track yet.
    failures += expect(run(src, uncommitted=True), "done bullet", "src changed, uncommitted")
    failures += expect(
        run({"crates/x/src/new.rs": "pub fn y() {}\n"}, uncommitted=True),
        "done bullet",
        "a new src file not yet added to git",
    )
    failures += expect_clean(
        run(
            {"crates/x/src/generated.rs": "pub fn g() {}\n"},
            uncommitted=True,
            base={**BASE, ".gitignore": "generated.rs\n"},
        ),
        "a new src file that git ignores",
    )
    failures += expect_clean(
        run({**src, **appended}, uncommitted=True), "src changed and a Done bullet, uncommitted"
    )
    failures += expect_clean(
        run({"crates/x/src/new.rs": "pub fn y() {}\n", **waiver}, uncommitted=True),
        "a new src file and a waiver, neither added to git",
    )

    # What counts as library code: crates/<crate>/src/ and nothing else.
    failures += expect_clean(run({"README.md": "# Readme\n"}), "no src change, no Done bullet")
    failures += expect_clean(
        run(
            {
                "crates/x/tests/t.rs": "#[test]\nfn t() {}\n",
                "crates/x/benches/b.rs": "fn main() {}\n",
                "crates/x/tests/src/helper.rs": "pub fn h() {}\n",
                "crates/x/Cargo.toml": "[package]\nname = \"x\"\n",
                "crates/x/build.rs": "fn main() {}\n",
                "xtask/src/main.rs": "fn main() {}\n",
                "validation/tests/x.rs": "#[test]\nfn t() {}\n",
            }
        ),
        "tests, benches, a manifest and code outside crates/",
    )
    failures += expect(run({"crates/y/src/deep/mod.rs": "pub fn z() {}\n"}), "done bullet", "a src file added")
    failures += expect(run({"crates/x/src/lib.rs": None}), "done bullet", "a src file deleted")
    failures += expect(
        run({"crates/x/src/lib.rs": None, "crates/x/tests/lib.rs": BASE["crates/x/src/lib.rs"]}),
        "done bullet",
        "a file renamed out of src",
    )
    failures += expect(
        run(
            {"crates/x/tests/t.rs": None, "crates/x/src/t.rs": "#[test]\nfn t() {}\n"},
            base={**BASE, "crates/x/tests/t.rs": "#[test]\nfn t() {}\n"},
        ),
        "done bullet",
        "a file renamed into src",
    )

    # One error for the diff, which says how to fix it.
    many = {f"crates/x/src/m{i}.rs": f"pub fn m{i}() {{}}\n" for i in range(5)}
    failures += expect_one(
        run(many),
        [
            "rule 'done bullet'",
            "(crates/x/src/m0.rs, crates/x/src/m1.rs, crates/x/src/m2.rs and 2 more)",
            "one line that starts with '- ' at the end of '## Done' in docs/lanes/done/<lane>.md",
            "the lane whose '**Owns:**' line in docs/lanes/<lane>.md names the crate",
            "for a crate that no line names",
            "(#N or [slug])",
            "changes/waivers/feature-x.md with the line 'done-bullet: <why>'",
            "this branch 'feature/x' with each / turned into -",
        ],
        "the Done bullet error",
    )
    failures += expect_one(
        run(src, branch=""),
        ["rule 'done bullet'", "(crates/x/src/lib.rs)", "changes/waivers/<slug>.md"],
        "the Done bullet error on a detached HEAD",
    )

    # A fork is exempt. A fold is not: a real fold changes no library code.
    failures += expect_clean(run(src, fork=True), "src changed in a fork")
    failures += expect_one(run({**fold, **src}, branch="fold"), ["done bullet"], "a fold that changes src")

    # What counts as a Done bullet: a line that starts with "- " and has text,
    # under '## Done' of a done file.
    for case, line in (
        ("a line that is no bullet", "Another (#6).\n"),
        ("a bullet with another marker", "* Another (#6).\n"),
        ("an indented bullet", "  - Another (#6).\n"),
        ("a bullet without text", "- \n"),
        ("a bullet under another heading", "\n## Notes\n\n- Another (#6).\n"),
    ):
        failures += expect_one(
            run({**src, "docs/lanes/done/lane.md": done + line}),
            ["done bullet", "starts with '- '"],
            f"src changed, {case}",
        )

    # A lane file whose name is not ASCII is read on both sides, so its old
    # bullets do not count as appended.
    accent = "docs/lanes/done/r" + chr(0xE9) + "serve.md"
    accented = {**BASE, accent: "# R\n\n## Done\n\n- An old bullet (#3).\n"}
    for ref in (False, True):
        failures += expect_one(
            run(src, base=accented, ref=ref), ["done bullet"], f"a done file with an accent, ref={ref}"
        )
        failures += expect_clean(
            run({**src, accent: accented[accent] + "- A new bullet (#4).\n"}, base=accented, ref=ref),
            f"a bullet appended to a done file with an accent, ref={ref}",
        )
        failures += expect(
            run({accent: "# R\n\n## Done\n\n"}, base=accented, ref=ref),
            "append-only",
            f"a bullet removed from a done file with an accent, ref={ref}",
        )
    # The commit read as a ref gives what the working tree gives.
    failures += expect_one(run(src, ref=True), ["done bullet"], "src changed, read as a ref")
    failures += expect_clean(run({**src, **appended}, ref=True), "a Done bullet, read as a ref")
    failures += expect_clean(run({**src, **waiver}, ref=True), "a waiver, read as a ref")

    # A waiver the format's own words do not fill in, and one that an editor
    # on Windows saved with a byte order mark.
    failures += expect_one(
        run({**src, "changes/waivers/feature-x.md": "done-bullet: <why>\n"}),
        ["done bullet", "fold_changes.py --check"],
        "src changed, a waiver with the placeholder for a reason",
    )
    failures += expect_clean(
        run({**src, "changes/waivers/feature-x.md": chr(0xFEFF) + "done-bullet: a revert.\n"}),
        "src changed, a waiver with a byte order mark",
    )

    # A waiver file is a fragment: named for its branch, deleted by a fold,
    # and it waives only the diff that adds it.
    failures += expect_one(
        run({**src, "changes/waivers/other.md": "done-bullet: a revert.\n"}),
        ["fragment names", "Rename it to changes/waivers/feature-x.md"],
        "a waiver named for another branch",
    )
    failures += expect(
        run({**src, "changes/waivers/other.md": "done-bullet: a revert.\n"}, uncommitted=True),
        "fragment names",
        "a waiver named for another branch, not yet added to git",
    )
    parents_waiver = {"changes/waivers/claude-parent.md": "done-bullet: the bullet is in the pull request above.\n"}
    failures += expect_clean(
        run({**src, **parents_waiver}, stacked={"claude-parent"}), "a stacked parent's waiver"
    )
    failures += expect_clean(run({**src, "changes/waivers/other.md": "done-bullet: x.\n"}, fork=True), "a waiver from a fork")
    old_waiver = {**BASE, "changes/waivers/old-branch.md": "done-bullet: a revert.\n"}
    failures += expect_one(
        run(src, base=old_waiver), ["done bullet", "does neither. Append"], "a waiver already at the base"
    )
    failures += expect_one(
        run({**src, "changes/waivers/old-branch.md": "done-bullet: a revert, reworded.\n"}, base=old_waiver),
        ["done bullet"],
        "a waiver at the base, edited",
    )
    # The branch's own waiver path is taken at the base, or the branch's name
    # cannot name a fragment: the error says so and gives no path that fails.
    failures += expect_one(
        run(src, branch="old-branch", base=old_waiver),
        ["done bullet", "changes/waivers/old-branch.md, but that file is already on the base"],
        "a waiver for this branch already at the base",
    )
    failures += expect_one(
        run(src, branch="fix/a+b"),
        ["done bullet", "this branch 'fix/a+b' can take no waiver", "changes/waivers/<slug>.md"],
        "src changed on a branch whose name cannot name a fragment",
    )
    failures += expect(
        run({**src, "changes/waivers/fix-a+b.md": "done-bullet: a revert.\n"}, branch="fix/a+b"),
        "rename the branch first",
        "a waiver on a branch whose name cannot name a fragment",
    )
    failures += expect_clean(
        run({**fold, "changes/waivers/old-branch.md": None}, branch="fold", base=old_waiver),
        "a fold that deletes a waiver",
    )
    failures += expect(
        run(fold, branch="fold", base=old_waiver), "shared logs", "a fold that leaves a waiver"
    )
    failures += expect(
        run({**fold, **waiver}, branch="feature/x"), "shared logs", "a log edit with a waiver added"
    )

    # A base without the changes/ and docs/lanes/ folders, on both sides.
    bare = {"README.md": "# Readme\n", "crates/x/src/lib.rs": BASE["crates/x/src/lib.rs"]}
    failures += expect_clean(run({"README.md": "# Readme, edited\n"}, base=bare), "a bare base")
    failures += expect_clean(
        run({"README.md": "# Readme, edited\n"}, base=bare, uncommitted=True), "a bare working tree"
    )
    failures += expect(run(src, base=bare, uncommitted=True), "done bullet", "src changed on a bare base")
    failures += expect_clean(run({**src, **waiver}, base=bare), "a waiver on a base without the folder")

    # Every case above has been started; wait for them. The cases below call
    # main(), which changes the process's folder, so they run alone.
    failures += settle()

    # A stale origin/main.
    failures += stale_base_line()

    # The Done bullet rule through main(), on files git does not track yet.
    failures += done_bullet_from_main()

    # The same rule in the shape of a CI run.
    failures += done_bullet_in_ci()

    if failures:
        print(f"{failures} self-test case(s) failed")
        return 1
    print("ok: check_pr_diff self-test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
