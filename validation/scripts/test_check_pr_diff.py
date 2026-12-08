"""Self-test of check_pr_diff.py on throwaway git repositories.

    python3 validation/scripts/test_check_pr_diff.py

CI runs it before check_pr_diff.py on the real diff.
"""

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
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")


def make_base(repo, base_branch="main", base=None):
    git(repo, "init", "-q", "-b", base_branch)
    write(repo, base or BASE)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "base")


def run(edits, branch="feature/x", uncommitted=False, fork=False, base=None, stacked=()):
    """The errors check_pr_diff reports for `edits` ({path: text, or None to
    delete}) made on top of BASE, committed or left in the working tree."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = pathlib.Path(tmp)
        make_base(repo, base=base)
        git(repo, "checkout", "-q", "-b", "work")
        write(repo, edits)
        if not uncommitted:
            git(repo, "add", "-A")
            git(repo, "commit", "-q", "-m", "work")
        head = None if uncommitted else "work"
        base_side, head_side = check_pr_diff.read_diff(repo, "main", head)
        return check_pr_diff.problems(base_side, head_side, branch, fork, stacked)


def expect(errors, fragment, case):
    if not any(fragment in e for e in errors):
        print(f"FAIL {case}: expected an error containing {fragment!r}, got {errors}")
        return 1
    return 0


def expect_clean(errors, case):
    if errors:
        print(f"FAIL {case}: expected no error, got {errors}")
        return 1
    return 0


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
        old = os.getcwd()
        os.chdir(repo)
        os.environ.pop("GITHUB_EVENT_NAME", None)
        os.environ.pop("GITHUB_HEAD_REF", None)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                code = check_pr_diff.main(["check_pr_diff.py"])
        finally:
            os.chdir(old)
    last = buf.getvalue().strip().splitlines()[-1]
    if code != 1 or "git fetch origin" not in last:
        print(f"FAIL stale base: exit {code}, last line {last!r}")
        return 1
    return 0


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

    # A stale origin/main.
    failures += stale_base_line()

    if failures:
        print(f"{failures} self-test case(s) failed")
        return 1
    print("ok: check_pr_diff self-test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
