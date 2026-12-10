"""Check a pull request's diff against four rules that AGENTS.md used to
state only in prose.

    python validation/scripts/check_pr_diff.py [BASE]    # default origin/main

BASE is a git ref. The diff read is merge-base(BASE, HEAD) against HEAD plus
the working tree (what `changed_files` in xtask/src/check.rs reads). The head
branch is GITHUB_HEAD_REF when set, otherwise the current branch. On an event
other than a pull request (GITHUB_EVENT_NAME set to push, schedule and so on)
there is nothing to check and the script passes. PR_FROM_FORK=true (set by
ci.yml) skips the fragment-name rule, since a fork's branch name is the
contributor's own, and the Done bullet rule with it.

- Shared logs: knowledge/log.md changes only in a fold. The '## Unreleased'
  section of CHANGELOG.md gains lines only in a fold; a release may move it
  under its heading, and a correction below the first release heading is
  allowed. A fold deletes every fragment that exists at the base under
  changes/knowledge/, changes/changelog/ and changes/waivers/ and adds none
  (changes/README.md).
- Lane files are append-only: the bullets of '## Next' in docs/lanes/*.md and
  of '## Done' in docs/lanes/done/*.md are never removed or edited. The one
  exception is a Next bullet that a Done bullet at the base already repeats
  by id, in any lane's done file, which the fold deletes (check_lanes.py).
  Header, title and prose lines may change.
- Fragment names: a fragment the diff adds is named for its branch, with each
  "/" turned into "-": changes/knowledge/<YYYY-MM-DD>-<slug>.md,
  changes/changelog/<slug>.md and changes/waivers/<slug>.md. A stacked pull
  request carries its parent's fragments: one named for another branch that
  is merged into HEAD passes.
- Done bullet: a diff that changes a file under crates/<crate>/src/ (added,
  modified, deleted, or either side of a rename; in the working tree also an
  untracked file that is not ignored) appends at least one bullet with text
  to '## Done' in a docs/lanes/done/*.md file, or adds a waiver: a file
  changes/waivers/<slug>.md that holds a line 'done-bullet: <reason>'
  (changes/README.md). A fold is not exempt: it changes no such file.

Known limits: a fold is known by its shape, so what it writes to the logs is
not compared with the fragments it deletes; a revert of a pull request that
appended a Done bullet, a renamed or retired lane and a bullet moved between
lanes fail and need the rule lifted by hand; the position of a new Done
bullet is not checked, nor that it is in the done file of the lane that owns
the changed crate, nor that it repeats an id; any Done bullet or waiver file
the diff adds satisfies the Done bullet rule, so a stacked pull request read
against main passes on its parent's bullet or waiver (give the parent branch
as BASE to check the child alone); a malformed waiver file is reported by
fold_changes.py, not here.
"""

import collections
import os
import pathlib
import re
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import check_lanes  # noqa: E402
import fold_changes  # noqa: E402

KNOWLEDGE_LOG = "knowledge/log.md"
CHANGELOG = "CHANGELOG.md"
# The folders fold_changes.load reads; a fragment is any file in them that is
# not in fold_changes.KEEP, as the fold deletes it.
WAIVER_DIR = "changes/waivers/"
FRAGMENT_DIRS = ("changes/knowledge/", "changes/changelog/", WAIVER_DIR)
# The folders a snapshot lists.
LISTED = ("docs/lanes", *(d.rstrip("/") for d in FRAGMENT_DIRS))
LANE_FILE = re.compile(r"^docs/lanes/(done/)?[^/]+\.md$")
# Library code: a path that the Done bullet rule counts.
SRC_FILE = re.compile(r"^crates/[^/]+/src/")
# A branch's slug that can name a fragment (fold_changes.CHANGELOG_NAME).
SLUG = re.compile(rf"^{fold_changes.NAME}$")
BAD_SLUG = (
    "A fragment name holds only letters, digits, '.', '_' and '-' and starts with a letter or "
    "a digit, which this branch's name does not give"
)
STALE_BASE = (
    "If the files listed are not from this branch, your origin/main is stale: "
    "run git fetch origin and merge main, then run this check again"
)


def git(repo, *args):
    # A path whose bytes are not UTF-8 must not stop the check: no rule reads
    # such a path, so its bytes only have to survive the decoding.
    out = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8",
        errors="surrogateescape",
    )
    if out.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def is_fragment(path):
    return path.startswith(FRAGMENT_DIRS) and path.rsplit("/", 1)[-1] not in fold_changes.KEEP


def snapshot(repo, ref):
    """What the rules read of one side: {'files': {path: text} for the lane
    files and the two logs, 'fragments': set of fragment paths, 'waivers':
    {path: text} for the waiver files among them}. ref None is the working
    tree. A folder that this side does not have (changes/waivers/ at a base
    from before the folder existed) lists nothing."""
    repo = pathlib.Path(repo)
    if ref is None:
        names = [
            p.relative_to(repo).as_posix()
            for top in LISTED
            if (repo / top).is_dir()
            for p in (repo / top).rglob("*")
            if p.is_file()
        ]
    else:
        # -z: without it git quotes a path that is not ASCII, and a lane file
        # with such a name would be read on the working-tree side alone.
        listed = git(repo, "ls-tree", "-r", "-z", "--name-only", ref, "--", *LISTED)
        names = [p for p in listed.split("\0") if p]

    def read(path):
        if ref is None:
            f = repo / path
            return f.read_bytes() if f.is_file() else None
        shown = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=repo, capture_output=True)
        return shown.stdout if shown.returncode == 0 else None

    files = {}
    for path in [p for p in names if LANE_FILE.match(p)] + [KNOWLEDGE_LOG, CHANGELOG]:
        data = read(path)
        if data is not None:
            files[path] = data.decode("utf-8").replace("\r\n", "\n")
    fragments = {p for p in names if is_fragment(p)}
    waivers = {}
    for path in sorted(p for p in fragments if p.startswith(WAIVER_DIR)):
        data = read(path)
        if data is None:
            continue
        try:
            waivers[path] = data.decode("utf-8").replace("\r\n", "\n")
        except UnicodeDecodeError:
            # fold_changes.py reports the file; here it waives nothing.
            waivers[path] = ""
    return {"files": files, "fragments": fragments, "waivers": waivers}


def changed_paths(repo, start, head=None):
    """The paths that differ between the commit `start` and `head`: added,
    modified and deleted files, a rename counting as its old path deleted and
    its new path added. When head is None the other side is the working tree,
    with its untracked files that are not ignored."""
    out = git(repo, "diff", "--name-only", "--no-renames", "-z", start, *([head] if head else []))
    if head is None:
        out += git(repo, "ls-files", "--others", "--exclude-standard", "-z")
    return {p for p in out.split("\0") if p}


def read_diff(repo, base, head=None):
    """(base snapshot, head snapshot) of merge-base(base, head or HEAD) and
    head (the working tree when head is None). The head snapshot also carries
    'changed', the set of paths that differ between the two sides."""
    start = git(repo, "merge-base", base, head or "HEAD").strip()
    base_side, head_side = snapshot(repo, start), snapshot(repo, head)
    head_side["changed"] = changed_paths(repo, start, head)
    return base_side, head_side


def bullets(text, section):
    """The bullet lines under '## <section>'."""
    out, current = [], None
    for line in (text or "").splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
        elif current == section and line.startswith("- "):
            out.append(line.rstrip())
    return out


def unreleased(text):
    """The '## Unreleased' section of CHANGELOG.md, heading to the next
    heading; None when there is none."""
    lines = (text or "").split("\n")
    for i, line in enumerate(lines):
        if line.strip() == "## Unreleased":
            end = next((j for j in range(i + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
            return "\n".join(lines[i:end])
    return None


def problems(base, head, branch, fork=False, stacked=()):
    errors = []
    bf, hf = base["files"], head["files"]
    fold = bool(base["fragments"]) and not head["fragments"]
    is_fold = (
        "a fold is a diff that deletes every fragment under changes/knowledge/, "
        "changes/changelog/ and changes/waivers/ and adds none (a fold that main has outrun "
        "merges main and folds again)"
    )
    revert_says = (
        "Revert your edit and add a fragment instead (changes/README.md): "
        "changes/knowledge/<YYYY-MM-DD>-<slug>.md and, for a user-facing change, "
        "changes/changelog/<slug>.md"
    )
    if not fold:
        if bf.get(KNOWLEDGE_LOG) != hf.get(KNOWLEDGE_LOG):
            errors.append(
                f"{KNOWLEDGE_LOG}: rule 'shared logs': this file changes only in a fold; "
                f"{is_fold}. {revert_says}"
            )
        was = set((unreleased(bf.get(CHANGELOG)) or "").splitlines())
        now = (unreleased(hf.get(CHANGELOG)) or "").splitlines()
        if any(line.strip() and line not in was for line in now):
            errors.append(
                f"{CHANGELOG}: rule 'shared logs': its '## Unreleased' section gains lines only in "
                f"a fold; {is_fold}. A release may move the section under its heading, and a "
                f"correction below the first release heading is allowed. {revert_says}"
            )

    base_done = [
        d for p, t in bf.items() if p.startswith("docs/lanes/done/") for d in bullets(t, "Done")
    ]
    for path in sorted(set(bf) | set(hf)):
        if not LANE_FILE.match(path):
            continue
        is_done = path.startswith("docs/lanes/done/")
        section = "Done" if is_done else "Next"
        gone = collections.Counter(bullets(bf.get(path), section)) - collections.Counter(
            bullets(hf.get(path), section)
        )
        if is_done and not gone:
            rest = iter(bullets(hf.get(path), section))
            if not all(b in rest for b in bullets(bf.get(path), section)):
                errors.append(
                    f"{path}: rule 'lane files are append-only': the Done bullets are reordered. "
                    "Restore their order: Done bullets are never edited, reordered or reflowed. "
                    "Append new Done bullets at the end of '## Done'"
                )
        for text in sorted(gone):
            if is_done:
                errors.append(
                    f"{path}: rule 'lane files are append-only': a Done bullet is removed or edited: "
                    f"{text[:70]!r}. Restore it: Done bullets are never edited, removed, reordered or reflowed. "
                    "Append a new Done bullet at the end of '## Done' instead"
                )
                continue
            ident = check_lanes.next_id(text)
            if ident and any(check_lanes.done_mentions(d, ident) for d in base_done):
                continue
            errors.append(
                f"{path}: rule 'lane files are append-only': a Next bullet is removed or edited: "
                f"{text[:70]!r}. Restore it. To finish an item, append a Done bullet to "
                "docs/lanes/done/<lane>.md that repeats the Next bullet's id; the fold prunes the "
                "Next bullet once a Done bullet repeats its id (AGENTS.md, 'Lane status files')"
            )

    added = sorted(head["fragments"] - base["fragments"])
    if branch and not fork:
        slug = branch.replace("/", "-")
        slugs = {slug, *stacked}
        for path in added:
            name = path.rsplit("/", 1)[-1]
            if path.startswith("changes/knowledge/"):
                m = fold_changes.KNOWLEDGE_NAME.match(name)
                fits = m and m.group(2) in slugs
                want = f"changes/knowledge/<YYYY-MM-DD>-{slug}.md"
            else:
                # A changelog fragment and a waiver file share one name pattern.
                folder = WAIVER_DIR if path.startswith(WAIVER_DIR) else "changes/changelog/"
                m = fold_changes.CHANGELOG_NAME.match(name)
                fits = m and m.group(1) in slugs
                want = f"{folder}{slug}.md"
            if not fits:
                error = (
                    f"{path}: rule 'fragment names': a fragment is named for its branch '{branch}' "
                    f"with each / turned into -. Rename it to {want}. If it belongs to the "
                    "branch this one is stacked on, fetch that branch, or target it with the "
                    "pull request"
                )
                if not SLUG.match(slug):
                    error += f". {BAD_SLUG}, so rename the branch first"
                errors.append(error)

    src = sorted(p for p in head.get("changed", ()) if SRC_FILE.match(p))
    if src and not fork:
        head_done = [
            d for p, t in hf.items() if p.startswith("docs/lanes/done/") for d in bullets(t, "Done")
        ]
        # A bullet counts when it has text after its "- ".
        appended = [
            d
            for d in (collections.Counter(head_done) - collections.Counter(base_done))
            if d[2:].strip()
        ]
        new_waivers = [p for p in added if p in head.get("waivers", {})]
        waived = any(
            fold_changes.DONE_BULLET in fold_changes.waiver_lines(head["waivers"][p])[0]
            for p in new_waivers
        )
        if not appended and not waived:
            # A path may hold bytes that are not UTF-8 (git() above).
            named = ", ".join(src[:3]).encode("utf-8", "replace").decode("utf-8")
            if len(src) > 3:
                named += f" and {len(src) - 3} more"
            line = f"'{fold_changes.DONE_BULLET}: <why>'"
            slug = branch.replace("/", "-") if branch else ""
            if not branch:
                where = (
                    f"add the file {WAIVER_DIR}<slug>.md with the line {line} instead, "
                    "where <slug> is this branch with each / turned into -"
                )
            elif not SLUG.match(slug):
                where = (
                    f"a waiver file is named for its branch with each / turned into -. "
                    f"{BAD_SLUG}, so this branch '{branch}' can take no waiver: append a Done "
                    "bullet, or move the work to a branch with a plain name and add the file "
                    f"{WAIVER_DIR}<slug>.md with the line {line}"
                )
            elif f"{WAIVER_DIR}{slug}.md" in base["fragments"]:
                where = (
                    f"a waiver file would be {WAIVER_DIR}{slug}.md, but that file is already on "
                    "the base, and a waiver counts only in the diff that adds it: append a Done "
                    "bullet, or move the work to a branch with another name and add its waiver "
                    f"file with the line {line}"
                )
            else:
                where = (
                    f"add the file {WAIVER_DIR}{slug}.md with the line {line} instead; "
                    f"{slug} is this branch '{branch}' with each / turned into -"
                )
            error = (
                "rule 'done bullet': a diff that changes a file under crates/<crate>/src/ appends "
                f"a Done bullet or carries a waiver. This diff changes library code ({named}) and "
                "does neither. Append one line that starts with '- ' at the end of '## Done' in "
                "docs/lanes/done/<lane>.md for the lane that owns the code (the lane whose "
                "'**Owns:**' line in docs/lanes/<lane>.md names the crate, or, for a crate that "
                "no line names, such as a bindings crate or prospicio-core, the lane whose item "
                "the change serves; AGENTS.md, 'Work lanes'), repeating the id (#N or [slug]) of "
                "the Next bullet or issue it finishes. If the diff finishes no item (a mechanical "
                "change across lanes, a revert, the lower pull request of a stack whose Done "
                f"bullet is in the pull request above), {where}"
            )
            if new_waivers:
                error += (
                    f". No waiver file this diff adds ({', '.join(new_waivers)}) holds a line "
                    f"{line} with a reason, so the rule stands; fold_changes.py --check reports "
                    "each malformed line of a waiver file"
                )
            errors.append(error)
    return errors


def current_branch(repo):
    return git(repo, "branch", "--show-current").strip()


def merged_slugs(repo):
    """The slugs of the other branches merged into HEAD, local and remote."""
    refs = git(
        repo, "for-each-ref", "--merged", "HEAD", "--format=%(refname)", "refs/heads", "refs/remotes"
    ).split()
    names = (
        r.split("/", 3)[-1] if r.startswith("refs/remotes/") else r[len("refs/heads/"):] for r in refs
    )
    return {n.replace("/", "-") for n in names if n not in ("HEAD", "main")}


def main(argv):
    event = os.environ.get("GITHUB_EVENT_NAME")
    if event and event != "pull_request":
        print(f"ok: check_pr_diff skipped, {event} is not a pull request")
        return 0
    base = argv[1] if len(argv) > 1 else "origin/main"
    branch = os.environ.get("GITHUB_HEAD_REF") or current_branch(".")
    fork = os.environ.get("PR_FROM_FORK", "").lower() == "true"
    if not branch:
        print("note: HEAD is detached and GITHUB_HEAD_REF is unset, so fragment names are not checked")
    errors = problems(*read_diff(".", base), branch, fork, merged_slugs("."))
    for e in errors:
        print(e)
    if errors:
        print(f"{len(errors)} problem(s) in the diff against {base}")
        if base == "origin/main":
            print(STALE_BASE)
        return 1
    print(
        f"ok: the diff against {base} keeps the shared logs, the lane files, the fragment names "
        "and the Done bullet rule"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
