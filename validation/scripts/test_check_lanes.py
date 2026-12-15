"""Self-test of check_lanes.py on lanes written to a temporary directory.

    python3 validation/scripts/test_check_lanes.py

CI runs it before check_lanes.py on the real files (#846).
"""

import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import check_lanes  # noqa: E402

LANE = """# Test lane

**Owns:** nothing

## Next

{next}
"""

DONE = """# Test lane: done

## Done

{done}
"""


def imports(agents_lines):
    """What check_lanes reports about AGENTS.md's lane imports, for a
    repository with the lanes a.md and b.md."""
    with tempfile.TemporaryDirectory() as tmp:
        lanes = pathlib.Path(tmp) / "docs" / "lanes"
        lanes.mkdir(parents=True)
        files = [lanes / "a.md", lanes / "b.md"]
        for f in files:
            f.write_text(LANE.format(next="- #1 open"), encoding="utf-8", newline="\n")
        (pathlib.Path(tmp) / "AGENTS.md").write_text("\n".join(agents_lines) + "\n", encoding="utf-8", newline="\n")
        return check_lanes.import_errors(lanes, files)


def run(next_bullets, done_bullets, *, lane_extra="", done_file=True, what="errors"):
    """What check_lanes reports for one lane: its errors, its finished Next
    bullets, or its text after pruning them."""
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        (root / "done").mkdir()
        lane = root / "test.md"
        # LF on every platform, as the real lane files have: on Windows the
        # default newline would write CRLF, which the pruned text keeps.
        lane.write_text(
            LANE.format(next="\n".join(next_bullets)) + lane_extra,
            encoding="utf-8",
            newline="\n",
        )
        if done_file:
            (root / "done" / "test.md").write_text(
                DONE.format(done="\n".join(done_bullets)), encoding="utf-8", newline="\n"
            )
        if what == "finished":
            return check_lanes.finished(lane)
        if what == "pruned":
            return check_lanes.pruned(lane)
        return check_lanes.check_lane(lane)


def expect(errors, fragment, case):
    if not any(fragment in e for e in errors):
        print(f"FAIL {case}: expected an error containing {fragment!r}, got {errors}")
        return 1
    return 0


def main():
    failures = 0
    ok = run(["- #12 an open item", "- [open-slug] another"], ["- #11 a finished item"])
    if ok:
        print(f"FAIL clean lane: {ok}")
        failures += 1
    # A finished item, left in Next until the fold (or brought back by a
    # union merge), is not an error: it is listed as finished, and pruned.
    for nxt, done, label in [
        (["- #12 open", "- #11 the finished item"], ["- #11 a finished item"], "#11"),
        (["- [done-slug] finished", "- #12 open"], ["- [done-slug] finished"], "[done-slug]"),
    ]:
        if run(nxt, done):
            print(f"FAIL finished {label}: reported as an error: {run(nxt, done)}")
            failures += 1
        got = [lab for _, lab, _ in run(nxt, done, what="finished")]
        if got != [label]:
            print(f"FAIL finished {label}: listed {got}")
            failures += 1
        text, n = run(nxt, done, what="pruned")
        want = LANE.format(next="- #12 open")
        if n != 1 or text != want:
            print(f"FAIL prune {label}: removed {n}, left {text!r}")
            failures += 1
    # #1 must not match #11.
    if run(["- #1 open"], ["- #11 a finished item"], what="finished"):
        print("FAIL #1 matched #11")
        failures += 1
    failures += expect(run(["- no id here"], []), "has no id", "Next bullet without id")
    failures += expect(
        run(["- #12 open", "  wrapped line"], []), "not a bullet", "wrapped bullet"
    )
    failures += expect(run(["- #12 open"], ["- #9 a", "- #9 a"]), "duplicate", "duplicate")
    # A Done section in the imported lane file belongs in done/.
    failures += expect(
        run(["- #12 open"], [], lane_extra="\n## Done\n\n- #10 put here by an old branch\n"),
        "belongs in done/test.md",
        "Done section in the lane file",
    )
    failures += expect(run(["- #12 open"], [], done_file=False), "no ", "missing done file")
    both = ["# Agents", "@docs/lanes/a.md", "@docs/lanes/b.md"]
    if imports(both):
        print(f"FAIL both lanes imported: {imports(both)}")
        failures += 1
    failures += expect(imports(both[:2]), "no import line for docs/lanes/b.md", "a lane that is not imported")
    failures += expect(imports(both + ["@docs/lanes/gone.md"]), "not a lane file", "an import of no lane file")
    if failures:
        print(f"{failures} self-test case(s) failed")
        return 1
    print("ok: check_lanes self-test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
