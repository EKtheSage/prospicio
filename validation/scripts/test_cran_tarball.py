"""Self-test of cran_tarball.py's crate copying, on crates written to a
temporary directory.

    python3 validation/scripts/test_cran_tarball.py

The CRAN tarball workflow (`.github/workflows/cran.yml`) runs it before it
builds the tarball (#1276).
"""

import contextlib
import hashlib
import io
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cran_tarball as ct  # noqa: E402

FAILURES = []


def check(name, cond):
    if not cond:
        FAILURES.append(name)


def write_crate(root, name, files, manifest_extra=""):
    """A vendored crate as cargo vendor writes it: its files and a
    .cargo-checksum.json with each file's SHA-256."""
    crate = root / name
    files = {"Cargo.toml": f'[package]\nname = "{name}"\nversion = "1.0.0"\n{manifest_extra}', **files}
    sums = {}
    for rel, text in files.items():
        p = crate / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        data = text.encode("utf-8")
        p.write_bytes(data)
        sums[rel] = hashlib.sha256(data).hexdigest()
    (crate / ".cargo-checksum.json").write_text(json.dumps({"files": sums, "package": "ab" * 32}))
    return crate


LICENCES_STUB = {
    "LICENSE.txt": "arrow's licence\n",
    "NOTICE.txt": "arrow's notice\n",
    "LICENSE.APACHE": "naga's Apache text\n",
    "LICENSE.MIT": "naga's MIT text\n",
    "license-mit": "windows' MIT text\n",
    "License.Md": "mixed case\n",
    "LICENCE": "British spelling\n",
    "COPYRIGHT": "copyright\n",
    "UNLICENSE": "unlicense\n",
    "NOTICES": "notices\n",
    "COPYING": "copying\n",
    "xz/COPYING.GPLv2": "nested GPL text\n",
    "LICENSES/MIT.txt": "a licence directory\n",
    "legal/terms of use": "the manifest's license-file\n",
}
SOURCES_STUB = {
    "src/lib.rs": "pub fn f() {}\n",
    "src/copying.rs": "// a source file, not a licence\n",
    "README.md": "readme\n",
}
LICENCES_COMPILED = {
    "LICENSE-MIT": "MIT\n",
    "tests/LICENSE-THIRD-PARTY": "a licence inside a pruned directory\n",
}
SOURCES_COMPILED = {
    "src/lib.rs": '#![doc = include_str!("../README.md")]\n'
                  '// See tests/it.rs, benches/b.rs and notes.txt.\n'
                  'pub const DOC: &str = include_str!("../examples/doc.rs");\n'
                  'pub const TABLE: &str = include_str!("tables/a.csv");\n',
    "README.md": "included by lib.rs\n",
    "src/tables/a.csv": "1,2\n",
    "src/tables/b.csv": "in a directory that the code names\n",
    "tests/it.rs": "#[test] fn t() {}\n",
    "benches/b.rs": "fn main() {}\n",
    "examples/doc.rs": "fn main() {}\n",
    "notes.txt": "only a comment names this\n",
    "data/paper.pdf": "nothing names this\n",
    "proto/schema.proto": "not a data suffix: a build script may read it\n",
}


def check_windows_bindings(tmp):
    """windows-sys loses the modules whose feature no build turns on."""
    mod = '#[cfg(feature = "Win32_{0}")]\npub mod {0};\n'
    crate = write_crate(tmp / "raw2", "windows-sys", {
        "src/lib.rs": "",
        "src/Windows/mod.rs": '#[cfg(feature = "Win32")]\npub mod Win32;\n#[cfg(feature = "Wdk")]\npub mod Wdk;\n',
        "src/Windows/Wdk/mod.rs": "",
        "src/Windows/Win32/mod.rs": mod.format("Foundation") + mod.format("Gaming"),
        "src/Windows/Win32/Foundation/mod.rs": "",
        "src/Windows/Win32/Gaming/mod.rs": '#[cfg(feature = "Win32_Gaming_Input")]\npub mod Input;\n',
        "src/Windows/Win32/Gaming/Input/mod.rs": "",
    })
    on = {"Win32", "Win32_Foundation"}
    check("windows-sys drops unused modules", ct.unused_bindings(crate, "windows-sys", on)
          == {"src/Windows/Wdk", "src/Windows/Win32/Gaming"})
    check("other crates keep every module", ct.unused_bindings(crate, "other", on) == set())
    ct.copy_crate(crate, tmp / "windows-sys", compiled=True, features=on)
    left = {p.relative_to(tmp / "windows-sys").as_posix() for p in (tmp / "windows-sys").rglob("mod.rs")}
    check("the copy holds the used modules", left == {
        "src/Windows/mod.rs", "src/Windows/Win32/mod.rs", "src/Windows/Win32/Foundation/mod.rs"})


def check_lower_minimum(tmp):
    """The staged package declares CRAN_RUST, and nothing else changes."""
    stage = tmp / "stage"
    (stage / "src" / "rust").mkdir(parents=True)
    manifest, description = stage / "src" / "rust" / "Cargo.toml", stage / "DESCRIPTION"
    manifest.write_text((ct.ROOT / "Cargo.toml").read_text(encoding="utf-8"), encoding="utf-8")
    description.write_text((ct.PKG / "DESCRIPTION").read_text(encoding="utf-8"), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        ct.lower_minimum(stage)
    for name, before, after in [
        ("Cargo.toml", (ct.ROOT / "Cargo.toml").read_text(encoding="utf-8"), manifest.read_text(encoding="utf-8")),
        ("DESCRIPTION", (ct.PKG / "DESCRIPTION").read_text(encoding="utf-8"), description.read_text(encoding="utf-8")),
    ]:
        changed = [b for a, b in zip(before.splitlines(), after.splitlines(), strict=True) if a != b]
        check(f"one line of {name} changes, to CRAN_RUST", len(changed) == 1 and ct.CRAN_RUST in changed[0])


def check_times(tmp):
    """The steps of a check, and which of them CRAN's limit counts."""
    lines = [
        "* using log directory 'x'\n", "* checking for file 'p/DESCRIPTION' ... OK\n",
        "* checking whether package 'p' can be installed ... [15m] OK\n", "* checking tests ...\n",
        "  Running 'run-all.R'\n", " [9s] OK\n", "* checking examples with --run-donttest ... [71s] OK\n",
        "* checking PDF version of manual ... [16s] OK\n", "* DONE\n",
    ]
    with contextlib.redirect_stdout(io.StringIO()) as echoed:
        names = [name for name, _ in ct.timed_steps(lines)]
        minutes = ct.report_times(
            [("checking tests", 60.0), ("checking whether package 'p' can be installed", 900.0),
             ("checking examples with --run-donttest", 90.0), ("checking examples", 60.0)], tmp / "times.tsv")
    check("every line of the check is echoed", all(line in echoed.getvalue() for line in lines))
    check("each step is found once", names == [
        "checking for file 'p/DESCRIPTION'", "checking whether package 'p' can be installed", "checking tests",
        "checking examples with --run-donttest", "checking PDF version of manual"])
    check("the total leaves out the installation and the second examples run", minutes == 2.0)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        raw, out = tmp / "raw", tmp / "vendor"
        stub = write_crate(raw, "stub", {**LICENCES_STUB, **SOURCES_STUB}, 'license-file = "legal/terms of use"\n')
        compiled = write_crate(raw, "compiled", {**LICENCES_COMPILED, **SOURCES_COMPILED})

        check("licence_files finds every licence text of the stub", ct.licence_files(stub) == set(LICENCES_STUB))
        check("licence_files skips source files named like licences", "src/copying.rs" not in ct.licence_files(stub))
        check("licence_files finds a licence inside tests/", ct.licence_files(compiled) == set(LICENCES_COMPILED))

        ct.copy_crate(stub, out / "stub", compiled=False)
        ct.copy_crate(compiled, out / "compiled", compiled=True)

        for rel, text in LICENCES_STUB.items():
            p = out / "stub" / rel
            check(f"stub keeps {rel} byte for byte", p.is_file() and p.read_text(encoding="utf-8") == text)
        check("stub's lib.rs is empty", (out / "stub" / "src" / "lib.rs").read_text() == "")
        check("stub drops its other sources", not (out / "stub" / "src" / "copying.rs").exists() and not (out / "stub" / "README.md").exists())
        stub_sums = json.loads((out / "stub" / ".cargo-checksum.json").read_text())
        check("stub's checksum file keeps the package checksum", stub_sums["package"] == "ab" * 32)
        check("stub's checksum file lists the licences and manifest, not the empty lib.rs",
              set(stub_sums["files"]) == set(LICENCES_STUB) | {"Cargo.toml"})

        check("compiled crate drops benches/", not (out / "compiled" / "benches").exists())
        check("compiled crate keeps examples/ that its code names", (out / "compiled" / "examples" / "doc.rs").is_file())
        check("compiled crate drops tests/ but its licence", not (out / "compiled" / "tests" / "it.rs").exists()
              and (out / "compiled" / "tests" / "LICENSE-THIRD-PARTY").is_file())
        comp_sums = json.loads((out / "compiled" / ".cargo-checksum.json").read_text())
        check("compiled crate's checksum file lists exactly the kept files",
              set(comp_sums["files"]) == {"Cargo.toml", "LICENSE-MIT", "tests/LICENSE-THIRD-PARTY", "src/lib.rs", "examples/doc.rs", "README.md",
                                        "src/tables/a.csv", "src/tables/b.csv", "proto/schema.proto"})

        archive = tmp / "vendor.tar.xz"
        with contextlib.redirect_stdout(io.StringIO()):
            ct.write_archive(out, archive)
        first = archive.read_bytes()
        check("the audit counts every licence file", ct.audit_archive(archive, raw, {"stub"}) == len(LICENCES_STUB) + len(LICENCES_COMPILED))
        with contextlib.redirect_stdout(io.StringIO()):
            ct.write_archive(out, archive)
        check("the archive is byte for byte the same when written again", archive.read_bytes() == first)

        # A licence file lost from the archive, or changed, fails the audit.
        (out / "stub" / "NOTICE.txt").unlink()
        with contextlib.redirect_stdout(io.StringIO()):
            ct.write_archive(out, archive)
        try:
            ct.audit_archive(archive, raw, {"stub"})
            check("the audit fails on a missing licence file", False)
        except SystemExit as e:
            check("the audit names the missing licence file", "NOTICE.txt" in str(e))
        (out / "stub" / "NOTICE.txt").write_text("changed\n", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            ct.write_archive(out, archive)
        try:
            ct.audit_archive(archive, raw, {"stub"})
            check("the audit fails on a changed file", False)
        except SystemExit as e:
            check("the audit names the changed file", "NOTICE.txt" in str(e))

        check_windows_bindings(tmp)
        check_lower_minimum(tmp)
        check_times(tmp)

    if FAILURES:
        for f in FAILURES:
            print(f"FAIL: {f}")
        sys.exit(1)
    print("test_cran_tarball: all checks passed")


if __name__ == "__main__":
    main()
