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
    "src/lib.rs": "pub fn g() {}\n",
    "tests/it.rs": "#[test] fn t() {}\n",
    "benches/b.rs": "fn main() {}\n",
    "examples/doc.rs": "fn main() {}\n",
    "src/doc.md": "see examples/doc.rs\n",
}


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
        check("compiled crate keeps examples/ that its docs name", (out / "compiled" / "examples" / "doc.rs").is_file())
        check("compiled crate drops tests/ but its licence", not (out / "compiled" / "tests" / "it.rs").exists()
              and (out / "compiled" / "tests" / "LICENSE-THIRD-PARTY").is_file())
        comp_sums = json.loads((out / "compiled" / ".cargo-checksum.json").read_text())
        check("compiled crate's checksum file lists exactly the kept files",
              set(comp_sums["files"]) == {"Cargo.toml", "LICENSE-MIT", "tests/LICENSE-THIRD-PARTY", "src/lib.rs", "examples/doc.rs", "src/doc.md"})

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

    if FAILURES:
        for f in FAILURES:
            print(f"FAIL: {f}")
        sys.exit(1)
    print("test_cran_tarball: all checks passed")


if __name__ == "__main__":
    main()
