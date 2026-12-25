#!/usr/bin/env python3
"""Build and check the CRAN source tarball of the R package (#1276).

    python3 validation/scripts/cran_tarball.py build OUT
    python3 validation/scripts/cran_tarball.py check OUT/prospicio_<version>.tar.gz WORK

`build` writes `OUT/prospicio_<version>.tar.gz`, a source package that
installs without a network and without this checkout, as CRAN's policy for
Rust asks (https://cran.r-project.org/web/packages/using_rust.html):

1. It copies `R/prospicio` to `OUT/stage/prospicio`, then runs
   `bootstrap.R` (PROSPICIO_BOOTSTRAP_OUT) to put the workspace crates the
   package needs, with the root manifest and `Cargo.lock`, into its
   `src/rust/`. Every copied workspace file is compared byte for byte with
   its source.
2. It lets cargo cut the lock file down to `prospicio-r`'s graph and checks
   that every remaining entry has the version and checksum of the root
   `Cargo.lock`: the package builds the versions the workspace tests.
3. `cargo vendor --locked` writes every crate of that lock file. The crates
   that no CRAN platform builds (`PLATFORMS`, with `prospicio-r`'s default
   features: optional backends such as `tch` and `cudarc`, and other
   operating systems' crates such as `winapi-i686-pc-windows-gnu`) keep
   their `Cargo.toml` and lose their sources, so cargo still resolves the
   lock file offline but the tarball does not carry them. Tests, benches and
   examples of the kept crates go too (cargo does not build them for a
   dependency), and each `.cargo-checksum.json` keeps the package checksum
   and drops the per-file list, as `cargo vendor` users do when they prune.
4. The vendored crates become `src/rust/vendor.tar.xz` (xz, as CRAN asks),
   written in a fixed order with fixed owners and times, so the same lock
   file gives the same bytes; `src/rust/vendor-config.toml` points cargo at
   it. `src/Makevars` and `src/Makevars.win` unpack it and build with
   `--offline --locked -j 2` and a CARGO_HOME of their own.
5. `inst/AUTHORS` lists each vendored crate with its authors, licence and
   repository, and DESCRIPTION gains a `ctb`/`cph` entry that points to it.
6. The test files that need this checkout (`validation/reference/`, the
   guides) or run for more than a few seconds (`SLOW_TESTS`, the
   NUTS-heavy files) stay out of the tarball; CI runs them all from the
   checkout as before.
7. `R CMD build` makes the tarball, and the script prints its size and the
   vendored archive's size and SHA-256.

`check` copies the tarball into WORK (a new directory outside the
checkout), points CARGO_HOME at an empty directory, sets
CARGO_NET_OFFLINE, and runs `R CMD check --as-cran` there with
`R_LIBS` set to a private library under WORK when `--lib` is not given.
CI wraps it in a network namespace without a network on Linux.

Neither command deletes anything outside OUT or WORK, and both refuse a
directory that exists and is not empty.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import lzma
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "R" / "prospicio"

# The targets the CRAN tarball builds on: CRAN's check machines (Linux,
# macOS on both architectures, Windows with Rtools' GNU toolchain) and the
# other systems R users build source packages on, and each as the host
# that runs build scripts (rustup installs the MSVC host on Windows). A
# crate no target here builds is cut to its manifest.
PLATFORMS = [
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "powerpc64le-unknown-linux-gnu",
    "s390x-unknown-linux-gnu",
    "x86_64-unknown-linux-musl",
    "x86_64-apple-darwin",
    "aarch64-apple-darwin",
    "x86_64-pc-windows-gnu",
    "x86_64-pc-windows-msvc",
    "x86_64-pc-windows-gnullvm",
    "aarch64-pc-windows-gnullvm",
    "x86_64-unknown-freebsd",
]

# Test files left out of the CRAN tarball for their run time: each took
# five seconds or more with one rayon thread (in CI or in the staged
# Windows package), mostly NUTS sampling, or starts worker processes.
# CRAN asks for minimal CPU time during checks. CI runs every test.
SLOW_TESTS = {
    "test-boosting.R",
    "test-guides.R",
    "test-models.R",
    "test-models-bayes-logistic-credibility.R",
    "test-models-parallel.R",
    "test-nn.R",
    "test-pareto.R",
    "test-reserving-bayes-bf-normalised.R",
    "test-reserving-bayes-bf.R",
    "test-reserving-bayes-excess-prior.R",
    "test-reserving-bayes-new-year.R",
    "test-reserving-bayes-one-year.R",
    "test-reserving-bayes-segments.R",
    "test-reserving-bayes.R",
    "test-reserving-compartmental-backtest.R",
    "test-reserving-compartmental-one-year-segments.R",
    "test-reserving-compartmental-segments.R",
    "test-reserving-compartmental.R",
    "test-reserving-completed-compartmental.R",
    "test-reserving-hierarchical-bf.R",
    "test-reserving-meyers-segments.R",
    "test-reserving-meyers.R",
    "test-reserving-munich.R",
    "test-reserving-pattern-draws.R",
    "test-reserving.R",
    "test-risk.R",
}

# A test file that reads files of the checkout outside the package:
# `validation()` and `reference()` (helper.R) and paths built from
# "validation" read validation/data and validation/reference, and the
# guides and notebooks live in docs/ and examples/.
NEEDS_CHECKOUT = re.compile(r'"validation"|validation/|\bvalidation\(|\breference\(|examples/|docs/guides')

# How each test file finds helper.R: next to itself when run as
# `Rscript tests/test-x.R`, else under R/prospicio/tests of the checkout.
HELPER_LINE = (
    'source(file.path(local({ f <- grep("^--file=", commandArgs(FALSE), value = TRUE); '
    'if (length(f)) dirname(sub("^--file=", "", f[1])) else file.path("R", "prospicio", "tests") }), "helper.R"))'
)
# A test file may also source helper.R by its path from the checkout's
# root, where run_r_tests.py and CI run the tests.
HELPER_LINES = (HELPER_LINE, 'source("R/prospicio/tests/helper.R")')

# Directories of a vendored crate that cargo never builds for a dependency.
# One stays when the crate's other files name it: `winnow` puts
# `include_str!("../examples/css/parser.rs")` in its documentation.
PRUNED_DIRS = {"tests", "benches", "examples"}


def prunable(crate: Path) -> set[str]:
    """The PRUNED_DIRS of a crate that no file outside them mentions (its
    Cargo.toml aside, which lists the test and bench targets)."""
    present = {d for d in PRUNED_DIRS if (crate / d).is_dir()}
    if not present:
        return set()
    text = []
    for f in crate.rglob("*"):
        rel = f.relative_to(crate)
        if f.is_file() and rel.parts[0] not in PRUNED_DIRS and rel.as_posix() != "Cargo.toml" and f.suffix in {".rs", ".md", ".toml", ""}:
            try:
                text.append(f.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, OSError):
                pass
    joined = "\n".join(text)
    return {d for d in present if f"{d}/" not in joined}


# A crate's licence and notice texts stay in the archive byte for byte,
# whether the crate is compiled or kept as a manifest, and wherever they
# sit: `LICENSE-MIT`, `LICENSE.txt`, `NOTICE.txt` (arrow), `LICENSE.APACHE`
# (naga), `license-mit` (windows), `COPYRIGHT`, `UNLICENSE`, `COPYING.*`,
# `AUTHORS`, nested ones such as `liblzma-sys/xz/COPYING.GPLv2`, any file
# under a `LICENSES/` directory, and the manifest's `license-file`. Source
# files whose names happen to match (objc2's `copying.rs`) are not texts.
LICENCE_NAME = re.compile(
    r"^(licen[cs]e|unlicen[cs]e|copying|copyright|notice|notices|authors|patents)([-._ ].*)?$", re.I
)
LICENCE_DIR = re.compile(r"^licen[cs]es?$", re.I)
NOT_TEXT = {".rs", ".sh", ".py", ".c", ".h", ".cc", ".cpp", ".js", ".ts", ".toml", ".json", ".yml", ".yaml"}


def licence_files(crate: Path) -> set[str]:
    """The licence and notice files of an unpacked crate, as paths relative
    to it."""
    found = set()
    for f in crate.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(crate)
        in_dir = any(LICENCE_DIR.match(p) for p in rel.parts[:-1])
        if (in_dir or LICENCE_NAME.match(f.name)) and f.suffix.lower() not in NOT_TEXT:
            found.add(rel.as_posix())
    manifest = crate / "Cargo.toml"
    if manifest.is_file():
        named = tomllib.loads(manifest.read_text(encoding="utf-8")).get("package", {}).get("license-file")
        if isinstance(named, str) and (crate / named).is_file():
            found.add((crate / named).resolve().relative_to(crate.resolve()).as_posix())
    return found


def copy_crate(src: Path, dst: Path, compiled: bool) -> None:
    """Copy one vendored crate: all of it but its prunable directories when
    it is compiled, else its manifest, its licence files and an empty
    lib.rs. Either way every licence file comes along, and the checksum
    file lists the kept files with their upstream checksums, which cargo
    verifies when it builds."""
    upstream = json.loads((src / ".cargo-checksum.json").read_text(encoding="utf-8"))
    lib = None
    if compiled:
        drop = prunable(src)

        def ignore(directory: str, names: list[str], top=src, drop=drop) -> set[str]:
            return set(names) & drop if Path(directory) == top else set()
        shutil.copytree(src, dst, ignore=ignore)
    else:
        # The manifest alone: cargo reads it to resolve the lock file,
        # and never compiles the crate. An empty lib.rs at the path it
        # names keeps a manifest that lists no [lib] valid.
        dst.mkdir(parents=True)
        shutil.copy2(src / "Cargo.toml", dst / "Cargo.toml")
        lib = tomllib.loads((src / "Cargo.toml").read_text(encoding="utf-8")).get("lib", {}).get("path", "src/lib.rs")
        (dst / lib).parent.mkdir(parents=True, exist_ok=True)
        (dst / lib).write_text("")
    for rel in sorted(licence_files(src)):
        if not (dst / rel).is_file():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, dst / rel)
    files = {
        rel: digest
        for rel, digest in upstream["files"].items()
        if (dst / rel).is_file() and rel != lib
    }
    (dst / ".cargo-checksum.json").write_text(
        json.dumps({"files": dict(sorted(files.items())), "package": upstream["package"]}), encoding="utf-8"
    )


def audit_archive(archive: Path, raw: Path, stubs: set[str]) -> int:
    """Read vendor.tar.xz back and compare it with the crates cargo vendor
    wrote: every file but a stub's empty lib.rs and the checksum files
    equals its upstream bytes and the SHA-256 in upstream's checksum file,
    every checksum file lists only such files, and every licence file of
    every crate is there. Returns the number of licence files."""
    seen: dict[str, set[str]] = {}
    with tarfile.open(archive, mode="r:xz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            crate, rel = m.name.split("/", 2)[1:]
            data = tar.extractfile(m).read()
            seen.setdefault(crate, set()).add(rel)
            if rel == ".cargo-checksum.json":
                listed = json.loads(data)["files"]
                upstream = json.loads((raw / crate / ".cargo-checksum.json").read_text(encoding="utf-8"))
                if json.loads(data)["package"] != upstream["package"]:
                    sys.exit(f"{crate}: package checksum differs from upstream")
                for f, digest in listed.items():
                    if upstream["files"].get(f) != digest:
                        sys.exit(f"{crate}/{f}: listed checksum is not upstream's")
                continue
            if crate in stubs and data == b"" and rel.endswith(".rs"):
                continue
            want = json.loads((raw / crate / ".cargo-checksum.json").read_text(encoding="utf-8"))["files"].get(rel)
            if want is None or hashlib.sha256(data).hexdigest() != want or (raw / crate / rel).read_bytes() != data:
                sys.exit(f"{crate}/{rel}: archive bytes differ from upstream")
    n = 0
    for crate in sorted(p.name for p in raw.iterdir() if p.is_dir()):
        for rel in licence_files(raw / crate):
            n += 1
            if rel not in seen.get(crate, set()):
                sys.exit(f"{crate}/{rel}: licence file missing from the archive")
    return n


# Fixed metadata for the archive's entries, so its bytes depend on the
# files alone: 2020-01-01T00:00:00Z.
EPOCH = 1577836800


def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def long_path(path: Path) -> Path:
    """Windows limits ordinary paths to 260 characters, and some vendored
    crates go deeper; the extended-length prefix lifts the limit."""
    prefix = "\\\\?\\"
    if os.name == "nt" and not str(path).startswith(prefix):
        return Path(prefix + str(path.resolve()))
    return path


def fresh_dir(path: Path) -> Path:
    path = path.resolve()
    if path.exists() and any(path.iterdir()):
        sys.exit(f"{path} exists and is not empty; give a new directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_r(name: str) -> str:
    """R's commands, from R_HOME, the PATH, or the usual Windows place."""
    exe = name + (".exe" if os.name == "nt" else "")
    if os.environ.get("R_HOME"):
        cand = Path(os.environ["R_HOME"]) / "bin" / exe
        if cand.exists():
            return str(cand)
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt":
        for base in sorted(Path("C:/Program Files/R").glob("R-*"), reverse=True):
            cand = base / "bin" / exe
            if cand.exists():
                return str(cand)
    sys.exit(f"{name} not found: put R on the PATH or set R_HOME")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_packages(lock: Path) -> dict[tuple[str, str], dict]:
    data = tomllib.loads(lock.read_text(encoding="utf-8"))
    return {(p["name"], p["version"]): p for p in data.get("package", [])}


# --- build ---------------------------------------------------------------


def copy_package(stage: Path) -> None:
    """R/prospicio without its build outputs and without a src/rust/ left by
    an earlier bootstrap."""

    def ignore(directory: str, names: list[str]) -> set[str]:
        rel = Path(directory).resolve().relative_to(PKG)
        out = {n for n in names if n.endswith((".o", ".so", ".dll", ".dylib", ".Rout"))}
        out |= {n for n in names if n in {".Rhistory", ".Rproj.user", "docs"}}
        if rel == Path("src"):
            out |= {"rust", ".cargo", "vendor", "rust-lld.specs"}
        return out

    shutil.copytree(PKG, stage, ignore=ignore)


def bootstrap(stage: Path, rscript: str) -> None:
    env = dict(os.environ, PROSPICIO_BOOTSTRAP_OUT=str(stage / "src" / "rust"))
    run([rscript, "bootstrap.R"], cwd=PKG, env=env)
    # bootstrap.R copies everything of each crate but target/, tests/ and
    # benches/; check that the copy is the source, byte for byte.
    crates = stage / "src" / "rust" / "crates"
    count = 0
    for crate in sorted(crates.iterdir()):
        for f in sorted(p for p in crate.rglob("*") if p.is_file()):
            src = ROOT / "crates" / crate.name / f.relative_to(crate)
            if not src.is_file() or src.read_bytes() != f.read_bytes():
                sys.exit(f"bootstrap copy of {f} differs from {src}")
            count += 1
    print(f"workspace crates: {len(list(crates.iterdir()))}, {count} files identical to the checkout")


def trim_lock(rust: Path, offline: bool) -> dict:
    """Let cargo cut the copied lock file to prospicio-r's graph, then check
    that it kept the workspace's versions and checksums."""
    flags = ["--offline"] if offline else []
    meta = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", *flags],
        cwd=rust, check=True, capture_output=True, text=True, encoding="utf-8",
    )
    root_lock = lock_packages(ROOT / "Cargo.lock")
    trimmed = lock_packages(rust / "Cargo.lock")
    for key, pkg in trimmed.items():
        ref = root_lock.get(key)
        if ref is None or ref.get("checksum") != pkg.get("checksum"):
            sys.exit(f"{key[0]} {key[1]} in the trimmed lock file is not the workspace's")
    print(f"lock file: {len(root_lock)} packages in the workspace, {len(trimmed)} for prospicio-r")
    return json.loads(meta.stdout)


def built_packages(rust: Path, offline: bool) -> set[tuple[str, str]]:
    """Packages (name, version) that a build of prospicio-r with its default
    features can compile when the target, and the host that runs build
    scripts and proc macros, are any of PLATFORMS. Two cargo views,
    intersected, so the answer does not depend on the machine running this:

    - `cargo tree --target all` applies the feature resolver (only the
      optional dependencies the default features turn on) but keeps every
      platform's dependencies;
    - `cargo metadata --filter-platform <p>` keeps the dependencies of
      platform p, build dependencies included, but also every optional
      dependency some feature could turn on. (`cargo tree --target <p>`
      would judge build dependencies by this machine's host, and leave out,
      for instance, the MSVC host's crates when run on Linux.)"""
    flags = ["--offline"] if offline else []
    out = subprocess.run(
        ["cargo", "tree", "-p", "prospicio-r", "-e", "normal,build", "--target", "all",
         "--prefix", "none", "-f", "{p}", *flags],
        cwd=rust, check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout
    resolved = set()
    for line in out.splitlines():
        m = re.match(r"(\S+) v(\S+)", line)
        if m:
            resolved.add((m.group(1), m.group(2)))
    on_platforms: set[tuple[str, str]] = set()
    for target in PLATFORMS:
        meta = json.loads(subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--filter-platform", target, *flags],
            cwd=rust, check=True, capture_output=True, text=True, encoding="utf-8",
        ).stdout)
        names = {p["id"]: (p["name"], p["version"]) for p in meta["packages"]}
        nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
        root = next(i for i, nv in names.items() if nv[0] == "prospicio-r")
        seen, queue = {root}, [root]
        while queue:
            for dep in nodes[queue.pop()]["deps"]:
                if {k["kind"] for k in dep["dep_kinds"]} <= {"dev"} or dep["pkg"] in seen:
                    continue
                seen.add(dep["pkg"])
                queue.append(dep["pkg"])
        on_platforms |= {names[i] for i in seen}
    return resolved & on_platforms


def vendor(rust: Path, work: Path, offline: bool, reuse: Path | None) -> tuple[Path, list[dict], list[dict]]:
    flags = ["--offline"] if offline else []
    work = long_path(work)
    if reuse:
        raw = long_path(reuse)
    else:
        raw = work / "vendor-raw"
        run(["cargo", "vendor", "--locked", *flags, str(raw)], cwd=rust, stdout=subprocess.DEVNULL)
    built = built_packages(rust, offline)
    lock = lock_packages(rust / "Cargo.lock")
    # Each vendored directory's own manifest names the package (cargo vendor
    # adds the version to the directory's name when the lock file holds two
    # versions of a crate); its authors, licence and repository go to
    # inst/AUTHORS.
    by_dir: dict[str, dict] = {}
    for d in sorted(p for p in raw.iterdir() if p.is_dir()):
        package = tomllib.loads((d / "Cargo.toml").read_text(encoding="utf-8"))["package"]
        key = (package["name"], package["version"])
        if key not in lock:
            sys.exit(f"vendored {d.name} is not in the lock file")
        by_dir[d.name] = {k: package.get(k) for k in ("name", "version", "authors", "license", "license-file", "repository")}
    vendored = {(p["name"], p["version"]) for p in by_dir.values()}
    registry = {k for k, v in lock.items() if v.get("source", "").startswith("registry+")}
    if vendored != registry:
        sys.exit(f"lock file and vendored crates differ: {sorted(vendored ^ registry)}")
    dirs = sorted(by_dir)
    out = work / "vendor"
    kept, stubbed = [], []
    for d in dirs:
        pkg = by_dir[d]
        compiled = (pkg["name"], pkg["version"]) in built
        copy_crate(raw / d, out / d, compiled)
        (kept if compiled else stubbed).append({**pkg, "dir": d})
    print(f"vendored crates: {len(kept)} with sources, {len(stubbed)} as manifests only")
    return out, raw, kept, stubbed


def write_archive(vendor_dir: Path, dest: Path) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        paths = sorted(vendor_dir.rglob("*"), key=lambda p: p.relative_to(vendor_dir).as_posix())
        for p in [vendor_dir, *paths]:
            name = "vendor" if p == vendor_dir else "vendor/" + p.relative_to(vendor_dir).as_posix()
            info = tarfile.TarInfo(name)
            info.mtime = EPOCH
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if p.is_dir():
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            else:
                data = p.read_bytes()
                info.size = len(data)
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(data))
    dest.write_bytes(lzma.compress(buf.getvalue(), preset=9 | lzma.PRESET_EXTREME))
    longest = max((p.relative_to(vendor_dir).as_posix() for p in paths), key=len)
    print(f"vendor.tar.xz: {len(paths)} entries, {len(buf.getvalue()) / 1e6:.1f} MB unpacked, longest path {len(longest) + 7} characters (vendor/{longest})")


def write_authors(path: Path, kept: list[dict], stubbed: list[dict], version: str) -> list[str]:
    def entry(p: dict) -> list[str]:
        authors = ", ".join(a.split(" <")[0] for a in p.get("authors") or []) or "not listed in its manifest; the contributors named in its repository"
        lines = [f"{p['name']} {p['version']}", f"  Authors: {authors}", f"  License: {p.get('license') or p.get('license-file') or 'not given'}"]
        if p.get("repository"):
            lines.append(f"  Repository: {p['repository']}")
        return lines

    text = [
        "Authors and copyright of the Rust code in the prospicio R package",
        "",
        f"prospicio {version}: the R package and the prospicio-* Rust crates it builds",
        "(src/rust/crates/) are by Ethan Kang, licensed MIT OR Apache-2.0.",
        "",
        "src/rust/vendor.tar.xz holds the third-party Rust crates below, from",
        "crates.io, each under its own licence, with its copyright held by its",
        "authors. Their licence files are in the archive with their sources.",
        "",
        "Crates compiled into the package",
        "================================",
        "",
    ]
    for p in sorted(kept, key=lambda p: (p["name"], p["version"])):
        text += entry(p) + [""]
    text += [
        "Crates present as manifests only",
        "================================",
        "",
        "The lock file names these crates (optional features and other operating",
        "systems); the archive carries their Cargo.toml and licence files so",
        "cargo can resolve the lock file offline, and none of their code.",
        "",
    ]
    for p in sorted(stubbed, key=lambda p: (p["name"], p["version"])):
        text += entry(p) + [""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text), encoding="utf-8", newline="\n")
    return sorted({p.get("license") or "?" for p in kept})


def add_authors_entry(description: Path) -> None:
    text = description.read_text(encoding="utf-8")
    old = re.search(r"^Authors@R: (.*)$", text, re.M)
    if not old:
        sys.exit("DESCRIPTION has no one-line Authors@R")
    new = (
        "Authors@R: c(\n"
        f"    {old.group(1)},\n"
        '    person("The authors of the dependency Rust crates", role = c("ctb", "cph"),\n'
        '           comment = "see inst/AUTHORS for their names, licences and copyright")\n'
        "  )"
    )
    description.write_text(text.replace(old.group(0), new), encoding="utf-8", newline="\n")


def leave_out_tests(stage: Path) -> list[str]:
    tests = stage / "tests"
    left = []
    for f in sorted(tests.glob("test-*.R")):
        # A standalone test often cites its Rust counterpart under
        # validation/tests/ in a comment. Keep paths in executable lines,
        # including strings that contain a literal '#'.
        with f.open(encoding="utf-8") as lines:
            if f.name in SLOW_TESTS or any(
                NEEDS_CHECKOUT.search(line) for line in lines if not line.lstrip().startswith("#")
            ):
                left.append(f.name)
    with open(stage / ".Rbuildignore", "a", encoding="utf-8", newline="\n") as ign:
        ign.write("\n# The CRAN tarball (validation/scripts/cran_tarball.py)\n")
        for name in left:
            ign.write(f"^tests/{re.escape(name)}$\n")
    # R CMD check runs each file from tests/ without --file, where the
    # files' own lookup of helper.R falls back to the checkout's
    # R/prospicio/tests/: in the tarball they source it from tests/.
    for f in sorted(tests.glob("test-*.R")):
        if f.name in left:
            continue
        text = f.read_text(encoding="utf-8")
        line = next((h for h in HELPER_LINES if h in text), None)
        if line is None:
            sys.exit(
                f"{f.name} needs the shared helper for CRAN staging. "
                f"Add {HELPER_LINES[1]} or use the standard file lookup."
            )
        f.write_text(text.replace(line, 'source("helper.R")'), encoding="utf-8", newline="\n")
    kept = len(list(tests.glob("test-*.R"))) - len(left)
    print(f"tests: {kept} files in the tarball, {len(left)} left out (slow or reading the checkout)")
    return left


def build(args: argparse.Namespace) -> None:
    out = fresh_dir(Path(args.out))
    rscript, r = find_r("Rscript"), find_r("R")
    stage = out / "stage" / "prospicio"
    copy_package(stage)
    bootstrap(stage, rscript)
    rust = stage / "src" / "rust"
    trim_lock(rust, args.offline)
    vendor_dir, raw, kept, stubbed = vendor(rust, out / "work", args.offline, Path(args.reuse_vendor) if args.reuse_vendor else None)
    archive = rust / "vendor.tar.xz"
    write_archive(vendor_dir, archive)
    licences = audit_archive(archive, raw, {p["dir"] for p in stubbed})
    print(f"vendor.tar.xz matches upstream: every file's bytes and checksum, and {licences} licence files of {len(kept) + len(stubbed)} crates")
    (rust / "vendor-config.toml").write_text(
        '[source.crates-io]\nreplace-with = "vendored-sources"\n\n'
        '[source.vendored-sources]\ndirectory = "vendor"\n',
        encoding="utf-8", newline="\n",
    )
    version = re.search(r"^Version: *(\S+)", (stage / "DESCRIPTION").read_text(), re.M).group(1)
    licences = write_authors(stage / "inst" / "AUTHORS", kept, stubbed, version)
    add_authors_entry(stage / "DESCRIPTION")
    leave_out_tests(stage)
    # Leave the PDF out of the source package. Each R CMD check then
    # builds the manual from the archived Rd files, as CRAN does.
    run([r, "CMD", "build", "--no-build-vignettes", "--no-manual", str(stage)], cwd=out)
    tarball = out / f"prospicio_{version}.tar.gz"
    print()
    print(f"tarball: {tarball} ({tarball.stat().st_size / 1e6:.2f} MB)")
    print(f"vendor.tar.xz: {archive.stat().st_size / 1e6:.2f} MB, sha256 {sha256(archive)}")
    print(f"tarball sha256 {sha256(tarball)}")
    print("licences of the compiled crates: " + "; ".join(licences))
    if tarball.stat().st_size > 10e6:
        print("note: over CRAN's 10 MB guideline for a source tarball; say why in cran-comments")


# --- check ---------------------------------------------------------------


def check(args: argparse.Namespace) -> None:
    tarball = Path(args.tarball).resolve()
    work = fresh_dir(Path(args.work))
    if ROOT in work.parents or work == ROOT:
        sys.exit("WORK must be outside the checkout")
    r, rscript = find_r("R"), find_r("Rscript")
    local = work / tarball.name
    shutil.copy2(tarball, local)
    cargo_home = fresh_dir(work / "cargo-home")
    lib = Path(args.lib).resolve() if args.lib else fresh_dir(work / "library")
    env = dict(
        os.environ,
        CARGO_HOME=str(cargo_home),
        CARGO_NET_OFFLINE="true",
        R_LIBS=str(lib),
        R_LIBS_USER=str(lib),
        # The optional packages in Suggests are not all installed here
        # (arrow, lightgbm, xgboost); CRAN's machines have them.
        _R_CHECK_FORCE_SUGGESTS_="false",
        # CRAN's incoming Debian checks report arguments without usage.
        _R_CHECK_RD_CONTENTS_USAGE_="true",
        _R_CHECK_CRAN_INCOMING_REMOTE_=os.environ.get("_R_CHECK_CRAN_INCOMING_REMOTE_", "false"),
    )
    env.pop("NOT_CRAN", None)
    if not args.lib:
        run([rscript, "-e", f'install.packages("S7", lib = "{lib.as_posix()}", repos = "https://cloud.r-project.org")'], env=env)
    cmd = [r, "CMD", "check", "--as-cran", "--timings", *args.check_args, local.name]
    print("+", " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=work, env=env).returncode
    checkdir = work / "prospicio.Rcheck"
    print(f"\ncheck directory: {checkdir}")
    print(f"files cargo wrote under the empty CARGO_HOME: {sum(1 for _ in cargo_home.rglob('*'))}")
    timings = checkdir / "prospicio-Ex.timings"
    if timings.is_file():
        rows = [line.strip().split("\t")[:4] for line in timings.read_text().splitlines()[1:] if line.strip()]
        rows = sorted(rows, key=lambda r: -float(r[3]))
        total = sum(float(r[3]) for r in rows)
        print(f"examples: {len(rows)} topics, {total:.1f} s elapsed; slowest:")
        for name, user, system, elapsed in rows[:5]:
            print(f"  {name}: user {user} s, system {system} s, elapsed {elapsed} s")
    log = checkdir / "00check.log"
    status = ""
    if log.is_file():
        text = log.read_text(encoding="utf-8", errors="replace")
        status = next((line for line in text.splitlines() if line.startswith("Status:")), "")
        print(status or "00check.log has no Status line")
    if code != 0 or "ERROR" in status or "WARNING" in status or not status:
        sys.exit(f"R CMD check failed (exit {code}): {status or 'no status'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the CRAN tarball into OUT")
    b.add_argument("out", help="a new directory")
    b.add_argument("--offline", action="store_true", help="vendor from cargo's local cache only")
    b.add_argument("--reuse-vendor", help="the vendor-raw directory of an earlier build of the same lock file, to skip cargo vendor")
    c = sub.add_parser("check", help="R CMD check --as-cran the tarball offline in WORK")
    c.add_argument("tarball")
    c.add_argument("work", help="a new directory outside the checkout")
    c.add_argument("--lib", help="an R library with S7, instead of installing it into WORK")
    c.add_argument("check_args", nargs="*", help="more arguments for R CMD check, after --")
    args = parser.parse_args()
    {"build": build, "check": check}[args.cmd](args)


if __name__ == "__main__":
    main()
