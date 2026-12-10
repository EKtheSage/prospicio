//! The build identity of a binding library (#1323): the git commit it was
//! built from, which the library registers with
//! `prospicio_prob::provenance::set_build` when it loads, so that
//! `Provenance::build` tells two builds of one release apart.
//!
//! `build.rs` includes this file with `#[path]` and calls [`emit`], which
//! sets `PROSPICIO_BUILD` for the crate's compilation (empty when the
//! build is not known) and never fails the build. The same file is in
//! `crates/prospicio-python` and `crates/prospicio-r`, since the R
//! package's source tarball copies only `prospicio-r` and the crates it
//! depends on; `validation/tests/probability_build_identity.rs` checks that
//! the two copies are identical and tests [`identity`].

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// What git says about the checkout the crate is built in.
pub struct Git<'a> {
    /// The top level of the working tree (`git rev-parse --show-toplevel`),
    /// canonicalised.
    pub toplevel: &'a Path,
    /// The commit checked out (`git rev-parse HEAD`).
    pub head: &'a str,
    /// The tags on that commit (`git tag --points-at HEAD`), one per line.
    pub tags: &'a str,
}

/// The build identity, or `None` when absent:
///
/// 1. `env`, the environment variable `PROSPICIO_BUILD`, when set (empty
///    means absent);
/// 2. absent without git (`git` is `None`: no git, no repository, or git
///    failed), or when the working tree's top level is not `workspace`, the
///    canonicalised workspace root (a copy of the crates in a source
///    tarball unpacked inside another repository must not take that
///    repository's commit), or when HEAD is not 40 hex digits;
/// 3. absent when `v<version>` is among the tags on HEAD: a release build
///    is named by its release number alone;
/// 4. otherwise `git:` and HEAD's 40 hex digits.
pub fn identity(
    env: Option<&str>,
    git: Option<Git<'_>>,
    workspace: &Path,
    version: &str,
) -> Option<String> {
    if let Some(value) = env {
        let value = value.trim();
        return (!value.is_empty()).then(|| value.to_string());
    }
    let git = git?;
    if git.toplevel != workspace {
        return None;
    }
    let head = git.head.trim();
    let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
    if head.len() != 40 || !head.bytes().all(hex) {
        return None;
    }
    let release = format!("v{version}");
    if git.tags.lines().any(|tag| tag.trim() == release) {
        return None;
    }
    Some(format!("git:{head}"))
}

/// Runs git in `dir`; `None` when git is missing or fails.
fn git(dir: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

/// The build script's work: prints `cargo:rustc-env=PROSPICIO_BUILD=<id>`
/// (empty when absent) and what to rerun on. It reruns when
/// `PROSPICIO_BUILD` changes or HEAD moves: on the files of [`watched`].
/// Uncommitted changes are not marked: the id would go stale, as the
/// script does not rerun on them.
pub fn emit() {
    println!("cargo:rerun-if-env-changed=PROSPICIO_BUILD");
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let version = env::var("CARGO_PKG_VERSION").unwrap_or_default();
    let from_env = env::var("PROSPICIO_BUILD").ok();
    let workspace = manifest.join("..").join("..").canonicalize().ok();
    let id = match (&from_env, &workspace) {
        (Some(_), _) | (_, None) => identity(from_env.as_deref(), None, Path::new(""), &version),
        (None, Some(workspace)) => {
            let found = git(&manifest, &["rev-parse", "--show-toplevel", "HEAD"]).and_then(|out| {
                let mut lines = out.lines();
                let toplevel = PathBuf::from(lines.next()?.trim()).canonicalize().ok()?;
                Some((toplevel, lines.next()?.trim().to_string()))
            });
            match found {
                Some((toplevel, head)) if &toplevel == workspace => {
                    for path in watched(&manifest) {
                        println!("cargo:rerun-if-changed={}", path.display());
                    }
                    let tags = git(&manifest, &["tag", "--points-at", "HEAD"]).unwrap_or_default();
                    let facts = Git {
                        toplevel: &toplevel,
                        head: &head,
                        tags: &tags,
                    };
                    identity(None, Some(facts), workspace, &version)
                }
                _ => None,
            }
        }
    };
    println!("cargo:rustc-env=PROSPICIO_BUILD={}", id.unwrap_or_default());
}

/// The files whose change means HEAD may have moved, those that exist
/// (Cargo reruns on every build for a path that does not): git's HEAD
/// file, HEAD's reflog `logs/HEAD` (appended to on every move of HEAD,
/// commits included, so it covers a branch whose ref is packed and gains
/// a loose file only on its next commit), the branch's ref file,
/// `packed-refs`, and `reftable/tables.list`, which a reftable repository
/// rewrites on every ref update (there HEAD's file never changes). git
/// gives the paths, since in a worktree `.git` is a file. A packed branch
/// ref without a reflog (`core.logAllRefUpdates` off) is the one case
/// left: its next commit changes no watched file.
pub fn watched(dir: &Path) -> Vec<PathBuf> {
    let mut names = ["HEAD", "logs/HEAD", "packed-refs", "reftable/tables.list"]
        .map(String::from)
        .to_vec();
    if let Some(branch) = git(dir, &["symbolic-ref", "-q", "HEAD"]) {
        names.push(branch.trim().to_string());
    }
    names
        .iter()
        .filter_map(|name| git(dir, &["rev-parse", "--git-path", name]))
        .map(|path| dir.join(path.trim()))
        .filter(|path| path.is_file())
        .collect()
}
