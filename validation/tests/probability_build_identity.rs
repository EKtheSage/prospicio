//! The rules of the binding crates' build scripts for the build identity
//! (#1323), `build_identity::identity`, as a function of what the script
//! finds: the environment variable, git's answers and the version. The
//! binding crates are not in a plain `cargo test`, so their rules file is
//! tested here.

use std::path::Path;

#[allow(dead_code)]
#[path = "../../crates/prospicio-python/build_identity.rs"]
mod rules;

use rules::{Git, identity};

const HEAD: &str = "0123456789abcdef0123456789abcdef01234567";

fn git<'a>(toplevel: &'a Path, head: &'a str, tags: &'a str) -> Option<Git<'a>> {
    Some(Git {
        toplevel,
        head,
        tags,
    })
}

#[test]
fn the_python_and_r_crates_carry_the_same_rules() {
    assert_eq!(
        include_str!("../../crates/prospicio-python/build_identity.rs"),
        include_str!("../../crates/prospicio-r/build_identity.rs")
    );
    assert_eq!(
        include_str!("../../crates/prospicio-python/build.rs"),
        include_str!("../../crates/prospicio-r/build.rs")
    );
}

#[test]
fn the_environment_variable_comes_first() {
    let root = Path::new("/work/prospicio");
    let commit = git(root, HEAD, "");
    assert_eq!(
        identity(Some("git:abc"), commit, root, "0.6.0").as_deref(),
        Some("git:abc")
    );
    // Set and empty (or blank) means absent, whatever git says.
    for blank in ["", "  "] {
        assert_eq!(identity(Some(blank), git(root, HEAD, ""), root, "0.6.0"), None);
    }
}

#[test]
fn a_commit_outside_a_release_is_named() {
    let root = Path::new("/work/prospicio");
    let expected = format!("git:{HEAD}");
    assert_eq!(
        identity(None, git(root, HEAD, ""), root, "0.6.0"),
        Some(expected.clone())
    );
    // git's trailing newline, and tags that are not this release's.
    let head = format!("{HEAD}\n");
    assert_eq!(
        identity(None, git(root, &head, "v0.5.0\nv0.6.0-rc1\nnightly\n"), root, "0.6.0"),
        Some(expected)
    );
}

#[test]
fn a_release_build_has_none() {
    let root = Path::new("/work/prospicio");
    assert_eq!(identity(None, git(root, HEAD, "v0.6.0\n"), root, "0.6.0"), None);
    assert_eq!(
        identity(None, git(root, HEAD, "nightly\nv0.6.0\n"), root, "0.6.0"),
        None
    );
}

#[test]
fn no_git_or_another_repository_has_none() {
    let root = Path::new("/work/prospicio");
    // No git, no repository, or git failed.
    assert_eq!(identity(None, None, root, "0.6.0"), None);
    // The crates copied into a source tarball unpacked inside another
    // repository: its top level is not the workspace.
    assert_eq!(
        identity(None, git(Path::new("/home/me/project"), HEAD, ""), root, "0.6.0"),
        None
    );
    // HEAD that is not a 40-digit lowercase hex commit.
    for head in ["", "0123abc", &HEAD.to_uppercase(), &format!("{HEAD}00")] {
        assert_eq!(identity(None, git(root, head, ""), root, "0.6.0"), None, "{head}");
    }
}
