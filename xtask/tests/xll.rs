//! Exercise the CLI before any compiler work can begin.

use std::env;
use std::fs;
use std::process::Command;

#[test]
fn strict_rejects_both_absent_and_failing_tools_before_cargo() {
    let xtask = env!("CARGO_BIN_EXE_xtask");
    let dir = env::temp_dir().join(format!("xtask xll probe {}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let probe = || {
        Command::new(xtask)
            .args(["xll", "--strict", "--thin-lto"])
            .env("PATH", &dir)
            .env("CARGO", dir.join("must-not-run"))
            .current_dir(&dir)
            .output()
            .unwrap()
    };
    let absent = probe();
    // This executable rejects --version. Starting a process alone cannot
    // tell a working compiler from a broken installation.
    let compiler = dir.join(format!("x86_64-w64-mingw32-gcc{}", env::consts::EXE_SUFFIX));
    fs::copy(xtask, &compiler).unwrap();
    let failing = probe();
    fs::remove_file(compiler).unwrap();
    fs::remove_dir(dir).unwrap();

    for result in [absent, failing] {
        assert!(!result.status.success());
        let message = String::from_utf8(result.stderr).unwrap();
        assert!(message.contains("xll --strict"), "{message}");
        assert!(message.contains("x86_64-w64-mingw32-gcc"), "{message}");
        assert_eq!(message.contains("wine"), !cfg!(windows), "{message}");
        assert!(result.stdout.is_empty());
    }
}
