use super::{sha256_line, stage_xll_bundle};
use std::fs;

#[test]
fn the_hash_line_is_one_sha256sum_reads() {
    let digest = "9F86D081884C7D659A2FEAA0C55AD015A3BF4F1B2B0B822CD15D6C15B0F00A08";
    assert_eq!(
        sha256_line(&format!("{digest}\r\n")).unwrap(),
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08  prospicio.xll\n"
    );
    assert!(sha256_line("").is_err());
    assert!(sha256_line(&digest[1..]).is_err());
    assert!(sha256_line(&digest.replace('9', "g")).is_err());
}

#[test]
fn only_a_complete_bundle_replaces_the_previous_one() {
    let out = std::env::temp_dir().join(format!("xtask xll bundle {}", std::process::id()));
    fs::create_dir(&out).unwrap();
    let bundle = out.join("prospicio-xll");
    stage_xll_bundle(&out, |dir| {
        fs::write(dir.join("old"), "complete").unwrap();
        Ok(())
    })
    .unwrap();

    let result = stage_xll_bundle(&out, |dir| {
        fs::write(dir.join("workbook"), "partial").unwrap();
        Err("workbook failed".into())
    });
    assert_eq!(result.unwrap_err(), "workbook failed");
    assert_eq!(fs::read_to_string(bundle.join("old")).unwrap(), "complete");
    assert!(!bundle.join("workbook").exists());
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1);

    // A failed final rename must restore the previous directory as well.
    let result = stage_xll_bundle(&out, |dir| {
        fs::remove_dir(dir).unwrap();
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(fs::read_to_string(bundle.join("old")).unwrap(), "complete");

    stage_xll_bundle(&out, |dir| {
        fs::write(dir.join("workbook"), "new").unwrap();
        Ok(())
    })
    .unwrap();
    assert_eq!(fs::read_to_string(bundle.join("workbook")).unwrap(), "new");
    assert!(!bundle.join("old").exists());
    assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
    fs::remove_dir_all(out).unwrap();
}
