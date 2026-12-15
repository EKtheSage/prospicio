//! The process-wide build identity (#1323): `set_build` and `build`.
//!
//! A binary of its own, since the identity is set once per process: no other
//! test sees the value set here. One test, so the steps run in order.

use prospicio_core::Error;
use prospicio_prob::Provenance;
use prospicio_prob::provenance::{build, set_build};

#[test]
fn the_first_id_is_kept_and_recorded_by_every_new_record() {
    let id = "git:0123456789abcdef0123456789abcdef01234567";
    assert_eq!(build(), None);
    assert_eq!(Provenance::new("m").build, None);
    assert!(matches!(set_build(""), Err(Error::Data(_))));
    assert_eq!(build(), None);

    set_build(id).unwrap();
    assert_eq!(build(), Some(id));
    set_build(id).unwrap();
    match set_build("git:ffffffffffffffffffffffffffffffffffffffff") {
        Err(Error::Data(msg)) => assert!(msg.contains(id), "{msg}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(build(), Some(id));

    let p = Provenance::new("m");
    assert_eq!(p.build.as_deref(), Some(id));
    let back = Provenance::from_json(&p.to_json()).unwrap();
    assert_eq!(back.build.as_deref(), Some(id));
}
