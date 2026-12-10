//! The vines' saved document (#1318), through the public API: every pair
//! family and rotation, full and truncated C-, D- and R-vines reload equal
//! and draw the same numbers bit for bit, an R-vine rebuilds from its own
//! matrix, and bad documents are refused with an error that names the
//! problem.

use prospicio_core::StreamRng;
use prospicio_prob::copula::Copula;
use prospicio_prob::copula_serial::AnyCopula;
use prospicio_prob::rvine::RVineCopula;
use prospicio_prob::vine::{PairCopula, PairFamily, VineCopula, VineKind};
use serde_json::{Value, json};

fn draws(c: &dyn Copula) -> Vec<Vec<u64>> {
    (0..20)
        .map(|i| {
            let mut u = vec![0.0; c.dim()];
            c.sample(&mut StreamRng::new(7, i), &mut u);
            u.iter().map(|x| x.to_bits()).collect()
        })
        .collect()
}

fn pair(f: PairFamily, p: f64, r: u16) -> PairCopula {
    PairCopula::new(f, p, r).unwrap()
}

fn every_pair() -> Vec<PairCopula> {
    let mut v = vec![
        PairCopula::independence(),
        pair(PairFamily::Gaussian, 0.62, 0),
        pair(PairFamily::Frank, -2.3, 0),
        PairCopula::student(-0.25, 7.5).unwrap(),
    ];
    for (f, p) in [
        (PairFamily::Clayton, 2.1),
        (PairFamily::Gumbel, 1.25),
        (PairFamily::Joe, 1.9),
    ] {
        for r in [0, 90, 180, 270] {
            v.push(pair(f, p, r));
        }
    }
    v
}

fn c_or_d_vine(kind: VineKind, trees: usize) -> VineCopula {
    let all = vec![
        vec![
            pair(PairFamily::Gumbel, 1.7, 180),
            PairCopula::student(0.35, 5.0).unwrap(),
            pair(PairFamily::Gaussian, -0.3, 0),
        ],
        vec![pair(PairFamily::Joe, 1.3, 270), pair(PairFamily::Frank, 2.0, 0)],
        vec![PairCopula::independence()],
    ];
    VineCopula::new(kind, vec![3, 1, 0, 2], all[..trees].to_vec()).unwrap()
}

/// A 5-dimensional R-vine whose first tree is 1-2, 2-3, 2-4, 4-5.
fn r_vine(trees: usize) -> RVineCopula {
    let g = |r| pair(PairFamily::Gaussian, r, 0);
    let all = vec![
        vec![g(0.5), g(0.4), pair(PairFamily::Clayton, 1.1, 90), g(-0.2)],
        vec![g(0.3), PairCopula::student(0.2, 4.0).unwrap(), g(0.1)],
        vec![pair(PairFamily::Gumbel, 1.2, 0), g(0.15)],
        vec![pair(PairFamily::Frank, 0.7, 0)],
    ];
    let m = vec![
        vec![2, 2, 4, 5, 5],
        vec![3, 4, 5, 4, 0],
        vec![4, 5, 2, 0, 0],
        vec![5, 3, 0, 0, 0],
        vec![1, 0, 0, 0, 0],
    ];
    RVineCopula::new(m, all[..trees].to_vec()).unwrap()
}

fn round_trips(c: AnyCopula) {
    let text = c.to_json().unwrap();
    let back = AnyCopula::from_json(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
    assert_eq!(back, c, "{text}");
    assert_eq!(back.to_json().unwrap(), text);
    assert_eq!(draws(&back), draws(&c), "{text}");
    assert_eq!(c.document(), Some(text));
}

#[test]
fn every_pair_family_and_rotation_reloads() {
    for p in every_pair() {
        let d = VineCopula::new(VineKind::Drawable, vec![1, 0], vec![vec![p]]).unwrap();
        round_trips(d.into());
        let r = RVineCopula::new(vec![vec![2, 2], vec![1, 0]], vec![vec![p]]).unwrap();
        round_trips(r.into());
    }
}

#[test]
fn full_and_truncated_vines_reload_and_draw_the_same() {
    for kind in [VineKind::Canonical, VineKind::Drawable] {
        for trees in [3, 2, 1, 0] {
            let v = c_or_d_vine(kind, trees);
            assert_eq!(Copula::document(&v), Some(v.to_json()));
            round_trips(v.into());
        }
    }
    for trees in [4, 2, 1] {
        let v = r_vine(trees);
        assert_eq!(Copula::document(&v), Some(v.to_json()));
        let back = AnyCopula::from_json(&v.to_json()).unwrap();
        let AnyCopula::RVine(back) = back else {
            panic!("not an R-vine");
        };
        assert_eq!(back.trunc_level(), trees);
        round_trips(v.into());
    }
    // A C- or D-vine reloads as a C- or D-vine, not as the R-vine it
    // equals.
    let v = c_or_d_vine(VineKind::Canonical, 3);
    assert!(matches!(
        AnyCopula::from_json(&v.to_json()).unwrap(),
        AnyCopula::Vine(_)
    ));
}

#[test]
fn an_r_vine_rebuilds_from_its_own_matrix() {
    for trees in [4, 2] {
        let v = r_vine(trees);
        assert_eq!(RVineCopula::new(v.matrix(), v.pairs().to_vec()).unwrap(), v);
    }
    // The matrix of a vine truncated after two trees has 0 in rows 2 and 3
    // but for the antidiagonal.
    assert_eq!(r_vine(2).matrix()[2], vec![0, 0, 2, 0, 0]);
    assert_eq!(r_vine(2).matrix()[3], vec![0, 3, 0, 0, 0]);
}

fn changed(c: &AnyCopula, change: impl FnOnce(&mut Value)) -> String {
    let mut doc: Value = serde_json::from_str(&c.to_json().unwrap()).unwrap();
    change(&mut doc);
    doc.to_string()
}

#[test]
fn bad_documents_are_refused() {
    let vine: AnyCopula = c_or_d_vine(VineKind::Drawable, 2).into();
    let rv: AnyCopula = r_vine(2).into();
    let refused = |text: String, part: &str| {
        let e = AnyCopula::from_json(&text).unwrap_err().to_string();
        assert!(e.contains(part), "{text}: {e} does not name {part}");
    };
    // A trunc_level that is not the number of trees.
    refused(changed(&vine, |d| d["trunc_level"] = json!(3)), "trunc_level");
    refused(changed(&rv, |d| d["trunc_level"] = json!(4)), "trunc_level");
    // A Student t pair without nu.
    refused(
        changed(&vine, |d| {
            d["pairs"][0][1].as_object_mut().unwrap().remove("nu");
        }),
        "nu",
    );
    // A rotation of 90 on a Gaussian pair.
    refused(changed(&vine, |d| d["pairs"][0][2]["rotation"] = json!(90)), "rotation");
    // An order that is not a permutation.
    refused(changed(&vine, |d| d["order"] = json!([3, 1, 0, 0])), "order");
    // A matrix that breaks the proximity condition: tree 2 of the full
    // vine joining 1-5 | 2 3 in place of 1-4 | 2 3.
    refused(
        changed(&r_vine(4).into(), |d| {
            d["matrix"][2] = json!([5, 5, 2, 0, 0]);
            d["matrix"][3] = json!([4, 3, 0, 0, 0]);
        }),
        "proximity",
    );
    // A negative or fractional integer.
    refused(changed(&vine, |d| d["order"][0] = json!(-3)), "order");
    refused(changed(&rv, |d| d["matrix"][1][1] = json!(4.5)), "matrix");
    refused(changed(&vine, |d| d["trunc_level"] = json!(2.5)), "trunc_level");
    // An unknown kind.
    refused(changed(&vine, |d| d["kind"] = json!("d")), "kind");
}
