#![cfg(feature = "io")]
//! The memory, workbook and CSV readers share one interpretation of a row.
use std::io::Cursor;
use prospicio_reserving::{Cell, FileLayout, Month, Triangle};

#[test]
fn typed_rows_and_both_excel_sheets_match_the_raa_csv() {
    let csv = include_bytes!("../data/raa.csv");
    let layout = FileLayout::long("origin", "development", ["value"]).comment(Some(b'#'));
    let want = Triangle::from_csv(csv.as_slice(), &layout).unwrap();
    let long = want.to_long();
    let rows: Vec<_> = long.origin.iter().enumerate().map(|(i, &origin)| {
        vec![Cell::Date(origin), Cell::Number(f64::from(long.development[i])),
             Cell::Number(long.values[0].1[i])]
    }).collect();
    assert_eq!(Triangle::from_table(&["origin", "development", "value"], &rows, &layout).unwrap(), want);
    let bytes = include_bytes!("../data/raa.xlsx");
    let mut cursor = Cursor::new(bytes.as_slice());
    cursor.set_position(12);
    let wide = Triangle::from_excel(&mut cursor, None, &FileLayout::wide("origin", "value")).unwrap();
    assert_eq!(wide, want);
    let paid = FileLayout::long("origin", "development", ["paid"]);
    let long_sheet = Triangle::from_excel(&mut cursor, Some("long"), &paid).unwrap();
    let expected = Triangle::from_excel(&mut cursor, None, &FileLayout::wide("origin", "paid")).unwrap();
    assert_eq!(long_sheet, expected);
    assert_eq!(long_sheet.to_long().values[0].1, want.to_long().values[0].1);
}

#[test]
fn whitespace_dates_duplicate_rows_and_blanks_match_csv() {
    use Cell::{Date, Empty, Number, Text};
    let layout = FileLayout::long("year", "age", ["paid", "case"]);
    let csv = "year,age,paid,case\n2020,12,100,\n2020,12,-5,30\n2020,24,120,NA\n";
    let header = [" year ", "age", "paid", "case"];
    let rows = [
        vec![Date(Month::january(2020)), Text(" 12 ".into()), Number(100.0), Text("  ".into())],
        vec![Empty],
        vec![Number(2020.0), Number(12.0), Number(-5.0), Number(30.0)],
        vec![Text("2020".into()), Number(24.0), Text(" 120 ".into()), Empty],
    ];
    let got = Triangle::from_table(&header, &rows, &layout).unwrap();
    assert_eq!(got, Triangle::from_csv(csv.as_bytes(), &layout).unwrap());
    assert_eq!(got.get(0, 0, 0, 0), Some(95.0));
    assert_eq!(got.get(0, 1, 0, 1), None);
}

#[test]
fn invalid_inputs_name_the_supplied_cell_or_sheet() {
    let layout = FileLayout::long("origin", "development", ["paid"]);
    let header = ["origin", "development", "paid"];
    let row = vec![Cell::Number(2020.0), Cell::Number(12.0), Cell::Number(f64::INFINITY)];
    let error = |rows: &[Vec<Cell>]| Triangle::from_table(&header, rows, &layout).unwrap_err().to_string();
    assert!(error(&[vec![Cell::Empty], row]).contains("row 2, column \"paid\""));
    assert!(error(&[vec![Cell::Number(2020.0)]]).contains("row 1 has 1 cells"));
    let bytes = include_bytes!("../data/raa.xlsx");
    for (sheet, message) in [("bad", "cell C3"), ("absent", "no sheet")] {
        let err = Triangle::from_excel(Cursor::new(bytes.as_slice()), Some(sheet), &layout).unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
    }
    assert!(Triangle::from_excel(Cursor::new(b"not a workbook"), None, &layout).is_err());
}
