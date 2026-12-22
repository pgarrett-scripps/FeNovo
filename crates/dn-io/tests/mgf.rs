//! Integration tests for `dn_io` — see also the crate's other tests/ files.

use dn_io::*;
use std::io::{self, Cursor};

#[test]
fn parses_a_simple_block() {
    let data = "\
BEGIN IONS
TITLE=scan=1
PEPMASS=500.25 12345.6
CHARGE=2+
110.0712 100.0
147.1128 250.0
END IONS
";
    let specs: Vec<_> = MgfReader::new(Cursor::new(data))
        .collect::<io::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(specs.len(), 1);
    let s = &specs[0];
    assert_eq!(s.id, "scan=1");
    assert_eq!(s.precursor_charge, 2);
    assert!((s.precursor_mz - 500.25).abs() < 1e-6);
    assert_eq!(s.peaks.len(), 2);
}
