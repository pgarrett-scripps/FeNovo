#![cfg(feature = "mzml")]
//! Integration tests for `dn_io` — see also the crate's other tests/ files.

use base64::Engine as _;
use dn_io::mzml::read_mzml_from;

fn b64_f64(values: &[f64]) -> String {
    let mut bytes = Vec::new();
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[test]
fn parses_one_ms2_spectrum() {
    let mz = b64_f64(&[110.0712, 147.1128, 263.0876]);
    let inten = b64_f64(&[100.0, 250.0, 75.0]);
    let xml = format!(
        r#"<mzML><run><spectrumList count="1">
<spectrum id="scan=42">
  <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>
  <precursorList>
<precursor><selectedIonList><selectedIon>
  <cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="500.25"/>
  <cvParam cvRef="MS" accession="MS:1000041" name="charge state" value="2"/>
</selectedIon></selectedIonList></precursor>
  </precursorList>
  <binaryDataArrayList>
<binaryDataArray>
  <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>
  <cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/>
  <binary>{mz}</binary>
</binaryDataArray>
<binaryDataArray>
  <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>
  <cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/>
  <binary>{inten}</binary>
</binaryDataArray>
  </binaryDataArrayList>
</spectrum>
</spectrumList></run></mzML>"#
    );
    let specs = read_mzml_from(std::io::Cursor::new(xml)).unwrap();
    assert_eq!(specs.len(), 1);
    let s = &specs[0];
    assert_eq!(s.id, "scan=42");
    assert_eq!(s.precursor_charge, 2);
    assert!((s.precursor_mz - 500.25).abs() < 1e-6);
    assert_eq!(s.peaks.len(), 3);
    assert!((s.peaks[0].mz - 110.0712).abs() < 1e-4);
    assert!((s.peaks[1].intensity - 250.0).abs() < 1e-3);
}

#[test]
fn skips_ms1() {
    let xml = r#"<mzML><spectrum id="s1">
  <cvParam accession="MS:1000511" value="1"/>
</spectrum></mzML>"#;
    let specs = read_mzml_from(std::io::Cursor::new(xml)).unwrap();
    assert!(specs.is_empty());
}
