#![cfg(feature = "raw")]
//! mzML input through `read_raw`.

use base64::Engine as _;

fn read(name: &str, xml: &str) -> Result<Vec<dn_core::Spectrum>, String> {
    let path = std::env::temp_dir().join(format!("dn-io-{}-{name}.mzML", std::process::id()));
    std::fs::write(&path, xml).unwrap();
    let spectra = dn_io::read_raw(&path);
    std::fs::remove_file(&path).unwrap();
    spectra
}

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
<spectrum index="0" id="scan=42" defaultArrayLength="3">
  <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="2"/>
  <precursorList>
<precursor><selectedIonList><selectedIon>
  <cvParam cvRef="MS" accession="MS:1000744" name="selected ion m/z" value="500.25"/>
  <cvParam cvRef="MS" accession="MS:1000041" name="charge state" value="2"/>
</selectedIon></selectedIonList></precursor>
  </precursorList>
  <binaryDataArrayList>
<binaryDataArray encodedLength="32">
  <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>
  <cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/>
  <binary>{mz}</binary>
</binaryDataArray>
<binaryDataArray encodedLength="32">
  <cvParam cvRef="MS" accession="MS:1000523" name="64-bit float"/>
  <cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/>
  <binary>{inten}</binary>
</binaryDataArray>
  </binaryDataArrayList>
</spectrum>
</spectrumList></run></mzML>"#
    );
    let specs = read("ms2", &xml).unwrap();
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
    let xml = r#"<mzML><run><spectrumList count="1"><spectrum index="0" id="s1">
  <cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/>
</spectrum></spectrumList></run></mzML>"#;
    let specs = read("ms1", xml).unwrap();
    assert!(specs.is_empty());
}
