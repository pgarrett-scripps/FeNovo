//! Native mzML reader — a self-contained streaming `quick-xml` parser, ported
//! from Sage's hand-written reader (`sage-cloudpath`, MIT) and adapted to a
//! synchronous API and our [`Spectrum`] type. No `mzdata`, no C toolchain.
//!
//! Credit: the parsing structure and PSI-MS accession handling follow
//! <https://github.com/lazear/sage> (`crates/sage-cloudpath/src/mzml.rs`).
//!
//! Compiled only with the `mzml` feature.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

use base64::Engine;
use quick_xml::events::Event;
use quick_xml::reader::Reader;

use dn_core::{Peak, Spectrum};

// PSI-MS controlled-vocabulary accessions we care about.
const MS_LEVEL: &[u8] = b"MS:1000511";
const MZ_ARRAY: &[u8] = b"MS:1000514";
const INTENSITY_ARRAY: &[u8] = b"MS:1000515";
const F64_TYPE: &[u8] = b"MS:1000523";
const F32_TYPE: &[u8] = b"MS:1000521";
const ZLIB: &[u8] = b"MS:1000574";
const SELECTED_ION_MZ: &[u8] = b"MS:1000744";
const CHARGE_STATE: &[u8] = b"MS:1000041";
const ISO_WINDOW_TARGET: &[u8] = b"MS:1000827";

#[derive(Clone, Copy, PartialEq)]
enum Dtype {
    F32,
    F64,
}

#[derive(Clone, Copy, PartialEq)]
enum ArrayKind {
    Mz,
    Intensity,
    Other,
}

/// Per-spectrum accumulator.
#[derive(Default)]
struct SpecBuf {
    id: String,
    ms_level: u8,
    precursor_mz: f64,
    iso_target: f64,
    charge: u8,
    mz: Vec<f64>,
    intensity: Vec<f32>,
}

impl SpecBuf {
    fn reset(&mut self) {
        self.id.clear();
        self.ms_level = 0;
        self.precursor_mz = 0.0;
        self.iso_target = 0.0;
        self.charge = 0;
        self.mz.clear();
        self.intensity.clear();
    }
}

/// Read all MS2 spectra from an mzML file.
pub fn read_mzml(path: impl AsRef<Path>) -> io::Result<Vec<Spectrum>> {
    let file = File::open(path)?;
    read_mzml_from(BufReader::new(file))
}

/// Read all MS2 spectra from any buffered reader of mzML XML.
pub fn read_mzml_from<R: std::io::BufRead>(reader: R) -> io::Result<Vec<Spectrum>> {
    let mut xml = Reader::from_reader(reader);
    xml.config_mut().trim_text(true);

    let mut out = Vec::new();
    let mut buf = Vec::new();
    let mut stack: Vec<Vec<u8>> = Vec::new();

    let mut spec = SpecBuf::default();
    // Current binaryDataArray descriptors.
    let mut cur_kind = ArrayKind::Other;
    let mut cur_dtype = Dtype::F64;
    let mut cur_zlib = false;

    loop {
        match xml.read_event_into(&mut buf).map_err(xml_err)? {
            Event::Start(e) => {
                let name = e.local_name().as_ref().to_vec();
                match name.as_slice() {
                    b"spectrum" => {
                        spec.reset();
                        if let Some(id) = attr(&e, b"id")? {
                            spec.id = id;
                        }
                    }
                    b"binaryDataArray" => {
                        cur_kind = ArrayKind::Other;
                        cur_dtype = Dtype::F64;
                        cur_zlib = false;
                    }
                    _ => {}
                }
                stack.push(name);
            }
            Event::Empty(e) => {
                // cvParam / userParam: interpret by immediate parent.
                if e.local_name().as_ref() == b"cvParam" {
                    let parent = stack.last().map(|s| s.as_slice()).unwrap_or(b"");
                    handle_cvparam(
                        &e, parent, &mut spec, &mut cur_kind, &mut cur_dtype, &mut cur_zlib,
                    )?;
                }
            }
            Event::Text(e) => {
                if stack.last().map(|s| s.as_slice()) == Some(b"binary") && cur_kind != ArrayKind::Other {
                    let raw = e.unescape().map_err(xml_err)?;
                    let values = decode_binary(raw.as_bytes(), cur_dtype, cur_zlib)?;
                    match cur_kind {
                        ArrayKind::Mz => spec.mz = values,
                        ArrayKind::Intensity => {
                            spec.intensity = values.iter().map(|&v| v as f32).collect()
                        }
                        ArrayKind::Other => {}
                    }
                }
            }
            Event::End(e) => {
                let name = e.local_name().as_ref().to_vec();
                if name == b"spectrum" && spec.ms_level == 2 {
                    let precursor_mz =
                        if spec.precursor_mz > 0.0 { spec.precursor_mz } else { spec.iso_target };
                    let charge = if spec.charge > 0 { spec.charge } else { 2 };
                    let peaks = spec
                        .mz
                        .iter()
                        .zip(spec.intensity.iter())
                        .map(|(&mz, &intensity)| Peak { mz, intensity })
                        .collect();
                    out.push(Spectrum::new(std::mem::take(&mut spec.id), precursor_mz, charge, peaks));
                }
                stack.pop();
            }
            Event::Eof => break,
            _ => {}
        }
        buf.clear();
    }

    Ok(out)
}

fn handle_cvparam(
    e: &quick_xml::events::BytesStart,
    parent: &[u8],
    spec: &mut SpecBuf,
    kind: &mut ArrayKind,
    dtype: &mut Dtype,
    zlib: &mut bool,
) -> io::Result<()> {
    let Some(acc) = attr_bytes(e, b"accession")? else { return Ok(()) };
    let acc = acc.as_slice();
    match parent {
        b"binaryDataArray" => match acc {
            MZ_ARRAY => *kind = ArrayKind::Mz,
            INTENSITY_ARRAY => *kind = ArrayKind::Intensity,
            F32_TYPE => *dtype = Dtype::F32,
            F64_TYPE => *dtype = Dtype::F64,
            ZLIB => *zlib = true,
            _ => {}
        },
        b"spectrum" if acc == MS_LEVEL => {
            if let Some(v) = attr(e, b"value")? {
                spec.ms_level = v.parse().unwrap_or(0);
            }
        }
        b"selectedIon" => match acc {
            SELECTED_ION_MZ => {
                if let Some(v) = attr(e, b"value")? {
                    spec.precursor_mz = v.parse().unwrap_or(0.0);
                }
            }
            CHARGE_STATE => {
                if let Some(v) = attr(e, b"value")? {
                    spec.charge = v.parse().unwrap_or(0);
                }
            }
            _ => {}
        },
        b"isolationWindow" if acc == ISO_WINDOW_TARGET => {
            if let Some(v) = attr(e, b"value")? {
                spec.iso_target = v.parse().unwrap_or(0.0);
            }
        }
        _ => {}
    }
    Ok(())
}

/// base64-decode, optionally zlib-decompress, then parse little-endian floats.
fn decode_binary(text: &[u8], dtype: Dtype, zlib: bool) -> io::Result<Vec<f64>> {
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(text)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("base64: {e}")))?;
    let bytes = if zlib {
        let mut out = Vec::new();
        flate2::read::ZlibDecoder::new(decoded.as_slice()).read_to_end(&mut out)?;
        out
    } else {
        decoded
    };
    let values = match dtype {
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)
            .collect(),
        Dtype::F64 => bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect(),
    };
    Ok(values)
}

fn attr(e: &quick_xml::events::BytesStart, key: &[u8]) -> io::Result<Option<String>> {
    Ok(attr_bytes(e, key)?.map(|b| String::from_utf8_lossy(&b).into_owned()))
}

fn attr_bytes(e: &quick_xml::events::BytesStart, key: &[u8]) -> io::Result<Option<Vec<u8>>> {
    match e.try_get_attribute(key).map_err(xml_err)? {
        Some(a) => Ok(Some(a.value.into_owned())),
        None => Ok(None),
    }
}

fn xml_err<E: std::fmt::Display>(e: E) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("mzML parse error: {e}"))
}
