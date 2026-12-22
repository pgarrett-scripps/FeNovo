//! `dn-io` — spectrum input and results output.
//!
//! MGF reading and TSV writing are always available. mzML reading is behind the
//! `mzml` feature (a native quick-xml parser ported from Sage); native Bruker
//! `.d`/TDF reading is behind the `bruker` feature (`timsrust`).

pub mod mgf;
pub mod writer;

pub use mgf::{read_mgf, MgfReader};
pub use writer::{write_header, write_result};

#[cfg(feature = "mzml")]
pub mod mzml;
#[cfg(feature = "mzml")]
pub use mzml::read_mzml;

#[cfg(feature = "bruker")]
pub mod bruker;
#[cfg(feature = "bruker")]
pub use bruker::read_bruker;
