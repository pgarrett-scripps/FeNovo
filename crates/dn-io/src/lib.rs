//! `dn-io` — spectrum input and results output.
//!
//! MGF reading and TSV writing are always available. Instrument files (Thermo `.raw`, Bruker
//! `.d`, mzML) are read through `rawbridge`, behind the `raw` feature.

pub mod mgf;
pub mod writer;

pub use mgf::{read_mgf, MgfReader};
pub use writer::{write_header, write_result};

#[cfg(feature = "raw")]
pub mod ms1;
#[cfg(feature = "raw")]
pub mod raw;
#[cfg(feature = "raw")]
mod tims;
#[cfg(feature = "raw")]
pub use raw::read_raw;
