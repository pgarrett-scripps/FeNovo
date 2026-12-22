//! Dump every model's feature-vector layout as JSON, in index order.
//!
//! Useful for documentation and for checking a feature table against the code.
//!
//!     cargo run -q -p dn-engine --example feature_names
//!
//! The reranker is emitted twice because its layout is conditional: the two
//! intensity-correlation features are appended only when an intensity model is
//! attached. Both variants are reported so the generator can describe the shape
//! the shipped configuration actually produces.

use dn_engine::{intensity_feature_names, node_feature_names, rerank_feature_names};

/// Minimal JSON string escaping. The names are `[a-z0-9_]` identifiers, so this
/// only has to be correct, not comprehensive.
fn quote(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn array(names: &[String]) -> String {
    let items: Vec<String> = names.iter().map(|n| quote(n)).collect();
    format!("[{}]", items.join(", "))
}

fn main() {
    let node = node_feature_names();
    let rerank_bare = rerank_feature_names(false);
    let rerank_intensity = rerank_feature_names(true);
    let intensity = intensity_feature_names();

    println!("{{");
    println!("  \"node\": {},", array(&node));
    println!("  \"rerank\": {},", array(&rerank_bare));
    println!("  \"rerank_with_intensity\": {},", array(&rerank_intensity));
    println!("  \"intensity\": {}", array(&intensity));
    println!("}}");
}
