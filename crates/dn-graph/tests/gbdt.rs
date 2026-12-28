//! Integration tests for `dn_graph` — see also the crate's other tests/ files.

use dn_graph::model::{GbdtModel, Tree};

#[test]
fn single_stump_splits() {
    // One stump: if feature 0 <= 0.5 -> -1 else +1, base 0, lr 1.
    let m = GbdtModel {
        base: 0.0,
        learning_rate: 1.0,
        n_features: 1,
        feature_names: vec![],
        memo: Default::default(),
        trees: vec![Tree {
            feature: vec![0, -1, -1],
            threshold: vec![0.5, 0.0, 0.0],
            left: vec![1, 0, 0],
            right: vec![2, 0, 0],
            value: vec![0.0, -1.0, 1.0],
        }],
    };
    assert!(m.predict_raw(&[0.0]) < 0.0);
    assert!(m.predict_raw(&[1.0]) > 0.0);
    assert!(m.predict_proba(&[1.0]) > 0.5);
}
