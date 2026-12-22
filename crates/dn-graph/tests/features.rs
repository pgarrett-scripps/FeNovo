//! Integration tests for `dn_graph` — see also the crate's other tests/ files.

use dn_core::mass::WATER;
use dn_core::{IonModel, NeutralPeak, Tolerance};
use dn_graph::features::{feature_names, FeatureCtx, N_FEATURES, N_ION_FIELDS, N_IONS};

#[test]
fn feature_names_match_length() {
    assert_eq!(feature_names().len(), N_FEATURES);
}

#[test]
fn complementary_site_lights_up() {
    // A real cleavage produces both a b and a y neutral peak.
    let total = 800.0;
    let mass = 300.0;
    let peaks = vec![
        NeutralPeak { neutral_mass: mass, intensity: 100.0, charge: 1 }, // b
        NeutralPeak { neutral_mass: (total - mass) + WATER, intensity: 80.0, charge: 1 }, // y
    ];
    let model = IonModel::hcd();
    let ctx = FeatureCtx::new(&peaks, total, &model, 2, Tolerance::Ppm(20.0));
    let f = ctx.features(mass);
    // b.pres (ion 0) and y.pres (ion 1) set, comp = 1.
    assert_eq!(f[0], 1.0);
    assert_eq!(f[N_ION_FIELDS], 1.0);
    assert_eq!(f[N_IONS * N_ION_FIELDS], 1.0, "complementary feature should be 1");
}
