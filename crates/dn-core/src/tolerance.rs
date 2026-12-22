//! Mass tolerance, used to decide when two masses are "the same" peak/node.

/// Fragment mass tolerance, either relative (ppm) or absolute (Da).
#[derive(Debug, Clone, Copy)]
pub enum Tolerance {
    Ppm(f64),
    Da(f64),
}

impl Tolerance {
    /// Absolute tolerance window (Da) at a given mass.
    #[inline]
    pub fn window(&self, mass: f64) -> f64 {
        match *self {
            Tolerance::Ppm(p) => mass.abs() * p * 1e-6,
            Tolerance::Da(d) => d,
        }
    }

    /// Whether two masses agree within tolerance (evaluated at `a`).
    #[inline]
    pub fn matches(&self, a: f64, b: f64) -> bool {
        (a - b).abs() <= self.window(a)
    }
}

impl Default for Tolerance {
    fn default() -> Self {
        Tolerance::Ppm(20.0)
    }
}
