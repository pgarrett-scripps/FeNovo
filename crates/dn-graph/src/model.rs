//! Trained gradient-boosted decision-tree scorer (inference only).
//!
//! The model is trained offline (see the `dn-train` crate) and exported
//! as JSON: an initial log-odds plus a sum of small regression trees. Inference
//! is a handful of comparisons per tree — negligible cost in the DP, keeping the
//! engine "ultra-fast" while replacing the hand-tuned node score with a learned
//! `P(real cleavage site)`. Scoring
//! fragmentation sites with decision trees follows Novor (Ma, 2015); the models
//! here are trained from scratch on public data.

use serde::Deserialize;
use std::path::Path;

/// Amino-acid class index (0..18) for a residue symbol's first letter, with I
/// folded into L (mass-identical). Returns 0xFF for non-standard residues.
/// The ordering is the base-19 alphabet [`KmerSet`] encodes its k-mers in, so
/// changing it invalidates any previously built proteome k-mer set.
#[inline]
pub fn aa_class(c: char) -> u8 {
    match c {
        'A' => 0, 'C' => 1, 'D' => 2, 'E' => 3, 'F' => 4, 'G' => 5, 'H' => 6,
        'K' => 7, 'L' | 'I' => 8, 'M' => 9, 'N' => 10, 'P' => 11, 'Q' => 12,
        'R' => 13, 'S' => 14, 'T' => 15, 'V' => 16, 'W' => 17, 'Y' => 18,
        _ => 0xFF,
    }
}

/// Membership set of the k-mers present in a reference proteome (a de Bruijn
/// edge set). Used as an opt-in, organism-aware reranker signal: candidates whose
/// k-mers are absent from the proteome are penalized. This is database-lookup-
/// flavored — it helps when the sample is from (a homolog of) the given proteome,
/// and does NOT generalize to novel sequences, so it is off unless a proteome is
/// supplied. Best k ≈ 7–8 empirically.
pub struct KmerSet {
    k: usize,
    set: std::collections::HashSet<u64>,
}

impl KmerSet {
    /// Build from a FASTA. I is folded into L; non-standard residues break the
    /// k-mer window. k-mers are encoded base-19 into a u64 (k ≤ 14).
    pub fn from_fasta(path: impl AsRef<Path>, k: usize) -> std::io::Result<Self> {
        assert!((2..=14).contains(&k), "k-mer size must be 2..=14");
        let data = std::fs::read_to_string(path)?;
        let mut set = std::collections::HashSet::new();
        let mut classes: Vec<u8> = Vec::new();
        let flush = |cls: &mut Vec<u8>, set: &mut std::collections::HashSet<u64>| {
            if cls.len() >= k {
                for w in cls.windows(k) {
                    let mut code = 0u64;
                    for &c in w {
                        code = code * 19 + c as u64;
                    }
                    set.insert(code);
                }
            }
            cls.clear();
        };
        for line in data.lines() {
            if line.starts_with('>') {
                flush(&mut classes, &mut set);
                continue;
            }
            for ch in line.chars() {
                match aa_class(ch) {
                    0xFF => flush(&mut classes, &mut set), // non-standard breaks the window
                    c => classes.push(c),
                }
            }
        }
        flush(&mut classes, &mut set);
        Ok(KmerSet { k, set })
    }

    /// Number of k-mer windows in `bases` (an amino-acid sequence) that are NOT
    /// present in the proteome. Windows spanning a non-standard residue are skipped.
    pub fn unseen_count(&self, bases: &[char]) -> u32 {
        let cls: Vec<u8> = bases.iter().map(|&c| aa_class(c)).collect();
        let mut unseen = 0u32;
        let mut i = 0usize;
        while i + self.k <= cls.len() {
            let w = &cls[i..i + self.k];
            if w.contains(&0xFF) {
                // advance past the bad residue
                i += w.iter().position(|&c| c == 0xFF).unwrap() + 1;
                continue;
            }
            let mut code = 0u64;
            for &c in w {
                code = code * 19 + c as u64;
            }
            if !self.set.contains(&code) {
                unseen += 1;
            }
            i += 1;
        }
        unseen
    }

    pub fn len(&self) -> usize {
        self.set.len()
    }
    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }
    pub fn k(&self) -> usize {
        self.k
    }
}

/// One regression tree as parallel flat arrays (CART layout). A node `i` is a
/// leaf iff `feature[i] < 0`; otherwise go `left` if `x[feature[i]] <= threshold[i]`
/// else `right`. `value[i]` is the leaf contribution (the tree's additive output).
#[derive(Debug, Clone, Deserialize)]
pub struct Tree {
    pub feature: Vec<i32>,
    // f32 thresholds: features are f32, so the compare needs no per-node f32->f64
    // widening (a hot-loop saving), and f32 halves the threshold array footprint
    // for better cache locality. Split decisions are unaffected at f32 precision.
    #[serde(deserialize_with = "de_f32_vec")]
    pub threshold: Vec<f32>,
    pub left: Vec<i32>,
    pub right: Vec<i32>,
    pub value: Vec<f64>,
}

/// Deserialize a JSON array of numbers (possibly f64-valued) into `Vec<f32>`.
fn de_f32_vec<'de, D>(d: D) -> Result<Vec<f32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v: Vec<f64> = Vec::deserialize(d)?;
    Ok(v.into_iter().map(|x| x as f32).collect())
}

impl Tree {
    #[inline]
    fn eval(&self, x: &[f32]) -> f64 {
        let mut node = 0usize;
        loop {
            let f = self.feature[node];
            if f < 0 {
                return self.value[node];
            }
            node = if x[f as usize] <= self.threshold[node] {
                self.left[node] as usize
            } else {
                self.right[node] as usize
            };
        }
    }
}

/// A gradient-boosted additive model: `raw = base + lr · Σ tree(x)`.
/// `raw` is a log-odds; `predict` applies the logistic to get a probability.
#[derive(Debug, Clone, Deserialize)]
pub struct GbdtModel {
    /// Initial prediction (log-odds of the positive class).
    pub base: f64,
    /// Learning rate already folded out — tree values are pre-scaled, so we sum
    /// them directly. (Exporter multiplies leaf values by the learning rate.)
    #[serde(default = "default_lr")]
    pub learning_rate: f64,
    pub trees: Vec<Tree>,
    pub n_features: usize,
    #[serde(default)]
    pub feature_names: Vec<String>,
    #[serde(skip)]
    pub memo: Memo,
}

/// Hasher for keys that are already well-packed integers (one multiply).
#[derive(Default, Clone, Copy)]
pub struct IntHasher(u64);
impl std::hash::Hasher for IntHasher {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, b: &[u8]) { for &x in b { self.write_u64(u64::from(x)); } }
    fn write_u64(&mut self, x: u64) { self.0 = (self.0 ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15); self.0 ^= self.0 >> 32; }
}
pub type IntMap<V> = std::collections::HashMap<u64, V, std::hash::BuildHasherDefault<IntHasher>>;

const SHARDS: usize = 256;
/// Most predictions remembered per shard (about 2 million in all).
const SHARD_MAX: usize = 8192;

/// Predictions shared by all threads, for models whose inputs repeat between spectra.
pub struct Memo(Vec<std::sync::RwLock<IntMap<f64>>>);
impl Default for Memo {
    fn default() -> Self { Memo((0..SHARDS).map(|_| Default::default()).collect()) }
}
impl Clone for Memo {
    fn clone(&self) -> Self { Memo::default() }
}
impl std::fmt::Debug for Memo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("Memo") }
}

fn default_lr() -> f64 {
    1.0
}

impl GbdtModel {
    /// Load a model from a JSON file.
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let data = std::fs::read_to_string(path)?;
        let model: GbdtModel =
            serde_json::from_str(&data).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        Ok(model)
    }

    /// Raw additive score (log-odds) for a feature vector.
    ///
    /// Leaf values are exported pre-scaled by the learning rate (`learning_rate`
    /// stays 1.0 for trained models), so trees are summed directly. If a model
    /// ever ships `learning_rate != 1`, fold it back in.
    #[inline]
    pub fn predict_raw(&self, x: &[f32]) -> f64 {
        let mut acc = self.base;
        if self.learning_rate == 1.0 {
            for t in &self.trees {
                acc += t.eval(x);
            }
        } else {
            for t in &self.trees {
                acc += self.learning_rate * t.eval(x);
            }
        }
        acc
    }

    /// The value `fill` computes with this model, remembered under `key`, which must
    /// determine it completely.
    pub fn remember(&self, key: u64, fill: impl FnOnce() -> f64) -> f64 {
        let shard = &self.memo.0[(key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize];
        if let Some(v) = shard.read().unwrap().get(&key) {
            return *v;
        }
        let v = fill();
        let mut w = shard.write().unwrap();
        if w.len() < SHARD_MAX {
            w.insert(key, v);
        }
        v
    }

    /// Probability of the positive class.
    #[inline]
    pub fn predict_proba(&self, x: &[f32]) -> f64 {
        1.0 / (1.0 + (-self.predict_raw(x)).exp())
    }
}
