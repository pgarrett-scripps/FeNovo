//! Evidence from related spectra at each graph node. Relatives are
//! found label-free (precursor mass and cosine) outside the engine. Spectra are not
//! merged: each relative contributes its own nodes with their single-spectrum scores.

use std::collections::HashMap;
use std::io::{Read, Write};

/// Extra node inputs.
pub const GF: usize = 12;
/// Extra reranker inputs.
pub const GR: usize = 7;
/// Relatives used per spectrum (the most similar ones).
pub const MAX_REL: usize = 20;
/// Nodes kept per relative (the best scoring ones).
pub const KEEP: usize = 150;

/// One spectrum's nodes in prefix-mass space with their single-spectrum log-odds.
#[derive(Debug, Clone, Default)]
pub struct NodeList { pub total: f64, pub z: u8, pub mass: Vec<f64>, pub logit: Vec<f32> }

/// All node lists and, per spectrum id, its relatives as (list index, cosine).
#[derive(Debug, Default)]
pub struct GroupDb { pub lists: HashMap<u32, NodeList>, pub rel: HashMap<String, (usize, Vec<(u32, f32)>)> }

pub fn write_lists(f: &str, l: &[(u32, NodeList)]) -> std::io::Result<()> {
    let mut w = std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(f)?);
    for (i, n) in l {
        w.write_all(&i.to_le_bytes())?;
        w.write_all(&[n.z])?;
        w.write_all(&n.total.to_le_bytes())?;
        w.write_all(&(n.mass.len() as u16).to_le_bytes())?;
        for (m, s) in n.mass.iter().zip(&n.logit) {
            w.write_all(&((m * 1e5).round() as u32).to_le_bytes())?;
            w.write_all(&s.to_le_bytes())?;
        }
    }
    w.flush()
}

impl GroupDb {
    pub fn load(lists: &str, rel: &str) -> std::io::Result<Self> {
        let mut db = GroupDb::default();
        for l in std::fs::read_to_string(rel)?.lines() {
            let mut a = l.split('\t');
            let (Some(id), Some(n)) = (a.next(), a.next()) else { continue };
            let r = a.next().unwrap_or("").split(' ').filter_map(|x| x.split_once(':'))
                .map(|(i, q)| (i.parse().unwrap(), q.parse().unwrap())).take(MAX_REL).collect();
            db.rel.insert(id.to_string(), (n.parse().unwrap(), r));
        }
        let need: std::collections::HashSet<u32> = db.rel.values().flat_map(|r| r.1.iter().map(|x| x.0)).collect();
        let mut r = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(lists)?);
        let mut h = [0u8; 15];
        let mut b = Vec::new();
        while r.read_exact(&mut h).is_ok() {
            let i = u32::from_le_bytes(h[..4].try_into().unwrap());
            let n = u16::from_le_bytes(h[13..15].try_into().unwrap()) as usize;
            b.resize(n * 8, 0);
            r.read_exact(&mut b)?;
            if !need.contains(&i) { continue; }
            let q = |c: &[u8]| [c[0], c[1], c[2], c[3]];
            db.lists.insert(i, NodeList {
                z: h[4], total: f64::from_le_bytes(h[5..13].try_into().unwrap()),
                mass: b.chunks(8).map(|c| u32::from_le_bytes(q(c)) as f64 * 1e-5).collect(),
                logit: b.chunks(8).map(|c| f32::from_le_bytes(q(&c[4..]))).collect(),
            });
        }
        let gone = need.iter().filter(|i| !db.lists.contains_key(i)).count();
        assert_eq!(gone, 0, "relatives without a node list");
        Ok(db)
    }
    /// The relatives of spectrum `id`; None when it has none.
    pub fn group(&self, id: &str, total: f64, z: u8) -> Option<Group<'_>> {
        let (n, r) = self.rel.get(id)?;
        if r.is_empty() { return None; }
        Some(Group { total, z, n: *n, rel: r.iter().map(|(i, q)| (*q, &self.lists[i])).collect() })
    }
}

/// The relatives of one spectrum, best first.
#[derive(Clone)]
pub struct Group<'a> { pub total: f64, pub z: u8, pub n: usize, pub rel: Vec<(f32, &'a NodeList)> }

fn window(m: f64) -> f64 { (m * 15e-6).max(0.008) }
fn sig(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }

impl Group<'_> {
    /// Best node of `l` at prefix mass `m`, as (log-odds, mass agreement 0..1). The match may
    /// hold from either end, because an error of the precursor mass shifts C-terminal ions.
    fn find(&self, l: &NodeList, m: f64) -> Option<(f32, f32)> {
        let dt = l.total - self.total;
        let (wn, wc) = (window(m), window(self.total - m));
        let (lo, hi) = ((m - wn).min(m + dt - wc), (m + wn).max(m + dt + wc));
        let mut best: Option<(f32, f32)> = None;
        for k in l.mass.partition_point(|x| *x < lo)..l.mass.len() {
            let x = l.mass[k];
            if x > hi { break; }
            let a = 1.0 - ((x - m).abs() / wn).min((x - m - dt).abs() / wc);
            if a >= 0.0 && best.is_none_or(|b| l.logit[k] > b.0) { best = Some((l.logit[k], a as f32)); }
        }
        best
    }
    /// The extra node inputs at prefix mass `m`.
    pub fn at(&self, m: f64, borrowed: bool) -> [f32; GF] {
        let mut f = [0f32; GF];
        let (mut w, mut wo, mut no) = (0f32, 0f32, 0f32);
        for (q, l) in &self.rel {
            w += q;
            let other = l.z != self.z;
            if other { wo += q; no += 1.0; }
            if let Some((s, a)) = self.find(l, m) {
                let p = sig(s);
                f[1] += q; f[2] += q * p; f[3] = f[3].max(p); f[4] += q * (s.clamp(-6.0, 8.0) + 6.0) / 6.0;
                f[5] += p; f[6] += q * a; if other { f[7] += q * p; }
                if s > 0.0 { f[9] += q; }
            }
        }
        for k in [1, 2, 4, 6, 9] { f[k] /= w; }
        if wo > 0.0 { f[7] /= wo; }
        f[0] = (self.n as f32).ln_1p() / 3.0;
        f[5] = f[5].ln_1p();
        f[8] = borrowed as u8 as f32;
        f[10] = w / self.rel.len() as f32;
        f[11] = no.ln_1p();
        f
    }
    /// Prefix masses well supported by the relatives and absent from `own` (sorted).
    pub fn borrow(&self, own: &[f64], thr: f64, max: usize) -> Vec<f64> {
        let w: f64 = self.rel.iter().map(|r| r.0 as f64).sum();
        let mut c: Vec<(f64, f64)> = Vec::new(); // (mass, support)
        for (q, l) in &self.rel {
            let dt = l.total - self.total;
            for (&x, &s) in l.mass.iter().zip(&l.logit) {
                let p = *q as f64 * sig(s) as f64 / w;
                if p <= 0.0 || x < 57.0 { continue; }
                // far from the precursor's mass the two ends disagree: offer both readings
                if dt.abs() < 0.003 { c.push((x - dt / 2.0, p)); } else { c.push((x, p)); c.push((x - dt, p)); }
            }
        }
        c.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out: Vec<(f64, f64)> = Vec::new();
        let mut i = 0;
        while i < c.len() {
            let (mut j, mut a, mut b) = (i, 0.0, 0.0);
            while j < c.len() && c[j].0 - c[i].0 <= 0.005 { a += c[j].0 * c[j].1; b += c[j].1; j += 1; }
            let m = a / b;
            let k = own.partition_point(|x| *x < m - 0.006);
            if b >= thr && m < self.total - 57.0 && (k == own.len() || own[k] > m + 0.006) { out.push((m, b)); }
            i = j;
        }
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.truncate(max);
        out.into_iter().map(|x| x.0).collect()
    }
    /// Extra reranker inputs of a candidate.
    pub fn candidate(&self, res: &[f64]) -> [f32; GR] {
        let mut o = [0f32; GR];
        let mut m = 0.0;
        o[1] = 1.0;
        for r in &res[..res.len().saturating_sub(1)] {
            m += r;
            let f = self.at(m, false);
            o[0] += f[2]; o[1] = o[1].min(f[3]); o[2] += f[1]; o[3] += f[4]; o[4] += f[5];
        }
        let n = (res.len().max(2) - 1) as f32;
        for k in [0, 2, 3, 4] { o[k] /= n; }
        o[5] = self.n as f32;
        o[6] = self.rel.iter().map(|r| r.0).sum::<f32>() / self.rel.len() as f32;
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn support_is_found_from_both_ends_and_borrowed_only_when_absent() {
        // the relative's precursor is 0.02 Da heavier: its C-terminal nodes shift with it
        let l = NodeList { total: 1000.02, z: 2, mass: vec![200.0, 700.02], logit: vec![3.0, 2.0] };
        let g = Group { total: 1000.0, z: 3, n: 1, rel: vec![(0.5, &l)] };
        assert_eq!(g.at(200.0, false)[1], 1.0);
        assert_eq!(g.at(700.0, false)[1], 1.0);
        assert_eq!(g.at(450.0, false)[1], 0.0);
        let b = g.borrow(&[0.0, 200.0, 1000.0], 0.3, 10);
        assert!(b.iter().any(|m| (m - 700.0).abs() < 1e-6), "{b:?}");
        assert!(!b.iter().any(|m| (m - 200.0).abs() < 1e-6), "{b:?}");
    }
}
