//! `dn-search` — k-best path search over the spectrum graph.
//!
//! A forward dynamic program in topological (mass) order keeps the top-K partial
//! paths at each node. Full peptides are paths source→sink; sequence *tags* are
//! the highest-scoring contiguous sub-paths (any start, any end) used as a
//! fallback when no full path is confident.

use dn_graph::{EdgeLabel, SpectrumGraph};
use dn_score::{Path, PathEdge};

/// One partial-path record in the DP table.
#[derive(Clone, Copy)]
struct Entry {
    score: f64,
    prev_node: usize,
    prev_rank: usize,
    label: Option<EdgeLabel>,
}

const NO_PREV: usize = usize::MAX;

/// Generic k-best DP. `is_start` marks valid path starts (seeded with the node's
/// own score); `is_end` marks valid path ends (collected as results).
fn k_best(
    graph: &SpectrumGraph,
    k: usize,
    is_start: impl Fn(usize) -> bool,
    is_end: impl Fn(usize) -> bool,
    diversity_cap: usize,
) -> Vec<Path> {
    let n = graph.nodes.len();
    let mut buf: Vec<Vec<Entry>> = vec![Vec::new(); n];

    // Running k-th-best score per node, and the pruning it enables.
    //
    // The DP relaxes an edge by pushing ALL of v's entries into the successor,
    // which at k = 100 (report_psms in the shipped configs) means every edge
    // contributes 100 candidates and the successor then discards all but 100 of
    // however many thousand it received. Most of those pushes are hopeless on
    // arrival.
    //
    // Two facts make them skippable. v's buffer is sorted descending when we
    // relax it, and every candidate from v through one edge adds the SAME
    // constant (edge weight + destination score), so the candidate scores are
    // descending too. And a node's k-th-best score can only rise as more
    // candidates arrive. So once a candidate fails to beat the destination's
    // current k-th best, every later candidate from that buffer fails too, and
    // the inner loop can stop rather than push.
    //
    // `thresh` is NEG_INFINITY until a node has been compacted at least once,
    // so nothing is pruned before there is a real k-th best to compare against.
    // That makes this exact: it changes which candidates are *materialized*,
    // never which survive. Verified by identical benchmark output.
    //
    // Compaction also caps each buffer at 2k instead of letting it grow to
    // in-degree x k, which is where this reclaims memory as well as time.
    // ONLY valid for plain top-K. With a diversity cap the survivors are not the
    // k highest scores -- the cap deliberately keeps a lower-scoring entry with a
    // different predecessor over a higher-scoring duplicate -- so a score
    // threshold would prune entries the cap would have kept. Off in that mode.
    let prune = diversity_cap == 0 && k > 0;
    let mut thresh: Vec<f64> = vec![f64::NEG_INFINITY; n];
    let compact_at = k.saturating_mul(2).max(1);

    // Index order over a mass-sorted node list IS the topological order; the DP
    // pushes into *successor* buffers, so a range loop (not an iterator) is the
    // clearest expression here.
    #[allow(clippy::needless_range_loop)]
    for v in 0..n {
        if is_start(v) {
            buf[v].push(Entry {
                score: graph.nodes[v].score,
                prev_node: NO_PREV,
                prev_rank: 0,
                label: None,
            });
        }
        // Finalize node v: keep the top-K partial paths arriving here.
        let by_score =
            |a: &Entry, b: &Entry| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal);
        if diversity_cap > 0 {
            // Diverse top-K needs the full score order: keep at most
            // `diversity_cap` partial paths sharing the same immediate predecessor,
            // so the beam holds structurally distinct prefixes instead of
            // near-duplicates of one dominant path.
            buf[v].sort_by(by_score);
            keep_diverse(&mut buf[v], k, diversity_cap);
        } else if k == 0 {
            // Degenerate beam width: keep nothing (matches the old `truncate(k)`,
            // and avoids the `k - 1` underflow in the partition path below).
            buf[v].clear();
        } else if buf[v].len() > k {
            // Plain top-K: we only need the k highest, not a total order. Partition
            // the k best to the front in O(n) (vs O(n log n) for a full sort — this
            // sort runs at every node and dominated the DP), then sort just those k.
            buf[v].select_nth_unstable_by(k - 1, by_score);
            buf[v].truncate(k);
            buf[v].sort_by(by_score);
        } else {
            buf[v].sort_by(by_score);
        }

        // Relax outgoing edges using v's finalized buffer. Successors always have
        // a higher index than v (mass order is topological order), so split_at_mut
        // hands out a shared borrow of v's buffer and a mutable borrow of every
        // successor's at once. The previous code copied v's entries into a scratch
        // Vec to dodge the borrow conflict; this needs no copy and no allocation.
        let (left, right) = buf.split_at_mut(v + 1);
        let v_buf = &left[v];
        for edge in &graph.adj[v] {
            debug_assert!(edge.to > v, "edge {v} -> {} violates topological order", edge.to);
            let delta = edge.weight + graph.nodes[edge.to].score;
            let dest = &mut right[edge.to - v - 1];
            let cut = if prune { thresh[edge.to] } else { f64::NEG_INFINITY };
            for (rank, e) in v_buf.iter().enumerate() {
                let score = e.score + delta;
                // Descending source, constant delta: the first candidate that
                // cannot make the destination's top-k means none of the rest can.
                // Strict `<`, so a candidate TYING the current k-th best is still
                // materialized. Ties are rare in f64 but real (two spellings of one
                // mass), and dropping them here would silently pick a different
                // winner than the unpruned DP does.
                if score < cut {
                    break;
                }
                dest.push(Entry {
                    score,
                    prev_node: v,
                    prev_rank: rank,
                    label: Some(edge.label),
                });
            }
            // Amortized trim: keep the buffer near k rather than letting it reach
            // in-degree x k, and publish a real k-th best so later predecessors
            // can prune against it.
            if prune && dest.len() >= compact_at {
                dest.select_nth_unstable_by(k - 1, by_score);
                dest.truncate(k);
                thresh[edge.to] = dest[k - 1].score;
            }
        }
    }

    // Collect candidate (score, node, rank) from all valid end nodes.
    let mut ends: Vec<(f64, usize, usize)> = Vec::new();
    #[allow(clippy::needless_range_loop)]
    for v in 0..n {
        if is_end(v) {
            for (rank, e) in buf[v].iter().enumerate() {
                ends.push((e.score, v, rank));
            }
        }
    }
    ends.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (_, v, r) in ends {
        if out.len() >= k {
            break;
        }
        let path = backtrack(graph, &buf, v, r);
        // Deduplicate by spelled sequence; skip zero-residue single-node paths.
        let key = path.peptide();
        if !key.is_empty() && seen.insert(key) {
            out.push(path);
        }
    }
    out
}

/// Keep the top-`k` entries of a (score-sorted) buffer, but allow at most `cap`
/// entries sharing the same immediate predecessor node — a cheap diversity
/// constraint that stops one dominant path's variants from filling the beam.
fn keep_diverse(buf: &mut Vec<Entry>, k: usize, cap: usize) {
    let mut kept: Vec<Entry> = Vec::with_capacity(k);
    let mut counts: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut overflow: Vec<Entry> = Vec::new();
    for e in buf.drain(..) {
        if kept.len() >= k {
            break;
        }
        let c = counts.entry(e.prev_node).or_insert(0);
        if *c < cap {
            *c += 1;
            kept.push(e);
        } else {
            overflow.push(e);
        }
    }
    // If the cap left us short of k, backfill with the highest-scoring overflow.
    if kept.len() < k {
        for e in overflow {
            if kept.len() >= k {
                break;
            }
            kept.push(e);
        }
    }
    *buf = kept;
}

/// Reconstruct a path ending at (node `v`, rank `r`) by following backpointers,
/// rendering edge labels into residues via the graph's residue table.
fn backtrack(graph: &SpectrumGraph, buf: &[Vec<Entry>], v: usize, r: usize) -> Path {
    let mut nodes = Vec::new();
    let mut edges: Vec<PathEdge> = Vec::new();
    let score = buf[v][r].score;
    let mut cur_node = v;
    let mut cur_rank = r;
    loop {
        nodes.push(cur_node);
        let e = buf[cur_node][cur_rank];
        match e.label {
            None => break,
            Some(label) => {
                let residues = label.indices().iter().map(|&i| graph.residue(i).clone()).collect();
                edges.push(PathEdge { residues, bridged: label.is_bridge() });
                cur_node = e.prev_node;
                cur_rank = e.prev_rank;
            }
        }
    }
    nodes.reverse();
    edges.reverse();
    Path { nodes, edges, score }
}

/// Find up to `k` best full-length peptides (source → sink). `diversity_cap` > 0
/// enables diverse k-best (≤cap beam entries per predecessor); 0 = plain top-K.
pub fn search_peptides(graph: &SpectrumGraph, k: usize) -> Vec<Path> {
    search_peptides_diverse(graph, k, 0)
}

/// Diverse-beam variant of [`search_peptides`].
pub fn search_peptides_diverse(graph: &SpectrumGraph, k: usize, diversity_cap: usize) -> Vec<Path> {
    let source = graph.source;
    let sink = graph.sink;
    k_best(graph, k, |v| v == source, |v| v == sink, diversity_cap)
}

/// Find up to `k` best contiguous sequence tags of at least `min_len` residues.
pub fn search_tags(graph: &SpectrumGraph, k: usize, min_len: usize) -> Vec<Path> {
    let mut tags = k_best(graph, k.saturating_mul(4).max(k), |_| true, |_| true, 0);
    tags.retain(|p| p.residue_len() >= min_len);
    tags.truncate(k);
    tags
}
