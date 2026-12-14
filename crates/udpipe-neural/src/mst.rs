//! Pure safe Rust Chu-Liu-Edmonds maximum spanning arborescence (MST) decoder
//! for non-projective dependency parsing.
//!
//! Follows the `udpipe2.py` and `ufal.chu_liu_edmonds` matrix layout:
//! `scores[dep, head]` with shape `(n, n)` where index `0` is the artificial
//! root node, row `0` is ignored, and self-loops (`dep == head`) are excluded.

// DD:DQ-40 — Implement dependency tree decoding in pure safe Rust without C++/Cython bindings.
// DD:DQ-42 — Provide deterministic Chu-Liu-Edmonds MST decoding with MultiRoot, ExactSingleRoot, and Udpipe2SingleRoot modes.
// DD:DQ-45 — Match scores[dep, head] layout, 3 RootConstraint modes with original f64 score sums, and C++ CLE 1:1 parity.
// DD:DQ-14 — Mark extensible MST option, mode, and result types as #[non_exhaustive].
// DD:F-1 — Validate square shape and finite scores without panics or non-deterministic tie-breaking.

use udpipe_resf_infra::{UdpipeError, UdpipeResult};

use crate::tensor::Tensor;

/// Root multiplicity constraint for Chu-Liu-Edmonds dependency decoding.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootConstraint {
    /// Allows any number of tokens (`>= 1` for `n >= 2`) to attach directly to root `0`.
    MultiRoot,
    /// Finds the globally maximum-scoring spanning tree with exactly one edge from root `0`.
    ExactSingleRoot,
    /// Matches `udpipe2.py` lines 381-383 by fixing the single root child to
    /// `1 + argmax(scores[1.., 0])` before running Chu-Liu-Edmonds.
    Udpipe2SingleRoot,
}

/// Configuration options for [`chu_liu_edmonds_with_options`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MstOptions {
    /// Root constraint strategy applied during decoding.
    pub root_constraint: RootConstraint,
}

impl Default for MstOptions {
    fn default() -> Self {
        Self {
            root_constraint: RootConstraint::ExactSingleRoot,
        }
    }
}

impl MstOptions {
    /// Creates options with the specified [`RootConstraint`].
    pub const fn new(root_constraint: RootConstraint) -> Self {
        Self { root_constraint }
    }

    /// Creates options allowing multiple tokens to attach to root `0`.
    pub const fn multi_root() -> Self {
        Self::new(RootConstraint::MultiRoot)
    }

    /// Creates options enforcing an exact global maximum single-root arborescence.
    pub const fn exact_single_root() -> Self {
        Self::new(RootConstraint::ExactSingleRoot)
    }

    /// Creates options matching `udpipe2.py`'s greedy single-root masking.
    pub const fn udpipe2_single_root() -> Self {
        Self::new(RootConstraint::Udpipe2SingleRoot)
    }
}

/// Result of Chu-Liu-Edmonds maximum spanning arborescence decoding.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct MstResult {
    /// Predicted head index for every node `0..n` (`heads[0] == 0` for the artificial root).
    pub heads: Vec<usize>,
    /// Total tree score computed as the `f64` sum of original `scores[dep, heads[dep]]`
    /// over all real dependents `dep = 1..n`.
    pub score: f64,
}

impl MstResult {
    /// Returns the head indices for real tokens `1..n` (excluding artificial root `0`).
    pub fn word_heads(&self) -> &[usize] {
        if self.heads.len() <= 1 {
            &[]
        } else {
            &self.heads[1..]
        }
    }
}

/// Decodes a maximum spanning dependency tree from a square `(n, n)` score tensor
/// laid out as `scores[dep, head]`.
///
/// When `single_root` is `true`, uses [`RootConstraint::ExactSingleRoot`]; when
/// `false`, uses [`RootConstraint::MultiRoot`]. For `udpipe2.py` greedy single-root
/// parity, call [`chu_liu_edmonds_with_options`] with [`MstOptions::udpipe2_single_root`].
pub fn chu_liu_edmonds(scores: &Tensor, single_root: bool) -> UdpipeResult<MstResult> {
    let options = if single_root {
        MstOptions::exact_single_root()
    } else {
        MstOptions::multi_root()
    };
    chu_liu_edmonds_with_options(scores, &options)
}

/// Decodes a maximum spanning dependency tree from `scores[dep, head]` using explicit [`MstOptions`].
pub fn chu_liu_edmonds_with_options(
    scores: &Tensor,
    options: &MstOptions,
) -> UdpipeResult<MstResult> {
    scores.validate_finite()?;
    let (rows, cols) = scores.expect_2d()?;
    if rows == 0 || rows != cols {
        return Err(UdpipeError::Tensor(format!(
            "chu_liu_edmonds requires a non-empty square 2D tensor (n, n), got ({rows}, {cols})"
        )));
    }
    let n = rows;
    if n == 1 {
        return Ok(MstResult {
            heads: vec![0],
            score: 0.0,
        });
    }

    let raw = scores.as_slice();
    let heads = match options.root_constraint {
        RootConstraint::MultiRoot => decode_multi_root(raw, n)?,
        RootConstraint::ExactSingleRoot => decode_exact_single_root(raw, n)?,
        RootConstraint::Udpipe2SingleRoot => decode_udpipe2_single_root(raw, n)?,
    };

    let score = sum_original_scores(raw, n, &heads);
    Ok(MstResult { heads, score })
}

fn sum_original_scores(raw: &[f32], n: usize, heads: &[usize]) -> f64 {
    let mut total = 0.0f64;
    for (dep, &head) in heads.iter().enumerate().skip(1) {
        total += f64::from(raw[dep * n + head]);
    }
    total
}

fn decode_multi_root(raw: &[f32], n: usize) -> UdpipeResult<Vec<usize>> {
    let mut candidate_heads = vec![Vec::new(); n];
    let mut candidate_scores = vec![Vec::new(); n];
    for dep in 1..n {
        candidate_heads[dep].reserve(n - 1);
        candidate_scores[dep].reserve(n - 1);
        for head in 0..n {
            if dep == head {
                continue;
            }
            candidate_heads[dep].push(head);
            candidate_scores[dep].push(f64::from(raw[dep * n + head]));
        }
    }
    let mut disabled = vec![false; n];
    let mut heads = vec![0usize; n];
    let _tree_value = cle_recursive(
        &mut disabled,
        &mut candidate_heads,
        &mut candidate_scores,
        &mut heads,
    )?;
    heads[0] = 0;
    Ok(heads)
}

fn decode_exact_single_root(raw: &[f32], n: usize) -> UdpipeResult<Vec<usize>> {
    if n == 2 {
        return Ok(vec![0, 0]);
    }

    let mut best_heads = Vec::new();
    let mut best_score = f64::NEG_INFINITY;

    for chosen_root in 1..n {
        let mut candidate_heads = vec![Vec::new(); n];
        let mut candidate_scores = vec![Vec::new(); n];
        for dep in 1..n {
            if dep == chosen_root {
                candidate_heads[dep].push(0);
                candidate_scores[dep].push(f64::from(raw[dep * n]));
            } else {
                candidate_heads[dep].reserve(n - 2);
                candidate_scores[dep].reserve(n - 2);
                for head in 1..n {
                    if dep == head {
                        continue;
                    }
                    candidate_heads[dep].push(head);
                    candidate_scores[dep].push(f64::from(raw[dep * n + head]));
                }
            }
        }
        let mut disabled = vec![false; n];
        let mut heads = vec![0usize; n];
        let _val = cle_recursive(
            &mut disabled,
            &mut candidate_heads,
            &mut candidate_scores,
            &mut heads,
        )?;
        heads[0] = 0;
        let actual_score = sum_original_scores(raw, n, &heads);
        if best_heads.is_empty() || actual_score > best_score {
            best_score = actual_score;
            best_heads = heads;
        }
    }

    Ok(best_heads)
}

fn decode_udpipe2_single_root(raw: &[f32], n: usize) -> UdpipeResult<Vec<usize>> {
    // Match udpipe2.py:381-383:
    //   best_root = 1 + np.argmax(prior_heads[i][:L, 0])
    //   padded_heads[:, 0] = np.nan
    //   padded_heads[best_root, 0] = 0.0
    let mut best_root = 1usize;
    let mut best_root_score = f64::from(raw[n]);
    for dep in 2..n {
        let score = f64::from(raw[dep * n]);
        if score > best_root_score {
            best_root_score = score;
            best_root = dep;
        }
    }

    let mut candidate_heads = vec![Vec::new(); n];
    let mut candidate_scores = vec![Vec::new(); n];
    for dep in 1..n {
        for head in 0..n {
            if dep == head {
                continue;
            }
            if head == 0 {
                if dep == best_root {
                    candidate_heads[dep].push(0);
                    candidate_scores[dep].push(0.0);
                }
            } else {
                candidate_heads[dep].push(head);
                candidate_scores[dep].push(f64::from(raw[dep * n + head]));
            }
        }
    }

    let mut disabled = vec![false; n];
    let mut heads = vec![0usize; n];
    let _val = cle_recursive(
        &mut disabled,
        &mut candidate_heads,
        &mut candidate_scores,
        &mut heads,
    )?;
    heads[0] = 0;
    Ok(heads)
}

/// Core Chu-Liu-Edmonds recursion matching `chu_liu_edmonds_internal.cpp` tie-breaking:
/// ascending candidate scan with strict `>` comparison, ascending cycle scan `1..n`,
/// and representative node `cycle[0]`.
fn cle_recursive(
    disabled: &mut [bool],
    candidate_heads: &mut [Vec<usize>],
    candidate_scores: &mut [Vec<f64>],
    heads: &mut [usize],
) -> UdpipeResult<f64> {
    let length = disabled.len();
    let mut best_scores = vec![0.0f64; length];

    // 1. Pick the best incoming arc for each active node.
    for m in 1..length {
        if disabled[m] {
            continue;
        }
        let mut best: Option<usize> = None;
        for k in 0..candidate_heads[m].len() {
            match best {
                None => best = Some(k),
                Some(b) if candidate_scores[m][k] > candidate_scores[m][b] => best = Some(k),
                _ => {}
            }
        }
        match best {
            None => {
                return Err(UdpipeError::Tensor(format!(
                    "no valid incoming arc available for node {m} during MST decoding"
                )));
            }
            Some(b) => {
                heads[m] = candidate_heads[m][b];
                best_scores[m] = candidate_scores[m][b];
            }
        }
    }

    // 2. Find the first cycle by walking ancestors from m = 1..length.
    let mut cycle = Vec::new();
    let mut visited = vec![0usize; length];
    for (start, &is_disabled) in disabled.iter().enumerate().skip(1) {
        if is_disabled {
            continue;
        }
        let mut h = start;
        while h != 0 {
            if visited[h] != 0 {
                break;
            }
            visited[h] = start;
            h = heads[h];
        }
        if h != 0 && visited[h] == start {
            let mut cur = h;
            loop {
                cycle.push(cur);
                cur = heads[cur];
                if cur == h {
                    break;
                }
            }
            break;
        }
    }

    // 3. Base case: no cycles => valid maximum arborescence.
    if cycle.is_empty() {
        let mut total = 0.0f64;
        for m in 1..length {
            if !disabled[m] {
                total += best_scores[m];
            }
        }
        return Ok(total);
    }

    // 4. Contract the cycle into representative = cycle[0].
    let mut cycle_score = 0.0f64;
    let mut in_cycle = vec![false; length];
    let representative = cycle[0];
    for &m in &cycle {
        in_cycle[m] = true;
        cycle_score += best_scores[m];
        if m != representative {
            disabled[m] = true;
        }
    }

    // 4a. Update incoming arcs of nodes outside the cycle that come from inside the cycle.
    let mut best_heads_cycle = vec![0usize; length];
    for m in 1..length {
        if disabled[m] || m == representative {
            continue;
        }
        let mut best: Option<(usize, f64)> = None;
        for (k, &h) in candidate_heads[m].iter().enumerate() {
            if !in_cycle[h] {
                continue;
            }
            let s = candidate_scores[m][k];
            match best {
                None => best = Some((k, s)),
                Some((_, bs)) if s > bs => best = Some((k, s)),
                _ => {}
            }
        }
        let Some((best_k, best_score)) = best else {
            continue;
        };
        best_heads_cycle[m] = candidate_heads[m][best_k];

        let mut new_heads = Vec::with_capacity(candidate_heads[m].len());
        let mut new_scores = Vec::with_capacity(candidate_scores[m].len());
        for (&h, &s) in candidate_heads[m].iter().zip(candidate_scores[m].iter()) {
            if !in_cycle[h] {
                new_heads.push(h);
                new_scores.push(s);
            }
        }
        new_heads.push(representative);
        new_scores.push(best_score);
        candidate_heads[m] = new_heads;
        candidate_scores[m] = new_scores;
    }

    // 4b. Update incoming arcs into the contracted cycle supernode.
    let mut best_modifiers_cycle: Vec<Option<usize>> = vec![None; length];
    let mut best_scores_cycle = vec![0.0f64; length];
    for &m in &cycle {
        for (&h, &raw_s) in candidate_heads[m].iter().zip(candidate_scores[m].iter()) {
            if in_cycle[h] {
                continue;
            }
            let adjusted = raw_s - best_scores[m];
            match best_modifiers_cycle[h] {
                None => {
                    best_modifiers_cycle[h] = Some(m);
                    best_scores_cycle[h] = adjusted;
                }
                Some(_) if adjusted > best_scores_cycle[h] => {
                    best_modifiers_cycle[h] = Some(m);
                    best_scores_cycle[h] = adjusted;
                }
                _ => {}
            }
        }
    }

    let mut rep_heads = Vec::new();
    let mut rep_scores = Vec::new();
    for h in 0..length {
        if best_modifiers_cycle[h].is_some() {
            rep_heads.push(h);
            rep_scores.push(best_scores_cycle[h] + cycle_score);
        }
    }
    candidate_heads[representative] = rep_heads;
    candidate_scores[representative] = rep_scores;

    let head_representative = heads[representative];

    // 5. Solve contracted graph recursively.
    let value = cle_recursive(disabled, candidate_heads, candidate_scores, heads)?;

    // 6. Uncontract the cycle.
    let chosen_parent = heads[representative];
    heads[representative] = head_representative;
    let Some(entry_modifier) = best_modifiers_cycle[chosen_parent] else {
        return Err(UdpipeError::Internal(format!(
            "missing cycle entry modifier for contracted parent {chosen_parent}"
        )));
    };
    heads[entry_modifier] = chosen_parent;

    for m in 1..length {
        if disabled[m] {
            continue;
        }
        if heads[m] == representative {
            heads[m] = best_heads_cycle[m];
        }
    }
    for &m in &cycle {
        disabled[m] = false;
    }

    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn next_f32(&mut self) -> f32 {
            let bits = (self.next_u64() >> 40) as u32;
            (bits as f32) / ((1u32 << 24) as f32) * 10.0 - 5.0
        }
    }

    fn is_valid_arborescence(heads: &[usize], single_root: bool) -> bool {
        let n = heads.len();
        if n == 0 || heads[0] != 0 {
            return false;
        }
        let mut root_children = 0usize;
        for dep in 1..n {
            let h = heads[dep];
            if h >= n || h == dep {
                return false;
            }
            if h == 0 {
                root_children += 1;
            }
            // Walk up to root 0 without visiting more than n steps (acyclic check).
            let mut cur = h;
            let mut steps = 0usize;
            while cur != 0 {
                cur = heads[cur];
                steps += 1;
                if steps >= n {
                    return false;
                }
            }
        }
        if single_root && n > 1 {
            root_children == 1
        } else {
            true
        }
    }

    fn brute_force_best(scores: &[f32], n: usize, single_root: bool) -> (Vec<usize>, f64) {
        let mut current = vec![0usize; n];
        let mut best_heads = Vec::new();
        let mut best_score = f64::NEG_INFINITY;

        fn dfs(
            dep: usize,
            n: usize,
            scores: &[f32],
            single_root: bool,
            current: &mut [usize],
            best_heads: &mut Vec<usize>,
            best_score: &mut f64,
        ) {
            if dep == n {
                if is_valid_arborescence(current, single_root) {
                    let total = sum_original_scores(scores, n, current);
                    if best_heads.is_empty() || total > *best_score {
                        *best_score = total;
                        *best_heads = current.to_vec();
                    }
                }
                return;
            }
            for head in 0..n {
                if head == dep {
                    continue;
                }
                current[dep] = head;
                dfs(
                    dep + 1,
                    n,
                    scores,
                    single_root,
                    current,
                    best_heads,
                    best_score,
                );
            }
        }

        dfs(
            1,
            n,
            scores,
            single_root,
            &mut current,
            &mut best_heads,
            &mut best_score,
        );
        (best_heads, best_score)
    }

    #[test]
    fn matches_brute_force_oracle_across_120_seeded_graphs() {
        let mut rng = SplitMix64(0x1234_5678_9abc_def0);
        for case in 0..120 {
            let n = 2 + (case % 5); // n in 2..=6
            let data: Vec<f32> = (0..n * n).map(|_| rng.next_f32()).collect();
            let tensor = Tensor::from_vec(vec![n, n], data.clone()).unwrap();

            let multi = chu_liu_edmonds(&tensor, false).unwrap();
            assert!(is_valid_arborescence(&multi.heads, false));
            let (_, expected_multi) = brute_force_best(&data, n, false);
            assert!(
                (multi.score - expected_multi).abs() < 1e-9,
                "multi-root mismatch on case {case} (n={n}): got {}, expected {expected_multi}",
                multi.score
            );

            let exact = chu_liu_edmonds(&tensor, true).unwrap();
            assert!(is_valid_arborescence(&exact.heads, true));
            let (_, expected_exact) = brute_force_best(&data, n, true);
            assert!(
                (exact.score - expected_exact).abs() < 1e-9,
                "exact single-root mismatch on case {case} (n={n}): got {}, expected {expected_exact}",
                exact.score
            );

            let greedy =
                chu_liu_edmonds_with_options(&tensor, &MstOptions::udpipe2_single_root()).unwrap();
            assert!(is_valid_arborescence(&greedy.heads, true));
            assert!(greedy.score <= exact.score + 1e-9);
        }
    }

    #[test]
    fn handles_nested_cycles_non_projective_trees_ties_and_edge_cases() {
        // 1x1 artificial root only
        let t1 = Tensor::from_vec(vec![1, 1], vec![0.0]).unwrap();
        let r1 = chu_liu_edmonds(&t1, true).unwrap();
        assert_eq!(r1.heads, vec![0]);
        assert!(r1.word_heads().is_empty());
        assert_eq!(r1.score, 0.0);

        // Nested cycle requiring two levels of contraction:
        // Inner cycle (1 <-> 2) and outer cycle ((1,2) -> 3 -> 4 -> 1)
        let n = 5;
        let mut s = vec![-10.0f32; n * n];
        // Root edges
        let set = |buf: &mut [f32], stride: usize, dep: usize, head: usize, val: f32| {
            buf[dep * stride + head] = val;
        };
        set(&mut s, n, 1, 0, -4.0);
        set(&mut s, n, 2, 0, -5.0);
        set(&mut s, n, 3, 0, -6.0);
        set(&mut s, n, 4, 0, -3.0);
        // Strong 1 <-> 2 cycle
        set(&mut s, n, 1, 2, 10.0);
        set(&mut s, n, 2, 1, 10.0);
        // Cycle involving 3 and 4 attached to {1,2}
        set(&mut s, n, 3, 1, 8.0);
        set(&mut s, n, 4, 3, 9.0);
        set(&mut s, n, 1, 4, 9.5);
        set(&mut s, n, 2, 4, 9.2);
        let tensor = Tensor::from_vec(vec![n, n], s.clone()).unwrap();
        let res = chu_liu_edmonds(&tensor, false).unwrap();
        assert!(is_valid_arborescence(&res.heads, false));
        let (_, expected) = brute_force_best(&s, n, false);
        assert!((res.score - expected).abs() < 1e-9);

        // Non-projective tree: 0 -> 2, 2 -> 4, 4 -> 1, 1 -> 3 (crossing arcs 2->4 and 1->3)
        let mut np = vec![-20.0f32; 5 * 5];
        set(&mut np, 5, 2, 0, 5.0);
        set(&mut np, 5, 4, 2, 5.0);
        set(&mut np, 5, 1, 4, 5.0);
        set(&mut np, 5, 3, 1, 5.0);
        let np_tensor = Tensor::from_vec(vec![5, 5], np).unwrap();
        let np_res = chu_liu_edmonds(&np_tensor, true).unwrap();
        assert_eq!(np_res.heads, vec![0, 4, 0, 1, 2]);
        assert!((np_res.score - 20.0).abs() < 1e-9);

        // ExactSingleRoot vs Udpipe2SingleRoot divergence:
        // Token 1 has slightly higher root score (0.1 vs 0.0), but token 2 -> 1 is -10 while 1 -> 2 is +5.
        let div = Tensor::from_vec(
            vec![3, 3],
            vec![
                0.0, 0.0, 0.0, // row 0 ignored
                0.1, 0.0, 5.0, // dep 1: head 0 = 0.1, head 2 = 5.0
                0.0, -10.0, 0.0, // dep 2: head 0 = 0.0, head 1 = -10.0
            ],
        )
        .unwrap();
        let exact = chu_liu_edmonds_with_options(&div, &MstOptions::exact_single_root()).unwrap();
        assert_eq!(exact.heads, vec![0, 2, 0]);
        assert!((exact.score - 5.0).abs() < 1e-6);

        let greedy =
            chu_liu_edmonds_with_options(&div, &MstOptions::udpipe2_single_root()).unwrap();
        assert_eq!(greedy.heads, vec![0, 0, 1]);
        assert!((greedy.score - (-9.9)).abs() < 1e-5);

        // Equal-score tie breaking deterministically selects smallest head index.
        let ties = Tensor::full(vec![4, 4], -1.0).unwrap();
        let tie_multi = chu_liu_edmonds(&ties, false).unwrap();
        assert_eq!(tie_multi.heads, vec![0, 0, 0, 0]);

        // Reject non-square and empty tensors.
        let rect = Tensor::zeros(vec![2, 3]).unwrap();
        assert!(matches!(
            chu_liu_edmonds(&rect, true),
            Err(UdpipeError::Tensor(_))
        ));
    }
}
