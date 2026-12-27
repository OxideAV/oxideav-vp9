//! Encoder-side integer motion estimation: a predictor-centred pattern
//! search over an edge-extended copy of the reference luma plane.
//!
//! Nothing here is normative — any vector the search returns is coded
//! and reconstructed by the §8.5.2 process — so the design is free:
//!
//! * the reference luma is copied once per frame into a [`RefGrid`]
//!   whose border replicates the edge samples (what the §8.5.2.4
//!   `Clip3( 0, lastX / lastY, . )` reads yield for a full-pel vector),
//!   so every candidate is a pair of unclamped row slices and the
//!   sum of absolute differences is a plain, vectorisable loop;
//! * a block starts from a short list of **predictors** (the zero
//!   vector, already-searched spatial neighbours, the co-located vector
//!   of the previous frame) instead of scanning a window;
//! * the best predictor is refined by a shrinking cross pattern — the
//!   step starts wide only when the predictor still leaves a large
//!   error, and each step re-centres while it keeps improving;
//! * candidates are ranked by `SAD + lambda * bits( mv - anchor )`, an
//!   estimate of the motion-vector difference the block would code, so
//!   a noisy match never drags the field away from its neighbours;
//! * every candidate stops summing as soon as it cannot win.

use crate::intra::Plane;

/// A reference luma plane extended by `pad` replicated samples on every
/// side of a `cover_w x cover_h` area (itself the visible plane with
/// its last column / row replicated out to the coded extents).
pub(crate) struct RefGrid {
    data: Vec<u16>,
    /// The same samples as bytes when every one fits (8-bit content),
    /// else empty: twice the samples per vector register in the sums.
    narrow: Vec<u8>,
    stride: usize,
    pad: usize,
}

/// `samples` as bytes when every one fits, else empty.
pub(crate) fn narrow_samples(samples: &[u16]) -> Vec<u8> {
    let mut all = 0u16;
    for &s in samples {
        all |= s;
    }
    if all > 255 {
        return Vec::new();
    }
    samples.iter().map(|&s| s as u8).collect()
}

impl RefGrid {
    /// Build the grid from a visible-extent plane (`vis_w x vis_h`
    /// samples at `stride`), covering `cover_w x cover_h` plus `pad`.
    pub fn new(
        samples: &[i32],
        stride: usize,
        vis_w: usize,
        vis_h: usize,
        cover_w: usize,
        cover_h: usize,
        pad: usize,
    ) -> Self {
        let gw = cover_w + 2 * pad;
        let gh = cover_h + 2 * pad;
        let mut data = vec![0u16; gw * gh];
        for gy in 0..gh {
            let sy = (gy as isize - pad as isize).clamp(0, vis_h as isize - 1) as usize;
            let src = &samples[sy * stride..sy * stride + vis_w];
            let row = &mut data[gy * gw..(gy + 1) * gw];
            let first = src[0] as u16;
            let last = src[vis_w - 1] as u16;
            row[..pad].fill(first);
            for (d, &s) in row[pad..pad + vis_w].iter_mut().zip(src) {
                *d = s as u16;
            }
            row[pad + vis_w..].fill(last);
        }
        let narrow = narrow_samples(&data);
        Self {
            data,
            narrow,
            stride: gw,
            pad,
        }
    }

    /// The row slice starting at plane coordinates `(x, y)` (which may
    /// lie up to `pad` outside the covered area).
    #[inline]
    fn row(&self, x: i32, y: i32, len: usize) -> &[u16] {
        let gx = (x + self.pad as i32) as usize;
        let gy = (y + self.pad as i32) as usize;
        let at = gy * self.stride + gx;
        &self.data[at..at + len]
    }
}

/// Sum of absolute differences of two equal-length sample rows.
#[inline]
fn row_sad(a: &[u16], b: &[u16]) -> u32 {
    let mut s = 0u32;
    for (&x, &y) in a.iter().zip(b) {
        s += u32::from(x.abs_diff(y));
    }
    s
}

/// [`row_sad`] over byte samples (rows of at most 64).
#[inline]
fn row_sad8(a: &[u8], b: &[u8]) -> u32 {
    let mut s = 0u16;
    for (&x, &y) in a.iter().zip(b) {
        s += u16::from(x.abs_diff(y));
    }
    u32::from(s)
}

/// One frame's search inputs: the target luma plane, the extended
/// reference, the largest vector component allowed (full pels) and the
/// SAD price of one estimated motion-vector bit.
pub(crate) struct Search<'a> {
    /// The target luma plane as bytes ([`narrow_samples`]; may be
    /// empty): with a reference that also has its byte form, the sums
    /// run on bytes — the same values.
    pub target8: &'a [u8],
    pub target: &'a Plane,
    pub reference: &'a RefGrid,
    pub range: i32,
    pub lambda: u32,
}

/// Estimated bits of one full-pel motion-vector difference component:
/// a zero is one flag; otherwise a sign, a magnitude class growing with
/// `log2`, and the fractional part.
#[inline]
fn component_bits(d: i32) -> u32 {
    if d == 0 {
        1
    } else {
        6 + 2 * (32 - d.unsigned_abs().leading_zeros())
    }
}

/// Estimated bits of coding the full-pel vector `mv` as a difference
/// from `anchor`.
#[inline]
pub(crate) fn vector_bits(mv: (i32, i32), anchor: (i32, i32)) -> u32 {
    component_bits(mv.0 - anchor.0) + component_bits(mv.1 - anchor.1)
}

/// Estimated bits of one eighth-pel motion-vector difference component
/// as §6.4.20 codes it: nothing but the joint flag for zero; otherwise
/// sign, class, integer bits growing with the class, and the two
/// fractional fields.
#[inline]
pub(crate) fn mvd_component_bits(d: i32) -> u32 {
    if d == 0 {
        1
    } else {
        5 + 2 * (32 - (d.unsigned_abs() >> 3).leading_zeros())
    }
}

/// A search result: the vector `(dy, dx)` in full pels, its SAD, and
/// the SAD of the zero vector.
pub(crate) type Found = ((i32, i32), u64, u64);

impl Search<'_> {
    /// SAD of the `bw x bh` block at `(bx, by)` displaced by `(dy,
    /// dx)`, abandoned (returning a value `>= bound`) once the partial
    /// sum reaches `bound`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn sad(&self, bx: i32, by: i32, bw: usize, bh: usize, dy: i32, dx: i32, bound: u32) -> u32 {
        let tw = self.target.width();
        let ts = self.target.samples();
        let mut sum = 0u32;
        if !self.target8.is_empty() && !self.reference.narrow.is_empty() && bw <= 64 {
            let g = self.reference;
            let gx = (bx + dx + g.pad as i32) as usize;
            let gy = (by + dy + g.pad as i32) as usize;
            for i in 0..bh {
                let at = (by as usize + i) * tw + bx as usize;
                let rat = (gy + i) * g.stride + gx;
                sum += row_sad8(&self.target8[at..at + bw], &g.narrow[rat..rat + bw]);
                if sum >= bound {
                    return sum;
                }
            }
            return sum;
        }
        for i in 0..bh {
            let at = (by as usize + i) * tw + bx as usize;
            sum += row_sad(
                &ts[at..at + bw],
                self.reference.row(bx + dx, by + i as i32 + dy, bw),
            );
            if sum >= bound {
                return sum;
            }
        }
        sum
    }

    /// Search the `bw x bh` block at `(bx, by)`: evaluate the zero
    /// vector and every predictor in `cands`, then refine the cheapest
    /// with a shrinking cross pattern. `anchor` is the vector the
    /// motion-vector-difference cost is measured against.
    pub fn block(
        &self,
        bx: i32,
        by: i32,
        bw: usize,
        bh: usize,
        cands: &[(i32, i32)],
        anchor: (i32, i32),
    ) -> Found {
        let range = self.range;
        let rate = |mv: (i32, i32)| -> u32 { self.lambda * vector_bits(mv, anchor) };
        let zero_sad = self.sad(bx, by, bw, bh, 0, 0, u32::MAX);
        let mut best = (0i32, 0i32);
        let mut best_sad = zero_sad;
        let mut best_cost = zero_sad.saturating_add(rate(best));

        let probe =
            |mv: (i32, i32), best: &mut (i32, i32), best_sad: &mut u32, best_cost: &mut u32| {
                if mv.0.abs() > range || mv.1.abs() > range || mv == *best {
                    return false;
                }
                let r = rate(mv);
                if r >= *best_cost {
                    return false;
                }
                let sad = self.sad(bx, by, bw, bh, mv.0, mv.1, *best_cost - r);
                if sad + r < *best_cost {
                    *best = mv;
                    *best_sad = sad;
                    *best_cost = sad + r;
                    true
                } else {
                    false
                }
            };

        for &c in cands {
            if c != (0, 0) {
                probe(c, &mut best, &mut best_sad, &mut best_cost);
            }
        }

        // A predictor that already matches to within about one grey
        // level per sample is not worth refining.
        let area = (bw * bh) as u32;
        if best_sad > area {
            // Start wide only while the error is still large (several
            // grey levels per sample): the block has not found its
            // motion yet and a local step would stall.
            let mut step = if best_sad > 6 * area {
                8.min(range.max(1))
            } else if best_sad > 3 * area {
                2
            } else {
                1
            };
            let mut moves = 0;
            while step >= 1 {
                let c = best;
                let mut moved = false;
                for (ddy, ddx) in [(-step, 0), (0, -step), (0, step), (step, 0)] {
                    moved |= probe(
                        (c.0 + ddy, c.1 + ddx),
                        &mut best,
                        &mut best_sad,
                        &mut best_cost,
                    );
                }
                if step == 1 {
                    // The finest step also looks along the diagonals.
                    for (ddy, ddx) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                        moved |= probe(
                            (c.0 + ddy, c.1 + ddx),
                            &mut best,
                            &mut best_sad,
                            &mut best_cost,
                        );
                    }
                }
                moves += 1;
                if !moved || moves >= 12 {
                    step /= 2;
                    moves = 0;
                }
            }
        }
        (best, u64::from(best_sad), u64::from(zero_sad))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth texture: three sinusoids with long, unrelated periods.
    fn tex(x: i32, y: i32) -> i32 {
        let (x, y) = (f64::from(x), f64::from(y));
        (128.0 + 50.0 * (x / 9.0).sin() + 40.0 * (y / 7.0).cos() + 25.0 * ((x + y) / 13.0).sin())
            .round() as i32
    }

    fn planes(w: usize, h: usize, dy: i32, dx: i32) -> (Plane, Vec<i32>) {
        let mut t = Plane::new(w, h);
        let mut r = vec![0i32; w * h];
        for y in 0..h {
            for x in 0..w {
                // target( x, y ) = reference( x + dx, y + dy )
                t.set(x, y, tex(x as i32 + dx + 100, y as i32 + dy + 100));
                r[y * w + x] = tex(x as i32 + 100, y as i32 + 100);
            }
        }
        (t, r)
    }

    #[test]
    fn finds_a_pure_translation_without_a_predictor() {
        for (dy, dx) in [(0, 0), (3, -5), (-7, 2), (6, 9), (-5, -4)] {
            let (t, r) = planes(128, 128, dy, dx);
            let grid = RefGrid::new(&r, 128, 128, 128, 128, 128, 40);
            let s = Search {
                target8: &[],
                target: &t,
                reference: &grid,
                range: 32,
                lambda: 2,
            };
            let (mv, sad, zero) = s.block(48, 48, 16, 16, &[], (0, 0));
            assert_eq!(mv, (dy, dx), "translation ({dy}, {dx})");
            assert_eq!(sad, 0);
            assert!(zero >= sad);
        }
    }

    #[test]
    fn a_predictor_reaches_motion_beyond_the_pattern() {
        let (t, r) = planes(160, 160, 30, -29);
        let grid = RefGrid::new(&r, 160, 160, 160, 160, 160, 40);
        let s = Search {
            target8: &[],
            target: &t,
            reference: &grid,
            range: 32,
            lambda: 2,
        };
        let (mv, sad, _) = s.block(64, 64, 8, 8, &[(29, -28)], (29, -28));
        assert_eq!((mv, sad), ((30, -29), 0));
    }

    #[test]
    fn border_reads_replicate_the_edge() {
        let w = 16;
        let r: Vec<i32> = (0..w * w).map(|i| (i % w) as i32 * 10).collect();
        let grid = RefGrid::new(&r, w, w, w, 24, 24, 8);
        assert_eq!(grid.row(-8, -8, 3), &[0, 0, 0]);
        assert_eq!(grid.row(14, 30, 4), &[140, 150, 150, 150]);
        assert_eq!(grid.row(28, 0, 4), &[150, 150, 150, 150]);
    }

    #[test]
    fn vectors_stay_inside_the_range() {
        let (t, r) = planes(128, 128, 0, 40);
        let grid = RefGrid::new(&r, 128, 128, 128, 128, 128, 24);
        let s = Search {
            target8: &[],
            target: &t,
            reference: &grid,
            range: 16,
            lambda: 1,
        };
        let (mv, ..) = s.block(56, 56, 16, 16, &[(0, 99), (0, 16)], (0, 0));
        assert!(mv.0.abs() <= 16 && mv.1.abs() <= 16);
    }
}
