//! Encode-side §8.8 loop-filter mirror + frame filter-level election.
//!
//! ## Why the encoder must filter its own reconstruction
//!
//! §8.1 step 2 runs the §8.8 loop filter process on every decoded
//! frame with `loop_filter_level != 0`, and §8.10 stores the
//! **filtered** planes into `FrameStore[ ]` — so the reference frames
//! a decoder predicts from are post-filter. An encoder that codes a
//! non-zero `loop_filter_level` but motion-compensates against its
//! *unfiltered* reconstruction drifts from every conforming decoder on
//! the very next inter frame. [`filter_reconstruction`] therefore
//! replays the identical §8.8 chain the decode path runs — the §8.8.1
//! `loop_filter_frame_init( )` over the §7.2-resolved deltas, then the
//! §8.8 superblock raster ([`frame_loop_filter`]) over the working
//! planes — on the encoder's [`ReconState`], keyed by the writer's own
//! §6.4.4 [`Vp9FrameState`] per-MI arrays (`MiSizes` / `TxSizes` /
//! `Skips` / `YModes` / `SegmentIds` / `RefFrames`), which are
//! bit-identical to the arrays the decoder reconstructs from the coded
//! bytes.
//!
//! ## Filter-level election
//!
//! The frame's `loop_filter_level` is free encoder choice (any value
//! `0..=63` yields a conforming stream; the level is coded as a §6.2.8
//! fixed-width field, so the choice never changes the stream length).
//! [`elect_filter_level`] picks the level that minimises the
//! reconstruction's sample-squared error against the **source** frame
//! over the visible extents: it replays the §8.8 chain on a scratch
//! copy of the reconstruction at every candidate level and keeps the
//! argmin (ties resolve to the smaller level, so flat / lossless-clean
//! content elects 0 and stays untouched). At quantizers that leave
//! visible block-edge discontinuities the elected level is non-zero —
//! the smoothed edges land closer to the source than the raw quantized
//! reconstruction — while content whose detail the filter would smear
//! elects low levels or 0. This is a pure encoder-side search: the
//! decode side just runs §8.8 at whatever level the header carries.
//!
//! ## Provenance
//!
//! VP9 Bitstream & Decoding Process Specification v0.7
//! (`docs/video/vp9/vp9-spec.txt`): §8.1 step 2 (filter gate), §8.8 /
//! §8.8.1 / §8.8.2 (the filter chain), §8.10 (post-filter reference
//! store), §7.2 `setup_past_independence( )` delta defaults, §6.2.8
//! `loop_filter_params( )` fixed-width `filter_level` field.

use crate::decode_block::Vp9FrameState;
use crate::header::Vp9FrameHeader;
use crate::intra::Plane;
use crate::loop_filter::{MAX_LOOP_FILTER, loop_filter_frame_init, resolve_lf_deltas};
use crate::pixel_encoder::ReconState;
use crate::superblock_loop_filter::SuperblockFilterFrame;

/// Borrow-free per-MI copies of the [`Vp9FrameState`] columns the §8.8
/// processes read, in the exact shapes [`SuperblockFilterFrame`] wants
/// (`skips` as `bool`, `ref_frames` reduced to `RefFrames[ ][ ][ 0 ]`).
struct FilterMiArrays {
    skips: Vec<bool>,
    ref_frames_0: Vec<i32>,
}

impl FilterMiArrays {
    fn from_state(state: &Vp9FrameState) -> Self {
        Self {
            skips: state.skips.iter().map(|&s| s != 0).collect(),
            ref_frames_0: state
                .ref_frames
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| p[0])
                .collect(),
        }
    }
}

/// What one §8.8 pass over a reconstruction delivers.
enum FilterSink<'a> {
    /// The filtered samples, written back.
    Write,
    /// The visible-extent squared error of the filtered samples
    /// against these source planes (`vis_w x vis_h` luma samples).
    Sse(&'a [Plane; 3], usize, usize),
}

/// What one worker of a pass hands back: its squared error and the
/// filtered bands (by superblock row) it kept.
type RowsDone = (u64, Vec<(usize, [Vec<u16>; 3])>);

/// The rows between two superblock rows of a pass: the bottom
/// [`HALO`] rows of the upper one, final as far as it is concerned,
/// for the superblock columns it has `published`.
struct RowBoundary {
    rows: [Vec<u16>; 3],
    published: usize,
}

/// The §8.8 raster over the three planes `src`, superblock rows as a
/// wavefront on up to `threads` workers: a superblock's calls read and
/// write its own samples and the [`HALO`] rows above it, which are
/// final once the row above has finished the superblock one column to
/// the right, so every call sees exactly the samples the serial raster
/// shows it (the reasoning of the decoder's row jobs). Each row works
/// on a private copy of its rows and receives the rows above it
/// through a [`RowBoundary`]; `sink` says what becomes of the result.
/// Returns the squared error for [`FilterSink::Sse`], else 0.
fn filter_rows(
    src: &[Plane; 3],
    arrays: &FilterMiArrays,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    lvl_lookup: &crate::loop_filter::LvlLookup,
    threads: usize,
    sink: FilterSink<'_>,
) -> (u64, Vec<[Vec<u16>; 3]>) {
    use crate::frame_buf::{HALO, band_rows};
    use crate::superblock_loop_filter::{LfRowCells, PlaneWindow, superblock_loop_filter_cells};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};

    let (ssx, ssy) = (
        hdr.color_config.subsampling_x,
        hdr.color_config.subsampling_y,
    );
    let (mi_rows, mi_cols) = (state.mi_rows, state.mi_cols);
    let cols = mi_cols as usize;
    let sb_rows = mi_rows.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8) as usize;
    // Per plane: width, height, log2 rows per band, log2 columns per
    // superblock.
    let geom: [(usize, usize, u32, u32); 3] = std::array::from_fn(|p| {
        let (sx, sy) = (u32::from(p > 0 && ssx), u32::from(p > 0 && ssy));
        (src[p].width(), src[p].height(), 6 - sy, 6 - sx)
    });
    let boundaries: Vec<(Mutex<RowBoundary>, Condvar)> = (0..sb_rows.saturating_sub(1))
        .map(|_| {
            (
                Mutex::new(RowBoundary {
                    rows: std::array::from_fn(|p| vec![0u16; HALO * geom[p].0]),
                    published: 0,
                }),
                Condvar::new(),
            )
        })
        .collect();
    let next = AtomicUsize::new(0);
    let keep = matches!(sink, FilterSink::Write);

    let row_job = |r: usize| -> (u64, [Vec<u16>; 3]) {
        let base = r * 8 * cols;
        let frame = SuperblockFilterFrame {
            mi_sizes: &state.mi_sizes[base..],
            tx_sizes: &state.tx_sizes[base..],
            skips: &arrays.skips[base..],
            ref_frames_0: &arrays.ref_frames_0[base..],
            y_modes: &state.y_modes[base..],
            segment_ids: &state.segment_ids[base..],
            mi_cols,
            mi_rows,
            subsampling_x: u8::from(ssx),
            subsampling_y: u8::from(ssy),
            loop_filter_sharpness: hdr.loop_filter.sharpness,
            bit_depth: hdr.color_config.bit_depth,
            lvl_lookup,
        };
        let cells = LfRowCells::new(&frame, (r * 8) as u32);
        // Each plane: HALO rows for the band above, then this band.
        let mut band: [Vec<u16>; 3] = std::array::from_fn(|p| {
            let (w, h, shift, _) = geom[p];
            let own = band_rows(h, shift, r);
            let y0 = r << shift;
            let mut buf = vec![0u16; (HALO + own) * w];
            buf[HALO * w..].copy_from_slice(&src[p].samples()[y0 * w..(y0 + own) * w]);
            buf
        });
        let col_range = |p: usize, c: usize| -> (usize, usize) {
            let (w, _, _, sbw) = geom[p];
            ((c << sbw).min(w), ((c + 1) << sbw).min(w))
        };
        let publish = |band: &[Vec<u16>; 3], c: usize, published: usize| {
            let (lock, wake) = &boundaries[r];
            let mut b = lock.lock().expect("filter row boundary");
            for p in 0..3 {
                let (w, h, shift, _) = geom[p];
                let own = band_rows(h, shift, r);
                let (x0, x1) = col_range(p, c);
                for k in 0..HALO {
                    b.rows[p][k * w + x0..k * w + x1]
                        .copy_from_slice(&band[p][(own + k) * w + x0..(own + k) * w + x1]);
                }
            }
            b.published = published;
            drop(b);
            wake.notify_all();
        };
        for c in 0..sb_cols {
            if r > 0 {
                let (lock, wake) = &boundaries[r - 1];
                let mut b = lock.lock().expect("filter row boundary");
                while b.published <= c {
                    b = wake.wait(b).expect("filter row boundary");
                }
                for p in 0..3 {
                    let (w, ..) = geom[p];
                    let (x0, x1) = col_range(p, c);
                    for k in 0..HALO {
                        band[p][k * w + x0..k * w + x1]
                            .copy_from_slice(&b.rows[p][k * w + x0..k * w + x1]);
                    }
                }
            }
            for p in 0..3 {
                let (w, h, shift, _) = geom[p];
                let own = band_rows(h, shift, r);
                let mut window = if r == 0 {
                    PlaneWindow {
                        data: &mut band[p][HALO * w..],
                        stride: w,
                        width: w,
                        height: own,
                        y_origin: 0,
                    }
                } else {
                    PlaneWindow {
                        data: &mut band[p][..],
                        stride: w,
                        width: w,
                        height: HALO + own,
                        y_origin: (r << shift) - HALO,
                    }
                };
                for pass in 0..2u8 {
                    superblock_loop_filter_cells(
                        &mut window,
                        &cells,
                        p as u8,
                        pass,
                        (r * 8) as u32,
                        (c * 8) as u32,
                    );
                }
            }
            if c > 0 && r + 1 < sb_rows {
                publish(&band, c - 1, c);
            }
        }
        if r + 1 < sb_rows {
            publish(&band, sb_cols - 1, sb_cols);
        }
        // The rows this job leaves final: the band above's last HALO
        // rows (its halo) and its own rows short of its last HALO,
        // which the row below finishes.
        let mut sse = 0u64;
        if let FilterSink::Sse(targets, vis_w, vis_h) = sink {
            for p in 0..3 {
                let (w, h, shift, _) = geom[p];
                let own = band_rows(h, shift, r);
                let y0 = r << shift;
                let (vw, vh) = if p == 0 {
                    (vis_w, vis_h)
                } else {
                    (
                        (vis_w + usize::from(ssx)) >> usize::from(ssx),
                        (vis_h + usize::from(ssy)) >> usize::from(ssy),
                    )
                };
                let first = if r > 0 { y0 - HALO } else { 0 };
                let last = if r + 1 < sb_rows {
                    y0 + own - HALO
                } else {
                    y0 + own
                };
                let t = targets[p].samples();
                for y in first..last.min(vh) {
                    let k = y + HALO - y0;
                    sse += row_sse(&band[p][k * w..k * w + vw], &t[y * w..y * w + vw]);
                }
            }
        }
        (sse, band)
    };
    let worker = || -> RowsDone {
        let mut sse = 0u64;
        let mut bands = Vec::new();
        loop {
            let r = next.fetch_add(1, Ordering::Relaxed);
            if r >= sb_rows {
                break;
            }
            let (s, band) = row_job(r);
            sse += s;
            if keep {
                bands.push((r, band));
            }
        }
        (sse, bands)
    };
    let workers = threads.clamp(1, sb_rows.max(1));
    let parts: Vec<RowsDone> = if workers > 1 {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (1..workers).map(|_| scope.spawn(worker)).collect();
            let mine = worker();
            std::iter::once(mine)
                .chain(
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("filter row worker panicked")),
                )
                .collect()
        })
    } else {
        vec![worker()]
    };
    let mut sse = 0u64;
    let mut bands: Vec<[Vec<u16>; 3]> = Vec::new();
    if keep {
        bands.resize_with(sb_rows, Default::default);
    }
    for (s, part) in parts {
        sse += s;
        for (r, band) in part {
            bands[r] = band;
        }
    }
    (sse, bands)
}

/// Squared error of two equal-length sample rows.
#[inline]
fn row_sse(a: &[u16], b: &[u16]) -> u64 {
    let mut s = 0u64;
    for (ca, cb) in a.chunks(64).zip(b.chunks(64)) {
        let mut part = 0u32;
        for (&x, &y) in ca.iter().zip(cb) {
            let d = u32::from(x.abs_diff(y));
            part += d * d;
        }
        s += u64::from(part);
    }
    s
}

/// Run the three-plane §8.8 raster over `planes` in place at the given
/// `LvlLookup` — the kernel under [`filter_reconstruction`] — on up to
/// `threads` workers (the samples do not depend on the count).
fn run_filter_threaded(
    planes: &mut [Plane; 3],
    arrays: &FilterMiArrays,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    lvl_lookup: &crate::loop_filter::LvlLookup,
    threads: usize,
) {
    use crate::frame_buf::{HALO, band_rows};
    let (_, bands) = filter_rows(
        planes,
        arrays,
        state,
        hdr,
        lvl_lookup,
        threads,
        FilterSink::Write,
    );
    let sb_rows = bands.len();
    let (ssx, ssy) = (
        hdr.color_config.subsampling_x,
        hdr.color_config.subsampling_y,
    );
    for (r, band) in bands.iter().enumerate() {
        for (p, plane) in planes.iter_mut().enumerate() {
            let shift = 6 - u32::from(p > 0 && ssy);
            let _ = ssx;
            let (w, h) = (plane.width(), plane.height());
            let own = band_rows(h, shift, r);
            let y0 = r << shift;
            let first = if r > 0 { y0 - HALO } else { 0 };
            let last = if r + 1 < sb_rows {
                y0 + own - HALO
            } else {
                y0 + own
            };
            let k0 = first + HALO - y0;
            plane.samples_mut()[first * w..last * w]
                .copy_from_slice(&band[p][k0 * w..(k0 + last - first) * w]);
        }
    }
}

/// The visible-extent squared error against `targets` of `planes`
/// filtered at `lvl_lookup` (`planes` are not modified) — one probe of
/// the filter elections.
#[allow(clippy::too_many_arguments)]
fn probe_filter_sse(
    planes: &[Plane; 3],
    arrays: &FilterMiArrays,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    lvl_lookup: &crate::loop_filter::LvlLookup,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    threads: usize,
) -> u64 {
    filter_rows(
        planes,
        arrays,
        state,
        hdr,
        lvl_lookup,
        threads,
        FilterSink::Sse(targets, vis_w, vis_h),
    )
    .0
}

/// The §8.8 raster through the public whole-frame driver over `i32`
/// sample views: the reference the row engine is checked against.
#[cfg(test)]
fn run_filter_reference(
    planes: &mut [Plane; 3],
    arrays: &FilterMiArrays,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    lvl_lookup: &crate::loop_filter::LvlLookup,
) {
    use crate::frame_loop_filter::{CurrFrame, frame_loop_filter};
    use crate::superblock_loop_filter::SuperblockFilterPlane;
    let [y, u, v] = planes;
    let (y_w, y_h) = (y.width(), y.height());
    let (u_w, u_h) = (u.width(), u.height());
    let (v_w, v_h) = (v.width(), v.height());
    let filter_frame = SuperblockFilterFrame {
        mi_sizes: &state.mi_sizes,
        tx_sizes: &state.tx_sizes,
        skips: &arrays.skips,
        ref_frames_0: &arrays.ref_frames_0,
        y_modes: &state.y_modes,
        segment_ids: &state.segment_ids,
        mi_cols: state.mi_cols,
        mi_rows: state.mi_rows,
        subsampling_x: u8::from(hdr.color_config.subsampling_x),
        subsampling_y: u8::from(hdr.color_config.subsampling_y),
        loop_filter_sharpness: hdr.loop_filter.sharpness,
        bit_depth: hdr.color_config.bit_depth,
        lvl_lookup,
    };
    let widen = |p: &Plane| -> Vec<i32> { p.samples().iter().map(|&s| i32::from(s)).collect() };
    let (mut yd, mut ud, mut vd) = (widen(y), widen(u), widen(v));
    {
        let mut curr = CurrFrame {
            planes: [
                SuperblockFilterPlane {
                    data: &mut yd,
                    stride: y_w,
                    width: y_w,
                    height: y_h,
                },
                SuperblockFilterPlane {
                    data: &mut ud,
                    stride: u_w,
                    width: u_w,
                    height: u_h,
                },
                SuperblockFilterPlane {
                    data: &mut vd,
                    stride: v_w,
                    width: v_w,
                    height: v_h,
                },
            ],
        };
        frame_loop_filter(&mut curr, &filter_frame);
    }
    for (p, d) in [(y, yd), (u, ud), (v, vd)] {
        for (o, s) in p.samples_mut().iter_mut().zip(d) {
            *o = s as u16;
        }
    }
}

/// Apply the decode path's §8.1 step 2 / §8.8 loop filter to the
/// encoder's reconstruction, in place — the exact transformation every
/// conforming decoder applies to these coded bytes before §8.10 stores
/// the frame as a reference.
///
/// * `recon` — the encoder's decoder-mirror reconstruction (the §6.4
///   working planes at the MI-padded extents), modified in place.
/// * `state` — the writer's final §6.4.4 per-MI arrays for the frame
///   (from the `_with_state` assemblers), bit-identical to the
///   decoder's.
/// * `hdr` — the frame header actually coded; `hdr.loop_filter.level`,
///   `.sharpness`, the §6.2.8 delta slots and `hdr.segmentation` drive
///   the §8.8.1 init exactly as on the decode side. Per §8.1 step 2 a
///   zero `loop_filter_level` skips the process entirely (the §8.8.1
///   deltas can NOT lift a zero frame level into filtering).
///
/// The §7.2 delta resolution here is defaults + this header's coded
/// updates — correct wherever no *earlier* frame's `delta_update`
/// persists (keyframes, error-resilient chains, and the first update
/// of a chain). Chain-framing callers whose previous frames coded
/// updates must use [`filter_reconstruction_with_deltas`] with the
/// §7.2.8-folded values instead.
pub(crate) fn filter_reconstruction(
    recon: &mut ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
) {
    let (ref_deltas, mode_deltas) = resolve_lf_deltas(&hdr.loop_filter);
    filter_reconstruction_with_deltas(recon, state, hdr, ref_deltas, mode_deltas);
}

/// [`filter_reconstruction`] with the §7.2.8 **resolved** delta arrays
/// supplied by the caller — the form the chain-framing sequence
/// encoders use, where a previous frame's coded `delta_update` leaves
/// persistent values a bare header resolve (defaults + this frame's
/// updates) would miss. The values must equal what the decoder's
/// persistent-delta fold yields for this frame.
pub(crate) fn filter_reconstruction_with_deltas(
    recon: &mut ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
) {
    filter_reconstruction_with_deltas_threaded(recon, state, hdr, ref_deltas, mode_deltas, 1);
}

/// [`filter_reconstruction_with_deltas`] on up to `threads` workers
/// (the samples do not depend on the count).
pub(crate) fn filter_reconstruction_with_deltas_threaded(
    recon: &mut ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
    threads: usize,
) {
    if hdr.loop_filter.level == 0 {
        return;
    }
    let lvl_lookup =
        loop_filter_frame_init(&hdr.loop_filter, &hdr.segmentation, ref_deltas, mode_deltas);
    let arrays = FilterMiArrays::from_state(state);
    run_filter_threaded(&mut recon.planes, &arrays, state, hdr, &lvl_lookup, threads);
}

/// Sample-squared error of `planes` against `targets` over the visible
/// `vis_w x vis_h` luma window (chroma windows at the header's §8.10
/// subsampled extents). The MI-padding overhang is excluded: it never
/// reaches the display output and only its clamped reads feed inter
/// prediction.
fn visible_sse(
    planes: &[Plane; 3],
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    ssx: bool,
    ssy: bool,
) -> u64 {
    let mut sse = 0u64;
    for (plane_idx, (p, t)) in planes.iter().zip(targets.iter()).enumerate() {
        let (w, h) = if plane_idx == 0 {
            (vis_w, vis_h)
        } else {
            (
                (vis_w + usize::from(ssx)) >> usize::from(ssx),
                (vis_h + usize::from(ssy)) >> usize::from(ssy),
            )
        };
        let (pw, tw) = (p.width(), t.width());
        for y in 0..h {
            sse += row_sse(
                &p.samples()[y * pw..y * pw + w],
                &t.samples()[y * tw..y * tw + w],
            );
        }
    }
    sse
}

/// Elect the frame `loop_filter_level` (`0..=MAX_LOOP_FILTER`) that
/// minimises the filtered reconstruction's sample-squared error against
/// the source over the visible extents — pure encoder freedom (§6.2.8
/// codes the level as a fixed-width field; every choice is conforming
/// and the stream length is unchanged).
///
/// Sweeps every candidate level, replaying the full §8.8 chain (the
/// §8.8.1 init at the candidate level with the same resolved deltas /
/// segmentation the coded header will carry, then the §8.8 raster) on
/// a scratch copy of `recon`. Ties resolve to the **smaller** level, so
/// content the filter cannot improve — flat areas, lossless-clean
/// reconstructions — elects 0.
///
/// * `recon` — the frame's unfiltered reconstruction (not modified).
/// * `state` — the writer's final §6.4.4 per-MI arrays.
/// * `hdr` — the header to be coded; its `loop_filter.level` is ignored
///   (each candidate is substituted), everything else — sharpness,
///   delta slots, segmentation — is scored exactly as it will decode.
/// * `targets` — the MI-padded source planes the encoder quantized.
/// * `vis_w` / `vis_h` — visible luma extents (`FrameWidth` /
///   `FrameHeight`).
// Level-only convenience over [`elect_filter_params`]; the non-test
// encoders elect the full pair, so only tests call this.
#[allow(dead_code)]
pub(crate) fn elect_filter_level(
    recon: &ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
) -> u8 {
    elect_filter_params(recon, state, hdr, targets, vis_w, vis_h).0
}

/// [`elect_filter_level`] extended over the second free §6.2.8 axis:
/// elect the `(loop_filter_level, loop_filter_sharpness)` pair (both
/// fixed-width fields — the whole election is rate-free).
///
/// Two-stage search keeping the probe count bounded at 64 + 7 full
/// §8.8 replays: sweep every level `0..=63` at the header's own
/// sharpness first (ties toward the smaller level, so unimprovable
/// content elects `(0, hdr.sharpness)` and stays untouched), then —
/// when a non-zero level won — sweep the remaining sharpness values
/// `0..=7` at that level (ties toward the header's own sharpness). The
/// §8.8.4 sharpness derivation only tightens the per-edge `limit`
/// (`limit = Clip3( 1, 9 - sharpness, lvl >> shift )` instead of
/// `Max( 1, lvl )`), so it trades smoothing strength for detail
/// retention along strong edges; the stage-2 sweep picks whichever
/// trade lands closer to the source.
pub(crate) fn elect_filter_params(
    recon: &ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
) -> (u8, u8) {
    let (ref_deltas, mode_deltas) = resolve_lf_deltas(&hdr.loop_filter);
    elect_filter_params_at(
        recon,
        state,
        hdr,
        targets,
        vis_w,
        vis_h,
        ref_deltas,
        mode_deltas,
    )
}

/// [`elect_filter_params`] scored at caller-supplied **resolved**
/// §7.2.8 delta arrays (the chain-framing baseline: a previous frame's
/// coded updates persist, so the probes must run at the values the
/// decoder will actually hold for this frame).
#[allow(clippy::too_many_arguments)]
pub(crate) fn elect_filter_params_at(
    recon: &ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
) -> (u8, u8) {
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let arrays = FilterMiArrays::from_state(state);

    let probe_sse = |cand_hdr: &Vp9FrameHeader| -> u64 {
        let lvl_lookup = loop_filter_frame_init(
            &cand_hdr.loop_filter,
            &cand_hdr.segmentation,
            ref_deltas,
            mode_deltas,
        );
        probe_filter_sse(
            &recon.planes,
            &arrays,
            state,
            cand_hdr,
            &lvl_lookup,
            targets,
            vis_w,
            vis_h,
            1,
        )
    };

    // Stage 1 — level sweep at the header's sharpness. Level 0: §8.1
    // step 2 skips the filter — the unfiltered baseline.
    let mut best_level = 0u8;
    let mut best_sse = visible_sse(&recon.planes, targets, vis_w, vis_h, ssx, ssy);
    let mut cand_hdr = *hdr;
    for level in 1..=MAX_LOOP_FILTER as u8 {
        cand_hdr.loop_filter.level = level;
        let sse = probe_sse(&cand_hdr);
        if sse < best_sse {
            best_sse = sse;
            best_level = level;
        }
    }
    if best_level == 0 {
        // No level improves at any strength-limit trade the header's
        // sharpness allows; keep the header's own sharpness (the field
        // is coded either way).
        return (0, hdr.loop_filter.sharpness);
    }

    // Stage 2 — sharpness sweep at the winning level.
    let mut best_sharpness = hdr.loop_filter.sharpness;
    cand_hdr.loop_filter.level = best_level;
    for sharpness in 0..=7u8 {
        if sharpness == hdr.loop_filter.sharpness {
            continue;
        }
        cand_hdr.loop_filter.sharpness = sharpness;
        let sse = probe_sse(&cand_hdr);
        if sse < best_sse {
            best_sse = sse;
            best_sharpness = sharpness;
        }
    }
    (best_level, best_sharpness)
}

/// Elect the frame `loop_filter_level` by a **bracketing descent**:
/// the visible-extent error is close to unimodal in the level, so
/// instead of probing all 63 the search starts with levels 16 / 32 /
/// 48 and halves the step around the best one (16, 8, 4, 2, 1 — or
/// only down to `last_step`) — at most eleven §8.8 passes. Level 0 (no filter, §8.1 step 2) is the
/// baseline every candidate must strictly beat. Sharpness is the
/// header's. With a `start` level (the one elected for the previous
/// frame) the search begins there with a step of four — seven passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn elect_filter_level_bracket(
    recon: &ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
    threads: usize,
    last_step: i32,
    start: Option<u8>,
) -> u8 {
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let arrays = FilterMiArrays::from_state(state);
    // One probe: filter a copy of the reconstruction at `level`.
    let probe_sse = |level: i32| -> u64 {
        let mut cand_hdr = *hdr;
        cand_hdr.loop_filter.level = level as u8;
        let lvl_lookup = loop_filter_frame_init(
            &cand_hdr.loop_filter,
            &cand_hdr.segmentation,
            ref_deltas,
            mode_deltas,
        );
        probe_filter_sse(
            &recon.planes,
            &arrays,
            state,
            &cand_hdr,
            &lvl_lookup,
            targets,
            vis_w,
            vis_h,
            threads,
        )
    };
    let max = MAX_LOOP_FILTER;
    let probe_pair = |a: i32, b: i32| -> [Option<u64>; 2] {
        let ok = |l: i32| (1..=max).contains(&l);
        [ok(a).then(|| probe_sse(a)), ok(b).then(|| probe_sse(b))]
    };

    let base_sse = visible_sse(&recon.planes, targets, vis_w, vis_h, ssx, ssy);
    // A frame that follows another at the same quantizer wants nearly
    // the same level: from the previous frame's the search needs only
    // the last three steps.
    let (mut centre, mut step) = match start {
        Some(level) if level > 0 => (i32::from(level).clamp(1, max), 4i32.max(last_step)),
        _ => (32i32, 16i32),
    };
    let mut centre_sse = probe_sse(centre);
    while step >= last_step {
        let cands = [centre - step, centre + step];
        let sses = probe_pair(cands[0], cands[1]);
        for (cand, sse) in cands.into_iter().zip(sses) {
            // Ties keep the lower level (less filtering).
            if let Some(sse) = sse
                && (sse < centre_sse || (sse == centre_sse && cand < centre))
            {
                centre_sse = sse;
                centre = cand;
            }
        }
        step /= 2;
    }
    if centre_sse < base_sse {
        centre as u8
    } else {
        0
    }
}

/// Per-delta candidate values the §6.2.8 delta election probes on each
/// axis — a coarse-to-fine ladder over the s(6)-codeable `-63..=63`
/// range keeping the search bounded (6 axes x ≤11 probes of a full
/// §8.8 replay).
const LF_DELTA_CANDIDATES: [i8; 11] = [-16, -8, -4, -2, -1, 0, 1, 2, 4, 8, 16];

/// Elect the §6.2.8 / §8.8.1 **loop-filter delta** arrays — per
/// reference frame (`loop_filter_ref_deltas[ 4 ]`: INTRA / LAST /
/// GOLDEN / ALTREF) and per mode class (`loop_filter_mode_deltas[ 2 ]`:
/// `ZEROMV` vs other inter modes) — that minimise the filtered
/// reconstruction's SSE against the source at the already-elected
/// `(level, sharpness)` in `hdr`.
///
/// §8.8.1 derives each block's filter strength as `lvlSeg +
/// (ref_deltas[ ref ] << nShift) + (mode_deltas[ mode ] << nShift)`
/// (intra blocks take only the INTRA ref delta), so on a frame whose
/// block classes want *different* strengths — static `ZEROMV` regions
/// that any smoothing degrades next to moving `NEWMV` regions the
/// filter helps — the deltas reach per-class strengths the single
/// frame level cannot express. Unlike the level/sharpness fields the
/// deltas are **not** rate-free: a moved slot codes a §6.2.8 update
/// (1 + 7 bits), so the caller only codes slots that changed and the
/// election accepts only strict SSE wins.
///
/// One pass of per-axis coordinate descent from `baseline` (the §7.2.8
/// resolved persistent values for this frame), each axis sweeping
/// [`LF_DELTA_CANDIDATES`]; ties keep the baseline.
/// The visible-extent SSE (all three planes) of `recon` after the §8.8
/// filter under `hdr` (level / sharpness / segmentation feature table)
/// at the given resolved §8.8.1 delta arrays — the score every
/// header-side filter election compares. `recon` is not modified.
#[allow(clippy::too_many_arguments)]
pub(crate) fn filtered_sse(
    recon: &ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
) -> u64 {
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    if hdr.loop_filter.level == 0 {
        return visible_sse(&recon.planes, targets, vis_w, vis_h, ssx, ssy);
    }
    let arrays = FilterMiArrays::from_state(state);
    let lvl_lookup =
        loop_filter_frame_init(&hdr.loop_filter, &hdr.segmentation, ref_deltas, mode_deltas);
    probe_filter_sse(
        &recon.planes,
        &arrays,
        state,
        hdr,
        &lvl_lookup,
        targets,
        vis_w,
        vis_h,
        1,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn elect_lf_deltas(
    recon: &ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    baseline_ref: [i8; 4],
    baseline_mode: [i8; 2],
) -> ([i8; 4], [i8; 2]) {
    elect_lf_deltas_threaded(
        recon,
        state,
        hdr,
        targets,
        vis_w,
        vis_h,
        baseline_ref,
        baseline_mode,
        1,
    )
}

/// [`elect_lf_deltas`] with every probe's filter pass on up to
/// `threads` workers (the election does not depend on the count).
#[allow(clippy::too_many_arguments)]
pub(crate) fn elect_lf_deltas_threaded(
    recon: &ReconState,
    state: &Vp9FrameState,
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    baseline_ref: [i8; 4],
    baseline_mode: [i8; 2],
    threads: usize,
) -> ([i8; 4], [i8; 2]) {
    debug_assert!(hdr.loop_filter.level > 0, "deltas are dead at level 0");
    let arrays = FilterMiArrays::from_state(state);

    let probe_sse = |ref_deltas: [i8; 4], mode_deltas: [i8; 2]| -> u64 {
        let lvl_lookup =
            loop_filter_frame_init(&hdr.loop_filter, &hdr.segmentation, ref_deltas, mode_deltas);
        probe_filter_sse(
            &recon.planes,
            &arrays,
            state,
            hdr,
            &lvl_lookup,
            targets,
            vis_w,
            vis_h,
            threads,
        )
    };

    let mut best_ref = baseline_ref;
    let mut best_mode = baseline_mode;
    let mut best_sse = probe_sse(best_ref, best_mode);

    for axis in 0..6usize {
        for &cand in &LF_DELTA_CANDIDATES {
            let mut ref_d = best_ref;
            let mut mode_d = best_mode;
            let slot = if axis < 4 {
                &mut ref_d[axis]
            } else {
                &mut mode_d[axis - 4]
            };
            if *slot == cand {
                continue;
            }
            *slot = cand;
            let sse = probe_sse(ref_d, mode_d);
            if sse < best_sse {
                best_sse = sse;
                best_ref = ref_d;
                best_mode = mode_d;
            }
        }
    }
    (best_ref, best_mode)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode_frame::decode_vp9_sequence;
    use crate::header::QuantizationParams;
    use crate::pixel_encoder::{
        PFRAME_SEARCH_RANGE, encode_keyframe_lossy_tree_with_state,
        encode_pframe_lossy_tree_motion_with_state, lossless_pframe_header,
        lossy_keyframe_header_420, padded_plane_from_bytes, plan_keyframe_tree,
    };

    /// Deterministic textured 4:2:0 planar frame — enough spatial
    /// structure that a mid-range quantizer leaves visible block-edge
    /// steps for the filter to work on.
    fn textured_planar(w: usize, h: usize, seed: i64) -> Vec<u8> {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut px = Vec::with_capacity(w * h + 2 * cw * ch);
        let f = |x: i64, y: i64| -> u8 {
            ((((x + seed) * 7 + y * 13) % 61) * 4 + ((x + seed) * y) % 19) as u8
        };
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                px.push(f(x, y));
            }
        }
        for y in 0..ch as i64 {
            for x in 0..cw as i64 {
                px.push(f(x + 40, y + seed));
            }
        }
        for y in 0..ch as i64 {
            for x in 0..cw as i64 {
                px.push(f(x + seed, y + 70));
            }
        }
        px
    }

    fn padded_targets(px: &[u8], w: usize, h: usize) -> [Plane; 3] {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let y_w = w.div_ceil(8) * 8;
        let y_h = h.div_ceil(8) * 8;
        [
            padded_plane_from_bytes(&px[..w * h], w, h, y_w, y_h),
            padded_plane_from_bytes(&px[w * h..w * h + cw * ch], cw, ch, y_w / 2, y_h / 2),
            padded_plane_from_bytes(&px[w * h + cw * ch..], cw, ch, y_w / 2, y_h / 2),
        ]
    }

    /// Encode a lossy keyframe at `q` with the given coded filter
    /// `level` / `sharpness`, returning (bytes, recon, state).
    fn encode_kf_sharp(
        px: &[u8],
        w: u32,
        h: u32,
        q: u8,
        level: u8,
        sharpness: u8,
    ) -> (Vec<u8>, ReconState, Vp9FrameState) {
        let targets = padded_targets(px, w as usize, h as usize);
        let mut hdr = lossy_keyframe_header_420(w, h, q);
        hdr.loop_filter.level = level;
        hdr.loop_filter.sharpness = sharpness;
        let plan = plan_keyframe_tree(&targets, (h + 7) >> 3, (w + 7) >> 3, true, true, 8, q);
        encode_keyframe_lossy_tree_with_state(&hdr, &targets, &plan).expect("kf encode")
    }

    /// [`encode_kf_sharp`] at sharpness 0.
    fn encode_kf(
        px: &[u8],
        w: u32,
        h: u32,
        q: u8,
        level: u8,
    ) -> (Vec<u8>, ReconState, Vp9FrameState) {
        encode_kf_sharp(px, w, h, q, level, 0)
    }

    /// The row wavefront equals the whole-frame §8.8 raster at every
    /// worker count — sample for sample, and as the squared error a
    /// probe reports — on frames whose last superblock row is a full
    /// one, a short one and a single 8-row one.
    #[test]
    fn row_wavefront_equals_the_frame_raster() {
        for (w, h, q, level, sharpness) in [
            (200u32, 136u32, 120u8, 23u8, 0u8),
            (72, 200, 180, 41, 3),
            (136, 64, 90, 9, 0),
            (64, 72, 150, 63, 7),
        ] {
            let px = gentle_planar(w as usize, h as usize);
            let targets = padded_targets(&px, w as usize, h as usize);
            let (_, recon, state) = encode_kf_sharp(&px, w, h, q, level, sharpness);
            let mut hdr = lossy_keyframe_header_420(w, h, q);
            hdr.loop_filter.level = level;
            hdr.loop_filter.sharpness = sharpness;
            let (ref_deltas, mode_deltas) = resolve_lf_deltas(&hdr.loop_filter);
            let lvl_lookup = loop_filter_frame_init(
                &hdr.loop_filter,
                &hdr.segmentation,
                ref_deltas,
                mode_deltas,
            );
            let arrays = FilterMiArrays::from_state(&state);
            let mut want = recon.planes.clone();
            run_filter_reference(&mut want, &arrays, &state, &hdr, &lvl_lookup);
            let want_sse = visible_sse(&want, &targets, w as usize, h as usize, true, true);
            assert!(
                want[0].samples() != recon.planes[0].samples(),
                "{w}x{h}: the filter changes the frame"
            );
            for threads in [1usize, 2, 3, 8] {
                let mut got = recon.planes.clone();
                run_filter_threaded(&mut got, &arrays, &state, &hdr, &lvl_lookup, threads);
                for p in 0..3 {
                    assert!(
                        got[p].samples() == want[p].samples(),
                        "{w}x{h} plane {p}, {threads} threads"
                    );
                }
                let sse = probe_filter_sse(
                    &recon.planes,
                    &arrays,
                    &state,
                    &hdr,
                    &lvl_lookup,
                    &targets,
                    w as usize,
                    h as usize,
                    threads,
                );
                assert_eq!(sse, want_sse, "{w}x{h}, {threads} threads");
            }
        }
    }

    /// §8.1 step 2: a zero coded level skips the whole §8.8 process —
    /// [`filter_reconstruction`] must leave every sample untouched.
    #[test]
    fn level_zero_is_a_no_op() {
        let (w, h) = (48u32, 32u32);
        let px = textured_planar(w as usize, h as usize, 3);
        let (_, mut recon, state) = encode_kf(&px, w, h, 80, 0);
        let before: Vec<Vec<u16>> = recon.planes.iter().map(|p| p.samples().to_vec()).collect();
        let hdr = lossy_keyframe_header_420(w, h, 80);
        filter_reconstruction(&mut recon, &state, &hdr);
        for (p, b) in recon.planes.iter().zip(&before) {
            assert_eq!(p.samples(), b.as_slice());
        }
    }

    /// Gentle low-amplitude 4:2:0 content: a slow diagonal ramp whose
    /// coarse-q reconstruction carries small block-edge steps — inside
    /// the §8.8.5.1 filterMask thresholds, so the filter engages even
    /// at low levels.
    fn gentle_planar(w: usize, h: usize) -> Vec<u8> {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut px = Vec::with_capacity(w * h + 2 * cw * ch);
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                px.push((110 + (x * 3 + y * 2) / 4 % 40) as u8);
            }
        }
        for y in 0..ch as i64 {
            for x in 0..cw as i64 {
                px.push((90 + (x + y * 3) / 3 % 30) as u8);
            }
        }
        for y in 0..ch as i64 {
            for x in 0..cw as i64 {
                px.push((140 + (x * 2 + y) / 5 % 24) as u8);
            }
        }
        px
    }

    /// Keyframe mirror: a lossy keyframe coded with a non-zero
    /// `loop_filter_level`, filtered through the encode-side §8.8
    /// chain, equals the decoder's output sample-exactly on every
    /// plane — including the §8.8.1 INTRA ref-delta (`+1 << nShift`)
    /// path every intra block takes.
    #[test]
    fn keyframe_filtered_recon_equals_decoder_output() {
        let (w, h) = (48u32, 40u32);
        let px = gentle_planar(w as usize, h as usize);
        let mut any_level_moved_samples = false;
        for level in [8u8, 32, 63] {
            let (bytes, mut recon, state) = encode_kf(&px, w, h, 140, level);
            let (_, recon_raw, _) = encode_kf(&px, w, h, 140, level);
            let mut hdr = lossy_keyframe_header_420(w, h, 140);
            hdr.loop_filter.level = level;
            filter_reconstruction(&mut recon, &state, &hdr);
            any_level_moved_samples |= recon.planes[0].samples() != recon_raw.planes[0].samples();

            let decoded = crate::decode_intra_frame(&bytes).expect("decode");
            let (vis_w, vis_h) = (w as usize, h as usize);
            for row in 0..vis_h {
                for col in 0..vis_w {
                    assert_eq!(
                        i32::from(decoded.y[row * vis_w + col]),
                        recon.planes[0].get(col, row),
                        "level {level}: luma mirror ({col},{row})"
                    );
                }
            }
            let (cw, ch) = (vis_w.div_ceil(2), vis_h.div_ceil(2));
            for (plane, samples) in [(1usize, &decoded.u), (2usize, &decoded.v)] {
                for row in 0..ch {
                    for col in 0..cw {
                        assert_eq!(
                            i32::from(samples[row * cw + col]),
                            recon.planes[plane].get(col, row),
                            "level {level}: chroma {plane} mirror ({col},{row})"
                        );
                    }
                }
            }
        }
        // The filter must actually have moved samples somewhere in the
        // tested level set (otherwise the mirror is vacuous).
        assert!(
            any_level_moved_samples,
            "expected at least one tested level to change the luma plane"
        );
    }

    /// P-frame mirror: a lossy P GOP whose inter frame codes a non-zero
    /// level — the filtered recon equals the sequence decoder's output,
    /// pinning the §8.8.4 inter path (LAST ref-delta 0, GOLDEN/ALTREF
    /// -1, mode deltas) through the encode-side chain.
    #[test]
    fn pframe_filtered_recon_equals_sequence_decoder_output() {
        let (w, h) = (48u32, 32u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let f0 = textured_planar(w as usize, h as usize, 0);
        let f1 = textured_planar(w as usize, h as usize, 2);

        // Lossless keyframe: the reference is the exact texture.
        let kf = crate::encode_vp9(&f0, w, h).expect("lossless kf");

        let targets = padded_targets(&f1, w as usize, h as usize);
        let ref_y: Vec<i32> = f0[..(w * h) as usize]
            .iter()
            .map(|&b| i32::from(b))
            .collect();
        let ref_u: Vec<i32> = f0[(w * h) as usize..(w * h) as usize + cw * ch]
            .iter()
            .map(|&b| i32::from(b))
            .collect();
        let ref_v: Vec<i32> = f0[(w * h) as usize + cw * ch..]
            .iter()
            .map(|&b| i32::from(b))
            .collect();
        let reference: [(&[i32], usize); 3] = [
            (ref_y.as_slice(), w as usize),
            (ref_u.as_slice(), cw),
            (ref_v.as_slice(), cw),
        ];

        for level in [10u8, 40] {
            let mut hdr = lossless_pframe_header(w, h);
            hdr.loop_filter.level = level;
            hdr.quantization = QuantizationParams {
                base_q_idx: 90,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
                lossless: false,
            };
            let (p1, mut recon, state) = encode_pframe_lossy_tree_motion_with_state(
                &hdr,
                &targets,
                &reference,
                None,
                w,
                h,
                PFRAME_SEARCH_RANGE,
                true,
                true,
                None,
            )
            .expect("p1 encode");
            filter_reconstruction(&mut recon, &state, &hdr);

            let decoded = decode_vp9_sequence(&[kf.as_slice(), p1.as_slice()]).expect("decode");
            assert_eq!(decoded.len(), 2);
            let out = &decoded[1];
            for row in 0..h as usize {
                for col in 0..w as usize {
                    assert_eq!(
                        i32::from(out.y[row * w as usize + col]),
                        recon.planes[0].get(col, row),
                        "level {level}: luma mirror ({col},{row})"
                    );
                }
            }
            for (plane, samples) in [(1usize, &out.u), (2usize, &out.v)] {
                for row in 0..ch {
                    for col in 0..cw {
                        assert_eq!(
                            i32::from(samples[row * cw + col]),
                            recon.planes[plane].get(col, row),
                            "level {level}: chroma {plane} mirror ({col},{row})"
                        );
                    }
                }
            }
        }
    }

    /// A lossless-clean reconstruction elects level 0: filtering exact
    /// content can only move it away from the source, and ties resolve
    /// downward.
    #[test]
    fn election_on_exact_recon_is_zero() {
        let (w, h) = (48u32, 32u32);
        let px = textured_planar(w as usize, h as usize, 1);
        // q=1 quantizes very finely; the recon is near-exact and every
        // non-zero level's smoothing strictly loses.
        let (_, recon, state) = encode_kf(&px, w, h, 1, 0);
        let hdr = lossy_keyframe_header_420(w, h, 1);
        let targets = padded_targets(&px, w as usize, h as usize);
        let level = elect_filter_level(&recon, &state, &hdr, &targets, w as usize, h as usize);
        assert_eq!(level, 0);
    }

    /// At a coarse quantizer on textured content the election picks a
    /// non-zero level and the filtered reconstruction lands strictly
    /// closer to the source than the raw one.
    #[test]
    fn election_improves_coarse_quantized_content() {
        let (w, h) = (64u32, 48u32);
        let px = textured_planar(w as usize, h as usize, 7);
        let q = 160u8;
        let (_, recon, state) = encode_kf(&px, w, h, q, 0);
        let hdr = lossy_keyframe_header_420(w, h, q);
        let targets = padded_targets(&px, w as usize, h as usize);
        let level = elect_filter_level(&recon, &state, &hdr, &targets, w as usize, h as usize);
        assert!(
            level > 0,
            "coarse-q textured content should elect filtering"
        );

        let sse_raw = visible_sse(&recon.planes, &targets, w as usize, h as usize, true, true);
        let mut hdr2 = hdr;
        hdr2.loop_filter.level = level;
        let mut filtered = recon;
        filter_reconstruction(&mut filtered, &state, &hdr2);
        let sse_filtered = visible_sse(
            &filtered.planes,
            &targets,
            w as usize,
            h as usize,
            true,
            true,
        );
        assert!(
            sse_filtered < sse_raw,
            "elected level {level} must strictly reduce SSE ({sse_filtered} vs {sse_raw})"
        );
    }

    /// The election is a pure function of its inputs (the corpus
    /// staging and the byte-determinism pins rely on it).
    #[test]
    fn election_is_deterministic() {
        let (w, h) = (48u32, 32u32);
        let px = textured_planar(w as usize, h as usize, 9);
        let (_, recon, state) = encode_kf(&px, w, h, 120, 0);
        let hdr = lossy_keyframe_header_420(w, h, 120);
        let targets = padded_targets(&px, w as usize, h as usize);
        let a = elect_filter_params(&recon, &state, &hdr, &targets, w as usize, h as usize);
        let b = elect_filter_params(&recon, &state, &hdr, &targets, w as usize, h as usize);
        assert_eq!(a, b);
    }

    /// Keyframe mirror at non-zero `loop_filter_sharpness`: the §8.8.4
    /// `shift` / `Clip3( 1, 9 - sharpness, … )` limit derivation runs
    /// through the encode-side chain exactly as through the decoder —
    /// and a sharpness change demonstrably alters the filtered output
    /// (the mirror is not vacuous in the sharpness axis).
    #[test]
    fn keyframe_filtered_recon_mirrors_decoder_at_nonzero_sharpness() {
        let (w, h) = (48u32, 40u32);
        let px = gentle_planar(w as usize, h as usize);
        let mut outputs: Vec<Vec<u16>> = Vec::new();
        for sharpness in [0u8, 3, 7] {
            let (bytes, mut recon, state) = encode_kf_sharp(&px, w, h, 140, 32, sharpness);
            let mut hdr = lossy_keyframe_header_420(w, h, 140);
            hdr.loop_filter.level = 32;
            hdr.loop_filter.sharpness = sharpness;
            filter_reconstruction(&mut recon, &state, &hdr);

            let decoded = crate::decode_intra_frame(&bytes).expect("decode");
            let (vis_w, vis_h) = (w as usize, h as usize);
            for row in 0..vis_h {
                for col in 0..vis_w {
                    assert_eq!(
                        i32::from(decoded.y[row * vis_w + col]),
                        recon.planes[0].get(col, row),
                        "sharpness {sharpness}: luma mirror ({col},{row})"
                    );
                }
            }
            outputs.push(recon.planes[0].samples().to_vec());
        }
        assert_ne!(
            outputs[0], outputs[2],
            "sharpness 0 vs 7 must alter the filtered plane on this content"
        );
    }

    /// The two-stage `(level, sharpness)` election never lands worse
    /// than the level-only election at the header's sharpness — stage
    /// 2 only moves on a strict SSE win.
    #[test]
    fn sharpness_election_never_regresses_the_level_election() {
        let (w, h) = (64u32, 48u32);
        let px = textured_planar(w as usize, h as usize, 11);
        let q = 160u8;
        let (_, recon, state) = encode_kf(&px, w, h, q, 0);
        let hdr = lossy_keyframe_header_420(w, h, q);
        let targets = padded_targets(&px, w as usize, h as usize);
        let (level, sharpness) =
            elect_filter_params(&recon, &state, &hdr, &targets, w as usize, h as usize);
        assert!(
            level > 0,
            "coarse-q textured content should elect filtering"
        );

        let sse_at = |lv: u8, sh: u8| -> u64 {
            let mut hdr2 = hdr;
            hdr2.loop_filter.level = lv;
            hdr2.loop_filter.sharpness = sh;
            let mut probe = ReconState {
                planes: recon.planes.clone(),
                mi_cols: recon.mi_cols,
                mi_rows: recon.mi_rows,
                subsampling_x: recon.subsampling_x,
                subsampling_y: recon.subsampling_y,
                bit_depth: recon.bit_depth,
            };
            filter_reconstruction(&mut probe, &state, &hdr2);
            visible_sse(&probe.planes, &targets, w as usize, h as usize, true, true)
        };
        assert!(
            sse_at(level, sharpness) <= sse_at(level, hdr.loop_filter.sharpness),
            "stage-2 sharpness must not regress the stage-1 winner"
        );
    }
}
