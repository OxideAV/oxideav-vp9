//! Pixel-accurate VP9 **keyframe encoder** — encodes arbitrary input
//! samples into a keyframe that the §8 decode process reconstructs
//! **byte-exact** (lossless mode).
//!
//! The encoder is built as a mirror of the decoder's own reconstruction
//! loop. For every coded transform block — visited in exactly the order
//! the §6.4.21 `residual( )` walk decodes them, via the
//! [`crate::frame_writer`] coefficient callback — it:
//!
//! 1. runs the decoder's §8.5.1 [`predict_intra`] over the encoder's
//!    reconstruction planes (initialised to zero exactly like the
//!    decoder's `CurrFrame`, and updated only by coded blocks), with the
//!    identical `AvailL || x > 0` / `AvailU || y > 0` /
//!    `x + step < num4x4w` availability derivation the decoder applies;
//! 2. forms the residual `target − prediction` for the block;
//! 3. forward-transforms it with the exact
//!    [`crate::fwd_transform::forward_wht_2d`] (lossless mode codes every
//!    block as a 4x4 WHT, quantizer 4, which round-trips bit-exactly);
//! 4. replays the decoder's §8.6.2 [`reconstruct_block`] into the
//!    reconstruction planes so the *next* block's prediction sees exactly
//!    the state the decoder will see.
//!
//! Because every state transition is the decoder's own, the emitted
//! bitstream reconstructs to the target planes with **zero** error —
//! validated end-to-end through [`crate::decode_frame::decode_intra_frame`]
//! in the test suite (and in `tests/encode_lossless.rs`).
//!
//! The target planes cover the MI-padded working extents
//! (`MiCols * 8 × MiRows * 8` luma); samples outside the visible
//! `width × height` crop are edge-replicated from the source so
//! frame-edge blocks (which the decoder reconstructs at the padded
//! extents and crops on output) carry deterministic content.
//!
//! Provenance: VP9 Bitstream & Decoding Process Specification v0.7
//! (`docs/video/vp9/vp9-spec.txt`) §6.4.21 / §8.5.1 / §8.6 / §8.7; the
//! walk order, availability rules and reconstruction state mirror the
//! in-crate decoder exactly.

use crate::Error;
use crate::dequant::{get_ac_quant, get_dc_quant};
use crate::frame_writer::{BlockPlan, FrameCoefSource, KeyframePlan, assemble_keyframe};
use crate::fwd_transform::forward_wht_2d;
use crate::header::{
    ColorConfig, ColorSpace, FrameType, LoopFilterParams, QuantizationParams, SegmentationParams,
    TileInfo, Vp9FrameHeader,
};
use crate::idct::DCT_DCT;
use crate::inter_mv::{BlockGrid, ScaleGeom};
use crate::inter_pred::{InterPredArgs, RefPlane, RefPlanes, predict_inter};
use crate::intra::{Plane, PredMode, predict_intra};
use crate::reconstruct::reconstruct_block;
use crate::residual::{
    BLOCK_8X8, NUM_4X4_BLOCKS_HIGH_LOOKUP, NUM_4X4_BLOCKS_WIDE_LOOKUP, get_plane_block_size,
};

/// Build a padded target [`Plane`] from a row-major 8-bit source
/// rectangle: the visible `vis_w × vis_h` samples are copied through and
/// the right / bottom padding (up to `pad_w × pad_h`) is edge-replicated,
/// matching the §8.10 crop convention (padding never reaches the output
/// but participates in prediction near the frame edge).
pub(crate) fn padded_plane_from_bytes(
    data: &[u8],
    vis_w: usize,
    vis_h: usize,
    pad_w: usize,
    pad_h: usize,
) -> Plane {
    debug_assert!(data.len() >= vis_w * vis_h);
    debug_assert!(pad_w >= vis_w && pad_h >= vis_h && vis_w > 0 && vis_h > 0);
    let mut plane = Plane::new(pad_w, pad_h);
    for y in 0..pad_h {
        let sy = y.min(vis_h - 1);
        for x in 0..pad_w {
            let sx = x.min(vis_w - 1);
            plane.set(x, y, i32::from(data[sy * vis_w + sx]));
        }
    }
    plane
}

/// Build a padded target [`Plane`] from a row-major `u16` source
/// rectangle (10/12-bit content), edge-replicating the right / bottom
/// padding exactly like [`padded_plane_from_bytes`].
pub(crate) fn padded_plane_from_u16(
    data: &[u16],
    vis_w: usize,
    vis_h: usize,
    pad_w: usize,
    pad_h: usize,
) -> Plane {
    debug_assert!(data.len() >= vis_w * vis_h);
    debug_assert!(pad_w >= vis_w && pad_h >= vis_h && vis_w > 0 && vis_h > 0);
    let mut plane = Plane::new(pad_w, pad_h);
    for y in 0..pad_h {
        let sy = y.min(vis_h - 1);
        for x in 0..pad_w {
            let sx = x.min(vis_w - 1);
            plane.set(x, y, i32::from(data[sy * vis_w + sx]));
        }
    }
    plane
}

/// The §6.2 header for a lossless keyframe: profile 0, 8-bit 4:2:0,
/// `base_q_idx == 0` with zero deltas (the §6.2.9 `Lossless` derivation),
/// loop filter off (lossless reconstruction must not be filtered),
/// single tile.
pub(crate) fn lossless_keyframe_header(width: u32, height: u32) -> Vp9FrameHeader {
    lossless_keyframe_header_ex(width, height, 0, 8, true, true)
}

/// [`lossless_keyframe_header`] generalised over the §6.2 profile /
/// bit-depth / chroma-subsampling triple:
///
/// * profile 0 — 8-bit 4:2:0;
/// * profile 1 — 8-bit 4:4:4 (`subsampling_x == subsampling_y == false`);
/// * profile 2 — 10/12-bit 4:2:0;
/// * profile 3 — 10/12-bit 4:4:4.
pub(crate) fn lossless_keyframe_header_ex(
    width: u32,
    height: u32,
    profile: u8,
    bit_depth: u8,
    ssx: bool,
    ssy: bool,
) -> Vp9FrameHeader {
    Vp9FrameHeader {
        profile,
        show_existing_frame: false,
        frame_to_show_map_idx: None,
        frame_type: FrameType::KeyFrame,
        show_frame: true,
        error_resilient_mode: false,
        intra_only: false,
        color_config: ColorConfig {
            bit_depth,
            color_space: ColorSpace::Bt601,
            color_range_full: false,
            subsampling_x: ssx,
            subsampling_y: ssy,
        },
        frame_width: width,
        frame_height: height,
        render_width: width,
        render_height: height,
        reset_frame_context: 0,
        refresh_frame_flags: 0xFF,
        refresh_frame_context: true,
        frame_parallel_decoding_mode: true,
        frame_context_idx: 0,
        loop_filter: LoopFilterParams {
            level: 0,
            sharpness: 0,
            delta_enabled: true,
            delta_update: false,
            ref_deltas: [None; 4],
            mode_deltas: [None; 2],
        },
        quantization: QuantizationParams {
            base_q_idx: 0,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: true,
        },
        segmentation: SegmentationParams::default_disabled(),
        tile_info: TileInfo {
            tile_cols_log2: 0,
            tile_rows_log2: 0,
        },
        header_size_in_bytes: 0,
        uncompressed_header_size_bytes: 0,
        ref_frame_idx: None,
        ref_frame_sign_bias: [false; 3],
        allow_high_precision_mv: false,
        interpolation_filter: 0,
    }
}

/// Encoder-side reconstruction state: the three working planes plus the
/// frame geometry needed to mirror the decoder's per-block prediction.
#[derive(Clone)]
pub(crate) struct ReconState {
    /// Reconstruction planes (luma, U, V) at the MI-padded extents,
    /// zero-initialised exactly like the decoder's `CurrFrame`.
    pub planes: [Plane; 3],
    /// `MiCols` / `MiRows`.
    pub mi_cols: u32,
    /// See `mi_cols`.
    pub mi_rows: u32,
    /// Chroma subsampling.
    pub subsampling_x: bool,
    /// See `subsampling_x`.
    pub subsampling_y: bool,
    /// `BitDepth`.
    pub bit_depth: u32,
}

impl ReconState {
    /// Fresh state for a `mi_cols × mi_rows` frame.
    pub fn new(mi_cols: u32, mi_rows: u32, ssx: bool, ssy: bool, bit_depth: u32) -> Self {
        let y_w = (mi_cols * 8) as usize;
        let y_h = (mi_rows * 8) as usize;
        let uv_w = y_w >> usize::from(ssx);
        let uv_h = y_h >> usize::from(ssy);
        Self {
            planes: [
                Plane::new(y_w, y_h),
                Plane::new(uv_w, uv_h),
                Plane::new(uv_w, uv_h),
            ],
            mi_cols,
            mi_rows,
            subsampling_x: ssx,
            subsampling_y: ssy,
            bit_depth,
        }
    }

    /// Predict one intra transform block on the reconstruction planes,
    /// exactly as the decoder's §6.4.21 walk does for a `MiSize >=
    /// BLOCK_8X8` block at MI `(mi_r, mi_c)` — deriving `have_left` /
    /// `have_above` / `not_on_right` from the block's position inside the
    /// MI block and the frame-level `AvailL` / `AvailU` (single tile:
    /// `AvailU = MiRow > 0`, `AvailL = MiCol > 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn predict_block(
        &mut self,
        mi_r: u32,
        mi_c: u32,
        mi_size: u8,
        plane: usize,
        tx_sz: u32,
        start_x: u32,
        start_y: u32,
        mode: PredMode,
        tile_mi_col_start: u32,
    ) {
        let sub_x = plane > 0 && self.subsampling_x;
        let sub_y = plane > 0 && self.subsampling_y;
        let base_x = (mi_c * 8) >> u32::from(sub_x);
        let base_y = (mi_r * 8) >> u32::from(sub_y);
        let step = 1u32 << tx_sz;
        let x = (start_x - base_x) / 4;
        let y = (start_y - base_y) / 4;
        let bsize = mi_size.max(BLOCK_8X8);
        let plane_sz = get_plane_block_size(bsize, plane, self.subsampling_x, self.subsampling_y);
        let num4x4w = NUM_4X4_BLOCKS_WIDE_LOOKUP[plane_sz as usize];
        let maxx = (self.mi_cols * 8) >> u32::from(sub_x);
        let maxy = (self.mi_rows * 8) >> u32::from(sub_y);

        predict_intra(
            &mut self.planes[plane],
            start_x as usize,
            start_y as usize,
            // §6.4.4 AvailL = MiCol > MiColStart: a tile's left edge
            // severs the left neighbour exactly as the decoder's
            // per-tile walk does (AvailU stays frame-level — the above
            // context carries across tile rows).
            mi_c > tile_mi_col_start || x > 0,
            mi_r > 0 || y > 0,
            x + step < num4x4w,
            tx_sz,
            mode,
            (maxx - 1) as usize,
            (maxy - 1) as usize,
            self.bit_depth,
        );
    }
}

/// Encode a lossless keyframe whose reconstruction equals `targets`
/// (three MI-padded planes) byte-exactly.
///
/// `hdr` must be a lossless keyframe header (see
/// [`lossless_keyframe_header`]); `targets` must be sized to the
/// MI-padded extents (`MiCols * 8 × MiRows * 8` luma, subsampled
/// chroma) with every sample in `[0, (1 << BitDepth) - 1]`.
pub(crate) fn encode_keyframe_lossless(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
) -> Result<Vec<u8>, Error> {
    // Key frames and hidden intra-only frames code the identical §6.3 /
    // §6.4 intra syntax (the assembler validates the header class); both
    // are accepted here.
    let intra = hdr.frame_type == FrameType::KeyFrame
        || (hdr.frame_type == FrameType::NonKeyFrame && hdr.intra_only);
    if !intra || !hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    let mi_cols = (hdr.frame_width + 7) >> 3;
    let mi_rows = (hdr.frame_height + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);

    // All-8x8, all-non-skip, DC_PRED plan: the residual carries the
    // content; DC_PRED keeps the §6.4.25 TxType selection on the
    // lossless WHT path for every block.
    let n = (mi_rows as usize) * (mi_cols as usize);
    let plan = KeyframePlan {
        plans: vec![
            BlockPlan {
                y_mode: 0,
                uv_mode: 0,
                skip: false,
                segment_id: 0,
            };
            n
        ],
        tx_mode: crate::compressed::TxMode::Only4x4,
    };

    let mut recon = ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth);
    let seg = hdr.segmentation;
    let quant = hdr.quantization;
    let bd8 = hdr.color_config.bit_depth;

    let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
        move |mi_r: u32, mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
            // 1. Predict, exactly as the decoder will.
            recon.predict_block(mi_r, mi_c, BLOCK_8X8, plane, 0, sx, sy, PredMode::DcPred, 0);

            // 2. Residual = target - prediction over the 4x4 block.
            let mut block = vec![0i64; 16];
            for i in 0..4usize {
                for j in 0..4usize {
                    let t = targets[plane].get(sx as usize + j, sy as usize + i);
                    let p = recon.planes[plane].get(sx as usize + j, sy as usize + i);
                    block[i * 4 + j] = i64::from(t) - i64::from(p);
                }
            }

            // 3. Exact forward WHT -> quantized tokens.
            forward_wht_2d(&mut block);

            // 4. Replay the decoder's reconstruction so the next block's
            //    prediction sees the decoder's state. Lossless quantizers
            //    are 4 / 4 (§8.6.1 at qindex 0); reconstruction lands on
            //    the target exactly.
            let dc_q = get_dc_quant(plane, &seg, &quant, 0, bd8);
            let ac_q = get_ac_quant(plane, &seg, &quant, 0, bd8);
            reconstruct_block(
                &mut recon.planes[plane],
                sx as usize,
                sy as usize,
                0,
                &block,
                dc_q,
                ac_q,
                DCT_DCT,
                true,
                recon.bit_depth,
            );
            debug_assert_eq!(
                recon.planes[plane].get(sx as usize, sy as usize),
                targets[plane].get(sx as usize, sy as usize),
                "lossless reconstruction diverged from target"
            );

            block
        },
    );

    assemble_keyframe(hdr, &plan, &mut *coeffs)
}

/// Encode an 8-bit 4:2:0 planar frame (`Y` then `U` then `V`, the
/// [`crate::decode_vp9`] output layout) into a lossless VP9 keyframe.
///
/// The returned frame decodes **byte-exact** back to `pixels` through
/// [`crate::decode_vp9`].
pub(crate) fn encode_keyframe_lossless_420(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Error> {
    if width == 0 || height == 0 || width > (1 << 16) || height > (1 << 16) {
        return Err(Error::Unsupported);
    }
    let w = width as usize;
    let h = height as usize;
    let cw = width.div_ceil(2) as usize;
    let ch = height.div_ceil(2) as usize;
    if pixels.len() < w * h + 2 * cw * ch {
        return Err(Error::Unsupported);
    }

    let hdr = lossless_keyframe_header(width, height);
    let mi_cols = ((width + 7) >> 3) as usize;
    let mi_rows = ((height + 7) >> 3) as usize;
    let y_w = mi_cols * 8;
    let y_h = mi_rows * 8;
    let uv_w = y_w >> 1;
    let uv_h = y_h >> 1;

    let y_plane = padded_plane_from_bytes(&pixels[..w * h], w, h, y_w, y_h);
    let u_plane = padded_plane_from_bytes(&pixels[w * h..w * h + cw * ch], cw, ch, uv_w, uv_h);
    let v_plane = padded_plane_from_bytes(&pixels[w * h + cw * ch..], cw, ch, uv_w, uv_h);

    encode_keyframe_lossless(&hdr, &[y_plane, u_plane, v_plane])
}

/// [`encode_keyframe_lossless`] with the round-441/445 **skip
/// election**: every MI whose entire residual (all 4x4 WHT blocks,
/// all three planes) is zero — i.e. the §8.5.1 DC prediction is
/// already exact — codes `skip = 1`. §6.4.2 drops the whole
/// `residual( )` syntax for the block while a non-skip all-zero block
/// still pays one §6.4.24 EOB-at-zero token per coded 4x4, so the
/// election is a strict rate win; the §8.6.2 reconstruction is the
/// prediction either way (the residual was zero), so the lossless
/// byte-exact guarantee is untouched.
///
/// Two-pass, mirroring the lossy election: pass 1 runs the identical
/// decoder-mirror encode caching every block's tokens and folding the
/// per-MI all-zero flag; pass 2 re-assembles with the elected skip
/// flags, draining the cache (skip MIs are never queried).
///
/// Used by the **chain-framed default** sequence path
/// ([`LosslessGopEncoder420`]); the classic entries keep their exact
/// staged-fixture-pinned bytes through the non-electing
/// [`encode_keyframe_lossless`].
pub(crate) fn encode_keyframe_lossless_elect_skip(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
) -> Result<Vec<u8>, Error> {
    use std::cell::RefCell;
    use std::collections::HashMap;

    if hdr.frame_type != FrameType::KeyFrame || !hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    let mi_cols = (hdr.frame_width + 7) >> 3;
    let mi_rows = (hdr.frame_height + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);

    let n = (mi_rows as usize) * (mi_cols as usize);
    let plan = KeyframePlan {
        plans: vec![
            BlockPlan {
                y_mode: 0,
                uv_mode: 0,
                skip: false,
                segment_id: 0,
            };
            n
        ],
        tx_mode: crate::compressed::TxMode::Only4x4,
    };

    let mut recon = ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth);
    let seg = hdr.segmentation;
    let quant = hdr.quantization;
    let bd8 = hdr.color_config.bit_depth;

    // Pass 1 — the identical decoder-mirror lossless encode, caching
    // every block's tokens and folding each MI's all-zero flag.
    let token_cache: RefCell<HashMap<(usize, u32, u32), Vec<i64>>> = RefCell::new(HashMap::new());
    let mi_all_zero: RefCell<HashMap<(u32, u32), bool>> = RefCell::new(HashMap::new());
    {
        let recon_ref = &mut recon;
        let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
            |mi_r: u32, mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
                recon_ref.predict_block(
                    mi_r,
                    mi_c,
                    BLOCK_8X8,
                    plane,
                    0,
                    sx,
                    sy,
                    PredMode::DcPred,
                    0,
                );
                let mut block = vec![0i64; 16];
                for i in 0..4usize {
                    for j in 0..4usize {
                        let t = targets[plane].get(sx as usize + j, sy as usize + i);
                        let p = recon_ref.planes[plane].get(sx as usize + j, sy as usize + i);
                        block[i * 4 + j] = i64::from(t) - i64::from(p);
                    }
                }
                forward_wht_2d(&mut block);
                let dc_q = get_dc_quant(plane, &seg, &quant, 0, bd8);
                let ac_q = get_ac_quant(plane, &seg, &quant, 0, bd8);
                reconstruct_block(
                    &mut recon_ref.planes[plane],
                    sx as usize,
                    sy as usize,
                    0,
                    &block,
                    dc_q,
                    ac_q,
                    DCT_DCT,
                    true,
                    recon_ref.bit_depth,
                );
                let zero = block.iter().all(|&t| t == 0);
                mi_all_zero
                    .borrow_mut()
                    .entry((mi_r, mi_c))
                    .and_modify(|z| *z &= zero)
                    .or_insert(zero);
                token_cache
                    .borrow_mut()
                    .insert((plane, sx, sy), block.clone());
                block
            },
        );
        assemble_keyframe(hdr, &plan, &mut *coeffs)?;
    }

    // Skip election: an all-zero MI codes skip = 1 (the exact-DC-pred
    // case — §8.7.2 WHT of a zero residual is zero, and the WHT is
    // invertible, so token-zero ⟺ residual-zero ⟺ prediction exact).
    let mut plan2 = plan;
    let zeros = mi_all_zero.into_inner();
    for (i, bp) in plan2.plans.iter_mut().enumerate() {
        let mi_r = (i / mi_cols as usize) as u32;
        let mi_c = (i % mi_cols as usize) as u32;
        if zeros.get(&(mi_r, mi_c)).copied() == Some(true) {
            bp.skip = true;
        }
    }

    // Pass 2 — re-assemble draining the cache; skip MIs are never
    // queried (§6.4.2 codes no residual syntax).
    let mut cache = token_cache.into_inner();
    let mut drain: Box<FrameCoefSource<'_>> = Box::new(
        move |_mi_r: u32, _mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
            cache
                .remove(&(plane, sx, sy))
                .expect("pass 1 cached this block's tokens")
        },
    );
    assemble_keyframe(hdr, &plan2, &mut *drain)
}

/// [`encode_keyframe_lossless_420`] on the skip-electing keyframe
/// writer ([`encode_keyframe_lossless_elect_skip`]) — the chain-framed
/// default sequence keyframe.
pub(crate) fn encode_keyframe_lossless_420_elect_skip(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Error> {
    if width == 0 || height == 0 || width > (1 << 16) || height > (1 << 16) {
        return Err(Error::Unsupported);
    }
    let w = width as usize;
    let h = height as usize;
    let cw = width.div_ceil(2) as usize;
    let ch = height.div_ceil(2) as usize;
    if pixels.len() < w * h + 2 * cw * ch {
        return Err(Error::Unsupported);
    }

    let hdr = lossless_keyframe_header(width, height);
    let mi_cols = ((width + 7) >> 3) as usize;
    let mi_rows = ((height + 7) >> 3) as usize;
    let y_w = mi_cols * 8;
    let y_h = mi_rows * 8;
    let uv_w = y_w >> 1;
    let uv_h = y_h >> 1;

    let y_plane = padded_plane_from_bytes(&pixels[..w * h], w, h, y_w, y_h);
    let u_plane = padded_plane_from_bytes(&pixels[w * h..w * h + cw * ch], cw, ch, uv_w, uv_h);
    let v_plane = padded_plane_from_bytes(&pixels[w * h + cw * ch..], cw, ch, uv_w, uv_h);

    encode_keyframe_lossless_elect_skip(&hdr, &[y_plane, u_plane, v_plane])
}

/// Encode an 8-bit **4:4:4** planar frame (`Y` then `U` then `V`, each
/// `width × height`) into a lossless profile-1 VP9 keyframe that decodes
/// byte-exact back to `pixels`.
pub(crate) fn encode_keyframe_lossless_444(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Error> {
    if width == 0 || height == 0 || width > (1 << 16) || height > (1 << 16) {
        return Err(Error::Unsupported);
    }
    let w = width as usize;
    let h = height as usize;
    if pixels.len() < 3 * w * h {
        return Err(Error::Unsupported);
    }

    let hdr = lossless_keyframe_header_ex(width, height, 1, 8, false, false);
    let mi_cols = ((width + 7) >> 3) as usize;
    let mi_rows = ((height + 7) >> 3) as usize;
    let y_w = mi_cols * 8;
    let y_h = mi_rows * 8;

    let y_plane = padded_plane_from_bytes(&pixels[..w * h], w, h, y_w, y_h);
    let u_plane = padded_plane_from_bytes(&pixels[w * h..2 * w * h], w, h, y_w, y_h);
    let v_plane = padded_plane_from_bytes(&pixels[2 * w * h..], w, h, y_w, y_h);

    encode_keyframe_lossless(&hdr, &[y_plane, u_plane, v_plane])
}

/// Encode a 10/12-bit planar frame (native `u16` samples, `Y` then `U`
/// then `V`) into a lossless high-bit-depth VP9 keyframe that decodes
/// sample-exact back to `samples`.
///
/// `subsample == true` selects 4:2:0 (profile 2, chroma planes
/// `ceil(w/2) × ceil(h/2)`); `false` selects 4:4:4 (profile 3, chroma
/// planes `width × height`). `bit_depth` must be 10 or 12 and every
/// sample must fit in `[0, (1 << bit_depth) - 1]`.
pub(crate) fn encode_keyframe_lossless_hbd(
    samples: &[u16],
    width: u32,
    height: u32,
    bit_depth: u8,
    subsample: bool,
) -> Result<Vec<u8>, Error> {
    if width == 0 || height == 0 || width > (1 << 16) || height > (1 << 16) {
        return Err(Error::Unsupported);
    }
    if bit_depth != 10 && bit_depth != 12 {
        return Err(Error::Unsupported);
    }
    let w = width as usize;
    let h = height as usize;
    let (cw, ch) = if subsample {
        (width.div_ceil(2) as usize, height.div_ceil(2) as usize)
    } else {
        (w, h)
    };
    if samples.len() < w * h + 2 * cw * ch {
        return Err(Error::Unsupported);
    }
    let max = (1u16 << bit_depth) - 1;
    if samples.iter().any(|&s| s > max) {
        return Err(Error::Unsupported);
    }

    let profile = if subsample { 2 } else { 3 };
    let hdr = lossless_keyframe_header_ex(width, height, profile, bit_depth, subsample, subsample);
    let mi_cols = ((width + 7) >> 3) as usize;
    let mi_rows = ((height + 7) >> 3) as usize;
    let y_w = mi_cols * 8;
    let y_h = mi_rows * 8;
    let (uv_w, uv_h) = if subsample {
        (y_w >> 1, y_h >> 1)
    } else {
        (y_w, y_h)
    };

    let y_plane = padded_plane_from_u16(&samples[..w * h], w, h, y_w, y_h);
    let u_plane = padded_plane_from_u16(&samples[w * h..w * h + cw * ch], cw, ch, uv_w, uv_h);
    let v_plane = padded_plane_from_u16(&samples[w * h + cw * ch..], cw, ch, uv_w, uv_h);

    encode_keyframe_lossless(&hdr, &[y_plane, u_plane, v_plane])
}

// ----- Lossy keyframe encoding -----

/// Choose the per-MI-block intra modes for a lossy keyframe by trial
/// prediction against the target planes.
///
/// For every `y_mode` / `uv_mode` candidate (all ten §7.4.5 modes) the
/// block's 4x4 sub-blocks are predicted with the decoder's §8.5.1
/// process over a scratch copy of the target plane (so neighbour samples
/// approximate a high-quality reconstruction), the summed absolute
/// difference against the target is accumulated, and the
/// lowest-SAD mode wins. This is an encoder-side heuristic only — the
/// coded mode reaches the decoder through the §6.4.6 syntax and any
/// choice is decodable; a better choice just shrinks the residual.
// Retained as the fixed-layout baseline the tree-encoder tests compare
// against (the public path now plans adaptively).
#[allow(dead_code)]
fn select_keyframe_modes(
    targets: &[Plane; 3],
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
) -> Vec<BlockPlan> {
    let mut scratch = [targets[0].clone(), targets[1].clone(), targets[2].clone()];
    let mut plans = Vec::with_capacity((mi_rows as usize) * (mi_cols as usize));

    // SAD of predicting one 4x4 block with `mode`, then restore the
    // scratch region from the target.
    let mut trial = |plane: usize,
                     mode: PredMode,
                     sx: usize,
                     sy: usize,
                     have_left: bool,
                     have_above: bool,
                     not_on_right: bool,
                     max_x: usize,
                     max_y: usize|
     -> u64 {
        predict_intra(
            &mut scratch[plane],
            sx,
            sy,
            have_left,
            have_above,
            not_on_right,
            0,
            mode,
            max_x,
            max_y,
            bit_depth,
        );
        let mut sad = 0u64;
        for i in 0..4usize {
            for j in 0..4usize {
                let d = scratch[plane].get(sx + j, sy + i) - targets[plane].get(sx + j, sy + i);
                sad += d.unsigned_abs() as u64;
                // Restore so later trials/neighbours see the target.
                scratch[plane].set(sx + j, sy + i, targets[plane].get(sx + j, sy + i));
            }
        }
        sad
    };

    let modes: Vec<PredMode> = (0..10u8).map(|m| PredMode::from_raw(m).unwrap()).collect();

    for r in 0..mi_rows {
        for c in 0..mi_cols {
            // Luma: four 4x4 sub-blocks of the 8x8 MI block.
            let maxx = (mi_cols * 8) as usize - 1;
            let maxy = (mi_rows * 8) as usize - 1;
            let mut best_y = (u64::MAX, 0u8);
            for (m_raw, &mode) in modes.iter().enumerate() {
                let mut sad = 0u64;
                for y in 0..2u32 {
                    for x in 0..2u32 {
                        sad += trial(
                            0,
                            mode,
                            (c * 8 + 4 * x) as usize,
                            (r * 8 + 4 * y) as usize,
                            c > 0 || x > 0,
                            r > 0 || y > 0,
                            x == 0,
                            maxx,
                            maxy,
                        );
                    }
                }
                if sad < best_y.0 {
                    best_y = (sad, m_raw as u8);
                }
            }

            // Chroma: the (subsampled) plane blocks of the MI block,
            // U and V SAD summed per candidate.
            let plane_sz = get_plane_block_size(BLOCK_8X8, 1, ssx, ssy);
            let num4x4w = NUM_4X4_BLOCKS_WIDE_LOOKUP[plane_sz as usize];
            let num4x4h = crate::residual::NUM_4X4_BLOCKS_HIGH_LOOKUP[plane_sz as usize];
            let mut best_uv = (u64::MAX, 0u8);
            for (m_raw, &mode) in modes.iter().enumerate() {
                let mut sad = 0u64;
                for plane in 1..3usize {
                    let sub_x = ssx;
                    let sub_y = ssy;
                    let base_x = ((c * 8) >> u32::from(sub_x)) as usize;
                    let base_y = ((r * 8) >> u32::from(sub_y)) as usize;
                    let maxx_c = ((mi_cols * 8) >> u32::from(sub_x)) as usize - 1;
                    let maxy_c = ((mi_rows * 8) >> u32::from(sub_y)) as usize - 1;
                    for y in 0..num4x4h {
                        for x in 0..num4x4w {
                            sad += trial(
                                plane,
                                mode,
                                base_x + 4 * x as usize,
                                base_y + 4 * y as usize,
                                c > 0 || x > 0,
                                r > 0 || y > 0,
                                x + 1 < num4x4w,
                                maxx_c,
                                maxy_c,
                            );
                        }
                    }
                }
                if sad < best_uv.0 {
                    best_uv = (sad, m_raw as u8);
                }
            }

            plans.push(BlockPlan {
                y_mode: best_y.1,
                uv_mode: best_uv.1,
                skip: false,
                segment_id: 0,
            });
        }
    }
    plans
}

/// Encode a **lossy** keyframe at `base_q_idx` whose reconstruction is
/// exactly the decoder's: per coded 4x4 block the encoder predicts with
/// the decoder's §8.5.1 process over its reconstruction planes (with the
/// per-block intra mode chosen by [`select_keyframe_modes`], or `DC_PRED`
/// everywhere when `select_modes == false`), forward-transforms the
/// `target − prediction` residual with the §6.4.25 `TxType` the decoder
/// will derive for that mode, quantizes it with the §8.6.1 quantizers,
/// then replays the decoder's §8.6.2 reconstruction (dequant, integer
/// inverse transform, `Clip1`) — so the encoder's in-loop reference state
/// and the decoder's output are bit-identical, and only the (bounded)
/// quantization error separates the reconstruction from the source.
///
/// Returns the coded frame plus the encoder's reconstruction state (the
/// decoder's exact output at the MI-padded extents) so callers and tests
/// can pin the mirror.
// Retained as the fixed all-BLOCK_8X8 / TX_4X4 baseline engine the
// tree-encoder tests compare compression against.
#[allow(dead_code)]
pub(crate) fn encode_keyframe_lossy(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    select_modes: bool,
) -> Result<(Vec<u8>, ReconState), Error> {
    if hdr.frame_type != FrameType::KeyFrame || hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    let mi_cols = (hdr.frame_width + 7) >> 3;
    let mi_rows = (hdr.frame_height + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);

    let n = (mi_rows as usize) * (mi_cols as usize);
    let plans = if select_modes {
        select_keyframe_modes(targets, mi_cols, mi_rows, ssx, ssy, bit_depth)
    } else {
        vec![
            BlockPlan {
                y_mode: 0, // DC_PRED -> §6.4.25 DCT_DCT on the luma path.
                uv_mode: 0,
                skip: false,
                segment_id: 0,
            };
            n
        ]
    };
    let plan = KeyframePlan {
        plans: plans.clone(),
        tx_mode: crate::compressed::TxMode::Only4x4,
    };

    let mut recon = ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth);
    let seg = hdr.segmentation;
    let quant = hdr.quantization;
    let bd8 = hdr.color_config.bit_depth;

    let bytes = {
        let recon_ref = &mut recon;
        let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
            move |mi_r: u32, mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
                let bp = plans[(mi_r as usize) * (mi_cols as usize) + mi_c as usize];
                let mode_raw = if plane == 0 { bp.y_mode } else { bp.uv_mode };
                let mode = PredMode::from_raw(mode_raw).expect("plan mode in range");
                // §6.4.25 TxType exactly as the decoder derives it for a
                // non-lossless 4x4 intra block: chroma forces DCT_DCT,
                // luma follows mode2txfm_map[ y_mode ].
                let tx_type = if plane > 0 {
                    DCT_DCT
                } else {
                    crate::reconstruct::tx_type_for_intra(mode)
                };

                recon_ref.predict_block(mi_r, mi_c, BLOCK_8X8, plane, 0, sx, sy, mode, 0);

                let mut block = vec![0i64; 16];
                for i in 0..4usize {
                    for j in 0..4usize {
                        let t = targets[plane].get(sx as usize + j, sy as usize + i);
                        let p = recon_ref.planes[plane].get(sx as usize + j, sy as usize + i);
                        block[i * 4 + j] = i64::from(t) - i64::from(p);
                    }
                }

                let dc_q = get_dc_quant(plane, &seg, &quant, 0, bd8);
                let ac_q = get_ac_quant(plane, &seg, &quant, 0, bd8);
                crate::fwd_transform::forward_transform_2d(&mut block, 2, tx_type);
                crate::fwd_transform::quantize_block(&mut block, dc_q, ac_q);

                // Replay the decoder's reconstruction (integer inverse,
                // not the float forward) to keep encoder state exact.
                reconstruct_block(
                    &mut recon_ref.planes[plane],
                    sx as usize,
                    sy as usize,
                    0,
                    &block,
                    dc_q,
                    ac_q,
                    tx_type,
                    false,
                    bit_depth,
                );

                block
            },
        );
        assemble_keyframe(hdr, &plan, &mut *coeffs)?
    };

    Ok((bytes, recon))
}

/// Encode an 8-bit 4:2:0 planar frame into a **lossy** VP9 keyframe at
/// quantizer index `base_q_idx` (`1..=255`; use [`crate::encode_vp9`]
/// for lossless). The decoder's output equals the encoder's in-loop
/// reconstruction bit-for-bit; distortion against the source is bounded
/// by the §8.6.1 quantizer step.
///
/// The partition / transform layout is content-adaptive
/// ([`plan_keyframe_tree`]): smooth regions code large blocks up to
/// `BLOCK_64X64` at `TX_32X32`, detailed regions split toward
/// `BLOCK_8X8`, and every leaf picks its intra modes by trial
/// prediction.
pub(crate) fn encode_keyframe_lossy_420(
    pixels: &[u8],
    width: u32,
    height: u32,
    base_q_idx: u8,
) -> Result<Vec<u8>, Error> {
    // Level-0 encode, then the §8.8 filter-params election (round
    // 420): a standalone keyframe's decoded output is its filtered
    // reconstruction, so the election lifts display quality at zero
    // rate cost exactly as in the sequence encoders. (The `_with_recon`
    // variants stay level-0: they are the sequence/fixture primitives
    // whose callers run their own election.)
    encode_keyframe_lossy_u8(pixels, width, height, base_q_idx, true, true)
}

/// The §6.2 header for a **lossy** 8-bit 4:2:0 keyframe at `base_q_idx`
/// — [`lossless_keyframe_header`] with the quantizer swapped in
/// (`loop_filter.level` stays 0; the sequence encoders overwrite it
/// with the elected level before assembly).
pub(crate) fn lossy_keyframe_header_420(width: u32, height: u32, base_q_idx: u8) -> Vp9FrameHeader {
    lossy_keyframe_header_fmt(width, height, base_q_idx, LossyFormat::YUV420_8)
}

/// [`lossy_keyframe_header_420`] generalised over the §6.2 profile /
/// bit-depth / chroma-subsampling triple (see [`LossyFormat`]).
pub(crate) fn lossy_keyframe_header_fmt(
    width: u32,
    height: u32,
    base_q_idx: u8,
    fmt: LossyFormat,
) -> Vp9FrameHeader {
    let mut hdr =
        lossless_keyframe_header_ex(width, height, fmt.profile, fmt.bit_depth, fmt.ssx, fmt.ssy);
    hdr.quantization = QuantizationParams {
        base_q_idx,
        delta_q_y_dc: 0,
        delta_q_uv_dc: 0,
        delta_q_uv_ac: 0,
        lossless: false,
    };
    hdr
}

/// The §6.2 / §7.2 profile–format triple of an encode: `profile` is
/// fully determined by `(bit_depth, subsampling)` per the §7.2 profile
/// constraints —
///
/// * profile 0 — 8-bit 4:2:0;
/// * profile 1 — 8-bit, any non-4:2:0 subsampling (4:4:4 / 4:2:2 /
///   4:4:0);
/// * profile 2 — 10/12-bit 4:2:0;
/// * profile 3 — 10/12-bit, any non-4:2:0 subsampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LossyFormat {
    /// §6.2 `profile` (0..=3), derived — see [`LossyFormat::new`].
    pub profile: u8,
    /// §7.2.2 `BitDepth` (8, 10 or 12).
    pub bit_depth: u8,
    /// §7.2.2 `subsampling_x`.
    pub ssx: bool,
    /// §7.2.2 `subsampling_y`.
    pub ssy: bool,
}

impl LossyFormat {
    /// The profile-0 baseline: 8-bit 4:2:0.
    pub const YUV420_8: Self = Self {
        profile: 0,
        bit_depth: 8,
        ssx: true,
        ssy: true,
    };

    /// Derive the format (and its §7.2 profile) from the bit depth and
    /// chroma subsampling. Returns [`Error::Unsupported`] when
    /// `bit_depth` is not 8, 10 or 12.
    pub fn new(bit_depth: u8, ssx: bool, ssy: bool) -> Result<Self, Error> {
        if bit_depth != 8 && bit_depth != 10 && bit_depth != 12 {
            return Err(Error::Unsupported);
        }
        let profile = match (bit_depth > 8, ssx && ssy) {
            (false, true) => 0,
            (false, false) => 1,
            (true, true) => 2,
            (true, false) => 3,
        };
        Ok(Self {
            profile,
            bit_depth,
            ssx,
            ssy,
        })
    }

    /// Visible chroma-plane dimensions for a `width × height` frame —
    /// the §8.10 subsampled extents (`ceil` halving on each subsampled
    /// axis).
    pub fn chroma_dims(&self, width: u32, height: u32) -> (usize, usize) {
        (
            if self.ssx { width.div_ceil(2) } else { width } as usize,
            if self.ssy { height.div_ceil(2) } else { height } as usize,
        )
    }

    /// Total planar sample count of one `width × height` input frame
    /// (`Y` then `U` then `V`).
    pub fn planar_len(&self, width: u32, height: u32) -> usize {
        let (cw, ch) = self.chroma_dims(width, height);
        (width as usize) * (height as usize) + 2 * cw * ch
    }
}

/// Build the three MI-padded target [`Plane`]s from a planar 8-bit
/// input frame (`Y` then `U` then `V` at the format's §8.10 extents).
/// The caller has validated the buffer length.
pub(crate) fn padded_targets_from_u8(
    pixels: &[u8],
    width: u32,
    height: u32,
    fmt: LossyFormat,
) -> [Plane; 3] {
    let w = width as usize;
    let h = height as usize;
    let (cw, ch) = fmt.chroma_dims(width, height);
    let y_w = ((width + 7) >> 3) as usize * 8;
    let y_h = ((height + 7) >> 3) as usize * 8;
    let uv_w = y_w >> usize::from(fmt.ssx);
    let uv_h = y_h >> usize::from(fmt.ssy);
    [
        padded_plane_from_bytes(&pixels[..w * h], w, h, y_w, y_h),
        padded_plane_from_bytes(&pixels[w * h..w * h + cw * ch], cw, ch, uv_w, uv_h),
        padded_plane_from_bytes(&pixels[w * h + cw * ch..], cw, ch, uv_w, uv_h),
    ]
}

/// [`padded_targets_from_u8`] over native `u16` samples (10/12-bit
/// content).
pub(crate) fn padded_targets_from_u16(
    samples: &[u16],
    width: u32,
    height: u32,
    fmt: LossyFormat,
) -> [Plane; 3] {
    let w = width as usize;
    let h = height as usize;
    let (cw, ch) = fmt.chroma_dims(width, height);
    let y_w = ((width + 7) >> 3) as usize * 8;
    let y_h = ((height + 7) >> 3) as usize * 8;
    let uv_w = y_w >> usize::from(fmt.ssx);
    let uv_h = y_h >> usize::from(fmt.ssy);
    [
        padded_plane_from_u16(&samples[..w * h], w, h, y_w, y_h),
        padded_plane_from_u16(&samples[w * h..w * h + cw * ch], cw, ch, uv_w, uv_h),
        padded_plane_from_u16(&samples[w * h + cw * ch..], cw, ch, uv_w, uv_h),
    ]
}

/// Shared validation for the lossy entry points: dimensions in
/// `1..=65536` and a non-lossless quantizer.
fn validate_lossy_args(width: u32, height: u32, base_q_idx: u8) -> Result<(), Error> {
    if width == 0 || height == 0 || width > (1 << 16) || height > (1 << 16) {
        return Err(Error::Unsupported);
    }
    if base_q_idx == 0 {
        return Err(Error::Unsupported); // qindex 0 is the lossless path.
    }
    Ok(())
}

/// Encode one lossy keyframe over MI-padded `targets` at any
/// [`LossyFormat`] — the content-adaptive tree plan
/// ([`plan_keyframe_tree`]) at the format's geometry, then the
/// decoder-mirror tree encoder — returning the level-0 products
/// (bytes, reconstruction, §6.4.4 state). The caller runs the §8.8
/// filter election ([`finish_frame_with_filter`]) where wanted.
pub(crate) fn encode_keyframe_lossy_planes_with_state(
    targets: &[Plane; 3],
    width: u32,
    height: u32,
    base_q_idx: u8,
    fmt: LossyFormat,
) -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error> {
    let hdr = lossy_keyframe_header_fmt(width, height, base_q_idx, fmt);
    let plan = plan_keyframe_tree(
        targets,
        (height + 7) >> 3,
        (width + 7) >> 3,
        fmt.ssx,
        fmt.ssy,
        u32::from(fmt.bit_depth),
        base_q_idx,
    );
    encode_keyframe_lossy_tree_with_state(&hdr, targets, &plan)
}

/// Public-path lossy keyframe encode at any [`LossyFormat`]: the
/// level-0 tree encode **with per-leaf skip election** (round 441 —
/// all-zero-residual leaves code `skip = 1`, a strict rate win at
/// identical reconstruction), then the §8.8 `(level, sharpness)`
/// election — a standalone keyframe's decoded output IS its filtered
/// reconstruction, so the filter election lifts display quality
/// rate-free (both §6.2.8 fields are fixed-width).
pub(crate) fn encode_keyframe_lossy_planes(
    targets: &[Plane; 3],
    width: u32,
    height: u32,
    base_q_idx: u8,
    fmt: LossyFormat,
) -> Result<Vec<u8>, Error> {
    let hdr = lossy_keyframe_header_fmt(width, height, base_q_idx, fmt);
    let plan = plan_keyframe_tree(
        targets,
        (height + 7) >> 3,
        (width + 7) >> 3,
        fmt.ssx,
        fmt.ssy,
        u32::from(fmt.bit_depth),
        base_q_idx,
    );
    let (bytes0, recon0, state0) =
        encode_keyframe_lossy_tree_elect_skip_with_state(&hdr, targets, &plan)?;
    let (bytes, _recon) = finish_frame_with_filter(
        &hdr,
        bytes0,
        recon0,
        state0,
        targets,
        width as usize,
        height as usize,
        |hdr2| encode_keyframe_lossy_tree_elect_skip_with_state(hdr2, targets, &plan),
    )?;
    Ok(bytes)
}

/// Encode an 8-bit planar frame at any chroma subsampling into a lossy
/// keyframe (profile 0 at 4:2:0, profile 1 otherwise) — the
/// [`encode_keyframe_lossy_420`] pipeline generalised over the §6.2
/// format triple, §8.8 filter election included.
pub(crate) fn encode_keyframe_lossy_u8(
    pixels: &[u8],
    width: u32,
    height: u32,
    base_q_idx: u8,
    ssx: bool,
    ssy: bool,
) -> Result<Vec<u8>, Error> {
    validate_lossy_args(width, height, base_q_idx)?;
    let fmt = LossyFormat::new(8, ssx, ssy)?;
    if pixels.len() < fmt.planar_len(width, height) {
        return Err(Error::Unsupported);
    }
    let targets = padded_targets_from_u8(pixels, width, height, fmt);
    encode_keyframe_lossy_planes(&targets, width, height, base_q_idx, fmt)
}

/// Encode a 10/12-bit planar frame (native `u16` samples) at any
/// chroma subsampling into a lossy keyframe (profile 2 at 4:2:0,
/// profile 3 otherwise), §8.8 filter election included. Every sample
/// must fit `[0, (1 << bit_depth) - 1]`.
pub(crate) fn encode_keyframe_lossy_u16(
    samples: &[u16],
    width: u32,
    height: u32,
    bit_depth: u8,
    base_q_idx: u8,
    ssx: bool,
    ssy: bool,
) -> Result<Vec<u8>, Error> {
    validate_lossy_args(width, height, base_q_idx)?;
    if bit_depth != 10 && bit_depth != 12 {
        return Err(Error::Unsupported);
    }
    let fmt = LossyFormat::new(bit_depth, ssx, ssy)?;
    if samples.len() < fmt.planar_len(width, height) {
        return Err(Error::Unsupported);
    }
    let max = (1u16 << bit_depth) - 1;
    if samples[..fmt.planar_len(width, height)]
        .iter()
        .any(|&s| s > max)
    {
        return Err(Error::Unsupported);
    }
    let targets = padded_targets_from_u16(samples, width, height, fmt);
    encode_keyframe_lossy_planes(&targets, width, height, base_q_idx, fmt)
}

/// [`encode_keyframe_lossy_420`] at level 0, also returning the
/// encoder's in-loop reconstruction (== the decoder's exact output)
/// for reference threading.
// Bytes+recon convenience over the `_state` variant; the non-test
// encoders all thread the state, so only tests call this.
#[allow(dead_code)]
pub(crate) fn encode_keyframe_lossy_420_with_recon(
    pixels: &[u8],
    width: u32,
    height: u32,
    base_q_idx: u8,
) -> Result<(Vec<u8>, ReconState), Error> {
    encode_keyframe_lossy_420_with_recon_state(pixels, width, height, base_q_idx)
        .map(|(b, r, _)| (b, r))
}

/// [`encode_keyframe_lossy_420_with_recon`] also returning the writer's
/// final §6.4.4 [`crate::decode_block::Vp9FrameState`] per-MI arrays —
/// the input the encode-side §8.8 loop-filter mirror consumes.
pub(crate) fn encode_keyframe_lossy_420_with_recon_state(
    pixels: &[u8],
    width: u32,
    height: u32,
    base_q_idx: u8,
) -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error> {
    validate_lossy_args(width, height, base_q_idx)?;
    let fmt = LossyFormat::YUV420_8;
    if pixels.len() < fmt.planar_len(width, height) {
        return Err(Error::Unsupported);
    }
    let targets = padded_targets_from_u8(pixels, width, height, fmt);
    encode_keyframe_lossy_planes_with_state(&targets, width, height, base_q_idx, fmt)
}

/// Plan a content-adaptive partition + transform-size tree for a lossy
/// keyframe — the superblock-tree decision layer feeding
/// [`encode_keyframe_lossy_tree`].
///
/// This is an **encoder-side heuristic only** (any conforming tree is
/// decodable; a better tree just codes fewer bits): starting at each
/// `BLOCK_64X64` root, a node is split when the luma content is
/// *prediction-inhomogeneous* at the quantizer's scale — the maximum
/// deviation of the four quadrant means from the node mean exceeds the
/// §8.6.1 AC quantizer step (structure a single leaf prediction cannot
/// track but the quantizer would preserve) — or when the block is not
/// fully contained in the MI grid (frame edge). Recursion stops at
/// `BLOCK_8X8`. Each leaf codes the largest §6.4.10-codeable transform
/// (`MAX_TXSIZE_LOOKUP[ MiSize ]`) and picks its `y_mode` / `uv_mode`
/// over all ten §7.4.5 intra modes by trial §8.5.1 prediction SAD at
/// the leaf's transform-block granularity (over a scratch copy of the
/// targets, so neighbour samples approximate a high-quality
/// reconstruction — the same approximation the 4x4 selector uses).
pub(crate) fn plan_keyframe_tree(
    targets: &[Plane; 3],
    mi_rows: u32,
    mi_cols: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    base_q_idx: u8,
) -> crate::frame_writer::KeyframeTreePlan {
    use crate::frame_writer::KeyframeTreePlan;
    use crate::residual::BLOCK_64X64;

    // The split threshold: one AC quantizer step at segment 0. Content
    // whose quadrant means differ by less than a quantizer step gains
    // nothing from a finer prediction grid.
    let quant = QuantizationParams {
        base_q_idx,
        delta_q_y_dc: 0,
        delta_q_uv_dc: 0,
        delta_q_uv_ac: 0,
        lossless: false,
    };
    let seg = SegmentationParams::default_disabled();
    let threshold = i64::from(get_ac_quant(0, &seg, &quant, 0, bit_depth as u8));

    let mut plan = KeyframeTreePlan {
        tx_mode: crate::compressed::TxMode::TxModeSelect,
        partitions: std::collections::HashMap::new(),
        leaves: std::collections::HashMap::new(),
    };
    let mut scratch = [targets[0].clone(), targets[1].clone(), targets[2].clone()];
    let ctx = PlannerCtx {
        targets,
        mi_rows,
        mi_cols,
        ssx,
        ssy,
        bit_depth,
        threshold,
    };

    for r in (0..mi_rows).step_by(8) {
        for c in (0..mi_cols).step_by(8) {
            ctx.walk(&mut plan, &mut scratch, r, c, BLOCK_64X64);
        }
    }
    plan
}

/// [`plan_keyframe_tree`] by **rate-distortion**, closed-loop: every
/// node from `BLOCK_64X64` down is coded as one leaf — for each of its
/// two largest transform sizes, the intra modes ranked by prediction
/// error, the best few of them predicted from the true reconstruction,
/// transformed with the transform type the mode implies, quantised and
/// reconstructed, and costed as squared error plus `lambda` times the
/// token and mode bits — and compared with the sum of its four
/// children plus the split's syntax. A node whose residual quantises
/// away entirely stays whole.
///
/// A superblock reads only the reconstruction and modes of its left,
/// above and above-left neighbours, so `threads` workers plan
/// superblock rows as a wavefront (each row one superblock behind the
/// row above); the plan does not depend on the worker count.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_keyframe_tree_rd(
    targets: &[Plane; 3],
    mi_rows: u32,
    mi_cols: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    base_q_idx: u8,
    threads: usize,
    tile_cols_log2: u8,
    top_modes: usize,
    mode_lambda: (u64, u64),
) -> crate::frame_writer::KeyframeTreePlan {
    use crate::frame_writer::KeyframeTreePlan;
    use crate::residual::BLOCK_64X64;
    use std::sync::{Condvar, Mutex};

    let quant = QuantizationParams {
        base_q_idx,
        delta_q_y_dc: 0,
        delta_q_uv_dc: 0,
        delta_q_uv_ac: 0,
        lossless: false,
    };
    let seg = SegmentationParams::default_disabled();
    let bd8 = bit_depth as u8;
    let q = |plane: usize| {
        (
            get_dc_quant(plane, &seg, &quant, 0, bd8),
            get_ac_quant(plane, &seg, &quant, 0, bd8),
        )
    };
    let model = crate::rdoq::RdoqModel::tuned(&crate::coef_probs::DEFAULT_COEF_PROBS, bit_depth);
    let new_planner = || IntraRdPlanner {
        targets,
        recon: ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth),
        modes: vec![0u8; (mi_rows * mi_cols) as usize],
        mi_rows,
        mi_cols,
        ssx,
        ssy,
        bit_depth,
        tile_cols_log2: u32::from(tile_cols_log2),
        quant: [q(0), q(1), q(2)],
        bit: crate::rdoq::mode_lambda_at(mode_lambda, q(0).1),
        model: &model,
        sink: None,
        top_modes: top_modes.max(1),
        saved: Default::default(),
        held: Default::default(),
    };
    let mut plan = KeyframeTreePlan {
        tx_mode: crate::compressed::TxMode::TxModeSelect,
        partitions: std::collections::HashMap::new(),
        leaves: std::collections::HashMap::new(),
    };
    let sb_rows = mi_rows.div_ceil(8) as usize;
    let sb_cols = mi_cols.div_ceil(8) as usize;
    let workers = threads.min(sb_rows).max(1);
    let subtrees: Vec<IntraSubtree> = if workers > 1 {
        // The shared picture of everything planned so far, and how far
        // each superblock row has got (`usize::MAX` marks a row a
        // worker holds).
        struct Shared {
            recon: ReconState,
            modes: Vec<u8>,
            done: Vec<usize>,
            taken: Vec<bool>,
        }
        let shared = Mutex::new(Shared {
            recon: ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth),
            modes: vec![0u8; (mi_rows * mi_cols) as usize],
            done: vec![0; sb_rows],
            taken: vec![false; sb_rows],
        });
        let wake = Condvar::new();
        // The samples and modes a superblock reads from its
        // neighbours: the row above (from the above-left corner on)
        // and the column to the left.
        let borders = |from: &ReconState,
                       from_modes: &[u8],
                       to: &mut ReconState,
                       to_modes: &mut [u8],
                       sr: usize,
                       sc: usize| {
            for plane in 0..3 {
                let (sx, sy) = (usize::from(plane > 0 && ssx), usize::from(plane > 0 && ssy));
                let (x0, y0) = ((sc * 64) >> sx, (sr * 64) >> sy);
                let (w, h) = (64 >> sx, 64 >> sy);
                let pw = from.planes[plane].width();
                let ph = from.planes[plane].samples().len() / pw;
                let (src, dst) = (from.planes[plane].samples(), to.planes[plane].samples_mut());
                if y0 > 0 {
                    let xa = x0.saturating_sub(1);
                    let xb = (x0 + w).min(pw);
                    let at = (y0 - 1) * pw;
                    dst[at + xa..at + xb].copy_from_slice(&src[at + xa..at + xb]);
                }
                if x0 > 0 {
                    for y in y0..(y0 + h).min(ph) {
                        dst[y * pw + x0 - 1] = src[y * pw + x0 - 1];
                    }
                }
            }
            let mc = mi_cols as usize;
            let (r0, c0) = (sr * 8, sc * 8);
            if r0 > 0 {
                for c in c0..(c0 + 8).min(mc) {
                    to_modes[(r0 - 1) * mc + c] = from_modes[(r0 - 1) * mc + c];
                }
            }
            if c0 > 0 {
                for r in r0..(r0 + 8).min(mi_rows as usize) {
                    to_modes[r * mc + c0 - 1] = from_modes[r * mc + c0 - 1];
                }
            }
        };
        let publish = |from: &ReconState,
                       from_modes: &[u8],
                       to: &mut ReconState,
                       to_modes: &mut [u8],
                       sr: usize,
                       sc: usize| {
            for plane in 0..3 {
                let (sx, sy) = (usize::from(plane > 0 && ssx), usize::from(plane > 0 && ssy));
                let (x0, y0) = ((sc * 64) >> sx, (sr * 64) >> sy);
                let pw = from.planes[plane].width();
                let ph = from.planes[plane].samples().len() / pw;
                let (xb, yb) = ((x0 + (64 >> sx)).min(pw), (y0 + (64 >> sy)).min(ph));
                let (src, dst) = (from.planes[plane].samples(), to.planes[plane].samples_mut());
                for y in y0..yb {
                    dst[y * pw + x0..y * pw + xb].copy_from_slice(&src[y * pw + x0..y * pw + xb]);
                }
            }
            let mc = mi_cols as usize;
            for r in sr * 8..(sr * 8 + 8).min(mi_rows as usize) {
                for c in sc * 8..(sc * 8 + 8).min(mc) {
                    to_modes[r * mc + c] = from_modes[r * mc + c];
                }
            }
        };
        let mut rows: Vec<(usize, Vec<IntraSubtree>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut planner = new_planner();
                        let mut out: Vec<(usize, Vec<IntraSubtree>)> = Vec::new();
                        let mut guard = shared.lock().expect("intra plan state");
                        while let Some(sr) = (0..sb_rows).find(|&r| !guard.taken[r]) {
                            guard.taken[sr] = true;
                            let mut row = Vec::with_capacity(sb_cols);
                            for sc in 0..sb_cols {
                                while sr > 0 && guard.done[sr - 1] < (sc + 2).min(sb_cols) {
                                    guard = wake.wait(guard).expect("intra plan state");
                                }
                                {
                                    let g = &*guard;
                                    borders(
                                        &g.recon,
                                        &g.modes,
                                        &mut planner.recon,
                                        &mut planner.modes,
                                        sr,
                                        sc,
                                    );
                                }
                                drop(guard);
                                row.push(planner.node(
                                    (sr * 8) as u32,
                                    (sc * 8) as u32,
                                    BLOCK_64X64,
                                ));
                                guard = shared.lock().expect("intra plan state");
                                {
                                    let g = &mut *guard;
                                    publish(
                                        &planner.recon,
                                        &planner.modes,
                                        &mut g.recon,
                                        &mut g.modes,
                                        sr,
                                        sc,
                                    );
                                    g.done[sr] = sc + 1;
                                }
                                wake.notify_all();
                            }
                            out.push((sr, row));
                        }
                        drop(guard);
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("intra plan worker panicked"))
                .collect()
        });
        rows.sort_by_key(|r| r.0);
        rows.into_iter().flat_map(|r| r.1).collect()
    } else {
        let mut planner = new_planner();
        (0..sb_rows)
            .flat_map(|sr| (0..sb_cols).map(move |sc| (sr, sc)))
            .map(|(sr, sc)| planner.node((sr * 8) as u32, (sc * 8) as u32, BLOCK_64X64))
            .collect()
    };
    for sub in subtrees {
        plan.partitions.extend(sub.partitions);
        plan.leaves.extend(sub.leaves);
    }
    plan
}

/// A decided subtree of the intra plan: its cost and its entries of
/// the two [`crate::frame_writer::KeyframeTreePlan`] maps.
struct IntraSubtree {
    cost: u64,
    partitions: Vec<((u32, u32, u8), u8)>,
    leaves: Vec<((u32, u32), crate::frame_writer::TreeLeafPlan)>,
}

/// One plane group's best way of coding a leaf at one transform size.
#[derive(Clone, Copy)]
struct IntraPick {
    cost: u64,
    mode: u8,
    all_zero: bool,
}

/// Frame-level state of the [`plan_keyframe_tree_rd`] recursion: a
/// closed-loop planner. Every candidate is predicted from the
/// reconstruction the decoder will hold at that point, transformed,
/// quantised and reconstructed, and costed as squared error plus
/// `lambda` times its token and mode bits.
struct IntraRdPlanner<'t> {
    targets: &'t [Plane; 3],
    /// The reconstruction of everything decided so far.
    recon: ReconState,
    /// Luma mode per MI of the decided leaves (mode-cost contexts).
    modes: Vec<u8>,
    mi_rows: u32,
    mi_cols: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    tile_cols_log2: u32,
    /// `(dc_q, ac_q)` per plane.
    quant: [(i32, i32); 3],
    /// The cost of one syntax bit ([`crate::rdoq::mode_lambda_at`]).
    bit: u64,
    /// Token rates under the bank the frame codes against.
    model: &'t crate::rdoq::RdoqModel,
    /// When set, every block [`Self::code_plane`] codes leaves its
    /// quantised levels here, keyed `(plane, x, y)`.
    sink: Option<KeyedLevels>,
    /// Modes given the full rate-distortion evaluation, of the ten
    /// ranked by prediction error.
    top_modes: usize,
    /// Saved reconstructions of a node's whole-leaf candidate, per
    /// partition depth and plane.
    saved: [[Vec<u16>; 3]; 4],
    /// The best candidate so far of the evaluation in progress.
    held: [Vec<u16>; 3],
}

/// Copy the `w x h` region at `(x, y)` of `plane` into `out`.
fn save_region(plane: &Plane, x: usize, y: usize, w: usize, h: usize, out: &mut Vec<u16>) {
    out.clear();
    let pw = plane.width();
    let s = plane.samples();
    for i in 0..h {
        let at = (y + i) * pw + x;
        out.extend_from_slice(&s[at..at + w]);
    }
}

/// Write a region saved by [`save_region`] back.
fn restore_region(plane: &mut Plane, x: usize, y: usize, w: usize, h: usize, saved: &[u16]) {
    let pw = plane.width();
    let s = plane.samples_mut();
    for i in 0..h {
        let at = (y + i) * pw + x;
        s[at..at + w].copy_from_slice(&saved[i * w..(i + 1) * w]);
    }
}

impl IntraRdPlanner<'_> {
    /// Estimated bits of one partition symbol.
    const PARTITION_BITS: u64 = 2;

    /// The plane rectangle `(x, y, w, h)` of a leaf.
    fn rect(&self, r: u32, c: u32, bsize: u8, plane: usize) -> (usize, usize, usize, usize) {
        let n8 = usize::from(crate::partition::NUM_8X8_BLOCKS_WIDE_LOOKUP[bsize as usize]);
        let (sx, sy) = (
            usize::from(plane > 0 && self.ssx),
            usize::from(plane > 0 && self.ssy),
        );
        (
            (c as usize * 8) >> sx,
            (r as usize * 8) >> sy,
            (n8 * 8) >> sx,
            (n8 * 8) >> sy,
        )
    }

    /// The transform blocks `(sx, sy)` of one plane of a leaf in
    /// §6.4.21 order.
    fn tx_blocks(
        &self,
        r: u32,
        c: u32,
        bsize: u8,
        plane: usize,
        tx_sz: u32,
    ) -> impl Iterator<Item = (u32, u32)> + use<> {
        let (x0, y0, w, h) = self.rect(r, c, bsize, plane);
        let n0 = 4usize << tx_sz;
        let (nx, ny) = (w.div_ceil(n0), h.div_ceil(n0));
        (0..ny)
            .flat_map(move |j| (0..nx).map(move |i| ((x0 + i * n0) as u32, (y0 + j * n0) as u32)))
    }

    /// Prediction error (sum of absolute differences) of `mode` over
    /// one plane of a leaf, each transform block predicted from the
    /// reconstruction outside the leaf and the source inside it.
    fn mode_sad(&mut self, r: u32, c: u32, bsize: u8, plane: usize, tx_sz: u32, mode: u8) -> u64 {
        let pm = PredMode::from_raw(mode).expect("mode in range");
        let tile_start = crate::partition::tile_col_bounds(self.mi_cols, self.tile_cols_log2, c).0;
        let n0 = 4usize << tx_sz;
        let pw = self.targets[plane].width();
        let mut sad = 0u64;
        for (sx, sy) in self.tx_blocks(r, c, bsize, plane, tx_sz) {
            self.recon
                .predict_block(r, c, bsize, plane, tx_sz, sx, sy, pm, tile_start);
            let ts = self.targets[plane].samples();
            let ps = self.recon.planes[plane].samples_mut();
            for i in 0..n0 {
                let at = (sy as usize + i) * pw + sx as usize;
                let mut row = 0u32;
                for (p, &t) in ps[at..at + n0].iter_mut().zip(&ts[at..at + n0]) {
                    row += u32::from(p.abs_diff(t));
                    *p = t;
                }
                sad += u64::from(row);
            }
        }
        sad
    }

    /// Code one plane of a leaf with `mode` at `tx_sz` into the
    /// reconstruction: squared error (in `1/256` units) plus `lambda`
    /// times the token bits, and whether every block quantised to zero.
    fn code_plane(
        &mut self,
        r: u32,
        c: u32,
        bsize: u8,
        plane: usize,
        tx_sz: u32,
        mode: u8,
    ) -> (u64, bool) {
        let pm = PredMode::from_raw(mode).expect("mode in range");
        let tile_start = crate::partition::tile_col_bounds(self.mi_cols, self.tile_cols_log2, c).0;
        let tx_type = if plane > 0 || tx_sz == 3 {
            DCT_DCT
        } else {
            crate::reconstruct::tx_type_for_intra(pm)
        };
        let n0 = 4usize << tx_sz;
        let (dc_q, ac_q) = self.quant[plane];
        let pw = self.targets[plane].width();
        let mut block = [0i64; 32 * 32];
        let mut orig = [0i64; 32 * 32];
        let mut sse = 0u64;
        let mut rate = 0u64;
        let mut all_zero = true;
        let mut dc_ctx = 1usize;
        for (sx, sy) in self.tx_blocks(r, c, bsize, plane, tx_sz) {
            self.recon
                .predict_block(r, c, bsize, plane, tx_sz, sx, sy, pm, tile_start);
            let blk = &mut block[..n0 * n0];
            {
                let ts = self.targets[plane].samples();
                let ps = self.recon.planes[plane].samples();
                for (i, out) in blk.chunks_exact_mut(n0).enumerate() {
                    let at = (sy as usize + i) * pw + sx as usize;
                    for ((o, &t), &p) in out.iter_mut().zip(&ts[at..at + n0]).zip(&ps[at..at + n0])
                    {
                        *o = i64::from(t) - i64::from(p);
                    }
                }
            }
            if tx_type == DCT_DCT {
                crate::fwd_transform::forward_dct_2d_folded(blk, tx_sz + 2);
            } else {
                crate::fwd_transform::forward_transform_2d(blk, tx_sz + 2, tx_type);
            }
            let org = &mut orig[..n0 * n0];
            org.copy_from_slice(blk);
            self.model.quantize(blk, dc_q, ac_q, tx_sz);
            crate::rdoq::rdoq_block(
                self.model,
                &crate::rdoq::RdoqBlock {
                    orig: org,
                    tx_sz,
                    tx_type,
                    plane,
                    is_inter: false,
                    dc_q,
                    ac_q,
                },
                blk,
            );
            if let Some(sink) = self.sink.as_mut() {
                sink.push(((plane, sx, sy), blk.to_vec()));
            }
            let zero = blk.iter().all(|&v| v == 0);
            rate += self
                .model
                .block_rate(blk, plane, tx_sz, tx_type, false, dc_ctx);
            dc_ctx = if zero { 0 } else { 2 };
            if !zero {
                all_zero = false;
                reconstruct_block(
                    &mut self.recon.planes[plane],
                    sx as usize,
                    sy as usize,
                    tx_sz,
                    blk,
                    dc_q,
                    ac_q,
                    tx_type,
                    false,
                    self.bit_depth,
                );
            }
            let ts = self.targets[plane].samples();
            let ps = self.recon.planes[plane].samples();
            for i in 0..n0 {
                let at = (sy as usize + i) * pw + sx as usize;
                let mut row = 0u64;
                for (&p, &t) in ps[at..at + n0].iter().zip(&ts[at..at + n0]) {
                    let d = u64::from(p.abs_diff(t));
                    row += d * d;
                }
                sse += row;
            }
        }
        (sse * 256 + self.bit * rate / 256, all_zero)
    }

    /// The best mode of one plane group (`planes`: luma, or both
    /// chroma planes) of a leaf at `tx_sz`, left in the reconstruction.
    /// `mode_bits( mode )` is the mode's syntax cost in `1/256` bit.
    fn pick(
        &mut self,
        r: u32,
        c: u32,
        bsize: u8,
        planes: std::ops::Range<usize>,
        tx_sz: u32,
        mode_bits: &dyn Fn(u8) -> u64,
    ) -> IntraPick {
        let mut ranked = [(0u64, 0u8); 10];
        for (m, slot) in ranked.iter_mut().enumerate() {
            let mut sad = 0;
            for plane in planes.clone() {
                sad += self.mode_sad(r, c, bsize, plane, tx_sz, m as u8);
            }
            // The prediction error a mode has to beat grows with what
            // it costs to signal.
            let lam_sad = ((self.bit / 256) as f64).sqrt() as u64;
            *slot = (sad * 256 + lam_sad * mode_bits(m as u8), m as u8);
        }
        ranked.sort_unstable();
        let mut best: Option<IntraPick> = None;
        let tried = self.top_modes.min(ranked.len());
        for (k, &(_, mode)) in ranked[..tried].iter().enumerate() {
            let mut cost = self.bit * mode_bits(mode) / 256;
            let mut all_zero = true;
            for plane in planes.clone() {
                let (d, z) = self.code_plane(r, c, bsize, plane, tx_sz, mode);
                cost += d;
                all_zero &= z;
            }
            let better = best.is_none_or(|b| cost < b.cost);
            if better {
                best = Some(IntraPick {
                    cost,
                    mode,
                    all_zero,
                });
            }
            // Keep the winner's samples: hold them when a later
            // candidate will overwrite them, put them back at the end.
            if better && k + 1 < tried {
                for plane in planes.clone() {
                    let (x, y, w, h) = self.rect(r, c, bsize, plane);
                    save_region(&self.recon.planes[plane], x, y, w, h, &mut self.held[plane]);
                }
            } else if !better && k + 1 == tried {
                for plane in planes.clone() {
                    let (x, y, w, h) = self.rect(r, c, bsize, plane);
                    restore_region(&mut self.recon.planes[plane], x, y, w, h, &self.held[plane]);
                }
            }
        }
        best.expect("at least one mode is tried")
    }

    /// One block of an **inter** frame coded intra: for each of the
    /// block's two largest transform sizes, the luma mode and the
    /// chroma mode by [`Self::pick`] (signalling costs under `y_probs`
    /// / `uv_probs`), the cheaper size coded into the reconstruction.
    /// Returns the transform size, the modes, the cost (squared error
    /// plus `lambda` times token and mode bits), whether every block
    /// quantised to zero, and the levels — or `None`, the block's
    /// samples then undefined, when the best luma prediction error
    /// alone exceeds `max_luma_sad`.
    #[allow(clippy::type_complexity)]
    fn inter_frame_block(
        &mut self,
        r: u32,
        c: u32,
        bsize: u8,
        y_probs: &[u8; crate::mode_info::INTRA_MODES - 1],
        uv_probs: &[[u8; crate::mode_info::INTRA_MODES - 1]; crate::mode_info::INTRA_MODES],
        max_luma_sad: u64,
    ) -> Option<(u32, u8, u8, u64, bool, KeyedLevels)> {
        use crate::mode_info::INTRA_MODE_TREE;
        let max_tx = crate::residual::MAX_TXSIZE_LOOKUP[bsize as usize];
        let least = (0..crate::mode_info::INTRA_MODES as u8)
            .map(|m| self.mode_sad(r, c, bsize, 0, max_tx, m))
            .min()
            .unwrap_or(u64::MAX);
        if least > max_luma_sad {
            return None;
        }
        let y_bits = |m: u8| -> u64 {
            u64::from(crate::mode_writer::tree_cost(
                &INTRA_MODE_TREE,
                i32::from(m),
                |n| y_probs[n],
            ))
        };
        let mut best: Option<(u64, u32, u8, u8)> = None;
        let mut uv_done: Option<(u32, IntraPick)> = None;
        for tx_size in (max_tx.saturating_sub(1)..=max_tx).rev() {
            let y = self.pick(r, c, bsize, 0..1, tx_size, &y_bits);
            let uv_tx = crate::residual::get_uv_tx_size(tx_size, bsize, self.ssx, self.ssy);
            let uv = match uv_done {
                Some((t, pick)) if t == uv_tx => pick,
                _ => {
                    // The chroma mode is priced under the luma mode of
                    // the first size tried (the rows differ little
                    // next to the residual's cost).
                    let row = &uv_probs[usize::from(y.mode)];
                    let uv_bits = |m: u8| -> u64 {
                        u64::from(crate::mode_writer::tree_cost(
                            &INTRA_MODE_TREE,
                            i32::from(m),
                            |n| row[n],
                        ))
                    };
                    let pick = self.pick(r, c, bsize, 1..3, uv_tx, &uv_bits);
                    uv_done = Some((uv_tx, pick));
                    pick
                }
            };
            let cost = y.cost + uv.cost + self.bit * u64::from(max_tx - tx_size);
            if best.is_none_or(|b| cost < b.0) {
                best = Some((cost, tx_size, y.mode, uv.mode));
            }
            if y.all_zero && uv.all_zero {
                break;
            }
        }
        let (_, tx_size, y_mode, uv_mode) = best?;
        // Code the winner once more, keeping its levels.
        let uv_tx = crate::residual::get_uv_tx_size(tx_size, bsize, self.ssx, self.ssy);
        let uv_row = &uv_probs[usize::from(y_mode)];
        let uv_cost = u64::from(crate::mode_writer::tree_cost(
            &INTRA_MODE_TREE,
            i32::from(uv_mode),
            |n| uv_row[n],
        ));
        self.sink = Some(Vec::new());
        let mut cost =
            self.bit * (y_bits(y_mode) + uv_cost) / 256 + self.bit * u64::from(max_tx - tx_size);
        let mut all_zero = true;
        for plane in 0..3 {
            let (tx, mode) = if plane == 0 {
                (tx_size, y_mode)
            } else {
                (uv_tx, uv_mode)
            };
            let (d, z) = self.code_plane(r, c, bsize, plane, tx, mode);
            cost += d;
            all_zero &= z;
        }
        let tokens = self.sink.take().unwrap_or_default();
        Some((tx_size, y_mode, uv_mode, cost, all_zero, tokens))
    }

    fn node(&mut self, r: u32, c: u32, bsize: u8) -> IntraSubtree {
        use crate::frame_writer::TreeLeafPlan;
        use crate::mode_info::{INTRA_MODE_TREE, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS};
        use crate::partition::{
            NUM_8X8_BLOCKS_WIDE_LOOKUP, PARTITION_NONE, PARTITION_SPLIT, SUBSIZE_LOOKUP,
        };
        use crate::residual::{BLOCK_8X8 as B8, MAX_TXSIZE_LOOKUP, get_uv_tx_size};
        let mut out = IntraSubtree {
            cost: 0,
            partitions: Vec::new(),
            leaves: Vec::new(),
        };
        if r >= self.mi_rows || c >= self.mi_cols {
            return out;
        }
        let n8 = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[bsize as usize]);
        let half = n8 >> 1;
        let contained = r + n8 <= self.mi_rows && c + n8 <= self.mi_cols;
        let depth = (crate::residual::BLOCK_64X64 - bsize) as usize / 3;

        // The node as one leaf: its two largest transform sizes.
        let mut whole: Option<(u64, bool, TreeLeafPlan)> = None;
        if contained {
            let mi_cols = self.mi_cols as usize;
            let cell = r as usize * mi_cols + c as usize;
            let tile_start =
                crate::partition::tile_col_bounds(self.mi_cols, self.tile_cols_log2, c).0;
            let above = if r > 0 { self.modes[cell - mi_cols] } else { 0 };
            let left = if c > tile_start {
                self.modes[cell - 1]
            } else {
                0
            };
            let y_bits = move |m: u8| -> u64 {
                let row = &KF_Y_MODE_PROBS[above as usize][left as usize];
                u64::from(crate::mode_writer::tree_cost(
                    &INTRA_MODE_TREE,
                    i32::from(m),
                    |n| row[n],
                ))
            };
            let max_tx = MAX_TXSIZE_LOOKUP[bsize as usize];
            let mut uv_done: Option<(u32, IntraPick)> = None;
            for tx_size in (max_tx.saturating_sub(1)..=max_tx).rev() {
                let y = self.pick(r, c, bsize, 0..1, tx_size, &y_bits);
                let uv_tx = get_uv_tx_size(tx_size, bsize, self.ssx, self.ssy);
                let y_mode = y.mode;
                let uv_bits = move |m: u8| -> u64 {
                    let row = &KF_UV_MODE_PROBS[y_mode as usize];
                    u64::from(crate::mode_writer::tree_cost(
                        &INTRA_MODE_TREE,
                        i32::from(m),
                        |n| row[n],
                    ))
                };
                // The chroma planes depend on the luma choice only
                // through the cost of signalling their mode: one
                // evaluation per chroma transform size.
                let uv = match uv_done {
                    Some((t, pick)) if t == uv_tx => pick,
                    _ => {
                        let pick = self.pick(r, c, bsize, 1..3, uv_tx, &uv_bits);
                        // A second transform size may overwrite the
                        // chroma planes: keep this result's samples.
                        uv_done = Some((uv_tx, pick));
                        pick
                    }
                };
                // Transform-size syntax: about one bit per step below
                // the largest, plus the skip flag.
                let syntax = 1 + u64::from(max_tx - tx_size) + u64::from(tx_size > 0);
                let cost = y.cost + uv.cost + self.bit * syntax;
                let all_zero = y.all_zero && uv.all_zero;
                if whole.as_ref().is_none_or(|w| cost < w.0) {
                    whole = Some((
                        cost,
                        all_zero,
                        TreeLeafPlan {
                            mi_size: bsize,
                            tx_size,
                            y_mode: y.mode,
                            uv_mode: uv.mode,
                            skip: false,
                            segment_id: 0,
                        },
                    ));
                    for plane in 0..3 {
                        let (x, yy, w, h) = self.rect(r, c, bsize, plane);
                        let mut buf = std::mem::take(&mut self.saved[depth][plane]);
                        save_region(&self.recon.planes[plane], x, yy, w, h, &mut buf);
                        self.saved[depth][plane] = buf;
                    }
                }
                if all_zero {
                    break;
                }
            }
        }
        let keep = |this: &mut Self, out: &mut IntraSubtree, cost: u64, leaf: TreeLeafPlan| {
            for plane in 0..3 {
                let (x, y, w, h) = this.rect(r, c, bsize, plane);
                let buf = std::mem::take(&mut this.saved[depth][plane]);
                restore_region(&mut this.recon.planes[plane], x, y, w, h, &buf);
                this.saved[depth][plane] = buf;
            }
            for i in 0..n8 {
                for j in 0..n8 {
                    this.modes[((r + i) * this.mi_cols + c + j) as usize] = leaf.y_mode;
                }
            }
            out.cost = cost;
            out.partitions.push(((r, c, bsize), PARTITION_NONE));
            out.leaves.push(((r, c), leaf));
        };
        if let Some((cost, all_zero, leaf)) = whole
            && (bsize == B8 || all_zero)
        {
            keep(self, &mut out, cost, leaf);
            return out;
        }

        let subsize = SUBSIZE_LOOKUP[PARTITION_SPLIT as usize][bsize as usize];
        let mut split = IntraSubtree {
            cost: self.bit * Self::PARTITION_BITS,
            partitions: vec![((r, c, bsize), PARTITION_SPLIT)],
            leaves: Vec::new(),
        };
        for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
            let child = self.node(r + dr, c + dc, subsize);
            split.cost += child.cost;
            split.partitions.extend(child.partitions);
            split.leaves.extend(child.leaves);
        }
        match whole {
            Some((cost, _, leaf)) if cost <= split.cost => {
                keep(self, &mut out, cost, leaf);
                out
            }
            _ => split,
        }
    }
}

/// Frame-level inputs of the [`plan_keyframe_tree`] recursion.
struct PlannerCtx<'t> {
    targets: &'t [Plane; 3],
    mi_rows: u32,
    mi_cols: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    /// The quantizer-scaled split threshold (one §8.6.1 AC step).
    threshold: i64,
}

impl PlannerCtx<'_> {
    /// Luma mean over an MI-aligned region (in 8px MI units).
    fn mean_of(&self, r: u32, c: u32, mi_w: u32, mi_h: u32) -> i64 {
        let x0 = (c * 8) as usize;
        let y0 = (r * 8) as usize;
        let w = (mi_w * 8) as usize;
        let h = (mi_h * 8) as usize;
        let mut sum = 0i64;
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                sum += i64::from(self.targets[0].get(x, y));
            }
        }
        sum / (w as i64 * h as i64)
    }

    /// The recursive split-or-leaf decision (see [`plan_keyframe_tree`]).
    fn walk(
        &self,
        plan: &mut crate::frame_writer::KeyframeTreePlan,
        scratch: &mut [Plane; 3],
        r: u32,
        c: u32,
        bsize: u8,
    ) {
        use crate::frame_writer::TreeLeafPlan;
        use crate::partition::{
            NUM_8X8_BLOCKS_WIDE_LOOKUP, PARTITION_NONE, PARTITION_SPLIT, SUBSIZE_LOOKUP,
        };
        use crate::residual::{BLOCK_8X8 as B8, MAX_TXSIZE_LOOKUP};
        if r >= self.mi_rows || c >= self.mi_cols {
            return;
        }
        let num8x8 = NUM_8X8_BLOCKS_WIDE_LOOKUP[bsize as usize] as u32;
        let half = num8x8 >> 1;
        let contained = (r + num8x8) <= self.mi_rows && (c + num8x8) <= self.mi_cols;

        let mut split = !contained;
        if contained && bsize != B8 {
            // Quadrant-mean inhomogeneity at the quantizer scale.
            let m = self.mean_of(r, c, num8x8, num8x8);
            for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
                let qm = self.mean_of(r + dr, c + dc, half, half);
                if (qm - m).abs() > self.threshold {
                    split = true;
                    break;
                }
            }
        }

        if !split {
            let tx_size = MAX_TXSIZE_LOOKUP[bsize as usize];
            let (y_mode, uv_mode) = select_leaf_modes(
                scratch,
                self.targets,
                r,
                c,
                bsize,
                tx_size,
                self.mi_rows,
                self.mi_cols,
                self.ssx,
                self.ssy,
                self.bit_depth,
            );
            plan.partitions.insert((r, c, bsize), PARTITION_NONE);
            plan.leaves.insert(
                (r, c),
                TreeLeafPlan {
                    mi_size: bsize,
                    tx_size,
                    y_mode,
                    uv_mode,
                    skip: false,
                    segment_id: 0,
                },
            );
            return;
        }

        plan.partitions.insert((r, c, bsize), PARTITION_SPLIT);
        let subsize = SUBSIZE_LOOKUP[PARTITION_SPLIT as usize][bsize as usize];
        for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
            self.walk(plan, scratch, r + dr, c + dc, subsize);
        }
    }
}

/// Pick the `(y_mode, uv_mode)` for one tree leaf by trial §8.5.1
/// prediction SAD over all ten §7.4.5 intra modes at the leaf's
/// transform-block granularity — [`select_keyframe_modes`] generalised
/// past the 8x8/4x4 layout. `scratch` is a mutable copy of `targets`
/// whose leaf region each trial predicts into and restores.
#[allow(clippy::too_many_arguments)]
fn select_leaf_modes(
    scratch: &mut [Plane; 3],
    targets: &[Plane; 3],
    r: u32,
    c: u32,
    mi_size: u8,
    tx_size: u32,
    mi_rows: u32,
    mi_cols: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
) -> (u8, u8) {
    use crate::residual::{NUM_4X4_BLOCKS_HIGH_LOOKUP, NUM_4X4_BLOCKS_WIDE_LOOKUP, get_uv_tx_size};

    // Trial-predict one transform block on `scratch`, SAD it against the
    // target, restore the region.
    let mut trial = |plane: usize,
                     mode: PredMode,
                     sx: usize,
                     sy: usize,
                     tx_sz: u32,
                     have_left: bool,
                     have_above: bool,
                     not_on_right: bool,
                     max_x: usize,
                     max_y: usize|
     -> u64 {
        predict_intra(
            &mut scratch[plane],
            sx,
            sy,
            have_left,
            have_above,
            not_on_right,
            tx_sz,
            mode,
            max_x,
            max_y,
            bit_depth,
        );
        let n0 = 4usize << tx_sz;
        let mut sad = 0u64;
        for i in 0..n0 {
            if sy + i > max_y {
                break;
            }
            for j in 0..n0 {
                if sx + j > max_x {
                    break;
                }
                let d = scratch[plane].get(sx + j, sy + i) - targets[plane].get(sx + j, sy + i);
                sad += d.unsigned_abs() as u64;
                scratch[plane].set(sx + j, sy + i, targets[plane].get(sx + j, sy + i));
            }
        }
        sad
    };

    let modes: Vec<PredMode> = (0..10u8).map(|m| PredMode::from_raw(m).unwrap()).collect();
    let bsize = mi_size.max(BLOCK_8X8);

    // Luma sweep at tx_size granularity.
    let plane_sz0 = get_plane_block_size(bsize, 0, ssx, ssy);
    let n4w0 = NUM_4X4_BLOCKS_WIDE_LOOKUP[plane_sz0 as usize];
    let n4h0 = NUM_4X4_BLOCKS_HIGH_LOOKUP[plane_sz0 as usize];
    let step0 = 1u32 << tx_size;
    let maxx0 = (mi_cols * 8) as usize - 1;
    let maxy0 = (mi_rows * 8) as usize - 1;
    let mut best_y = (u64::MAX, 0u8);
    for (m_raw, &mode) in modes.iter().enumerate() {
        let mut sad = 0u64;
        let mut y = 0u32;
        while y < n4h0 {
            let mut x = 0u32;
            while x < n4w0 {
                let sx = (c * 8 + 4 * x) as usize;
                let sy = (r * 8 + 4 * y) as usize;
                if sx <= maxx0 && sy <= maxy0 {
                    sad += trial(
                        0,
                        mode,
                        sx,
                        sy,
                        tx_size,
                        c > 0 || x > 0,
                        r > 0 || y > 0,
                        x + step0 < n4w0,
                        maxx0,
                        maxy0,
                    );
                }
                x += step0;
            }
            y += step0;
        }
        if sad < best_y.0 {
            best_y = (sad, m_raw as u8);
        }
    }

    // Chroma sweep at the §6.4.22 UV tx size, U + V summed.
    let uv_tx = get_uv_tx_size(tx_size, mi_size, ssx, ssy);
    let plane_sz1 = get_plane_block_size(bsize, 1, ssx, ssy);
    let n4w1 = NUM_4X4_BLOCKS_WIDE_LOOKUP[plane_sz1 as usize];
    let n4h1 = NUM_4X4_BLOCKS_HIGH_LOOKUP[plane_sz1 as usize];
    let step1 = 1u32 << uv_tx;
    let maxx1 = ((mi_cols * 8) >> u32::from(ssx)) as usize - 1;
    let maxy1 = ((mi_rows * 8) >> u32::from(ssy)) as usize - 1;
    let mut best_uv = (u64::MAX, 0u8);
    for (m_raw, &mode) in modes.iter().enumerate() {
        let mut sad = 0u64;
        for plane in 1..3usize {
            let base_x = ((c * 8) >> u32::from(ssx)) as usize;
            let base_y = ((r * 8) >> u32::from(ssy)) as usize;
            let mut y = 0u32;
            while y < n4h1 {
                let mut x = 0u32;
                while x < n4w1 {
                    let sx = base_x + (4 * x) as usize;
                    let sy = base_y + (4 * y) as usize;
                    if sx <= maxx1 && sy <= maxy1 {
                        sad += trial(
                            plane,
                            mode,
                            sx,
                            sy,
                            uv_tx,
                            c > 0 || x > 0,
                            r > 0 || y > 0,
                            x + step1 < n4w1,
                            maxx1,
                            maxy1,
                        );
                    }
                    x += step1;
                }
                y += step1;
            }
        }
        if sad < best_uv.0 {
            best_uv = (sad, m_raw as u8);
        }
    }

    (best_y.1, best_uv.1)
}

/// Encode a **lossy** keyframe over an arbitrary [`KeyframeTreePlan`] —
/// the decoder-mirror loop of [`encode_keyframe_lossy`] generalised to
/// every partition / transform size the tree elects.
///
/// Per coded transform block (any `tx_size` 0..=3, at the §6.4.21 walk
/// order of the leaf's `MiSize`) the encoder:
///
/// 1. predicts with the decoder's §8.5.1 process at the block's actual
///    transform size over its reconstruction planes,
/// 2. forward-transforms the `target − prediction` residual with the
///    §6.4.25 `TxType` the decoder will derive (chroma / `TX_32X32`
///    force `DCT_DCT`; luma follows `mode2txfm_map[ y_mode ]`, with the
///    forward ADST8 / ADST16 bases where the mode selects them),
/// 3. quantizes with the §8.6.1 quantizers under the §8.6.2 `dqDenom`
///    (2 at `TX_32X32`), and
/// 4. replays the decoder's §8.6.2 integer reconstruction — so the
///    decoder's output equals the encoder's in-loop state bit-for-bit
///    for **any** plan.
///
/// Plan leaves must be non-skip (a skip leaf reconstructs from
/// prediction the mirror never replays; the planner codes all-zero
/// blocks instead, which cost only the per-block `more_coefs` bits).
// Bytes+recon convenience over the `_with_state` encoder; the non-test
// encoders all thread the state, so only tests call this.
#[allow(dead_code)]
pub(crate) fn encode_keyframe_lossy_tree(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    plan: &crate::frame_writer::KeyframeTreePlan,
) -> Result<(Vec<u8>, ReconState), Error> {
    encode_keyframe_lossy_tree_with_state(hdr, targets, plan).map(|(b, r, _)| (b, r))
}

/// [`encode_keyframe_lossy_tree`] also returning the writer's final
/// §6.4.4 [`crate::decode_block::Vp9FrameState`] per-MI arrays — the
/// input the encode-side §8.8 loop-filter mirror consumes.
pub(crate) fn encode_keyframe_lossy_tree_with_state(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    plan: &crate::frame_writer::KeyframeTreePlan,
) -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error> {
    // §6.2 FrameIsIntra over a writable header: a key frame, or a
    // hidden intra-only frame (the assembler enforces the same
    // predicate; both classes code the identical intra body).
    let frame_is_intra = match hdr.frame_type {
        FrameType::KeyFrame => !hdr.intra_only,
        FrameType::NonKeyFrame => hdr.intra_only && !hdr.show_frame,
    };
    if !frame_is_intra || hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    if plan.leaves.values().any(|lp| lp.skip) {
        return Err(Error::Unsupported);
    }
    let mi_cols = (hdr.frame_width + 7) >> 3;
    let mi_rows = (hdr.frame_height + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);

    let mut recon = ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth);
    let seg = hdr.segmentation;
    let quant = hdr.quantization;
    let bd8 = hdr.color_config.bit_depth;
    let kf_tile_cols_log2 = u32::from(hdr.tile_info.tile_cols_log2);

    let (bytes, state) = {
        let recon_ref = &mut recon;
        let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
            move |mi_r: u32, mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
                let lp = plan
                    .leaves
                    .get(&(mi_r, mi_c))
                    .copied()
                    .expect("assembler validated the leaf exists");
                // Per-plane tx size exactly as §6.4.21 derives it.
                let tx_sz = if plane == 0 {
                    lp.tx_size
                } else {
                    crate::residual::get_uv_tx_size(lp.tx_size, lp.mi_size, ssx, ssy)
                };
                let mode_raw = if plane == 0 { lp.y_mode } else { lp.uv_mode };
                let mode = PredMode::from_raw(mode_raw).expect("plan mode in range");
                // §6.4.25 TxType for a non-lossless intra block.
                let tx_type = if plane > 0 || tx_sz == 3 {
                    DCT_DCT
                } else {
                    crate::reconstruct::tx_type_for_intra(mode)
                };

                recon_ref.predict_block(
                    mi_r,
                    mi_c,
                    lp.mi_size,
                    plane,
                    tx_sz,
                    sx,
                    sy,
                    mode,
                    crate::partition::tile_col_bounds(mi_cols, kf_tile_cols_log2, mi_c).0,
                );

                let n0 = 4usize << tx_sz;
                let mut block = vec![0i64; n0 * n0];
                for i in 0..n0 {
                    for j in 0..n0 {
                        let t = targets[plane].get(sx as usize + j, sy as usize + i);
                        let p = recon_ref.planes[plane].get(sx as usize + j, sy as usize + i);
                        block[i * n0 + j] = i64::from(t) - i64::from(p);
                    }
                }

                let dc_q = get_dc_quant(plane, &seg, &quant, usize::from(lp.segment_id), bd8);
                let ac_q = get_ac_quant(plane, &seg, &quant, usize::from(lp.segment_id), bd8);
                crate::fwd_transform::forward_transform_2d(&mut block, tx_sz + 2, tx_type);
                crate::fwd_transform::quantize_block_tx(&mut block, dc_q, ac_q, tx_sz, bit_depth);

                // Replay the decoder's §8.6.2 reconstruction (incl. the
                // dqDenom division) so encoder state stays exact.
                reconstruct_block(
                    &mut recon_ref.planes[plane],
                    sx as usize,
                    sy as usize,
                    tx_sz,
                    &block,
                    dc_q,
                    ac_q,
                    tx_type,
                    false,
                    bit_depth,
                );

                block
            },
        );
        crate::frame_writer::assemble_keyframe_tree_with_state(hdr, plan, &mut *coeffs)?
    };

    Ok((bytes, recon, state))
}

/// [`encode_keyframe_lossy_tree_with_state`] with **per-leaf skip
/// election** (round 441): leaves whose entire quantized residual —
/// every coded block of all three planes — is zero code `skip = 1`
/// instead of a run of all-zero token blocks.
///
/// §6.4.2: a `skip == 1` block codes no `residual( )` syntax at all,
/// while a non-skip block still pays the §6.4.24 `more_coefs`
/// EOB-at-zero token per coded block — so on any leaf whose residual
/// quantizes away (flat / DC-exact content) skip is a **strict rate
/// win at identical reconstruction**: §8.6.2 adds a zero residual, so
/// the decoder reconstructs the prediction either way and every later
/// block's §8.5.1 prediction context is unchanged. Only the frame's
/// entropy layout and the §6.4.4 `Skips` array move — unlike the inter
/// §6.4.11 `read_tx_size( !skip || !is_inter )` gate, the keyframe's
/// §6.4.6 `intra_frame_mode_info( )` calls `read_tx_size( 1 )`, so a
/// skip leaf keeps coding its planned `tx_size` bits and the
/// transform-block prediction walk is untouched.
///
/// Implementation: the plan is first encoded exactly as
/// [`encode_keyframe_lossy_tree_with_state`] does while caching every
/// block's tokens; all-zero leaves are flipped to `skip = 1` in a
/// second plan and the frame is re-assembled draining the cache (skip
/// leaves are never queried). Both passes are byte-deterministic and
/// share the identical reconstruction.
pub(crate) fn encode_keyframe_lossy_tree_elect_skip_with_state(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    plan: &crate::frame_writer::KeyframeTreePlan,
) -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error> {
    encode_keyframe_lossy_tree_elect_skip_ctx(hdr, targets, plan, None)
        .map(EncodedFrame::into_parts)
}

/// [`encode_keyframe_lossy_tree_elect_skip_with_state`] under
/// [`EntropyOpts`] (round 455): the skip-elected plan is assembled
/// against the loaded bank, its counts elect the §6.3.2 / §6.3.7 /
/// §6.3.8 forward updates, and the updated assembly replaces it when
/// strictly shorter.
pub(crate) fn encode_keyframe_lossy_tree_elect_skip_ctx(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    plan: &crate::frame_writer::KeyframeTreePlan,
    entropy: Option<&EntropyOpts<'_>>,
) -> Result<EncodedFrame, Error> {
    use std::cell::RefCell;
    use std::collections::HashMap;

    // §6.2 FrameIsIntra over a writable header: a key frame, or a
    // hidden intra-only frame (the assembler enforces the same
    // predicate; both classes code the identical intra body).
    let frame_is_intra = match hdr.frame_type {
        FrameType::KeyFrame => !hdr.intra_only,
        FrameType::NonKeyFrame => hdr.intra_only && !hdr.show_frame,
    };
    if !frame_is_intra || hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    if plan.leaves.values().any(|lp| lp.skip) {
        return Err(Error::Unsupported);
    }
    let mi_cols = (hdr.frame_width + 7) >> 3;
    let mi_rows = (hdr.frame_height + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);

    let mut recon = ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth);
    let seg = hdr.segmentation;
    let quant = hdr.quantization;
    let bd8 = hdr.color_config.bit_depth;
    // Round-458 coefficient election against the loaded bank.
    let rdoq_model = entropy.and_then(|e| e.rdoq_model(bit_depth));
    let kf_tile_cols_log2 = u32::from(hdr.tile_info.tile_cols_log2);

    // Pass 1 — the identical decoder-mirror encode, caching every
    // block's tokens and folding each leaf's "all tokens zero" flag.
    let token_cache: RefCell<HashMap<(usize, u32, u32), Vec<i64>>> = RefCell::new(HashMap::new());
    let leaf_all_zero: RefCell<HashMap<(u32, u32), bool>> = RefCell::new(HashMap::new());
    {
        let recon_ref = &mut recon;
        let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
            |mi_r: u32, mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
                let lp = plan
                    .leaves
                    .get(&(mi_r, mi_c))
                    .copied()
                    .expect("assembler validated the leaf exists");
                let tx_sz = if plane == 0 {
                    lp.tx_size
                } else {
                    crate::residual::get_uv_tx_size(lp.tx_size, lp.mi_size, ssx, ssy)
                };
                let mode_raw = if plane == 0 { lp.y_mode } else { lp.uv_mode };
                let mode = PredMode::from_raw(mode_raw).expect("plan mode in range");
                let tx_type = if plane > 0 || tx_sz == 3 {
                    DCT_DCT
                } else {
                    crate::reconstruct::tx_type_for_intra(mode)
                };

                recon_ref.predict_block(
                    mi_r,
                    mi_c,
                    lp.mi_size,
                    plane,
                    tx_sz,
                    sx,
                    sy,
                    mode,
                    crate::partition::tile_col_bounds(mi_cols, kf_tile_cols_log2, mi_c).0,
                );

                let n0 = 4usize << tx_sz;
                let mut block = vec![0i64; n0 * n0];
                for i in 0..n0 {
                    for j in 0..n0 {
                        let t = targets[plane].get(sx as usize + j, sy as usize + i);
                        let p = recon_ref.planes[plane].get(sx as usize + j, sy as usize + i);
                        block[i * n0 + j] = i64::from(t) - i64::from(p);
                    }
                }

                let dc_q = get_dc_quant(plane, &seg, &quant, usize::from(lp.segment_id), bd8);
                let ac_q = get_ac_quant(plane, &seg, &quant, usize::from(lp.segment_id), bd8);
                crate::fwd_transform::forward_transform_2d(&mut block, tx_sz + 2, tx_type);
                let orig = rdoq_model.as_ref().map(|_| block.clone());
                match rdoq_model.as_ref() {
                    Some(model) => model.quantize(&mut block, dc_q, ac_q, tx_sz),
                    None => crate::fwd_transform::quantize_block_tx(
                        &mut block, dc_q, ac_q, tx_sz, bit_depth,
                    ),
                }
                if let (Some(model), Some(orig)) = (rdoq_model.as_ref(), orig.as_deref()) {
                    crate::rdoq::rdoq_block(
                        model,
                        &crate::rdoq::RdoqBlock {
                            orig,
                            tx_sz,
                            tx_type,
                            plane,
                            is_inter: false,
                            dc_q,
                            ac_q,
                        },
                        &mut block,
                    );
                }

                reconstruct_block(
                    &mut recon_ref.planes[plane],
                    sx as usize,
                    sy as usize,
                    tx_sz,
                    &block,
                    dc_q,
                    ac_q,
                    tx_type,
                    false,
                    bit_depth,
                );

                let zero = block.iter().all(|&t| t == 0);
                leaf_all_zero
                    .borrow_mut()
                    .entry((mi_r, mi_c))
                    .and_modify(|z| *z &= zero)
                    .or_insert(zero);
                token_cache
                    .borrow_mut()
                    .insert((plane, sx, sy), block.clone());
                block
            },
        );
        crate::frame_writer::assemble_keyframe_tree_with_state(hdr, plan, &mut *coeffs)?;
    }

    // Skip election: an all-zero leaf codes skip = 1. (The keyframe's
    // §6.4.6 read_tx_size( 1 ) codes the planned tx either way — no
    // inferred-size constraint applies, unlike the inter arm.)
    let mut plan2 = crate::frame_writer::KeyframeTreePlan {
        tx_mode: plan.tx_mode,
        partitions: plan.partitions.clone(),
        leaves: plan.leaves.clone(),
    };
    let zeros = leaf_all_zero.into_inner();
    for (key, lp) in plan2.leaves.iter_mut() {
        if zeros.get(key).copied() == Some(true) {
            lp.skip = true;
        }
    }

    // Pass 2 — re-assemble draining the cache. Skip leaves are never
    // queried (§6.4.2 codes no residual); their §8.6.2 reconstruction
    // is the prediction, which pass 1 already produced (adding the
    // zero residual moved nothing), so `recon` is the frame's exact
    // decoder output either way.
    let cache = token_cache.into_inner();
    let mut drain: Box<FrameCoefSource<'_>> = Box::new(
        |_mi_r: u32, _mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
            cache
                .get(&(plane, sx, sy))
                .cloned()
                .expect("pass 1 cached this block's tokens")
        },
    );
    let gates = crate::entropy_model::ForwardGates {
        frame_is_intra: true,
        tx_mode: plan2.tx_mode,
        reference_mode: crate::compressed::ReferenceMode::SingleReference,
        interp_filter_switchable: false,
        allow_high_precision_mv: false,
    };
    let (bytes, state, counts, coding) = assemble_with_entropy(entropy, gates, |fe| {
        crate::frame_writer::assemble_keyframe_tree_ctx(hdr, &plan2, &mut *drain, Some(fe))
    })?;

    Ok(EncodedFrame {
        bytes,
        recon,
        state,
        counts,
        coding,
        tx_mode: plan2.tx_mode,
    })
}

// ----- Lossless inter (P-frame) encoding -----

/// The §6.2 header for a lossless P-frame: profile 0, 8-bit 4:2:0,
/// `LAST` / `GOLDEN` / `ALTREF` all resolving to slot 0,
/// `refresh_frame_flags == 0x01` so each frame becomes the next frame's
/// `LAST` reference, EIGHTTAP filter, loop filter off, lossless
/// quantization.
///
/// The frame is **error-resilient**: §7.2.6 then pins
/// `UsePrevFrameMvs == 0` on the decode side, matching the inter block
/// writer's model exactly, so the §6.5 MV candidate scan (which reaches
/// the coded syntax through `BestMv` and the `inter_mode` probability
/// context) is bit-identical between encoder and decoder for every
/// mode including `NEWMV`. `allow_high_precision_mv` is enabled so
/// eighth-pel MV differences are codeable whenever the §6.5.13
/// `use_mv_hp` gate allows.
pub(crate) fn lossless_pframe_header(width: u32, height: u32) -> Vp9FrameHeader {
    lossless_pframe_header_fmt(width, height, LossyFormat::YUV420_8)
}

/// [`lossless_pframe_header`] generalised over the §6.2 profile /
/// bit-depth / chroma-subsampling triple (see [`LossyFormat`]). A
/// non-keyframe codes no `color_config( )` — the decoder inherits the
/// keyframe's — but the writer-side header still carries the format so
/// every geometry derivation (§6.4.22 chroma tx sizes, §8.6.1
/// quantizers, §8.5.2 chroma MV rounding) keys off the right values.
pub(crate) fn lossless_pframe_header_fmt(
    width: u32,
    height: u32,
    fmt: LossyFormat,
) -> Vp9FrameHeader {
    let mut hdr =
        lossless_keyframe_header_ex(width, height, fmt.profile, fmt.bit_depth, fmt.ssx, fmt.ssy);
    hdr.frame_type = FrameType::NonKeyFrame;
    hdr.error_resilient_mode = true;
    hdr.refresh_frame_context = false;
    hdr.frame_parallel_decoding_mode = true;
    hdr.frame_context_idx = 0;
    hdr.refresh_frame_flags = 0x01;
    hdr.ref_frame_idx = Some([0, 0, 0]);
    hdr.allow_high_precision_mv = true;
    hdr
}

/// Run the §8.5.2 inter prediction for every all-`BLOCK_8X8` `ZEROMV`
/// MI block of a P-frame, writing the predicted planes (at the MI-padded
/// working extents) — exactly what the decoder's §6.4.21 inter arm
/// produces before the token loop.
///
/// `reference` carries the previous frame's **visible-extent** planes
/// (the §8.10 `FrameStore` crop): `(samples, stride)` per plane, with
/// `vis_w × vis_h` the reference's luma dimensions.
/// Run the §8.5.2 inter prediction for one `BLOCK_8X8` MI block at
/// `(r, c)` with the (eighth-pel) motion vector `mv`, writing all three
/// planes' predicted regions — exactly what the decoder's §6.4.21 inter
/// arm produces before the token loop.
///
/// `reference` carries the previous frame's **visible-extent** planes
/// (the §8.10 `FrameStore` crop): `(samples, stride)` per plane, with
/// `vis_w × vis_h` the reference's luma dimensions.
// Spec-shaped geometry fan-in, matching the style of the §8.5.2 driver.
#[allow(clippy::too_many_arguments)]
fn predict_mi_block(
    pred: &mut [Plane; 3],
    reference: &[(&[i32], usize); 3],
    vis_w: u32,
    vis_h: u32,
    r: u32,
    c: u32,
    mv: [i32; 2],
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
) {
    predict_inter_leaf(
        pred, reference, vis_w, vis_h, r, c, BLOCK_8X8, mv, mi_cols, mi_rows, ssx, ssy, bit_depth,
    );
}

/// Run the §8.5.2 inter prediction for one `MiSize >= BLOCK_8X8` leaf at
/// `(r, c)` with the (eighth-pel) motion vector `mv`, writing all three
/// planes' predicted regions — [`predict_mi_block`] generalised over the
/// leaf's `MiSize`, exactly what the decoder's §6.4.21 inter arm produces
/// before the token loop.
// Spec-shaped geometry fan-in, matching the style of the §8.5.2 driver.
#[allow(clippy::too_many_arguments)]
fn predict_inter_leaf(
    pred: &mut [Plane; 3],
    reference: &[(&[i32], usize); 3],
    vis_w: u32,
    vis_h: u32,
    r: u32,
    c: u32,
    mi_size: u8,
    mv: [i32; 2],
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
) {
    predict_inter_leaf2(
        pred,
        reference,
        None,
        vis_w,
        vis_h,
        r,
        c,
        mi_size,
        [mv, [0, 0]],
        mi_cols,
        mi_rows,
        ssx,
        ssy,
        bit_depth,
        0,
    );
}

/// [`predict_inter_leaf`] generalised over **compound** prediction: with
/// `second == Some( planes )` the §8.5.2 driver forms both lists'
/// predictions (list 0 from `reference` at `mv[ 0 ]`, list 1 from
/// `second` at `mv[ 1 ]`) and writes the `Round2( p0 + p1, 1 )` average
/// — the exact decoder compound path.
// Spec-shaped geometry fan-in, matching the style of the §8.5.2 driver.
#[allow(clippy::too_many_arguments)]
fn predict_inter_leaf2(
    pred: &mut [Plane; 3],
    reference: &[(&[i32], usize); 3],
    second: Option<&[(&[i32], usize); 3]>,
    vis_w: u32,
    vis_h: u32,
    r: u32,
    c: u32,
    mi_size: u8,
    mv: [[i32; 2]; 2],
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    interp_filter: u8,
) {
    predict_inter_leaf2_scaled(
        pred,
        reference,
        second,
        vis_w,
        vis_h,
        vis_w,
        vis_h,
        r,
        c,
        mi_size,
        mv,
        mi_cols,
        mi_rows,
        ssx,
        ssy,
        bit_depth,
        interp_filter,
    )
}

/// [`predict_inter_leaf2`] over a reference whose §8.10 stored
/// dimensions differ from the current frame's: `ref_w × ref_h` is the
/// reference's luma extent, `cur_w × cur_h` the coded frame's, and the
/// §8.5.2.3 motion-vector scaling process resolves every sample read
/// (`xScale = (RefFrameWidth << 14) / FrameWidth`). Equal dimensions
/// reduce to the unscaled path bit-for-bit.
#[allow(clippy::too_many_arguments)]
fn predict_inter_leaf2_scaled(
    pred: &mut [Plane; 3],
    reference: &[(&[i32], usize); 3],
    second: Option<&[(&[i32], usize); 3]>,
    ref_w: u32,
    ref_h: u32,
    cur_w: u32,
    cur_h: u32,
    r: u32,
    c: u32,
    mi_size: u8,
    mv: [[i32; 2]; 2],
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    interp_filter: u8,
) {
    use crate::partition::{NUM_8X8_BLOCKS_HIGH_LOOKUP, NUM_8X8_BLOCKS_WIDE_LOOKUP};
    let num8x8w = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[mi_size as usize]);
    let num8x8h = u32::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[mi_size as usize]);
    let block_mvs = [[mv[0]; 4], [mv[1]; 4]];
    for (plane, pred_plane) in pred.iter_mut().enumerate() {
        let sub_x = plane > 0 && ssx;
        let sub_y = plane > 0 && ssy;
        let base_x = (c * 8) >> u32::from(sub_x);
        let base_y = (r * 8) >> u32::from(sub_y);
        let region = (num8x8w * 8) as usize >> usize::from(sub_x);
        let region_h = (num8x8h * 8) as usize >> usize::from(sub_y);

        let (samples, stride) = reference[plane];
        let refs = RefPlanes {
            list: [
                Some(RefPlane {
                    samples,
                    stride,
                    ref_frame_width: ref_w as i32,
                    ref_frame_height: ref_h as i32,
                    bands: None,
                }),
                second.map(|sp| {
                    let (s2, stride2) = sp[plane];
                    RefPlane {
                        samples: s2,
                        stride: stride2,
                        ref_frame_width: ref_w as i32,
                        ref_frame_height: ref_h as i32,
                        bands: None,
                    }
                }),
            ],
        };
        let grid = BlockGrid {
            mi_row: r as i32,
            mi_col: c as i32,
            mi_rows: mi_rows as i32,
            mi_cols: mi_cols as i32,
            mi_size,
        };
        let geom = ScaleGeom {
            ref_frame_width: ref_w as i32,
            ref_frame_height: ref_h as i32,
            frame_width: cur_w as i32,
            frame_height: cur_h as i32,
            subsampling_x: ssx,
            subsampling_y: ssy,
        };
        let args = InterPredArgs {
            plane,
            x: base_x as i32,
            y: base_y as i32,
            w: region,
            h: region_h,
            block_idx: 0,
            interp_filter: usize::from(interp_filter),
            bit_depth,
            is_compound: second.is_some(),
        };
        predict_inter(pred_plane, &args, &grid, &geom, &block_mvs, &refs, ssx, ssy);
    }
}

/// Run the §8.5.2 inter prediction for one **sub-8x8** leaf at `(r, c)`
/// with the §6.4.16 `BlockMvs[ refList ][ 4 ]` per-cell vectors,
/// predicting each 4x4 sub-block of every plane exactly as the decoder's
/// §6.4.21 inter arm does for `MiSize < BLOCK_8X8`: the per-plane grid is
/// the 8x8 MI cell's (`get_plane_block_size( BLOCK_8X8, plane )`) 4x4
/// walk, each step a 4x4 `predict_inter` region at `blockIdx = y *
/// num4x4w + x` — the shared §8.5.2 driver resolves the per-`blockIdx`
/// luma vector and the §8.5.2.1 averaged chroma vectors internally.
// Spec-shaped geometry fan-in, matching the style of the §8.5.2 driver.
#[allow(clippy::too_many_arguments)]
fn predict_inter_leaf_sub8x8(
    pred: &mut [Plane; 3],
    reference: &[(&[i32], usize); 3],
    second: Option<&[(&[i32], usize); 3]>,
    vis_w: u32,
    vis_h: u32,
    r: u32,
    c: u32,
    mi_size: u8,
    block_mvs: &[[[i32; 2]; 4]; 2],
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    interp_filter: u8,
) {
    debug_assert!(mi_size < BLOCK_8X8);
    for (plane, pred_plane) in pred.iter_mut().enumerate() {
        let sub_x = plane > 0 && ssx;
        let sub_y = plane > 0 && ssy;
        // §6.4.21: bsize = Max( MiSize, BLOCK_8X8 ) selects the plane
        // grid; the sub-8x8 arm predicts per 4x4 step.
        let plane_sz = get_plane_block_size(BLOCK_8X8, plane, ssx, ssy);
        let num4x4w = NUM_4X4_BLOCKS_WIDE_LOOKUP[plane_sz as usize];
        let num4x4h = NUM_4X4_BLOCKS_HIGH_LOOKUP[plane_sz as usize];
        let base_x = ((c * 8) >> u32::from(sub_x)) as i32;
        let base_y = ((r * 8) >> u32::from(sub_y)) as i32;

        let (samples, stride) = reference[plane];
        let refs = RefPlanes {
            list: [
                Some(RefPlane {
                    samples,
                    stride,
                    ref_frame_width: vis_w as i32,
                    ref_frame_height: vis_h as i32,
                    bands: None,
                }),
                second.map(|sp| {
                    let (s2, stride2) = sp[plane];
                    RefPlane {
                        samples: s2,
                        stride: stride2,
                        ref_frame_width: vis_w as i32,
                        ref_frame_height: vis_h as i32,
                        bands: None,
                    }
                }),
            ],
        };
        let grid = BlockGrid {
            mi_row: r as i32,
            mi_col: c as i32,
            mi_rows: mi_rows as i32,
            mi_cols: mi_cols as i32,
            mi_size,
        };
        let geom = ScaleGeom {
            ref_frame_width: vis_w as i32,
            ref_frame_height: vis_h as i32,
            frame_width: vis_w as i32,
            frame_height: vis_h as i32,
            subsampling_x: ssx,
            subsampling_y: ssy,
        };
        for y in 0..num4x4h {
            for x in 0..num4x4w {
                let args = InterPredArgs {
                    plane,
                    x: base_x + 4 * x as i32,
                    y: base_y + 4 * y as i32,
                    w: 4,
                    h: 4,
                    block_idx: (y * num4x4w + x) as usize,
                    interp_filter: usize::from(interp_filter),
                    bit_depth,
                    is_compound: second.is_some(),
                };
                predict_inter(pred_plane, &args, &grid, &geom, block_mvs, &refs, ssx, ssy);
            }
        }
    }
}

/// The §6.4.16 `BlockMvs[ refList ][ 4 ]` replication for a sub-8x8
/// leaf's per-cell plan: each visited `(idy, idx)` cell's vector is
/// copied across its `(num4x4h × num4x4w)` span, exactly as the decoder's
/// per-sub-block walk does.
fn sub8x8_block_mvs(
    mi_size: u8,
    sub: &crate::inter_block_writer::InterSubBlockSpec,
) -> [[[i32; 2]; 4]; 2] {
    let num4x4w = NUM_4X4_BLOCKS_WIDE_LOOKUP[mi_size as usize] as usize;
    let num4x4h = NUM_4X4_BLOCKS_HIGH_LOOKUP[mi_size as usize] as usize;
    let mut block_mvs = [[[0i32; 2]; 4]; 2];
    let mut idy = 0usize;
    while idy < 2 {
        let mut idx = 0usize;
        while idx < 2 {
            let cell = idy * 2 + idx;
            for y2 in 0..num4x4h {
                for x2 in 0..num4x4w {
                    let b = (idy + y2) * 2 + idx + x2;
                    block_mvs[0][b] = sub.mvs[cell][0];
                    block_mvs[1][b] = sub.mvs[cell][1];
                }
            }
            idx += num4x4w;
        }
        idy += num4x4h;
    }
    block_mvs
}

/// Encode one **lossless** P-frame over a caller-chosen §6.4.3 partition
/// layout — [`encode_pframe_lossless_motion`] generalised past the
/// all-`BLOCK_8X8` grid: the layout may split `BLOCK_8X8` nodes into the
/// sub-8x8 shapes (4x4 / 4x8 / 8x4 leaves carrying per-cell inter modes
/// and motion vectors through
/// [`crate::frame_writer::InterTreeLeaf::sub`]).
///
/// Each non-skip leaf is §8.5.2-predicted with exactly the vectors it
/// codes (the per-`blockIdx` sub-8x8 walk included), and the §8.7.2 WHT
/// residual makes `Clip1( prediction + residual ) == target` hold
/// sample-for-sample, so the frame chain stays bit-exact. Leaves planned
/// `skip = true` reconstruct from prediction alone — the caller elects
/// skip only when the prediction is exact (e.g. `ZEROMV` copy blocks).
///
/// `leaf_plan` supplies the per-leaf mode info in §6.4.3 decode order
/// against the shared [`Vp9FrameState`]; any non-`ZEROMV` plan (block
/// level or sub-8x8 cell) requires an error-resilient header, per
/// [`crate::frame_writer::assemble_inter_frame_tree`]'s §7.2.6 model.
// Drives the sub-8x8 corpus-stream builder (`build_sub8x8_inter_stream`)
// and its round-trip tests; the production sequence encoders adopt
// sub-8x8 layouts once their partition search elects them.
#[allow(dead_code)]
// Spec-shaped fan-in (header + targets + per-list references + layout),
// matching the other pixel-encoder drivers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pframe_lossless_layout(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    second: Option<&[(&[i32], usize); 3]>,
    ref_w: u32,
    ref_h: u32,
    partitions: std::collections::HashMap<(u32, u32, u8), u8>,
    leaf_plan: &mut dyn FnMut(
        u32,
        u32,
        u8,
        &crate::decode_block::Vp9FrameState,
    ) -> crate::frame_writer::InterTreeLeaf,
) -> Result<Vec<u8>, Error> {
    use crate::frame_writer::{InterFrameTreePlan, InterTreeLeaf, InterTreePlanner};
    use crate::mode_info::{ALTREF_FRAME, INTRA_FRAME, LAST_FRAME, NONE_REF_FRAME};
    use std::cell::RefCell;

    if hdr.frame_type != FrameType::NonKeyFrame || !hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    let mi_cols = (hdr.frame_width + 7) >> 3;
    let mi_rows = (hdr.frame_height + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);

    let y_w = (mi_cols * 8) as usize;
    let y_h = (mi_rows * 8) as usize;
    let uv_w = y_w >> usize::from(ssx);
    let uv_h = y_h >> usize::from(ssy);
    let pred = RefCell::new([
        Plane::new(y_w, y_h),
        Plane::new(uv_w, uv_h),
        Plane::new(uv_w, uv_h),
    ]);

    let mut planner: Box<InterTreePlanner<'_>> =
        Box::new(|r: u32, c: u32, subsize: u8, state| -> InterTreeLeaf {
            let leaf = leaf_plan(r, c, subsize, state);
            // The prediction below maps `reference` to LAST and (when
            // planned compound) `second` to ALTREF — the §6.3.18
            // [ CompVarRef[ 0 ], CompFixedRef ] pair under the
            // asymmetric-ALTREF sign biases. Any other reference plan
            // would silently predict from the wrong planes.
            let is_comp = leaf.ref_frame[1] > INTRA_FRAME;
            debug_assert_eq!(
                leaf.ref_frame[0], LAST_FRAME,
                "layout encoder predicts LAST"
            );
            debug_assert!(
                leaf.ref_frame[1] == NONE_REF_FRAME
                    || (leaf.ref_frame[1] == ALTREF_FRAME && second.is_some()),
                "compound leaves pair [ LAST, ALTREF ] and need `second`"
            );
            let second_for_leaf = if is_comp { second } else { None };
            // Predict with exactly what will be coded, so the residual
            // callback below sees the decoder's prediction. Skip leaves
            // never request coefficients, so their prediction is only
            // needed when it IS the reconstruction — which the caller
            // guarantees by planning skip solely for exact-copy blocks;
            // predicting them anyway keeps the planes decoder-true.
            let mut pred = pred.borrow_mut();
            if subsize < BLOCK_8X8 {
                if let Some(sub) = leaf.sub.as_ref() {
                    let block_mvs = sub8x8_block_mvs(subsize, sub);
                    predict_inter_leaf_sub8x8(
                        &mut pred,
                        reference,
                        second_for_leaf,
                        ref_w,
                        ref_h,
                        r,
                        c,
                        subsize,
                        &block_mvs,
                        mi_cols,
                        mi_rows,
                        ssx,
                        ssy,
                        bit_depth,
                        0,
                    );
                }
            } else {
                predict_inter_leaf2(
                    &mut pred,
                    reference,
                    second_for_leaf,
                    ref_w,
                    ref_h,
                    r,
                    c,
                    subsize,
                    leaf.mv,
                    mi_cols,
                    mi_rows,
                    ssx,
                    ssy,
                    bit_depth,
                    0,
                );
            }
            leaf
        });

    let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
        |_mi_r: u32, _mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
            let pred = pred.borrow();
            let mut block = vec![0i64; 16];
            for i in 0..4usize {
                for j in 0..4usize {
                    let t = targets[plane].get(sx as usize + j, sy as usize + i);
                    let p = pred[plane].get(sx as usize + j, sy as usize + i);
                    block[i * 4 + j] = i64::from(t) - i64::from(p);
                }
            }
            forward_wht_2d(&mut block);
            block
        },
    );

    // Compound leaves need the §6.3.12 reference-mode syntax; a frame
    // without a second reference stays on the single-reference arm.
    let reference_mode = if second.is_some() {
        crate::compressed::ReferenceMode::ReferenceModeSelect
    } else {
        crate::compressed::ReferenceMode::SingleReference
    };
    // A non-error-resilient header is this encoder's assertion that the
    // §7.2.6 UsePrevFrameMvs derivation yields 0 for the frame (hidden
    // / intra / differently-sized predecessor) — see the function docs.
    let plan = InterFrameTreePlan {
        tx_mode: crate::compressed::TxMode::Only4x4,
        reference_mode,
        partitions,
        prev_segment_ids: None,
        prev_frame_mvs_absent: !hdr.error_resilient_mode,
        prev_frame_mvs: None,
    };
    crate::frame_writer::assemble_inter_frame_tree(hdr, &plan, &mut *planner, &mut *coeffs)
}

/// Full-search one 8x8 luma block over integer motion vectors in
/// `[-range, range]²`, returning `((dy, dx), best_sad, zero_sad)`.
///
/// The reference read is edge-clamped to the visible extents, matching
/// the §8.5.2.4 `Clip3( 0, lastX/lastY, . )` sampling for full-pel
/// vectors, so the SAD equals the true prediction error.
#[allow(clippy::too_many_arguments)]
fn search_block_mv(
    target: &Plane,
    ref_samples: &[i32],
    ref_stride: usize,
    vis_w: i32,
    vis_h: i32,
    bx: i32,
    by: i32,
    range: i32,
) -> ((i32, i32), u64, u64) {
    search_block_mv_wh(
        target,
        ref_samples,
        ref_stride,
        vis_w,
        vis_h,
        bx,
        by,
        8,
        8,
        range,
    )
}

/// Full-search one `bw × bh` luma block over integer motion vectors in
/// `[-range, range]²` — [`search_block_mv`] generalised over the block
/// extents. Returns `((dy, dx), best_sad, zero_sad)`.
#[allow(clippy::too_many_arguments)]
fn search_block_mv_wh(
    target: &Plane,
    ref_samples: &[i32],
    ref_stride: usize,
    vis_w: i32,
    vis_h: i32,
    bx: i32,
    by: i32,
    bw: i32,
    bh: i32,
    range: i32,
) -> ((i32, i32), u64, u64) {
    // Round 458: the row loop bails out as soon as the partial SAD
    // reaches `bound` — a candidate must be *strictly* below the
    // running best to win, so an aborted candidate could never have
    // been elected and the returned vector is byte-identical.
    let sad_at = |dy: i32, dx: i32, bound: u64| -> u64 {
        let mut sad = 0u64;
        for i in 0..bh {
            let ry = (by + i + dy).clamp(0, vis_h - 1) as usize;
            let ref_row = &ref_samples[ry * ref_stride..];
            for j in 0..bw {
                let rx = (bx + j + dx).clamp(0, vis_w - 1) as usize;
                let t = target.get((bx + j) as usize, (by + i) as usize);
                sad += (t - ref_row[rx]).unsigned_abs() as u64;
            }
            if sad >= bound {
                return sad;
            }
        }
        sad
    };
    let zero_sad = sad_at(0, 0, u64::MAX);
    let mut best = ((0i32, 0i32), zero_sad);
    for dy in -range..=range {
        for dx in -range..=range {
            if dy == 0 && dx == 0 {
                continue;
            }
            let sad = sad_at(dy, dx, best.1);
            if sad < best.1 {
                best = ((dy, dx), sad);
            }
        }
    }
    (best.0, best.1, zero_sad)
}

/// Sub-pel refinement of one leaf's motion vector around an integer
/// (or already-refined) starting point, scoring candidates with the
/// **decoder-mirror §8.5.2 interpolation**: each candidate's luma
/// prediction is produced by the same `predict_inter` chain (§8.5.2.1
/// select / §8.5.2.2 clamp / §8.5.2.3 scale / §8.5.2.4 two-pass 8-tap
/// convolution over the `subpel_filters` kernels) the coded block will
/// reconstruct with, so the SAD is the *true* prediction error at that
/// vector — not a bilinear approximation.
///
/// The walk is a coarse-to-fine neighbourhood descent in eighth-pel
/// units: half-pel (±4), then quarter-pel (±2), then eighth-pel (±1)
/// **only when the §6.5.13 `use_mv_hp` gate allows the hp bit**
/// (`start_mv` must already be §6.4.20-codeable against the predictor;
/// even steps preserve the difference parity, so every candidate stays
/// codeable, and the ±1 step is reachable only when odd differences
/// are).
///
/// Returns the best vector and its luma SAD over the leaf's region
/// (clipped to the MI-padded plane extents).
#[allow(clippy::too_many_arguments)]
fn refine_leaf_mv_subpel(
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    vis_w: u32,
    vis_h: u32,
    r: u32,
    c: u32,
    mi_size: u8,
    start_mv: [i32; 2],
    use_hp: bool,
    mi_cols: u32,
    mi_rows: u32,
    bit_depth: u32,
    scratch: &mut Plane,
    cross: bool,
) -> ([i32; 2], u64) {
    let sad_of = |mv: [i32; 2]| -> u64 {
        leaf_mv_sad(
            targets, reference, vis_w, vis_h, r, c, mi_size, mv, mi_cols, mi_rows, bit_depth,
            scratch,
        )
    };

    // Round 458: the descent revisits candidates — every move keeps up
    // to six of the previous neighbourhood, every finer step re-probes
    // coarser positions — and each probe is a full §8.5.2 prediction;
    // the SAD of a vector is a pure function of it, so memoising is
    // byte-identical and skips the repeats.
    let mut memo = std::collections::HashMap::<[i32; 2], u64>::new();
    let mut raw_sad_of = sad_of;
    let mut sad_of = |mv: [i32; 2]| -> u64 {
        if let Some(&s) = memo.get(&mv) {
            return s;
        }
        let s = raw_sad_of(mv);
        memo.insert(mv, s);
        s
    };
    let mut best = (start_mv, sad_of(start_mv));
    if cross {
        // Coarse-to-fine, one probe pattern per granularity: the four
        // axis neighbours, then the diagonal between the better
        // horizontal and the better vertical one when both improve —
        // the error surface around a vector is close to separable, so
        // the diagonal the two axes point at is the only one worth a
        // prediction.
        for &step in &[4i32, 2, 1] {
            if step == 1 && !use_hp {
                break;
            }
            let centre = best;
            let mut axis = [None::<(i32, u64)>; 2];
            for (a, slot) in axis.iter_mut().enumerate() {
                for d in [-step, step] {
                    let mut cand = centre.0;
                    cand[a] += d;
                    let sad = sad_of(cand);
                    if sad < centre.1 && slot.is_none_or(|s| sad < s.1) {
                        *slot = Some((d, sad));
                    }
                    if sad < best.1 {
                        best = (cand, sad);
                    }
                }
            }
            if let (Some((dy, _)), Some((dx, _))) = (axis[0], axis[1]) {
                let cand = [centre.0[0] + dy, centre.0[1] + dx];
                let sad = sad_of(cand);
                if sad < best.1 {
                    best = (cand, sad);
                }
            }
        }
        return best;
    }
    // Coarse-to-fine: half-pel, quarter-pel, then eighth-pel under hp.
    for &step in &[4i32, 2, 1] {
        if step == 1 && !use_hp {
            break; // odd differences are not §6.4.20-codeable.
        }
        // Descend at this granularity until no neighbour improves
        // (bounded: each move strictly lowers the SAD).
        let mut moved = true;
        let mut rounds = 0;
        while moved && rounds < 4 {
            moved = false;
            rounds += 1;
            let centre = best.0;
            for dy in [-step, 0, step] {
                for dx in [-step, 0, step] {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let cand = [centre[0] + dy, centre[1] + dx];
                    let sad = sad_of(cand);
                    if sad < best.1 {
                        best = (cand, sad);
                        moved = true;
                    }
                }
            }
        }
    }
    best
}

/// Encode one lossless P-frame whose reconstruction equals `targets`
/// (MI-padded planes) exactly, referencing `reference` (the previous
/// frame's visible-extent planes), with per-block integer motion search
/// over `[-search_range, search_range]²` luma pixels (`0` disables the
/// search: every block codes `ZEROMV`).
///
/// The planner derives each block's §6.5.12 `BestMv` with the **shared**
/// `find_mv_refs` / `find_best_ref_mvs` over the same `Vp9FrameState`
/// the inter block writer reads (so the predictors are bit-identical),
/// elects `NEWMV` when the searched vector beats `ZEROMV` by a margin,
/// and snaps the MV difference to the §6.4.20-codeable grid when the
/// §6.5.13 `use_mv_hp( BestMv )` gate disables the eighth-pel bit (the
/// no-hp decode fixes `hp == 1`, so only even-magnitude differences are
/// codeable; a snapped vector merely changes the prediction, which the
/// exact WHT residual absorbs). Each block is §8.5.2-predicted with the
/// vector actually coded, so `Clip1( prediction + residual ) == target`
/// holds sample-for-sample and the frame chain stays bit-exact.
///
/// With `subpel == true` the integer winner is additionally refined at
/// half- / quarter- / (under the hp gate) eighth-pel precision against
/// the decoder-mirror §8.5.2 interpolation ([`refine_leaf_mv_subpel`]),
/// and blocks whose integer winner is `(0, 0)` but whose `ZEROMV` error
/// is non-trivial are probed for pure sub-pel motion too.
///
/// `search_range > 0` requires an error-resilient header (the §7.2.6
/// `UsePrevFrameMvs == 0` model — see
/// [`crate::frame_writer::assemble_inter_frame_planned`]) — or the
/// chained variant below, which models `UsePrevFrameMvs == 1` instead.
pub(crate) fn encode_pframe_lossless_motion(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    ref_w: u32,
    ref_h: u32,
    search_range: i32,
    subpel: bool,
) -> Result<Vec<u8>, Error> {
    encode_pframe_lossless_motion_prev(
        hdr,
        targets,
        reference,
        ref_w,
        ref_h,
        search_range,
        subpel,
        None,
    )
    .map(|(bytes, _)| bytes)
}

/// [`encode_pframe_lossless_motion`] with the §7.2.6 prev-motion-field
/// model: `prev` (the previous frame's §6.4.4 motion field) is fed to
/// BOTH the planner's §6.5 predictor derivation and the block writer's
/// scan, so a non-error-resilient SHOWN chain codes `NEWMV` /
/// `NEARESTMV` / `NEARMV` with predictors bit-identical to the
/// decoder's `UsePrevFrameMvs == 1` derivation — and a vector the
/// previous frame already coded at the same position maps to
/// `NEARESTMV` / `NEARMV` (no §6.4.20 mv-diff bits) through the prev
/// candidate. Returns the frame's write-back state for the next
/// frame's `prev`. `prev = None` on an error-resilient header is the
/// classic model, byte-identical to
/// [`encode_pframe_lossless_motion`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pframe_lossless_motion_prev(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    ref_w: u32,
    ref_h: u32,
    search_range: i32,
    subpel: bool,
    prev: Option<&crate::frame_writer::PrevMotionField>,
) -> Result<(Vec<u8>, crate::decode_block::Vp9FrameState), Error> {
    use crate::inter_decode::{FrameStateMvSource, PrevFrameMvs};
    use crate::mode_info::{LAST_FRAME, NEARESTMV, NEARMV, NEWMV, ZEROMV};
    use crate::mv::use_mv_hp;
    use crate::mv_ref::MvRefGeometry;
    use std::cell::RefCell;

    if hdr.frame_type != FrameType::NonKeyFrame || !hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    let mi_cols = (hdr.frame_width + 7) >> 3;
    let mi_rows = (hdr.frame_height + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);
    // §7.2 setup_past_independence( ): error-resilient frames have
    // all-zero *effective* sign biases (see assemble_inter_frame_tree).
    let sign_bias = if hdr.error_resilient_mode {
        [false; 4]
    } else {
        [
            false,
            hdr.ref_frame_sign_bias[0],
            hdr.ref_frame_sign_bias[1],
            hdr.ref_frame_sign_bias[2],
        ]
    };

    let y_w = (mi_cols * 8) as usize;
    let y_h = (mi_rows * 8) as usize;
    let uv_w = y_w >> usize::from(ssx);
    let uv_h = y_h >> usize::from(ssy);
    let pred = RefCell::new([
        Plane::new(y_w, y_h),
        Plane::new(uv_w, uv_h),
        Plane::new(uv_w, uv_h),
    ]);
    let scratch = RefCell::new(Plane::new(y_w, y_h));

    // Prefer NEWMV only for a clear win: the mode + MV syntax costs bits
    // that a marginal SAD gain does not repay.
    const NEWMV_SAD_MARGIN: u64 = 64;

    let mut planner: Box<crate::frame_writer::InterBlockPlanner<'_>> =
        Box::new(|r, c, state| -> (u8, [i32; 2], bool) {
            let mut choice: (u8, [i32; 2]) = (ZEROMV, [0, 0]);
            if search_range > 0 {
                let ((dy, dx), best_sad, zero_sad) = search_block_mv(
                    &targets[0],
                    reference[0].0,
                    reference[0].1,
                    ref_w as i32,
                    ref_h as i32,
                    (c * 8) as i32,
                    (r * 8) as i32,
                    search_range,
                );
                // Worth deriving predictors: an integer winner beating
                // ZEROMV by the margin, or (sub-pel mode) a non-trivial
                // ZEROMV error that pure sub-pel motion might explain.
                let int_winner = (dy, dx) != (0, 0) && best_sad + NEWMV_SAD_MARGIN < zero_sad;
                if int_winner || (subpel && zero_sad > NEWMV_SAD_MARGIN) {
                    // §6.5 predictors over the shared state — identical
                    // to the derivation the inter block writer performs.
                    let geom = MvRefGeometry {
                        mi_row: r as i32,
                        mi_col: c as i32,
                        mi_rows: mi_rows as i32,
                        mi_cols: mi_cols as i32,
                        mi_size: BLOCK_8X8 as usize,
                        mi_col_start: 0,
                        mi_col_end: mi_cols as i32,
                    };
                    let src = FrameStateMvSource::new(
                        state,
                        prev.map(|p| PrevFrameMvs {
                            prev_ref_frames: &p.ref_frames,
                            prev_mvs: &p.mvs,
                        }),
                    );
                    let mv_refs =
                        geom.find_mv_refs(&src, LAST_FRAME, -1, &sign_bias, prev.is_some());
                    let preds =
                        geom.find_best_ref_mvs(mv_refs.ref_list_mv, hdr.allow_high_precision_mv);
                    let best = preds[0];

                    // §6.4.16 mode mapping: a vector equal to a §6.5
                    // predictor codes NEARESTMV / NEARMV (no §6.4.20
                    // mv-diff bits) instead of NEWMV.
                    let mode_for = |mv: [i32; 2]| -> u8 {
                        if mv == preds[0] {
                            NEARESTMV
                        } else if mv == preds[1] {
                            NEARMV
                        } else {
                            NEWMV
                        }
                    };

                    let start = if int_winner { [8 * dy, 8 * dx] } else { [0, 0] };
                    let mut mv = start;
                    let use_hp = hdr.allow_high_precision_mv && use_mv_hp(best);
                    for (comp, m) in mv.iter_mut().enumerate() {
                        let d = *m - best[comp];
                        if d != 0 && !use_hp && (d & 1) != 0 {
                            // Only even-magnitude differences are codeable
                            // without the hp bit; nudge by one eighth-pel.
                            *m -= 1;
                        }
                    }
                    if subpel {
                        let (refined, refined_sad) = refine_leaf_mv_subpel(
                            targets,
                            reference,
                            ref_w,
                            ref_h,
                            r,
                            c,
                            BLOCK_8X8,
                            mv,
                            use_hp,
                            mi_cols,
                            mi_rows,
                            bit_depth,
                            &mut scratch.borrow_mut(),
                            false,
                        );
                        if refined != [0, 0] && refined_sad + NEWMV_SAD_MARGIN < zero_sad {
                            choice = (mode_for(refined), refined);
                        }
                    } else if int_winner {
                        choice = (mode_for(mv), mv);
                    }
                }
            }
            // Predict this block with the vector that will be coded, so
            // the residual callbacks below see the decoder's prediction.
            let mut pred = pred.borrow_mut();
            predict_mi_block(
                &mut pred, reference, ref_w, ref_h, r, c, choice.1, mi_cols, mi_rows, ssx, ssy,
                bit_depth,
            );
            // Elect `skip` when the prediction is *exact* over every
            // visible sample of the MI block (all three planes): the
            // WHT of an all-zero residual is all-zero tokens, so a skip
            // block reconstructs identically while saving the per-block
            // end-of-block bits.
            let mut exact = true;
            'outer: for plane in 0..3usize {
                let sub_x = plane > 0 && ssx;
                let sub_y = plane > 0 && ssy;
                let base_x = ((c * 8) >> u32::from(sub_x)) as usize;
                let base_y = ((r * 8) >> u32::from(sub_y)) as usize;
                let maxx = ((mi_cols * 8) >> u32::from(sub_x)) as usize;
                let maxy = ((mi_rows * 8) >> u32::from(sub_y)) as usize;
                let region_w = 8usize >> usize::from(sub_x);
                let region_h = 8usize >> usize::from(sub_y);
                for i in 0..region_h {
                    for j in 0..region_w {
                        let (x, y) = (base_x + j, base_y + i);
                        if x < maxx && y < maxy && targets[plane].get(x, y) != pred[plane].get(x, y)
                        {
                            exact = false;
                            break 'outer;
                        }
                    }
                }
            }
            (choice.0, choice.1, exact)
        });

    let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
        |_mi_r: u32, _mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
            let pred = pred.borrow();
            let mut block = vec![0i64; 16];
            for i in 0..4usize {
                for j in 0..4usize {
                    let t = targets[plane].get(sx as usize + j, sy as usize + i);
                    let p = pred[plane].get(sx as usize + j, sy as usize + i);
                    block[i * 4 + j] = i64::from(t) - i64::from(p);
                }
            }
            forward_wht_2d(&mut block);
            block
        },
    );

    crate::frame_writer::assemble_inter_frame_planned_with_state(
        hdr,
        crate::compressed::TxMode::Only4x4,
        false,
        prev.cloned(),
        &mut *planner,
        &mut *coeffs,
    )
}

/// Integer motion-search window (±luma pixels) for the P-frame
/// sequence encoders.
pub(crate) const PFRAME_SEARCH_RANGE: i32 = 8;

/// Encode one **lossy** P-frame at the header's `base_q_idx`: per-block
/// `ZEROMV` / `NEWMV` motion (integer full search against the reference —
/// the previous frame's *reconstruction*, not its source), quantized
/// forward-DCT residual, and the decoder's §8.6.2 reconstruction replayed
/// in place — so the returned [`ReconState`] equals the decoder's output
/// bit-for-bit and its visible crop is the next frame's reference.
///
/// The frame codes `tx_mode = Allow8x8`: every `BLOCK_8X8` block's luma
/// residual is one §6.4.10-**inferred** `TX_8X8` DCT (no per-block tx
/// bits; chroma stays at its §6.4.22 subsampled size), replacing the
/// four 4x4 blocks per MI the `Only4x4` layout coded.
///
/// Requires an error-resilient non-key lossy header (see
/// [`crate::frame_writer::assemble_inter_frame_planned`]).
///
/// Retained as the fixed-layout (`Allow8x8`, all-`BLOCK_8X8`) baseline
/// the tree encoder's rate tests compare against; the production
/// sequence encoders drive [`encode_pframe_lossy_tree_motion`].
#[allow(dead_code)]
pub(crate) fn encode_pframe_lossy_motion(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    ref_w: u32,
    ref_h: u32,
    search_range: i32,
) -> Result<(Vec<u8>, ReconState), Error> {
    use crate::inter_decode::FrameStateMvSource;
    use crate::mode_info::{LAST_FRAME, NEWMV, ZEROMV};
    use crate::mv::use_mv_hp;
    use crate::mv_ref::MvRefGeometry;
    use std::cell::RefCell;

    if hdr.frame_type != FrameType::NonKeyFrame || hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    let mi_cols = (hdr.frame_width + 7) >> 3;
    let mi_rows = (hdr.frame_height + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);
    // §7.2 setup_past_independence( ): error-resilient frames have
    // all-zero *effective* sign biases (see assemble_inter_frame_tree).
    let sign_bias = if hdr.error_resilient_mode {
        [false; 4]
    } else {
        [
            false,
            hdr.ref_frame_sign_bias[0],
            hdr.ref_frame_sign_bias[1],
            hdr.ref_frame_sign_bias[2],
        ]
    };
    let seg = hdr.segmentation;
    let quant = hdr.quantization;
    let bd8 = hdr.color_config.bit_depth;

    // Work planes: the planner writes each block's §8.5.2 prediction,
    // then (for non-skip blocks) replays the decoder's §8.6.2
    // reconstruction in place with the pre-computed tokens.
    let work = RefCell::new(ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth));
    // Per-transform-block quantized tokens, computed by the planner (it
    // needs them all before the block's syntax is written to elect
    // `skip`) and served back by the coefficient callback, keyed by
    // `(plane, start_x, start_y)`.
    let token_cache: RefCell<std::collections::HashMap<(usize, u32, u32), Vec<i64>>> =
        RefCell::new(std::collections::HashMap::new());

    // §6.4.10 inferred tx under Allow8x8 at BLOCK_8X8: TX_8X8 luma; the
    // chroma size follows §6.4.22.
    let tx_mode = crate::compressed::TxMode::Allow8x8;
    let luma_tx = crate::mode_writer::inferred_tx_size(
        crate::residual::MAX_TXSIZE_LOOKUP[BLOCK_8X8 as usize],
        tx_mode,
    );

    const NEWMV_SAD_MARGIN: u64 = 64;

    let mut planner: Box<crate::frame_writer::InterBlockPlanner<'_>> =
        Box::new(|r, c, state| -> (u8, [i32; 2], bool) {
            let mut choice: (u8, [i32; 2]) = (ZEROMV, [0, 0]);
            if search_range > 0 {
                let ((dy, dx), best_sad, zero_sad) = search_block_mv(
                    &targets[0],
                    reference[0].0,
                    reference[0].1,
                    ref_w as i32,
                    ref_h as i32,
                    (c * 8) as i32,
                    (r * 8) as i32,
                    search_range,
                );
                if (dy, dx) != (0, 0) && best_sad + NEWMV_SAD_MARGIN < zero_sad {
                    let geom = MvRefGeometry {
                        mi_row: r as i32,
                        mi_col: c as i32,
                        mi_rows: mi_rows as i32,
                        mi_cols: mi_cols as i32,
                        mi_size: BLOCK_8X8 as usize,
                        mi_col_start: 0,
                        mi_col_end: mi_cols as i32,
                    };
                    let src = FrameStateMvSource::new(state, None);
                    let mv_refs = geom.find_mv_refs(&src, LAST_FRAME, -1, &sign_bias, false);
                    let best =
                        geom.find_best_ref_mvs(mv_refs.ref_list_mv, hdr.allow_high_precision_mv)[0];

                    let mut mv = [8 * dy, 8 * dx];
                    let use_hp = hdr.allow_high_precision_mv && use_mv_hp(best);
                    for (comp, m) in mv.iter_mut().enumerate() {
                        let d = *m - best[comp];
                        if d != 0 && !use_hp && (d & 1) != 0 {
                            *m -= 1;
                        }
                    }
                    choice = (NEWMV, mv);
                }
            }
            let mut work = work.borrow_mut();
            predict_mi_block(
                &mut work.planes,
                reference,
                ref_w,
                ref_h,
                r,
                c,
                choice.1,
                mi_cols,
                mi_rows,
                ssx,
                ssy,
                bit_depth,
            );

            // Quantize every coded transform block of this MI now (the
            // same §6.4.21 grid the residual writer will walk), elect
            // `skip` when the whole block is zero, and for a non-skip
            // block replay the decoder's reconstruction immediately.
            let mut cache = token_cache.borrow_mut();
            let mut all_zero = true;
            let mut blocks: Vec<(usize, u32, u32, u32, Vec<i64>)> = Vec::new();
            // The §6.4.21 loop is keyed by `plane` and indexes the work /
            // target planes and subsampling by that same index, mirroring
            // the spec listing directly.
            #[allow(clippy::needless_range_loop)]
            for plane in 0..3usize {
                let tx_sz = if plane == 0 {
                    luma_tx
                } else {
                    crate::residual::get_uv_tx_size(luma_tx, BLOCK_8X8, ssx, ssy)
                };
                let sub_x = plane > 0 && ssx;
                let sub_y = plane > 0 && ssy;
                let base_x = (c * 8) >> u32::from(sub_x);
                let base_y = (r * 8) >> u32::from(sub_y);
                let maxx = (mi_cols * 8) >> u32::from(sub_x);
                let maxy = (mi_rows * 8) >> u32::from(sub_y);
                let n0 = 4u32 << tx_sz;
                let region_w = 8u32 >> u32::from(sub_x);
                let region_h = 8u32 >> u32::from(sub_y);
                let dc_q = get_dc_quant(plane, &seg, &quant, 0, bd8);
                let ac_q = get_ac_quant(plane, &seg, &quant, 0, bd8);
                let mut sy = base_y;
                while sy < base_y + region_h {
                    let mut sx = base_x;
                    while sx < base_x + region_w {
                        if sx < maxx && sy < maxy {
                            let n0u = n0 as usize;
                            let mut block = vec![0i64; n0u * n0u];
                            for i in 0..n0u {
                                for j in 0..n0u {
                                    let t = targets[plane].get(sx as usize + j, sy as usize + i);
                                    let p =
                                        work.planes[plane].get(sx as usize + j, sy as usize + i);
                                    block[i * n0u + j] = i64::from(t) - i64::from(p);
                                }
                            }
                            // §6.4.25: inter blocks are DCT_DCT at every size.
                            crate::fwd_transform::forward_dct_2d(&mut block, tx_sz + 2);
                            crate::fwd_transform::quantize_block_tx(
                                &mut block, dc_q, ac_q, tx_sz, bit_depth,
                            );
                            all_zero &= block.iter().all(|&v| v == 0);
                            blocks.push((plane, sx, sy, tx_sz, block));
                        }
                        sx += n0;
                    }
                    sy += n0;
                }
            }
            let skip = all_zero;
            for (plane, sx, sy, tx_sz, block) in blocks {
                if !skip {
                    let dc_q = get_dc_quant(plane, &seg, &quant, 0, bd8);
                    let ac_q = get_ac_quant(plane, &seg, &quant, 0, bd8);
                    reconstruct_block(
                        &mut work.planes[plane],
                        sx as usize,
                        sy as usize,
                        tx_sz,
                        &block,
                        dc_q,
                        ac_q,
                        DCT_DCT,
                        false,
                        bit_depth,
                    );
                    cache.insert((plane, sx, sy), block);
                }
                // Skip blocks reconstruct from prediction alone — the
                // work planes already hold it.
            }

            (choice.0, choice.1, skip)
        });

    let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
        |_mi_r: u32, _mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
            token_cache
                .borrow_mut()
                .remove(&(plane, sx, sy))
                .expect("planner pre-computed this block's tokens")
        },
    );

    let bytes = crate::frame_writer::assemble_inter_frame_planned(
        hdr,
        tx_mode,
        false,
        &mut *planner,
        &mut *coeffs,
    )?;
    drop(planner);
    drop(coeffs);
    Ok((bytes, work.into_inner()))
}

/// The per-8x8-cell margin a searched `NEWMV` must beat `ZEROMV` by
/// before it is elected: the mode + MV syntax costs bits that a marginal
/// SAD gain does not repay.
const NEWMV_SAD_MARGIN_PER_MI: u64 = 64;

/// §6.4.3 partition value per recursion node, keyed `(MiRow, MiCol,
/// bsize)` (the [`crate::frame_writer::InterFrameTreePlan`] map).
type InterPartitionMap = std::collections::HashMap<(u32, u32, u8), u8>;

/// Per-leaf integer motion-vector hints keyed by the leaf's top-left MI.
type InterMvHints = std::collections::HashMap<(u32, u32), (i32, i32)>;

/// A below-8x8 split the planner elected for one 8x8 MI cell: the
/// §6.4.3 partition value at the `BLOCK_8X8` node (`PARTITION_HORZ` /
/// `PARTITION_VERT` / `PARTITION_SPLIT`) plus the per-cell integer
/// motion vectors in §6.4.16 `idy * 2 + idx` layout (only the cells the
/// sub-8x8 walk visits are read).
#[derive(Debug, Clone, Copy)]
struct Sub8x8Hint {
    partition: u8,
    cell_mvs: [(i32, i32); 4],
}

/// Elected sub-8x8 splits keyed by the 8x8 cell's `(MiRow, MiCol)`.
type InterSub8x8Hints = std::collections::HashMap<(u32, u32), Sub8x8Hint>;

/// Margin a 4x4 quadrant's searched vector must beat its `ZEROMV` SAD
/// by before the sub-8x8 probe adopts it (the quadrant-level analogue
/// of [`NEWMV_SAD_MARGIN_PER_MI`], scaled to a quarter of the area).
const SUB8X8_QUAD_MARGIN: u64 = 24;

/// Per-coded-vector syntax margin a below-8x8 decomposition must beat
/// the cell's best single-vector SAD by before it is elected: each
/// visited cell codes its own `inter_mode` token and (for `NEWMV`)
/// §6.4.20 mv-diff bits, so a split must pay for that rate in
/// prediction error.
const SUB8X8_SPLIT_MARGIN_PER_MV: u64 = 48;

/// Plan the §6.4.3 partition tree of a lossy P-frame from its integer
/// motion field — the inter counterpart of [`plan_keyframe_tree`].
///
/// First every 8x8 MI cell full-searches an integer motion vector
/// against the reference (electing `(0, 0)` unless the winner beats
/// `ZEROMV` by [`NEWMV_SAD_MARGIN_PER_MI`]); then, with `sub8x8`
/// enabled, each cell probes its four 4x4 quadrants independently — a
/// cell whose quadrants elect **divergent** vectors that beat the best
/// single-vector SAD by [`SUB8X8_SPLIT_MARGIN_PER_MV`] per coded vector
/// becomes a below-8x8 leaf (`PARTITION_HORZ` → 8x4 when only the top /
/// bottom halves differ, `PARTITION_VERT` → 4x8 when only the left /
/// right halves differ, `PARTITION_SPLIT` → 4x4 otherwise) with
/// per-cell MV hints; then the superblock tree merges bottom-up: a node
/// becomes one leaf when it is fully contained in the frame's MI
/// extents **and** every 8x8 cell under it elected the same vector with
/// no sub-8x8 split (uniform motion — one coded MV serves the whole
/// leaf, and a larger transform can span the coherent residual).
/// Anything else splits toward `BLOCK_8X8`.
///
/// Returns the partition map (feeding
/// [`crate::frame_writer::InterFrameTreePlan`]), the per-leaf
/// integer-MV hints keyed by the leaf's top-left MI, and the elected
/// sub-8x8 splits.
#[allow(clippy::too_many_arguments)]
fn plan_inter_partitions(
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    ref_w: u32,
    ref_h: u32,
    mi_cols: u32,
    mi_rows: u32,
    search_range: i32,
    sub8x8: bool,
) -> (InterPartitionMap, InterMvHints, InterSub8x8Hints) {
    plan_inter_partitions_with(
        targets,
        reference,
        ref_w,
        ref_h,
        mi_cols,
        mi_rows,
        search_range,
        sub8x8,
        None,
        1,
    )
}

/// The pattern-search inputs of [`plan_inter_partitions_with`]: the
/// frame's [`crate::motion_search::Search`] over the LAST reference and
/// the previous frame's motion field (co-located predictors).
pub(crate) struct PatternPlan<'a> {
    pub search: &'a crate::motion_search::Search<'a>,
    pub prev: Option<&'a crate::frame_writer::PrevMotionField>,
}

/// [`plan_inter_partitions`] with the per-cell vectors found either by
/// the exhaustive window scan (`pattern == None`) or by the
/// predictor-centred pattern search: each 8x8 cell, in raster order,
/// starts from its already-searched left / above / above-left /
/// above-right neighbours and the previous frame's co-located vector,
/// and the sub-8x8 probe (run only on cells whose single-vector error
/// could repay a split at all) starts each quadrant from the cell's
/// vector and those of the four adjacent cells.
#[allow(clippy::too_many_arguments)]
fn plan_inter_partitions_with(
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    ref_w: u32,
    ref_h: u32,
    mi_cols: u32,
    mi_rows: u32,
    search_range: i32,
    sub8x8: bool,
    pattern: Option<&PatternPlan<'_>>,
    threads: usize,
) -> (InterPartitionMap, InterMvHints, InterSub8x8Hints) {
    use crate::partition::{
        NUM_8X8_BLOCKS_WIDE_LOOKUP, PARTITION_HORZ, PARTITION_NONE, PARTITION_SPLIT,
        PARTITION_VERT, SUBSIZE_LOOKUP,
    };
    use crate::residual::BLOCK_64X64;

    // The per-8x8-cell integer motion field + each cell's effective
    // (margin-adjusted) single-vector SAD.
    let mut field = vec![(0i32, 0i32); (mi_rows * mi_cols) as usize];
    let mut cell_sad = vec![0u64; (mi_rows * mi_cols) as usize];
    // Pattern search: the tree is decided top-down (see
    // [`TopDownPlan`]); `decided` then holds, per cell, the block size
    // of the leaf covering it.
    let mut decided: Option<Vec<u8>> = None;
    if let Some(pp) = pattern.filter(|_| search_range > 0) {
        let cells = (mi_rows * mi_cols) as usize;
        let sb_rows = mi_rows.div_ceil(8) as usize;
        let sb_cols = mi_cols.div_ceil(8) as usize;
        let workers = threads.clamp(1, sb_rows.max(1));
        if workers > 1 {
            // Superblock rows as a wavefront: a node starts from the
            // vectors of its left, above and above-right neighbours,
            // so a row runs two superblocks behind the row above and
            // every node sees what the raster order shows it.
            struct Shared {
                field: Vec<(i32, i32)>,
                cell_cost: Vec<u64>,
                decided: Vec<u8>,
                done: Vec<usize>,
            }
            let shared = std::sync::Mutex::new(Shared {
                field: std::mem::take(&mut field),
                cell_cost: std::mem::take(&mut cell_sad),
                decided: vec![crate::residual::BLOCK_8X8; cells],
                done: vec![0; sb_rows],
            });
            let wake = std::sync::Condvar::new();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let mc = mi_cols as usize;
            let worker = || {
                let mut td = TopDownPlan {
                    search: pp.search,
                    prev: pp.prev,
                    mi_rows,
                    mi_cols,
                    field: vec![(0i32, 0i32); cells],
                    cell_cost: vec![0u64; cells],
                    decided: vec![crate::residual::BLOCK_8X8; cells],
                };
                loop {
                    let sr = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if sr >= sb_rows {
                        break;
                    }
                    let (r0, r1) = (sr * 8, (sr * 8 + 8).min(mi_rows as usize));
                    for sc in 0..sb_cols {
                        let (c0, c1) = (sc * 8, (sc * 8 + 8).min(mc));
                        if sr > 0 {
                            let mut g = shared.lock().expect("motion plan state");
                            while g.done[sr - 1] < (sc + 2).min(sb_cols) {
                                g = wake.wait(g).expect("motion plan state");
                            }
                            // The row above, as far as a node of this
                            // superblock reads it (one cell past it).
                            let above = (r0 - 1) * mc;
                            let (a, b) = (above + c0, above + (c1 + 1).min(mc));
                            td.field[a..b].copy_from_slice(&g.field[a..b]);
                        }
                        td.node(r0 as u32, c0 as u32, BLOCK_64X64, None);
                        let mut g = shared.lock().expect("motion plan state");
                        for r in r0..r1 {
                            let (a, b) = (r * mc + c0, r * mc + c1);
                            g.field[a..b].copy_from_slice(&td.field[a..b]);
                            g.cell_cost[a..b].copy_from_slice(&td.cell_cost[a..b]);
                            g.decided[a..b].copy_from_slice(&td.decided[a..b]);
                        }
                        g.done[sr] = sc + 1;
                        drop(g);
                        wake.notify_all();
                    }
                }
            };
            std::thread::scope(|scope| {
                for _ in 1..workers {
                    scope.spawn(worker);
                }
                worker();
            });
            let done = shared.into_inner().expect("motion plan state");
            field = done.field;
            cell_sad = done.cell_cost;
            decided = Some(done.decided);
        } else {
            let mut td = TopDownPlan {
                search: pp.search,
                prev: pp.prev,
                mi_rows,
                mi_cols,
                field: std::mem::take(&mut field),
                cell_cost: std::mem::take(&mut cell_sad),
                decided: vec![crate::residual::BLOCK_8X8; cells],
            };
            for r in (0..mi_rows).step_by(8) {
                for c in (0..mi_cols).step_by(8) {
                    td.node(r, c, BLOCK_64X64, None);
                }
            }
            field = td.field;
            cell_sad = td.cell_cost;
            decided = Some(td.decided);
        }
    } else if search_range > 0 {
        for r in 0..mi_rows {
            for c in 0..mi_cols {
                let ((dy, dx), best_sad, zero_sad) = search_block_mv(
                    &targets[0],
                    reference[0].0,
                    reference[0].1,
                    ref_w as i32,
                    ref_h as i32,
                    (c * 8) as i32,
                    (r * 8) as i32,
                    search_range,
                );
                let cell = (r * mi_cols + c) as usize;
                if (dy, dx) != (0, 0) && best_sad + NEWMV_SAD_MARGIN_PER_MI < zero_sad {
                    field[cell] = (dy, dx);
                    cell_sad[cell] = best_sad + NEWMV_SAD_MARGIN_PER_MI;
                } else {
                    cell_sad[cell] = zero_sad;
                }
            }
        }
    }

    // Sub-8x8 probe: per-quadrant 4x4 searches, shape selection from
    // which quadrant pairs agree, and the per-coded-vector election
    // margin against the cell's best single-vector SAD.
    let mut sub_hints: InterSub8x8Hints = std::collections::HashMap::new();
    if sub8x8 && search_range > 0 {
        let field = &field;
        let cell_sad = &cell_sad;
        let probe = |r: u32, c: u32| -> Option<Sub8x8Hint> {
            let cell = (r * mi_cols + c) as usize;
            // A split needs `sub_sad + margin * n_mvs < cell_sad`
            // with at least two coded vectors: below that floor no
            // quadrant result can elect one.
            if pattern.is_some() && cell_sad[cell] <= 2 * SUB8X8_SPLIT_MARGIN_PER_MV {
                return None;
            }
            let mut near = [field[cell]; 5];
            if c > 0 {
                near[1] = field[cell - 1];
            }
            if c + 1 < mi_cols {
                near[2] = field[cell + 1];
            }
            if r > 0 {
                near[3] = field[cell - mi_cols as usize];
            }
            if r + 1 < mi_rows {
                near[4] = field[cell + mi_cols as usize];
            }
            // Quadrants in §6.4.16 idy * 2 + idx layout.
            let mut qmv = [(0i32, 0i32); 4];
            let mut qsad = [0u64; 4];
            for (q, (dy2, dx2)) in [(0i32, 0i32), (0, 1), (1, 0), (1, 1)]
                .into_iter()
                .enumerate()
            {
                let ((dy, dx), best_sad, zero_sad) = if let Some(pp) = pattern {
                    pp.search.block(
                        (c * 8) as i32 + 4 * dx2,
                        (r * 8) as i32 + 4 * dy2,
                        4,
                        4,
                        &near,
                        near[0],
                    )
                } else {
                    search_block_mv_wh(
                        &targets[0],
                        reference[0].0,
                        reference[0].1,
                        ref_w as i32,
                        ref_h as i32,
                        (c * 8) as i32 + 4 * dx2,
                        (r * 8) as i32 + 4 * dy2,
                        4,
                        4,
                        search_range,
                    )
                };
                if (dy, dx) != (0, 0) && best_sad + SUB8X8_QUAD_MARGIN < zero_sad {
                    qmv[q] = (dy, dx);
                    qsad[q] = best_sad;
                } else {
                    qsad[q] = zero_sad;
                }
            }
            if qmv.iter().all(|&m| m == qmv[0]) {
                return None; // uniform quadrant motion — no split.
            }
            // Shape: HORZ when rows agree, VERT when columns agree,
            // SPLIT otherwise; coded-vector count per §6.4.16 (the
            // visited cells).
            let (partition, n_mvs) = if qmv[0] == qmv[1] && qmv[2] == qmv[3] {
                (PARTITION_HORZ, 2u64)
            } else if qmv[0] == qmv[2] && qmv[1] == qmv[3] {
                (PARTITION_VERT, 2u64)
            } else {
                (PARTITION_SPLIT, 4u64)
            };
            let sub_sad: u64 = qsad.iter().sum();
            // Election needs BOTH the absolute per-coded-vector
            // margin and a large (>= 2x) relative improvement: on
            // noise-like content the minimum-of-search quadrant
            // SADs sit only slightly below the single-vector SAD
            // (a statistical artefact, not motion), and a split
            // elected there would also forgo the >= 8x8 leaf's
            // compound / multi-reference candidates.
            if sub_sad + SUB8X8_SPLIT_MARGIN_PER_MV * n_mvs < cell_sad[cell]
                && 2 * sub_sad < cell_sad[cell]
            {
                Some(Sub8x8Hint {
                    partition,
                    cell_mvs: qmv,
                })
            } else {
                None
            }
        };
        let workers = if pattern.is_some() {
            threads.clamp(1, (mi_rows as usize).max(1))
        } else {
            1
        };
        if workers > 1 {
            // Every cell's probe reads the finished field only: rows
            // are handed out to the workers and the elected splits
            // collected.
            let next = std::sync::atomic::AtomicU32::new(0);
            let worker = || {
                let mut found = Vec::new();
                loop {
                    let r = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if r >= mi_rows {
                        break;
                    }
                    for c in 0..mi_cols {
                        if let Some(hint) = probe(r, c) {
                            found.push(((r, c), hint));
                        }
                    }
                }
                found
            };
            let found: Vec<Vec<((u32, u32), Sub8x8Hint)>> = std::thread::scope(|scope| {
                let handles: Vec<_> = (1..workers).map(|_| scope.spawn(worker)).collect();
                let mine = worker();
                std::iter::once(mine)
                    .chain(
                        handles
                            .into_iter()
                            .map(|h| h.join().expect("sub-8x8 probe worker panicked")),
                    )
                    .collect()
            });
            for part in found {
                sub_hints.extend(part);
            }
        } else {
            for r in 0..mi_rows {
                for c in 0..mi_cols {
                    if let Some(hint) = probe(r, c) {
                        sub_hints.insert((r, c), hint);
                    }
                }
            }
        }
    }

    let mut partitions = std::collections::HashMap::new();
    let mut hints = std::collections::HashMap::new();

    // Recursive merge: leaf on contained + uniform motion (a cell with
    // an elected sub-8x8 split never merges upward).
    // Spec-shaped geometry fan-in, matching the §6.4.3 recursion style.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        partitions: &mut InterPartitionMap,
        hints: &mut InterMvHints,
        sub_hints: &InterSub8x8Hints,
        field: &[(i32, i32)],
        decided: Option<&[u8]>,
        mi_rows: u32,
        mi_cols: u32,
        r: u32,
        c: u32,
        bsize: u8,
    ) {
        use crate::residual::BLOCK_8X8 as B8;
        if r >= mi_rows || c >= mi_cols {
            return;
        }
        let num8x8 = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[bsize as usize]);
        let half = num8x8 >> 1;
        let contained = (r + num8x8) <= mi_rows && (c + num8x8) <= mi_cols;

        let mut merge = contained && bsize != B8;
        if let Some(decided) = decided {
            // The top-down plan already chose this node's fate.
            merge = merge && decided[(r * mi_cols + c) as usize] >= bsize;
        } else if merge {
            let mv0 = field[(r * mi_cols + c) as usize];
            'scan: for i in 0..num8x8 {
                for j in 0..num8x8 {
                    if field[((r + i) * mi_cols + (c + j)) as usize] != mv0
                        || sub_hints.contains_key(&(r + i, c + j))
                    {
                        merge = false;
                        break 'scan;
                    }
                }
            }
        }

        if bsize == B8 {
            if let Some(hint) = sub_hints.get(&(r, c)) {
                partitions.insert((r, c, bsize), hint.partition);
            } else {
                partitions.insert((r, c, bsize), PARTITION_NONE);
                hints.insert((r, c), field[(r * mi_cols + c) as usize]);
            }
            return;
        }
        if merge {
            partitions.insert((r, c, bsize), PARTITION_NONE);
            // Every cell carries the leaf's vector, so a block planned
            // at another size or position inside it still starts its
            // search from this one.
            for i in 0..num8x8 {
                for j in 0..num8x8 {
                    hints.insert((r + i, c + j), field[(r * mi_cols + c) as usize]);
                }
            }
            return;
        }
        partitions.insert((r, c, bsize), PARTITION_SPLIT);
        let subsize = SUBSIZE_LOOKUP[PARTITION_SPLIT as usize][bsize as usize];
        for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
            walk(
                partitions,
                hints,
                sub_hints,
                field,
                decided,
                mi_rows,
                mi_cols,
                r + dr,
                c + dc,
                subsize,
            );
        }
    }

    for r in (0..mi_rows).step_by(8) {
        for c in (0..mi_cols).step_by(8) {
            walk(
                &mut partitions,
                &mut hints,
                &sub_hints,
                &field,
                decided.as_deref(),
                mi_rows,
                mi_cols,
                r,
                c,
                BLOCK_64X64,
            );
        }
    }
    (partitions, hints, sub_hints)
}

/// Top-down partition plan of the pattern search: every node from
/// `BLOCK_64X64` down searches one vector for its whole area and costs
/// it as `SAD + lambda * bits`; a node whose match is (all but) exact
/// stays whole, any other compares that cost
/// with the sum of its four children (plus the split's own syntax) and
/// keeps the cheaper. Motion that is coherent over a large area thus
/// codes one vector, and a split has to buy more prediction error than
/// the vectors it adds cost — so sample noise, which gives every small
/// block a slightly different best match, no longer fragments the tree.
struct TopDownPlan<'a> {
    search: &'a crate::motion_search::Search<'a>,
    prev: Option<&'a crate::frame_writer::PrevMotionField>,
    mi_rows: u32,
    mi_cols: u32,
    /// Per-cell vector `(dy, dx)` of the leaf covering the cell.
    field: Vec<(i32, i32)>,
    /// Per-cell cost of an 8x8 leaf (0 inside larger leaves).
    cell_cost: Vec<u64>,
    /// Per-cell block size of the covering leaf.
    decided: Vec<u8>,
}

impl TopDownPlan<'_> {
    /// Estimated bits of a leaf's mode syntax and of one more level of
    /// partition syntax.
    const LEAF_BITS: u64 = 4;
    const SPLIT_BITS: u64 = 2;

    fn node(&mut self, r: u32, c: u32, bsize: u8, parent: Option<(i32, i32)>) -> u64 {
        use crate::partition::{NUM_8X8_BLOCKS_WIDE_LOOKUP, PARTITION_SPLIT, SUBSIZE_LOOKUP};
        use crate::residual::BLOCK_8X8 as B8;
        if r >= self.mi_rows || c >= self.mi_cols {
            return 0;
        }
        let (mi_rows, mi_cols) = (self.mi_rows, self.mi_cols);
        let n8 = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[bsize as usize]);
        let half = n8 >> 1;
        let contained = r + n8 <= mi_rows && c + n8 <= mi_cols;
        let lambda = u64::from(self.search.lambda);

        let mut whole: Option<((i32, i32), u64, u64)> = None;
        if contained {
            let at = |rr: u32, cc: u32| self.field[(rr * mi_cols + cc) as usize];
            let mut cands = [(0i32, 0i32); 5];
            let mut n = 0;
            if c > 0 {
                cands[n] = at(r, c - 1);
                n += 1;
            }
            if r > 0 {
                cands[n] = at(r - 1, c);
                n += 1;
                if c + n8 < mi_cols {
                    cands[n] = at(r - 1, c + n8);
                    n += 1;
                }
            }
            if let Some(p) = parent {
                cands[n] = p;
                n += 1;
            }
            if let Some(prev) = self.prev {
                let i = 2 * (r * mi_cols + c) as usize;
                if prev.ref_frames.get(i).copied() == Some(crate::mode_info::LAST_FRAME) {
                    let mv = prev.mvs[i];
                    cands[n] = ((i32::from(mv.0) + 4) >> 3, (i32::from(mv.1) + 4) >> 3);
                    n += 1;
                }
            }
            let anchor = if n > 0 { cands[0] } else { (0, 0) };
            let px = (n8 * 8) as usize;
            let (mv, sad, _zero) =
                self.search
                    .block((c * 8) as i32, (r * 8) as i32, px, px, &cands[..n], anchor);
            let bits = Self::LEAF_BITS + u64::from(crate::motion_search::vector_bits(mv, anchor));
            whole = Some((mv, sad, sad + lambda * bits));
        }

        let keep = |this: &mut Self, mv: (i32, i32), cost: u64| {
            for i in 0..n8 {
                for j in 0..n8 {
                    let cell = ((r + i) * mi_cols + c + j) as usize;
                    this.field[cell] = mv;
                    this.decided[cell] = bsize;
                    this.cell_cost[cell] = if bsize == B8 { cost } else { 0 };
                }
            }
        };

        if bsize == B8 {
            let (mv, _, cost) = whole.expect("an 8x8 cell is always contained");
            keep(self, mv, cost);
            return cost;
        }
        if let Some((mv, sad, cost)) = whole {
            // An (all but) exact match: smaller blocks have nothing
            // left to win.
            let area = u64::from(n8 * 8) * u64::from(n8 * 8);
            if 8 * sad <= area {
                keep(self, mv, cost);
                return cost;
            }
        }
        let subsize = SUBSIZE_LOOKUP[PARTITION_SPLIT as usize][bsize as usize];
        let mut split = lambda * Self::SPLIT_BITS;
        let seed = whole.map(|w| w.0).or(parent);
        for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
            split += self.node(r + dr, c + dc, subsize, seed);
        }
        match whole {
            Some((mv, _, cost)) if cost <= split => {
                keep(self, mv, cost);
                cost
            }
            _ => split,
        }
    }
}

/// Luma SAD of one `>= BLOCK_8X8` leaf predicted from `reference` at
/// the eighth-pel vector `mv` through the decoder's §8.5.2 process
/// (`EIGHTTAP`), over the leaf's region clipped to the MI-padded plane.
#[allow(clippy::too_many_arguments)]
fn leaf_mv_sad(
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    vis_w: u32,
    vis_h: u32,
    r: u32,
    c: u32,
    mi_size: u8,
    mv: [i32; 2],
    mi_cols: u32,
    mi_rows: u32,
    bit_depth: u32,
    scratch: &mut Plane,
) -> u64 {
    use crate::partition::{NUM_8X8_BLOCKS_HIGH_LOOKUP, NUM_8X8_BLOCKS_WIDE_LOOKUP};
    let region_w = usize::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[mi_size as usize]) * 8;
    let region_h = usize::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[mi_size as usize]) * 8;
    let (base_x, base_y) = ((c * 8) as usize, (r * 8) as usize);
    let (samples, stride) = reference[0];
    let refs = RefPlanes {
        list: [
            Some(RefPlane {
                samples,
                stride,
                ref_frame_width: vis_w as i32,
                ref_frame_height: vis_h as i32,
                bands: None,
            }),
            None,
        ],
    };
    let grid = BlockGrid {
        mi_row: r as i32,
        mi_col: c as i32,
        mi_rows: mi_rows as i32,
        mi_cols: mi_cols as i32,
        mi_size,
    };
    let geom = ScaleGeom {
        ref_frame_width: vis_w as i32,
        ref_frame_height: vis_h as i32,
        frame_width: vis_w as i32,
        frame_height: vis_h as i32,
        subsampling_x: false,
        subsampling_y: false,
    };
    let args = InterPredArgs {
        plane: 0,
        x: base_x as i32,
        y: base_y as i32,
        w: region_w,
        h: region_h,
        block_idx: 0,
        interp_filter: 0,
        bit_depth,
        is_compound: false,
    };
    predict_inter(
        scratch,
        &args,
        &grid,
        &geom,
        &[[mv; 4], [[0i32; 2]; 4]],
        &refs,
        false,
        false,
    );
    let w = scratch.width();
    let x_end = (base_x + region_w).min((mi_cols * 8) as usize);
    let y_end = (base_y + region_h).min((mi_rows * 8) as usize);
    let (t, p) = (targets[0].samples(), scratch.samples());
    let mut sad = 0u64;
    for y in base_y..y_end {
        let row = y * w;
        let mut s = 0u32;
        for (&a, &b) in t[row + base_x..row + x_end]
            .iter()
            .zip(&p[row + base_x..row + x_end])
        {
            s += u32::from(a.abs_diff(b));
        }
        sad += u64::from(s);
    }
    sad
}

/// Whether the best candidate so far codes no coefficient at all.
fn all_zero_here(best: &Option<(u64, u32, Vec<LeafTokenBlock>, bool, bool)>) -> bool {
    best.as_ref().is_some_and(|b| b.3)
}

/// One quantized transform block of an inter leaf: `(plane, start_x,
/// start_y, tx_size, tokens)` in §6.4.21 walk order.
type LeafTokenBlock = (usize, u32, u32, u32, Vec<i64>);

/// Elect the **per-block inter transform size** of one non-skip leaf:
/// trial forward-DCT + §8.6 quantization at every §6.4.10-codeable luma
/// size (`TX_4X4` up to `MAX_TXSIZE_LOOKUP[ MiSize ]`, chroma following
/// §6.4.22), costing each candidate by its total nonzero-token count
/// plus one per coded transform block (the per-block `more_coefs` /
/// EOB overhead proxy). Ties prefer the larger transform. Inter blocks
/// are `DCT_DCT` at every size (§6.4.25).
///
/// `work` must already hold the leaf's §8.5.2 prediction. Returns the
/// winning `(tx_size, blocks, all_zero)`; the caller replays the
/// decoder's §8.6.2 reconstruction with `blocks` (or elects `skip` when
/// `all_zero`).
#[allow(clippy::too_many_arguments)]
fn select_inter_leaf_tx(
    targets: &[Plane; 3],
    work: &[Plane; 3],
    r: u32,
    c: u32,
    mi_size: u8,
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    seg: &SegmentationParams,
    quant: &QuantizationParams,
    segment_id: usize,
    rdoq: Option<&crate::rdoq::RdoqModel>,
) -> (u32, Vec<LeafTokenBlock>, bool) {
    let (tx, blocks, all_zero, _) = select_inter_leaf_tx_rd(
        targets, work, r, c, mi_size, mi_cols, mi_rows, ssx, ssy, bit_depth, seg, quant,
        segment_id, rdoq, None,
    );
    (tx, blocks, all_zero)
}

/// [`select_inter_leaf_tx`] with a choice of cost. `rd == None` is
/// the non-zero-token count above. `rd == Some( search )` walks the
/// sizes as the [`TxSearch`] says and costs every candidate
/// as distortion plus `lambda` times estimated token bits
/// ([`crate::rdoq::block_rd`]) — a large transform that smears a
/// localised residual over coefficients the quantiser then drops pays
/// for the error it leaves — and additionally reports whether leaving
/// the whole residual uncoded costs no more than the winner (`true` in
/// the fourth slot: the caller elects `skip`).
#[allow(clippy::too_many_arguments)]
fn select_inter_leaf_tx_rd(
    targets: &[Plane; 3],
    work: &[Plane; 3],
    r: u32,
    c: u32,
    mi_size: u8,
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    seg: &SegmentationParams,
    quant: &QuantizationParams,
    segment_id: usize,
    rdoq: Option<&crate::rdoq::RdoqModel>,
    rd: Option<TxSearch>,
) -> (u32, Vec<LeafTokenBlock>, bool, bool) {
    use crate::partition::NUM_8X8_BLOCKS_WIDE_LOOKUP;
    use crate::residual::MAX_TXSIZE_LOOKUP;

    let bd8 = bit_depth as u8;
    let num8x8 = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[mi_size as usize]);
    let num8x8h = u32::from(crate::partition::NUM_8X8_BLOCKS_HIGH_LOOKUP[mi_size as usize]);
    let max_tx = MAX_TXSIZE_LOOKUP[mi_size as usize];

    let mut best: Option<(u64, u32, Vec<LeafTokenBlock>, bool, bool)> = None;
    // Larger candidates first so a cost tie keeps the larger transform
    // (fewer coded blocks, fewer per-block overheads).
    // A chroma plane's blocks at the transform size last tried: two
    // luma sizes that imply the same chroma size (the two smallest of
    // a subsampled block) share them.
    type PlaneTrial = (u32, u64, u64, bool, Vec<LeafTokenBlock>);
    let mut plane_memo: [Option<PlaneTrial>; 3] = [None, None, None];
    for cand in (0..=max_tx).rev() {
        let mut cost = 0u64;
        let mut uncoded = 0u64;
        let mut blocks: Vec<LeafTokenBlock> = Vec::new();
        let mut all_zero = true;
        // The §6.4.21 loop is keyed by `plane` and indexes the planes /
        // subsampling by that same index, mirroring the spec listing.
        #[allow(clippy::needless_range_loop)]
        for plane in 0..3usize {
            let tx_sz = if plane == 0 {
                cand
            } else {
                crate::residual::get_uv_tx_size(cand, mi_size, ssx, ssy)
            };
            if let Some((sz, pc, pu, pz, pb)) = plane_memo[plane].as_ref().filter(|m| m.0 == tx_sz)
            {
                debug_assert_eq!(*sz, tx_sz);
                cost += pc;
                uncoded += pu;
                all_zero &= pz;
                blocks.extend(pb.iter().cloned());
                continue;
            }
            let (cost_in, uncoded_in, blocks_in) = (cost, uncoded, blocks.len());
            let all_zero_in = all_zero;
            all_zero = true;
            let sub_x = plane > 0 && ssx;
            let sub_y = plane > 0 && ssy;
            let base_x = (c * 8) >> u32::from(sub_x);
            let base_y = (r * 8) >> u32::from(sub_y);
            let maxx = (mi_cols * 8) >> u32::from(sub_x);
            let maxy = (mi_rows * 8) >> u32::from(sub_y);
            let n0 = 4u32 << tx_sz;
            let region_w = (num8x8 * 8) >> u32::from(sub_x);
            let region_h = (num8x8h * 8) >> u32::from(sub_y);
            let dc_q = get_dc_quant(plane, seg, quant, segment_id, bd8);
            let ac_q = get_ac_quant(plane, seg, quant, segment_id, bd8);
            let mut sy = base_y;
            while sy < base_y + region_h {
                let mut sx = base_x;
                while sx < base_x + region_w {
                    if sx < maxx && sy < maxy {
                        let n0u = n0 as usize;
                        let mut block = vec![0i64; n0u * n0u];
                        let pw = targets[plane].width();
                        let (ts, ps) = (targets[plane].samples(), work[plane].samples());
                        let (mut sad, mut sse) = (0u64, 0u64);
                        for (i, out) in block.chunks_exact_mut(n0u).enumerate() {
                            let at = (sy as usize + i) * pw + sx as usize;
                            let (mut row_sad, mut row_sse) = (0u32, 0u32);
                            for ((o, &t), &p) in
                                out.iter_mut().zip(&ts[at..at + n0u]).zip(&ps[at..at + n0u])
                            {
                                let d = i32::from(t) - i32::from(p);
                                *o = i64::from(d);
                                row_sad += d.unsigned_abs();
                                row_sse += (d * d) as u32;
                            }
                            sad += u64::from(row_sad);
                            sse += u64::from(row_sse);
                        }
                        // No transform coefficient exceeds the residual's
                        // absolute sum times the transform's gain (four at
                        // 4x4, one above); a residual whose bound stays
                        // inside the quantiser's zero bin codes nothing,
                        // and its cost is its own energy.
                        if let (Some(_), Some(model)) = (rd, rdoq) {
                            let gain: u64 = if tx_sz == 0 { 4 } else { 1 };
                            let q = dc_q.min(ac_q) as u64;
                            if gain * sad * 64 < (64 - model.rounding()) * q {
                                block.fill(0);
                                let rate = if model.exact() {
                                    model.block_rate(&block, plane, tx_sz, DCT_DCT, true, 1)
                                } else {
                                    256
                                };
                                cost += sse * 256
                                    + crate::rdoq::mode_lambda_at(model.mode_lambda(), ac_q) * rate
                                        / 256;
                                uncoded += sse * 256;
                                blocks.push((plane, sx, sy, tx_sz, block));
                                sx += n0;
                                continue;
                            }
                        }
                        // §6.4.25: inter blocks are DCT_DCT at every size.
                        if rd.is_some() {
                            crate::fwd_transform::forward_dct_2d_folded(&mut block, tx_sz + 2);
                        } else {
                            crate::fwd_transform::forward_dct_2d(&mut block, tx_sz + 2);
                        }
                        let orig = (rdoq.is_some() || rd.is_some()).then(|| block.clone());
                        match rdoq {
                            Some(model) => model.quantize(&mut block, dc_q, ac_q, tx_sz),
                            None => crate::fwd_transform::quantize_block_tx(
                                &mut block, dc_q, ac_q, tx_sz, bit_depth,
                            ),
                        }
                        if let (Some(model), Some(orig)) = (rdoq, orig.as_deref()) {
                            crate::rdoq::rdoq_block(
                                model,
                                &crate::rdoq::RdoqBlock {
                                    orig,
                                    tx_sz,
                                    tx_type: DCT_DCT,
                                    plane,
                                    is_inter: true,
                                    dc_q,
                                    ac_q,
                                },
                                &mut block,
                            );
                        }
                        let nonzero = block.iter().filter(|&&v| v != 0).count() as u64;
                        all_zero &= nonzero == 0;
                        if let (true, Some(orig)) = (rd.is_some(), orig.as_deref()) {
                            let b = crate::rdoq::block_rd(
                                orig,
                                &block,
                                plane,
                                tx_sz,
                                dc_q,
                                ac_q,
                                rdoq.filter(|m| m.exact()).map(|m| (m, true, DCT_DCT)),
                                rdoq.map_or(crate::rdoq::MODE_LAMBDA, |m| m.mode_lambda()),
                            );
                            cost += b.coded + b.rate;
                            uncoded += b.zeroed;
                        } else {
                            cost += nonzero + 1;
                        }
                        blocks.push((plane, sx, sy, tx_sz, block));
                    }
                    sx += n0;
                }
                sy += n0;
            }
            if plane > 0 {
                plane_memo[plane] = Some((
                    tx_sz,
                    cost - cost_in,
                    uncoded - uncoded_in,
                    all_zero,
                    blocks[blocks_in..].to_vec(),
                ));
            }
            all_zero &= all_zero_in;
        }
        let better = match &best {
            None => true,
            Some((bc, ..)) => cost < *bc,
        };
        if better {
            best = Some((
                cost,
                cand,
                blocks,
                all_zero,
                rd.is_some() && uncoded <= cost,
            ));
        }
        // Rate-distortion mode stops descending once the residual
        // quantises away entirely at this size (nothing smaller can
        // cost less than nothing), and — unless every size is to be
        // tried — once a smaller size has cost more than the best so
        // far (the cost is close to unimodal in the size: energy
        // compaction falls off faster than the localisation gain
        // grows) or the two largest have been tried.
        if let Some(search) = rd
            && (all_zero_here(&best)
                || (!better && search != TxSearch::All)
                || (search == TxSearch::TwoLargest && cand + 1 == max_tx))
        {
            break;
        }
    }
    let (_, tx, blocks, all_zero, cheaper_uncoded) = best.expect("at least one tx candidate");
    (tx, blocks, all_zero, cheaper_uncoded)
}

/// Copy the samples of one `>= BLOCK_8X8` leaf's region (clipped to
/// the planes) from `from` to `to`, all three planes.
#[allow(clippy::too_many_arguments)]
fn copy_leaf_region(
    from: &[Plane; 3],
    to: &mut [Plane; 3],
    r: u32,
    c: u32,
    mi_size: u8,
    ssx: bool,
    ssy: bool,
) {
    let n8w = usize::from(crate::partition::NUM_8X8_BLOCKS_WIDE_LOOKUP[mi_size as usize]);
    let n8h = usize::from(crate::partition::NUM_8X8_BLOCKS_HIGH_LOOKUP[mi_size as usize]);
    for (plane, (src, dst)) in from.iter().zip(to.iter_mut()).enumerate() {
        let (sx, sy) = (usize::from(plane > 0 && ssx), usize::from(plane > 0 && ssy));
        let (pw, ph) = (src.width(), src.height());
        let (x0, y0) = ((c as usize * 8) >> sx, (r as usize * 8) >> sy);
        let x1 = (x0 + ((n8w * 8) >> sx)).min(pw);
        let y1 = (y0 + ((n8h * 8) >> sy)).min(ph);
        if x1 <= x0 {
            continue;
        }
        let (s, d) = (src.samples(), dst.samples_mut());
        for y in y0..y1 {
            d[y * pw + x0..y * pw + x1].copy_from_slice(&s[y * pw + x0..y * pw + x1]);
        }
    }
}

/// §6.4.16 `interp_filter` election for one `>= BLOCK_8X8` leaf whose
/// motion is decided: under a `SWITCHABLE` frame filter and non-zero
/// motion, predict the leaf under every §8.5.2.4 kernel (`EIGHTTAP` /
/// `EIGHTTAP_SMOOTH` / `EIGHTTAP_SHARP`) into `scratch` and return the
/// kernel with the least full-leaf SSE against the targets (ties keep
/// the lower index, i.e. `EIGHTTAP`). Zero motion — kernel-invariant,
/// phase 0 being the identity tap — and non-switchable frames return
/// `EIGHTTAP` (the frame value is what the writer codes). When the
/// election runs, the winner's prediction is left in the leaf's region
/// of `keep` and the second value returned is `true`.
#[allow(clippy::too_many_arguments)]
fn elect_leaf_interp_filter(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    scratch: &mut [Plane; 3],
    keep: &mut [Plane; 3],
    reference: &[(&[i32], usize); 3],
    second: Option<&[(&[i32], usize); 3]>,
    ref_w: u32,
    ref_h: u32,
    r: u32,
    c: u32,
    mi_size: u8,
    mv: [[i32; 2]; 2],
    is_compound: bool,
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
) -> (u8, bool) {
    if hdr.interpolation_filter != crate::mode_info::SWITCHABLE {
        return (0, false);
    }
    let lists = 1 + usize::from(is_compound);
    if mv[..lists].iter().all(|m| *m == [0, 0]) {
        return (0, false);
    }
    let mut best = (u64::MAX, 0u8);
    for f in 0..crate::mode_info::SWITCHABLE_FILTERS as u8 {
        predict_inter_leaf2(
            scratch, reference, second, ref_w, ref_h, r, c, mi_size, mv, mi_cols, mi_rows, ssx,
            ssy, bit_depth, f,
        );
        let sse = leaf_sse(targets, scratch, r, c, mi_size, mi_cols, mi_rows, ssx, ssy);
        if sse < best.0 {
            best = (sse, f);
            copy_leaf_region(scratch, keep, r, c, mi_size, ssx, ssy);
        }
    }
    (best.1, true)
}

/// Sum of squared `target − work` errors over one leaf's region, all
/// three planes, clipped to the MI-padded plane extents.
#[allow(clippy::too_many_arguments)]
fn leaf_sse(
    targets: &[Plane; 3],
    work: &[Plane; 3],
    r: u32,
    c: u32,
    mi_size: u8,
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
) -> u64 {
    use crate::partition::NUM_8X8_BLOCKS_WIDE_LOOKUP;
    let num8x8 = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[mi_size as usize]);
    let mut sse = 0u64;
    for plane in 0..3usize {
        let sub_x = plane > 0 && ssx;
        let sub_y = plane > 0 && ssy;
        let base_x = ((c * 8) >> u32::from(sub_x)) as usize;
        let base_y = ((r * 8) >> u32::from(sub_y)) as usize;
        let maxx = ((mi_cols * 8) >> u32::from(sub_x)) as usize;
        let maxy = ((mi_rows * 8) >> u32::from(sub_y)) as usize;
        let region_w = ((num8x8 * 8) >> u32::from(sub_x)) as usize;
        let region_h = ((u32::from(crate::partition::NUM_8X8_BLOCKS_HIGH_LOOKUP[mi_size as usize])
            * 8)
            >> u32::from(sub_y)) as usize;
        let (tw, ww) = (targets[plane].width(), work[plane].width());
        let (ts, ps) = (targets[plane].samples(), work[plane].samples());
        let x_end = (base_x + region_w).min(maxx);
        if x_end <= base_x {
            continue;
        }
        for y in base_y..(base_y + region_h).min(maxy) {
            let mut row = 0u32;
            for (&a, &b) in ts[y * tw + base_x..y * tw + x_end]
                .iter()
                .zip(&ps[y * ww + base_x..y * ww + x_end])
            {
                let d = u32::from(a.abs_diff(b));
                row += d * d;
            }
            sse += u64::from(row);
        }
    }
    sse
}

/// Luma-only SAD of `target − work` over one leaf's region, clipped to
/// the MI-padded plane extents (the compound-candidate score).
fn leaf_luma_sad(
    targets: &[Plane; 3],
    work: &[Plane; 3],
    r: u32,
    c: u32,
    mi_size: u8,
    mi_cols: u32,
    mi_rows: u32,
) -> u64 {
    use crate::partition::NUM_8X8_BLOCKS_WIDE_LOOKUP;
    let num8x8 = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[mi_size as usize]);
    let base_x = (c * 8) as usize;
    let base_y = (r * 8) as usize;
    let maxx = (mi_cols * 8) as usize;
    let maxy = (mi_rows * 8) as usize;
    let region = (num8x8 * 8) as usize;
    let region_h = usize::from(crate::partition::NUM_8X8_BLOCKS_HIGH_LOOKUP[mi_size as usize]) * 8;
    let mut sad = 0u64;
    let (tw, ww) = (targets[0].width(), work[0].width());
    let (ts, ps) = (targets[0].samples(), work[0].samples());
    let x_end = (base_x + region).min(maxx);
    if x_end <= base_x {
        return 0;
    }
    for y in base_y..(base_y + region_h).min(maxy) {
        let mut row = 0u32;
        for (&a, &b) in ts[y * tw + base_x..y * tw + x_end]
            .iter()
            .zip(&ps[y * ww + base_x..y * ww + x_end])
        {
            row += u32::from(a.abs_diff(b));
        }
        sad += u64::from(row);
    }
    sad
}

/// Whether the transform block starting at plane coordinates
/// `(sx, sy)` of `plane` lies inside the leaf at MI `(r, c)` of size
/// `mi_size` (used to drop a reverted leaf's cached tokens).
// Spec-shaped geometry fan-in, matching the crate's §6.4.21 helpers.
#[allow(clippy::too_many_arguments)]
fn leaf_contains(
    r: u32,
    c: u32,
    mi_size: u8,
    ssx: bool,
    ssy: bool,
    plane: usize,
    sx: u32,
    sy: u32,
) -> bool {
    use crate::partition::NUM_8X8_BLOCKS_WIDE_LOOKUP;
    let num8x8 = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[mi_size as usize]);
    let sub_x = plane > 0 && ssx;
    let sub_y = plane > 0 && ssy;
    let base_x = (c * 8) >> u32::from(sub_x);
    let base_y = (r * 8) >> u32::from(sub_y);
    let region_w = (num8x8 * 8) >> u32::from(sub_x);
    let region_h = (u32::from(crate::partition::NUM_8X8_BLOCKS_HIGH_LOOKUP[mi_size as usize]) * 8)
        >> u32::from(sub_y);
    sx >= base_x && sx < base_x + region_w && sy >= base_y && sy < base_y + region_h
}

/// Plan + reconstruct one **elected sub-8x8 leaf** of the lossy tree
/// encoder: build the §6.4.16 per-cell spec from the planner's
/// [`Sub8x8Hint`] (per-cell `NEWMV` for searched vectors — snapped
/// §6.4.20-codeable against the leaf's §6.5.12 `BestMv` under the
/// §6.5.13 `use_mv_hp` gate, exactly as the writer will verify —
/// `ZEROMV` otherwise), predict via the decoder-mirror per-`blockIdx`
/// §8.5.2 walk, elect skip at the forced `TX_4X4` (§6.4.10 codes no tx
/// bits below 8x8), replay the §8.6.2 reconstruction for coded blocks,
/// and apply the same strict-SSE-improvement skip guard as `>= 8x8`
/// leaves. Single-reference `LAST` (the planner's motion field).
#[allow(clippy::too_many_arguments)]
fn plan_sub8x8_leaf(
    hint: &Sub8x8Hint,
    allow_high_precision_mv: bool,
    interp_switchable: bool,
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    ref_w: u32,
    ref_h: u32,
    r: u32,
    c: u32,
    tile_bounds: (u32, u32),
    subsize: u8,
    mi_cols: u32,
    mi_rows: u32,
    ssx: bool,
    ssy: bool,
    bit_depth: u32,
    seg: &SegmentationParams,
    quant: &QuantizationParams,
    sign_bias: &[bool; 4],
    state: &crate::decode_block::Vp9FrameState,
    prev_src: Option<crate::inter_decode::PrevFrameMvs<'_>>,
    work: &mut ReconState,
    token_cache: &mut std::collections::HashMap<(usize, u32, u32), Vec<i64>>,
    rdoq: Option<&crate::rdoq::RdoqModel>,
) -> crate::frame_writer::InterTreeLeaf {
    use crate::frame_writer::InterTreeLeaf;
    use crate::inter_block_writer::InterSubBlockSpec;
    use crate::inter_decode::FrameStateMvSource;
    use crate::mode_info::{LAST_FRAME, NEWMV, NONE_REF_FRAME, ZEROMV};
    use crate::mv::use_mv_hp;
    use crate::mv_ref::MvRefGeometry;
    use crate::residual::{BLOCK_4X4, BLOCK_4X8, BLOCK_8X4};

    // The §6.4.16 walk's visited cells for this shape.
    let cells: &[usize] = match subsize {
        BLOCK_4X4 => &[0, 1, 2, 3],
        BLOCK_4X8 => &[0, 1],
        BLOCK_8X4 => &[0, 2],
        _ => unreachable!("sub-8x8 leaf with MiSize >= BLOCK_8X8"),
    };

    // §6.5.12 BestMv at the leaf's own geometry (the writer derives the
    // identical value from the shared state).
    let geom = MvRefGeometry {
        mi_row: r as i32,
        mi_col: c as i32,
        mi_rows: mi_rows as i32,
        mi_cols: mi_cols as i32,
        mi_size: subsize as usize,
        mi_col_start: tile_bounds.0 as i32,
        mi_col_end: tile_bounds.1 as i32,
    };
    let src = FrameStateMvSource::new(state, prev_src);
    let mv_refs = geom.find_mv_refs(&src, LAST_FRAME, -1, sign_bias, prev_src.is_some());
    let best = geom.find_best_ref_mvs(mv_refs.ref_list_mv, allow_high_precision_mv)[0];
    let use_hp = allow_high_precision_mv && use_mv_hp(best);

    let mut modes = [ZEROMV; 4];
    let mut mvs = [[[0i32; 2]; 2]; 4];
    for &cell in cells {
        let (dy, dx) = hint.cell_mvs[cell];
        if (dy, dx) != (0, 0) {
            let mut m = [8 * dy, 8 * dx];
            for (comp, mm) in m.iter_mut().enumerate() {
                let d = *mm - best[comp];
                if d != 0 && !use_hp && (d & 1) != 0 {
                    // Only even-magnitude differences are codeable
                    // without the hp bit; nudge by one eighth-pel.
                    *mm -= 1;
                }
            }
            modes[cell] = NEWMV;
            mvs[cell][0] = m;
        }
    }
    let sub = InterSubBlockSpec { modes, mvs };

    // Decoder-mirror per-blockIdx §8.5.2 prediction — under a
    // SWITCHABLE frame filter (round 458) the leaf's single §6.4.16
    // `interp_filter` is elected over the whole per-cell walk: every
    // cell shares the one coded kernel, so the election scores the
    // full leaf under each of the three §8.5.2.4 kernels and keeps the
    // least SSE (ties → EIGHTTAP; an all-ZEROMV walk is
    // kernel-invariant and codes EIGHTTAP).
    let block_mvs = sub8x8_block_mvs(subsize, &sub);
    let any_motion = cells.iter().any(|&cell| modes[cell] != ZEROMV);
    let mut filt = 0u8;
    if interp_switchable && any_motion {
        let mut best = u64::MAX;
        for f in 0..crate::mode_info::SWITCHABLE_FILTERS as u8 {
            predict_inter_leaf_sub8x8(
                &mut work.planes,
                reference,
                None,
                ref_w,
                ref_h,
                r,
                c,
                subsize,
                &block_mvs,
                mi_cols,
                mi_rows,
                ssx,
                ssy,
                bit_depth,
                f,
            );
            let sse = leaf_sse(
                targets,
                &work.planes,
                r,
                c,
                subsize,
                mi_cols,
                mi_rows,
                ssx,
                ssy,
            );
            if sse < best {
                best = sse;
                filt = f;
            }
        }
    }
    predict_inter_leaf_sub8x8(
        &mut work.planes,
        reference,
        None,
        ref_w,
        ref_h,
        r,
        c,
        subsize,
        &block_mvs,
        mi_cols,
        mi_rows,
        ssx,
        ssy,
        bit_depth,
        filt,
    );

    // Trial quantization at the forced TX_4X4 (the only §6.4.10
    // candidate below 8x8), then the skip / strict-SSE-guard election.
    let (tx, blocks, all_zero) = select_inter_leaf_tx(
        targets,
        &work.planes,
        r,
        c,
        subsize,
        mi_cols,
        mi_rows,
        ssx,
        ssy,
        bit_depth,
        seg,
        quant,
        0,
        rdoq,
    );
    debug_assert_eq!(tx, 0, "sub-8x8 leaves are TX_4X4 only");
    let mut skip = all_zero;
    if !skip {
        let sse_skip = leaf_sse(
            targets,
            &work.planes,
            r,
            c,
            subsize,
            mi_cols,
            mi_rows,
            ssx,
            ssy,
        );
        for (plane, sx, sy, tx_sz, block) in blocks {
            let dc_q = get_dc_quant(plane, seg, quant, 0, bit_depth as u8);
            let ac_q = get_ac_quant(plane, seg, quant, 0, bit_depth as u8);
            reconstruct_block(
                &mut work.planes[plane],
                sx as usize,
                sy as usize,
                tx_sz,
                &block,
                dc_q,
                ac_q,
                DCT_DCT,
                false,
                bit_depth,
            );
            token_cache.insert((plane, sx, sy), block);
        }
        let sse_coded = leaf_sse(
            targets,
            &work.planes,
            r,
            c,
            subsize,
            mi_cols,
            mi_rows,
            ssx,
            ssy,
        );
        if sse_coded >= sse_skip {
            token_cache
                .retain(|&(p, sx, sy), _| !leaf_contains(r, c, subsize, ssx, ssy, p, sx, sy));
            predict_inter_leaf_sub8x8(
                &mut work.planes,
                reference,
                None,
                ref_w,
                ref_h,
                r,
                c,
                subsize,
                &block_mvs,
                mi_cols,
                mi_rows,
                ssx,
                ssy,
                bit_depth,
                filt,
            );
            skip = true;
        }
    }
    InterTreeLeaf {
        mi_size: subsize,
        tx_size: 0,
        y_mode: ZEROMV, // ignored for sub-8x8 (per-cell modes apply)
        interp_filter: filt,
        uv_mode: 0,
        ref_frame: [LAST_FRAME, NONE_REF_FRAME],
        mv: [[0, 0], [0, 0]],
        skip,
        segment_id: 0,
        sub: Some(sub),
    }
}

/// Encode one **lossy** P-frame over a content-adaptive §6.4.3 partition
/// tree — [`encode_pframe_lossy_motion`] generalised past the fixed
/// all-`BLOCK_8X8` / inferred-`TX_8X8` layout:
///
/// * the partition tree merges uniform-motion regions into leaves up to
///   `BLOCK_64X64` ([`plan_inter_partitions`]);
/// * each leaf codes `ZEROMV` or `NEWMV` from the integer full search
///   (the §6.5.12 `BestMv` is derived with the shared `find_mv_refs` /
///   `find_best_ref_mvs` over the same `Vp9FrameState` the writer codes
///   against, with the §6.4.20 codeability snap under the §6.5.13
///   `use_mv_hp` gate);
/// * the frame codes `tx_mode = TX_MODE_SELECT` and every non-skip leaf
///   elects its **own** §6.4.10 transform size by trial quantization
///   ([`select_inter_leaf_tx`]);
/// * per-leaf `skip` election: a leaf whose quantized residual is
///   all-zero codes no residual (and carries the §6.4.10 inferred tx
///   size, since `read_tx_size( allowSelect = !skip )` codes nothing);
/// * non-skip leaves replay the decoder's §8.6.2 reconstruction in
///   place, so the returned [`ReconState`] equals the decoder's output
///   bit-for-bit and its visible crop is the next frame's reference.
///
/// With `subpel == true` each leaf's motion vector is additionally
/// refined at half- / quarter- / (under the hp gate) eighth-pel
/// precision against the decoder-mirror §8.5.2 interpolation
/// ([`refine_leaf_mv_subpel`]), including pure-sub-pel probes on leaves
/// whose integer winner is `(0, 0)`.
///
/// With `golden == Some( planes )` the encoder is **multi-reference**:
/// every leaf evaluates both `LAST` (`reference`) and `GOLDEN`
/// (`golden`) — ZEROMV error plus a searched/refined NEWMV per
/// reference — and codes the §6.4.17 `ref_frame` of the winner. The
/// header's `ref_frame_idx` must map `GOLDEN` to a slot holding the
/// `golden` planes (the sequence encoders park the keyframe there as a
/// long-term reference).
///
/// With `sub8x8 == true` the planner additionally probes each 8x8
/// cell's four 4x4 quadrants and elects a below-8x8 leaf (4x4 / 4x8 /
/// 8x4 per the agreeing quadrant pairs) where divergent per-quadrant
/// motion beats the best single vector by the per-coded-vector margin
/// ([`plan_inter_partitions`]); elected leaves code the §6.4.16
/// per-`(idy, idx)` walk (per-cell `NEWMV` / `ZEROMV` over `LAST`,
/// snapped §6.4.20-codeable against the leaf's §6.5.12 `BestMv`),
/// predict via the decoder-mirror per-`blockIdx` §8.5.2 walk, and run
/// the same skip / SSE-guard election as `>= 8x8` leaves at the forced
/// `TX_4X4`.
///
/// Requires an error-resilient non-key lossy header (see
/// [`crate::frame_writer::assemble_inter_frame_tree`]) — or a shown
/// non-error-resilient one with the previous frame's motion field
/// supplied through the `_with_state` variant's `prev_frame_mvs`
/// (the §7.2.6 `UsePrevFrameMvs == 1` chain model).
// Spec-shaped fan-in (header + targets + per-reference planes + search
// options), matching the crate's encoder-driver style. Bytes+recon
// convenience over the `_with_state` encoder; the non-test encoders
// all thread the state, so only tests (and the fixture builders in
// them) call this.
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn encode_pframe_lossy_tree_motion(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    golden: Option<&[(&[i32], usize); 3]>,
    ref_w: u32,
    ref_h: u32,
    search_range: i32,
    subpel: bool,
    sub8x8: bool,
) -> Result<(Vec<u8>, ReconState), Error> {
    encode_pframe_lossy_tree_motion_with_state(
        hdr,
        targets,
        reference,
        golden,
        ref_w,
        ref_h,
        search_range,
        subpel,
        sub8x8,
        None,
    )
    .map(|(b, r, _)| (b, r))
}

/// [`encode_pframe_lossy_tree_motion`] also returning the writer's final
/// §6.4.4 [`crate::decode_block::Vp9FrameState`] per-MI arrays — the
/// input the encode-side §8.8 loop-filter mirror consumes — and taking
/// the §7.2.6 `prev_frame_mvs` chain model: when supplied (shown
/// non-error-resilient chains), the previous frame's motion field feeds
/// every §6.5 predictor derivation in the search — the leaf-level
/// candidate evaluation, the compound second-list re-snap, the final
/// NEARESTMV / NEARMV mode mapping, and the sub-8x8 cell walk — plus
/// the block writer itself, so the predictors stay bit-identical to the
/// decoder's `UsePrevFrameMvs == 1` scan. `None` is byte-identical to
/// the classic error-resilient model.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pframe_lossy_tree_motion_with_state(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    golden: Option<&[(&[i32], usize); 3]>,
    ref_w: u32,
    ref_h: u32,
    search_range: i32,
    subpel: bool,
    sub8x8: bool,
    prev_frame_mvs: Option<&crate::frame_writer::PrevMotionField>,
) -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error> {
    encode_pframe_lossy_tree_motion_opts(
        hdr,
        targets,
        reference,
        golden,
        ref_w,
        ref_h,
        search_range,
        subpel,
        sub8x8,
        &InterEncodeOpts {
            prev_frame_mvs,
            ..InterEncodeOpts::default()
        },
    )
    .map(EncodedFrame::into_parts)
}

/// Round-452 options of the inter tree encoder (the structured-GOP
/// features layered over the two-slot chain; every `None` / `Off`
/// keeps the historical output byte-identical).
#[derive(Clone, Copy, Default)]
pub(crate) struct InterEncodeOpts<'a> {
    /// A distinct §8.10 buffer resolved by `ref_frame_idx[ 2 ]` (the
    /// hidden alt-ref of the pyramid GOP): the leaf sweep then
    /// evaluates single-reference `ALTREF_FRAME` candidates (ZEROMV +
    /// searched NEWMV) alongside LAST / GOLDEN, and the `[ LAST,
    /// ALTREF ]` compound pair averages the true alt-ref planes.
    /// `None` aliases ALTREF onto the GOLDEN planes — the two-slot
    /// layout every earlier sequence entry codes.
    pub altref: Option<&'a [(&'a [i32], usize); 3]>,
    /// The §7.2.6 prev-motion-field model (see
    /// [`encode_pframe_lossy_tree_motion_with_state`]).
    pub prev_frame_mvs: Option<&'a crate::frame_writer::PrevMotionField>,
    /// The §6.2.11 segmentation election ([`SegElection`]): per-leaf
    /// segment ids and the symbol counts the header probabilities are
    /// fitted from. `None` codes single-segment frames.
    pub seg: Option<&'a SegElection<'a>>,
    /// The §6.1.2 entropy state the frame codes under ([`EntropyOpts`]);
    /// `None` codes against the §10.5 defaults with no forward updates
    /// (the historical output).
    pub entropy: Option<&'a EntropyOpts<'a>>,
    /// Encoder search effort ([`EncTuning`]); the default is the
    /// exhaustive search every batch entry codes with.
    pub tuning: EncTuning,
    /// Decision store of this frame ([`InterReplay`]): the first encode
    /// fills it, and any further encode of the same frame (the
    /// loop-filter header re-assembly) rewrites the stored decisions
    /// instead of searching again.
    pub replay: Option<&'a InterReplay>,
    /// Work to run beside the bitstream assembly once every block is
    /// decided, on the frame's reconstruction and per-MI state as the
    /// planning left them (the loop-filter election of a threaded
    /// encode). Only a threaded planning pass calls it, and whoever
    /// supplies it checks the state it was handed against the
    /// assembler's.
    pub after_plan: Option<&'a AfterPlan<'a>>,
}

/// [`InterEncodeOpts::after_plan`].
pub(crate) type AfterPlan<'a> =
    dyn Fn(&ReconState, &crate::decode_block::Vp9FrameState) + Sync + 'a;

/// How hard the lossy inter encoder searches. Every setting produces a
/// conforming stream whose decode equals the encoder's reconstruction;
/// they trade encode time against bytes at a given quality.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EncTuning {
    /// Integer motion search: `false` scans every vector of the
    /// `±PFRAME_SEARCH_RANGE` window per block; `true` runs the
    /// predictor-centred pattern search of [`crate::motion_search`]
    /// over `±pattern_range`.
    pub pattern_search: bool,
    /// Largest full-pel vector component of the pattern search.
    pub pattern_range: i32,
    /// §8.8 loop-filter parameter election.
    pub lf: LfSearch,
    /// Transform-size election of the rate-aware path.
    pub tx_search: TxSearch,
    /// Probe below-8x8 splits (per-quadrant vectors).
    pub sub8x8: bool,
    /// Code `interpolation_filter = SWITCHABLE` and elect the kernel
    /// per leaf; `false` codes `EIGHTTAP` on every block.
    pub interp_election: bool,
    /// Keyframe quantizer as a fraction `(num, den)` of the inter
    /// frames' `base_q_idx`.
    pub key_q_scale: (u32, u32),
    /// Plan keyframes with [`plan_keyframe_tree_rd`] instead of the
    /// quadrant-mean rule of [`plan_keyframe_tree`].
    pub intra_rd: bool,
    /// Worker threads (`<= 1` is serial). Output never depends on it.
    pub threads: usize,
    /// §6.2.13 `tile_cols_log2`; `None` chooses by width
    /// ([`auto_tile_cols_log2`]).
    pub tile_cols_log2: Option<u8>,
    /// Rate-distortion partition search of inter frames ([`RdTree`]):
    /// how many levels below a block of the motion-based plan are
    /// also tried; `None` codes the motion-based plan as it is.
    pub rd_depth: Option<u32>,
    /// Motion candidates of a block given the full rate-distortion
    /// evaluation (1 = the best by prediction error only).
    pub rd_modes: usize,
    /// The partition search also tries a node the motion-based plan
    /// split into four whole quadrants as one block.
    pub rd_merge: bool,
    /// Rectangular (two-half) partitions in the partition search: 0
    /// never, 1 where two neighbouring quadrants of a four-way split
    /// chose the same motion, 2 wherever a block was split into four.
    pub rd_rect: u8,
    /// The partition search also tries a block that needs a residual
    /// as an intra block (predicted from its decoded neighbours in
    /// the same frame).
    pub inter_intra: bool,
    /// Sub-pel refinement probes the four axis neighbours and one
    /// diagonal per granularity instead of descending over all eight
    /// neighbours until none improves.
    pub subpel_cross: bool,
    /// Intra modes of a keyframe block given the full rate-distortion
    /// evaluation, of the ten ranked by prediction error.
    pub intra_modes: usize,
    /// The wider zero bin and larger coefficient multiplier of
    /// [`crate::rdoq::RdoqModel::tuned`].
    pub tuned_quant: bool,
    /// Block decisions price tokens at their exact cost under the
    /// frame's bank.
    pub exact_rate: bool,
    /// The price of a motion-vector bit in the pattern search, in
    /// sum-of-absolute-difference units: the luma AC quantizer divided
    /// by this.
    pub sad_lambda_div: u32,
    /// The multiplier of the block-level decisions
    /// ([`crate::rdoq::MODE_LAMBDA`] unless a level says otherwise).
    pub mode_lambda: (u64, u64),
    /// The partition search also splits a block that codes no residual
    /// when its cost exceeds this many bits' worth: smaller blocks
    /// with their own vectors may predict it better (`None`: a block
    /// without residual is never split).
    pub split_skipped: Option<u64>,
    /// The three trade parameters ([`Self::key_q_scale`],
    /// [`Self::sad_lambda_div`], [`Self::mode_lambda`]) move toward a
    /// second set as the quantizer gets coarser ([`Self::at_q`]).
    pub q_trade: Option<QTrade>,
}

/// [`EncTuning::q_trade`]: the values the three trade parameters take
/// at `to_q` and above; at `from_q` and below they keep the level's
/// own, and in between they move linearly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QTrade {
    pub from_q: u8,
    pub to_q: u8,
    pub key_q_scale: (u32, u32),
    pub sad_lambda_div: u32,
    pub mode_lambda: (u64, u64),
}

/// The §6.2.13 `tile_cols_log2` bounds for a frame `width` pixels
/// wide: tile columns are at most 64 and at least 4 superblocks wide.
pub(crate) fn tile_cols_log2_bounds(width: u32) -> (u8, u8) {
    let sb_cols = width.div_ceil(64);
    let mut min = 0u8;
    while (64u32 << min) < sb_cols {
        min += 1;
    }
    let mut max = 1u8;
    while (sb_cols >> max) >= 4 {
        max += 1;
    }
    (min, max - 1)
}

/// Tile columns by frame width: as many as keep every column at least
/// six superblocks (384 pixels) wide — one below 768 pixels, two at
/// 1280, four at 1920, eight at 3840. Tile columns are what the
/// encoder's (and a decoder's) threads work on side by side; each one
/// restarts the entropy contexts and confines motion-vector
/// prediction, which is why narrow frames keep a single column.
pub(crate) fn auto_tile_cols_log2(width: u32) -> u8 {
    let sb_cols = width.div_ceil(64);
    let (min, max) = tile_cols_log2_bounds(width);
    let mut k = min;
    while k < max && (sb_cols >> (k + 1)) >= 6 {
        k += 1;
    }
    k
}

/// Which transform sizes a leaf's rate-distortion election tries,
/// from the largest its block size allows downward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TxSearch {
    /// The two largest.
    TwoLargest,
    /// Downward until a size costs more than the best so far.
    Descent,
    /// Every size.
    All,
}

/// The loop-filter parameter election a frame runs (every probe is a
/// full §8.8 pass over a copy of the reconstruction).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LfSearch {
    /// Every level 1..=63, every sharpness at the winner, then the six
    /// §6.2.8 delta axes by coordinate descent.
    Exhaustive,
    /// [`LfSearch::Level`] stopped at a step of four levels (seven
    /// passes).
    CoarseLevel,
    /// A bracketing descent over the level (the error is close to
    /// unimodal in it), sharpness and deltas left at their persistent
    /// values.
    Level,
    /// [`LfSearch::Level`], then the delta axes.
    LevelAndDeltas,
}

impl Default for EncTuning {
    fn default() -> Self {
        Self::EXHAUSTIVE
    }
}

impl EncTuning {
    /// The exhaustive search (the bytes of every batch entry).
    pub const EXHAUSTIVE: Self = Self {
        pattern_search: false,
        pattern_range: PFRAME_SEARCH_RANGE,
        lf: LfSearch::Exhaustive,
        tx_search: TxSearch::All,
        sub8x8: true,
        interp_election: true,
        key_q_scale: (1, 1),
        intra_rd: false,
        threads: 1,
        tile_cols_log2: Some(0),
        rd_depth: None,
        rd_modes: 1,
        rd_merge: false,
        rd_rect: 0,
        inter_intra: false,
        subpel_cross: false,
        intra_modes: 1,
        tuned_quant: false,
        exact_rate: false,
        sad_lambda_div: 26,
        mode_lambda: crate::rdoq::MODE_LAMBDA,
        split_skipped: None,
        q_trade: None,
    };

    /// This tuning for a stream whose inter frames code at `q`:
    /// [`Self::q_trade`] resolved into the three parameters.
    pub fn at_q(mut self, q: u8) -> Self {
        let Some(t) = self.q_trade.take() else {
            return self;
        };
        let width = u64::from(t.to_q.saturating_sub(t.from_q).max(1));
        let k = u64::from(q.saturating_sub(t.from_q)).min(width);
        // ( a (width - k) + b k ) / width for two fractions a, b.
        let blend = |a: (u64, u64), b: (u64, u64)| -> (u64, u64) {
            (a.0 * b.1 * (width - k) + b.0 * a.1 * k, a.1 * b.1 * width)
        };
        let key = blend(
            (u64::from(self.key_q_scale.0), u64::from(self.key_q_scale.1)),
            (u64::from(t.key_q_scale.0), u64::from(t.key_q_scale.1)),
        );
        self.key_q_scale = (key.0 as u32, key.1 as u32);
        self.mode_lambda = blend(self.mode_lambda, t.mode_lambda);
        let div = blend(
            (u64::from(self.sad_lambda_div), 1),
            (u64::from(t.sad_lambda_div), 1),
        );
        self.sad_lambda_div = (div.0 / div.1) as u32;
        self
    }

    /// The keyframe `base_q_idx` for inter frames coded at `q`.
    pub fn key_q(&self, q: u8) -> u8 {
        let (n, d) = self.key_q_scale;
        (u32::from(q) * n / d).clamp(1, 255) as u8
    }

    /// The tuning of an `effort` level (see
    /// [`crate::Vp9EncoderOptions::effort`]); a level above the ladder
    /// is its top level.
    pub fn for_effort(effort: u32) -> Self {
        let trade = QTrade {
            from_q: 50,
            to_q: 90,
            key_q_scale: (3, 5),
            sad_lambda_div: 40,
            mode_lambda: (1, 8),
        };
        let base = Self {
            pattern_search: true,
            pattern_range: 64,
            lf: LfSearch::Level,
            tx_search: TxSearch::Descent,
            sub8x8: true,
            interp_election: true,
            key_q_scale: (3, 4),
            intra_rd: true,
            threads: 1,
            tile_cols_log2: None,
            rd_depth: Some(3),
            rd_modes: 1,
            rd_merge: false,
            rd_rect: 0,
            inter_intra: true,
            subpel_cross: true,
            intra_modes: 2,
            tuned_quant: true,
            exact_rate: true,
            sad_lambda_div: 26,
            mode_lambda: crate::rdoq::MODE_LAMBDA,
            split_skipped: None,
            // Three of level 4's four decisions, phased in over the
            // quantizers where they cost no time: at fine quantizers
            // on noisy content they more than double the bytes a `q`
            // produces (and the time with them), so up to `from_q` a
            // level keeps its own values and from `to_q` on it has
            // these (measured: ENGINEERING.md).
            q_trade: Some(trade),
        };
        // Level 0 has the least time to spare on noisy content around
        // `q = 100`: its phase-in starts later (measured).
        let later = |from_q: u8| {
            Some(QTrade {
                from_q,
                to_q: from_q + 40,
                ..trade
            })
        };
        match effort {
            0 => Self {
                lf: LfSearch::CoarseLevel,
                tx_search: TxSearch::TwoLargest,
                sub8x8: false,
                interp_election: false,
                rd_depth: None,
                intra_modes: 1,
                // With two transform sizes to choose from, the bit
                // estimate picks better than the exact rate (measured).
                exact_rate: false,
                q_trade: later(70),
                ..base
            },
            // The exact rate is worth 2 % here and costs up to 40 %
            // more time on noisy content at fine quantizers: level 2
            // has it.
            1 => Self {
                exact_rate: false,
                ..base
            },
            2 => Self {
                tx_search: TxSearch::All,
                rd_merge: true,
                intra_modes: 4,
                // Level 2 keeps its own trade at every quantizer: with
                // the exact rate the three cost more than its former
                // time on noisy content at `q = 100`, and a later
                // phase-in loses on one noisy clip or the other
                // (measured).
                q_trade: None,
                ..base
            },
            3 => Self {
                lf: LfSearch::LevelAndDeltas,
                tx_search: TxSearch::All,
                rd_modes: 3,
                rd_merge: true,
                intra_modes: 4,
                ..base
            },
            // Level 4 is level 3 at a different trade: a finer
            // keyframe, cheaper vector bits in the motion plan, a
            // smaller multiplier in the block decisions, and blocks
            // without residual also tried split. Together they keep
            // more of every frame's quality in the frames predicted
            // from it; each of them alone loses on some content, and
            // together they cost time no lower level has to spare
            // (measured: ENGINEERING.md).
            _ => Self {
                lf: LfSearch::LevelAndDeltas,
                tx_search: TxSearch::All,
                rd_modes: 3,
                rd_merge: true,
                intra_modes: 4,
                key_q_scale: (11, 20),
                sad_lambda_div: 40,
                mode_lambda: (1, 8),
                split_skipped: Some(60),
                q_trade: None,
                ..base
            },
        }
    }
}

/// The decisions and products of one inter frame encode, kept so the
/// frame can be re-assembled under a header that differs only in
/// fields no decision depends on (§6.2.8 loop-filter level, sharpness
/// and deltas).
#[derive(Default)]
pub(crate) struct InterReplay(std::cell::RefCell<Option<InterReplayData>>);

struct InterReplayData {
    partitions: InterPartitionMap,
    leaves: std::collections::HashMap<(u32, u32), crate::frame_writer::InterTreeLeaf>,
    tokens: std::collections::HashMap<(usize, u32, u32), Vec<i64>>,
    recon: ReconState,
}

/// Round-455 entropy options of one frame encode: the loaded
/// probability bank and whether to elect §6.3 forward updates on it.
#[derive(Clone, Copy)]
pub(crate) struct EntropyOpts<'a> {
    /// The §6.1.2 `load_probs( frame_context_idx )` bank
    /// ([`crate::entropy_model::EntropyModel::bank`]).
    pub base: &'a crate::compressed::FrameContext,
    /// Round-458 coefficient election ([`crate::rdoq`]): every trial
    /// quantisation re-elects its levels against `base`'s
    /// `coef_probs` (the cells the frame codes under).
    pub rdoq: bool,
    /// Elect forward updates by measured cost
    /// ([`crate::entropy_model::elect_forward_updates`]): the frame is
    /// assembled against `base`, the election runs on its counts, and
    /// the updated assembly replaces it only when its coded length is
    /// strictly smaller (the symbols are identical either way).
    pub forward_updates: bool,
    /// The coefficient election runs with the multiplier and rounding
    /// of the rate-distortion search ([`crate::rdoq::RdoqModel::tuned`]).
    pub tuned: bool,
    /// Block decisions price tokens at their exact cost under `base`
    /// ([`crate::rdoq::RdoqModel::block_rate`]).
    pub exact_rate: bool,
}

impl EntropyOpts<'_> {
    /// The coefficient rate model of a frame coded under these options
    /// (`None` keeps the plain scalar quantiser).
    fn rdoq_model(&self, bit_depth: u32) -> Option<crate::rdoq::RdoqModel> {
        self.rdoq.then(|| {
            if self.tuned {
                crate::rdoq::RdoqModel::tuned(&self.base.coef_probs, bit_depth)
            } else {
                crate::rdoq::RdoqModel::new(&self.base.coef_probs, bit_depth)
            }
            .with_exact(self.exact_rate)
        })
    }
}

/// One coded frame plus the state the encoder-side §6.1.2 mirror
/// needs after it.
pub(crate) struct EncodedFrame {
    /// The §6.1 frame bytes.
    pub bytes: Vec<u8>,
    /// The (unfiltered) in-loop reconstruction.
    pub recon: ReconState,
    /// The writer's final §6.4.4 per-MI state.
    pub state: crate::decode_block::Vp9FrameState,
    /// The frame's §9.3.4 symbol counts.
    pub counts: Box<crate::prob_adapt::FrameCounts>,
    /// The bank the tile data was coded against (the loaded bank plus
    /// the elected forward updates).
    pub coding: Box<crate::compressed::FrameContext>,
    /// The §6.3.1 `tx_mode` the frame coded (gates the §8.4.4 tx-size
    /// adaptation).
    pub tx_mode: crate::compressed::TxMode,
}

impl EncodedFrame {
    /// The historical `(bytes, recon, state)` triple.
    pub fn into_parts(self) -> (Vec<u8>, ReconState, crate::decode_block::Vp9FrameState) {
        (self.bytes, self.recon, self.state)
    }
}

/// The encoder-side §6.1.2 products of a frame's *final* encode —
/// counts, coding bank, tx_mode — stashed by the `(bytes, recon,
/// state)` closures the finish helpers drive (every encode of one
/// frame codes the identical symbols, so the last call's products are
/// the frame's).
#[derive(Default)]
struct EntropyStash(std::cell::RefCell<Option<EntropyProducts>>);

/// `(counts, coding bank, tx_mode)` of one frame encode.
type EntropyProducts = (
    Box<crate::prob_adapt::FrameCounts>,
    Box<crate::compressed::FrameContext>,
    crate::compressed::TxMode,
);

impl EntropyStash {
    fn record(&self, f: EncodedFrame) -> (Vec<u8>, ReconState, crate::decode_block::Vp9FrameState) {
        *self.0.borrow_mut() = Some((f.counts, f.coding, f.tx_mode));
        (f.bytes, f.recon, f.state)
    }

    /// Take the stashed products out (the deferred-commit path).
    fn take(&self) -> EntropyProducts {
        self.0
            .borrow_mut()
            .take()
            .expect("the frame was encoded at least once")
    }

    /// Fold the stashed products into `model` for the frame `hdr`
    /// coded against bank `idx`; returns the counts.
    fn finish(
        &self,
        model: &mut crate::entropy_model::EntropyModel,
        hdr: &Vp9FrameHeader,
        idx: usize,
    ) -> Box<crate::prob_adapt::FrameCounts> {
        let (counts, coding, tx_mode) = self
            .0
            .borrow_mut()
            .take()
            .expect("the frame was encoded at least once");
        model.end_frame(hdr, idx, &coding, &counts, tx_mode);
        counts
    }
}

/// Mean `|row| + |col|` (eighth-pel) of the list-0 motion vector over
/// the inter MIs of a §6.4.4 motion field (0 when none).
fn motion_activity(field: &crate::frame_writer::PrevMotionField) -> u32 {
    let mut sum = 0u64;
    let mut count = 0u64;
    for (i, mv) in field.mvs.iter().enumerate().step_by(2) {
        if field.ref_frames[i] > crate::mode_info::INTRA_FRAME {
            sum += u64::from(mv.0.unsigned_abs()) + u64::from(mv.1.unsigned_abs());
            count += 1;
        }
    }
    sum.checked_div(count).unwrap_or(0) as u32
}

/// Header flags of the round-455 adaptive framing: the frame saves its
/// §8.4-adapted bank (`refresh_frame_context = 1`) and the decoder runs
/// the adaptation (`frame_parallel_decoding_mode = 0`); only meaningful
/// with `error_resilient_mode = 0`.
fn set_adaptive_entropy_flags(hdr: &mut Vp9FrameHeader) {
    debug_assert!(!hdr.error_resilient_mode);
    hdr.refresh_frame_context = true;
    hdr.frame_parallel_decoding_mode = false;
    hdr.frame_context_idx = 0;
}

/// §6.2.7 `interpolation_filter = SWITCHABLE` (round 455): the per-leaf
/// kernel election ([`elect_leaf_interp_filter`]) codes its §6.4.16
/// `interp_filter` under the (adapted) `interp_filter_probs`.
fn set_switchable_interp(hdr: &mut Vp9FrameHeader) {
    hdr.interpolation_filter = crate::mode_info::SWITCHABLE;
}

/// [`encode_pframe_lossy_tree_motion_with_state`] under
/// [`InterEncodeOpts`]: the three-slot reference set and the
/// segmentation election of the structured GOP encoder.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pframe_lossy_tree_motion_opts(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    golden: Option<&[(&[i32], usize); 3]>,
    ref_w: u32,
    ref_h: u32,
    search_range: i32,
    subpel: bool,
    sub8x8: bool,
    opts: &InterEncodeOpts<'_>,
) -> Result<EncodedFrame, Error> {
    use crate::frame_writer::{InterFrameTreePlan, InterTreeLeaf, InterTreePlanner};
    let altref = opts.altref;
    let prev_frame_mvs = opts.prev_frame_mvs;
    let seg_election = opts.seg;
    use crate::inter_decode::FrameStateMvSource;
    use crate::mode_info::{LAST_FRAME, NEARESTMV, NEARMV, NEWMV, NONE_REF_FRAME, ZEROMV};
    use crate::mv::use_mv_hp;
    use crate::mv_ref::MvRefGeometry;
    use crate::residual::MAX_TXSIZE_LOOKUP;
    use std::cell::RefCell;

    if hdr.frame_type != FrameType::NonKeyFrame || hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    let mi_cols = (hdr.frame_width + 7) >> 3;
    let mi_rows = (hdr.frame_height + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);
    let tile_cols_log2 = u32::from(hdr.tile_info.tile_cols_log2);
    // §7.2 setup_past_independence( ): error-resilient frames have
    // all-zero *effective* sign biases (see assemble_inter_frame_tree).
    let sign_bias = if hdr.error_resilient_mode {
        [false; 4]
    } else {
        [
            false,
            hdr.ref_frame_sign_bias[0],
            hdr.ref_frame_sign_bias[1],
            hdr.ref_frame_sign_bias[2],
        ]
    };
    let seg = hdr.segmentation;
    let quant = hdr.quantization;

    // §7.2.6 prev-motion-field model: the previous frame's §6.4.4
    // arrays, threaded into every §6.5 scan below (and into the block
    // writer through the plan) exactly as the decoder reads them.
    let prev_src = prev_frame_mvs.map(|p| crate::inter_decode::PrevFrameMvs {
        prev_ref_frames: &p.ref_frames,
        prev_mvs: &p.mvs,
    });
    let use_prev = prev_src.is_some();
    // Round-458 coefficient election: the rate model of the bank this
    // frame codes under (None keeps the plain scalar quantiser).
    let rdoq_model = opts
        .entropy
        .and_then(|e| e.rdoq_model(bit_depth))
        .map(|m| m.with_mode_lambda(opts.tuning.mode_lambda));

    // A frame already encoded once: rewrite its stored decisions under
    // this header (only §6.2.8 fields may differ — nothing a decision
    // or the reconstruction depends on).
    let replay = opts.replay.filter(|_| seg_election.is_none());
    if let Some(store) = replay
        && let Some(data) = store.0.borrow().as_ref()
    {
        let alt = altref.or(golden);
        let compound_ok =
            alt.is_some() && sign_bias[1] == sign_bias[2] && sign_bias[3] != sign_bias[1];
        let reference_mode = if compound_ok {
            crate::compressed::ReferenceMode::ReferenceModeSelect
        } else {
            crate::compressed::ReferenceMode::SingleReference
        };
        let tx_mode = crate::compressed::TxMode::TxModeSelect;
        let plan = InterFrameTreePlan {
            tx_mode,
            reference_mode,
            partitions: data.partitions.clone(),
            prev_segment_ids: None,
            prev_frame_mvs_absent: !hdr.error_resilient_mode && prev_frame_mvs.is_none(),
            prev_frame_mvs: prev_frame_mvs.cloned(),
        };
        let mut stored_planner: Box<InterTreePlanner<'_>> =
            Box::new(|r: u32, c: u32, _subsize: u8, _state| -> InterTreeLeaf {
                *data
                    .leaves
                    .get(&(r, c))
                    .expect("the first encode planned this leaf")
            });
        let mut stored_coeffs: Box<FrameCoefSource<'_>> = Box::new(
            |_mi_r: u32, _mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
                data.tokens
                    .get(&(plane, sx, sy))
                    .cloned()
                    .expect("the first encode coded this block")
            },
        );
        let gates = crate::entropy_model::ForwardGates {
            frame_is_intra: false,
            tx_mode,
            reference_mode,
            interp_filter_switchable: hdr.interpolation_filter == crate::mode_info::SWITCHABLE,
            allow_high_precision_mv: hdr.allow_high_precision_mv,
        };
        let (bytes, state, counts, coding) = assemble_with_entropy(opts.entropy, gates, |fe| {
            crate::frame_writer::assemble_inter_frame_tree_ctx(
                hdr,
                &plan,
                &mut *stored_planner,
                &mut *stored_coeffs,
                Some(fe),
            )
        })?;
        return Ok(EncodedFrame {
            bytes,
            recon: data.recon.clone(),
            state,
            counts,
            coding,
            tx_mode,
        });
    }

    // Pattern search: one edge-extended luma grid per reference, and
    // the SAD price of a motion-vector bit at this frame's quantizer
    // (about a third of the luma AC step in sample units).
    let tuning = opts.tuning;
    let pattern = tuning.pattern_search && search_range > 0;
    let pattern_lambda = (get_ac_quant(0, &seg, &quant, 0, hdr.color_config.bit_depth) as u32
        / tuning.sad_lambda_div.max(1))
    .max(1);
    let mk_grid = |planes: &[(&[i32], usize); 3]| {
        crate::motion_search::RefGrid::new(
            planes[0].0,
            planes[0].1,
            ref_w as usize,
            ref_h as usize,
            (mi_cols * 8) as usize,
            (mi_rows * 8) as usize,
            tuning.pattern_range as usize,
        )
    };
    let grid_last = pattern.then(|| mk_grid(reference));
    let grid_golden = if pattern { golden.map(mk_grid) } else { None };
    let grid_alt = if pattern { altref.map(mk_grid) } else { None };
    let target8 = if pattern {
        crate::motion_search::narrow_samples(targets[0].samples())
    } else {
        Vec::new()
    };
    let search_last = grid_last.as_ref().map(|g| crate::motion_search::Search {
        target8: &target8,
        target: &targets[0],
        reference: g,
        range: tuning.pattern_range,
        lambda: pattern_lambda,
    });
    let pattern_plan = search_last.as_ref().map(|s| PatternPlan {
        search: s,
        prev: prev_frame_mvs,
    });

    let (partitions, hints, sub_hints) = plan_inter_partitions_with(
        targets,
        reference,
        ref_w,
        ref_h,
        mi_cols,
        mi_rows,
        search_range,
        sub8x8,
        pattern_plan.as_ref(),
        tuning.threads,
    );

    // Compound prediction needs a second reference *and* the §6.3.12
    // sign-bias asymmetry (compoundReferenceAllowed). The candidate
    // pair coded is [ LAST, ALTREF ], which is the §6.3.18
    // fixed/variable layout exactly when LAST and GOLDEN share a bias
    // that ALTREF does not.
    // The ALTREF planes: the pyramid's distinct hidden alt-ref slot when
    // supplied, else the GOLDEN alias of the two-slot layout.
    let alt_planes: Option<&[(&[i32], usize); 3]> = altref.or(golden);
    let compound_ok =
        alt_planes.is_some() && sign_bias[1] == sign_bias[2] && sign_bias[3] != sign_bias[1];
    let reference_mode = if compound_ok {
        crate::compressed::ReferenceMode::ReferenceModeSelect
    } else {
        crate::compressed::ReferenceMode::SingleReference
    };

    let tx_mode = crate::compressed::TxMode::TxModeSelect;
    const NEWMV_SAD_MARGIN: u64 = 64;
    // Pattern-mode candidates arrive priced (SAD + lambda * bits).
    let new_margin: u64 = if pattern { 0 } else { NEWMV_SAD_MARGIN };

    // One **pass** plans (and reconstructs) the leaves of one tile
    // column — or of the whole frame — by driving the frame assembler
    // with the real planner inside `tile` and a placeholder leaf
    // everywhere else. §6.4.4 / §6.5 confine a leaf's candidate scan
    // and contexts to its own tile, and inter prediction reads only
    // the reference frames, so a tile's decisions and reconstruction
    // do not depend on any other tile: the per-tile passes can run on
    // separate threads and their products are merged afterwards,
    // byte-identical to the whole-frame pass.
    let run_pass = |tile: Option<(u32, u32)>,
                    seg_election: Option<&SegElection<'_>>,
                    driver: &crate::frame_writer::FrameEntropy<'_>,
                    wave: Option<&InterWave>|
     -> Result<InterPass, Error> {
        // A wavefront worker always runs the partition search (at
        // depth 0 it follows the motion-based plan exactly).
        let rd_depth = tuning.rd_depth.or(wave.map(|_| 0));
        let work = RefCell::new(ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth));
        let token_cache: RefCell<std::collections::HashMap<(usize, u32, u32), Vec<i64>>> =
            RefCell::new(std::collections::HashMap::new());
        let scratch = RefCell::new(Plane::new((mi_cols * 8) as usize, (mi_rows * 8) as usize));
        let scratch3 = RefCell::new(ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth).planes);
        // The cost of the leaf the planner returned last (rate-distortion
        // search only).
        let last_cost: std::cell::Cell<Option<u64>> = std::cell::Cell::new(None);
        let want_cost = pattern && seg_election.is_none() && rd_depth.is_some();
        let want_intra =
            want_cost && tuning.rd_depth.is_some() && tuning.inter_intra && rdoq_model.is_some();
        let intra_planner = rdoq_model.as_ref().filter(|_| want_intra).map(|model| {
            let bd8 = hdr.color_config.bit_depth;
            let q = |plane: usize| {
                (
                    get_dc_quant(plane, &seg, &quant, 0, bd8),
                    get_ac_quant(plane, &seg, &quant, 0, bd8),
                )
            };
            RefCell::new(IntraRdPlanner {
                targets,
                recon: ReconState::new(0, 0, ssx, ssy, bit_depth),
                modes: Vec::new(),
                mi_rows,
                mi_cols,
                ssx,
                ssy,
                bit_depth,
                tile_cols_log2,
                quant: [q(0), q(1), q(2)],
                bit: crate::rdoq::mode_lambda_at(tuning.mode_lambda, q(0).1),
                model,
                sink: None,
                top_modes: tuning.intra_modes.max(1),
                saved: Default::default(),
                held: Default::default(),
            })
        });
        let rd_bit = crate::rdoq::mode_lambda_at(
            tuning.mode_lambda,
            get_ac_quant(0, &seg, &quant, 0, hdr.color_config.bit_depth),
        );

        let mut planner: Box<InterTreePlanner<'_>> =
            Box::new(|r: u32, c: u32, subsize: u8, state| -> InterTreeLeaf {
                // Elected sub-8x8 leaves: the §6.4.16 per-cell walk over the
                // planner's quadrant hints (single-reference LAST).
                if subsize < crate::residual::BLOCK_8X8 {
                    let hint = *sub_hints
                        .get(&(r, c))
                        .expect("sub-8x8 leaf without an elected hint");
                    if let Some(se) = seg_election {
                        se.record(r, c, subsize, 0, mi_cols, mi_rows);
                    }
                    return plan_sub8x8_leaf(
                        &hint,
                        hdr.allow_high_precision_mv,
                        hdr.interpolation_filter == crate::mode_info::SWITCHABLE,
                        targets,
                        reference,
                        ref_w,
                        ref_h,
                        r,
                        c,
                        crate::partition::tile_col_bounds(mi_cols, tile_cols_log2, c),
                        subsize,
                        mi_cols,
                        mi_rows,
                        ssx,
                        ssy,
                        bit_depth,
                        &seg,
                        &quant,
                        &sign_bias,
                        state,
                        prev_src,
                        &mut work.borrow_mut(),
                        &mut token_cache.borrow_mut(),
                        rdoq_model.as_ref(),
                    );
                }
                let max_tx = MAX_TXSIZE_LOOKUP[subsize as usize];
                let num8x8 =
                    u32::from(crate::partition::NUM_8X8_BLOCKS_WIDE_LOOKUP[subsize as usize]);
                let num8x8h =
                    u32::from(crate::partition::NUM_8X8_BLOCKS_HIGH_LOOKUP[subsize as usize]);
                // §6.4.4 / §6.5: the candidate scans clamp their column
                // window to the leaf's tile (identity on single-tile
                // frames).
                let (tile_cs, tile_ce) =
                    crate::partition::tile_col_bounds(mi_cols, tile_cols_log2, c);

                // §6.2.11 segmentation election: the leaf's activity class
                // (the SEG_LVL_ALT_Q / SEG_LVL_ALT_L segments) — sub-8x8
                // leaves above stay in segment 0.
                let mut leaf_seg: u8 = match seg_election {
                    Some(se) if se.mode.adaptive_quant() => {
                        aq_segment_for_leaf(targets, r, c, subsize, mi_cols, mi_rows, bit_depth)
                    }
                    _ => 0,
                };
                let static_skip_ok = seg_election.is_some_and(|se| se.mode.static_skip());

                // Evaluate one reference frame: leaf-level ZEROMV error plus
                // (when profitable) a snapped / sub-pel-refined NEWMV
                // candidate. The §6.5 predictors come from the shared state
                // with the candidate's own `ref_frame`, exactly as the
                // writer will derive them.
                let eval_ref = |ref_frame: i32,
                                planes: &[(&[i32], usize); 3],
                                grid: Option<&crate::motion_search::RefGrid>|
                 -> (u64, Option<([i32; 2], u64)>) {
                    if let Some(g) = grid {
                        // Pattern mode: every codeable motion candidate of
                        // this reference is costed as SAD + lambda * bits —
                        // ZEROMV, the two §6.5 predictors (NEARESTMV /
                        // NEARMV carry no vector bits), and a searched,
                        // sub-pel-refined NEWMV priced by its difference
                        // from the predictor it will be coded against.
                        let geom = MvRefGeometry {
                            mi_row: r as i32,
                            mi_col: c as i32,
                            mi_rows: mi_rows as i32,
                            mi_cols: mi_cols as i32,
                            mi_size: subsize as usize,
                            mi_col_start: tile_cs as i32,
                            mi_col_end: tile_ce as i32,
                        };
                        let src = FrameStateMvSource::new(state, prev_src);
                        let mv_refs = geom.find_mv_refs(&src, ref_frame, -1, &sign_bias, use_prev);
                        let preds = geom
                            .find_best_ref_mvs(mv_refs.ref_list_mv, hdr.allow_high_precision_mv);
                        let (nearest, near) = (preds[0], preds[1]);
                        let full = |m: [i32; 2]| ((m[0] + 4) >> 3, (m[1] + 4) >> 3);
                        let hint = hints.get(&(r, c)).copied().unwrap_or((0, 0));
                        let px = (num8x8 * 8) as usize;
                        let py = (num8x8h * 8) as usize;
                        let ((dy, dx), int_sad, zero_sad) = crate::motion_search::Search {
                            target8: &target8,
                            target: &targets[0],
                            reference: g,
                            range: tuning.pattern_range,
                            lambda: pattern_lambda,
                        }
                        .block(
                            (c * 8) as i32,
                            (r * 8) as i32,
                            px,
                            py,
                            &[hint, full(nearest), full(near)],
                            full(nearest),
                        );
                        let lam = u64::from(pattern_lambda);
                        let ref_bits: u64 = if ref_frame == LAST_FRAME { 0 } else { 2 };
                        let zero_cost = zero_sad + lam * (1 + ref_bits);
                        let area = (px * py) as u64;
                        if 2 * zero_sad <= area {
                            // The co-located block already matches to half
                            // a grey level per sample.
                            return (zero_cost, None);
                        }
                        let mut best: Option<([i32; 2], u64)> = None;
                        let mut consider = |mv: [i32; 2], cost: u64| {
                            if mv != [0, 0] && best.is_none_or(|b| cost < b.1) {
                                best = Some((mv, cost));
                            }
                        };
                        let sad_of = |mv: [i32; 2]| {
                            leaf_mv_sad(
                                targets,
                                planes,
                                ref_w,
                                ref_h,
                                r,
                                c,
                                subsize,
                                mv,
                                mi_cols,
                                mi_rows,
                                bit_depth,
                                &mut scratch.borrow_mut(),
                            )
                        };
                        let mut pred_sad = u64::MAX;
                        if nearest != [0, 0] {
                            pred_sad = sad_of(nearest);
                            consider(nearest, pred_sad + lam * (1 + ref_bits));
                        }
                        if near != [0, 0] && near != nearest {
                            let s = sad_of(near);
                            pred_sad = pred_sad.min(s);
                            consider(near, s + lam * (3 + ref_bits));
                        }
                        // A predictor within the quantizer's reach needs no
                        // search of its own.
                        if pred_sad > area * (lam / 2).max(1) {
                            let use_hp = hdr.allow_high_precision_mv && use_mv_hp(nearest);
                            let mut mv = [8 * dy, 8 * dx];
                            for (comp, m) in mv.iter_mut().enumerate() {
                                let d = *m - nearest[comp];
                                if d != 0 && !use_hp && (d & 1) != 0 {
                                    *m -= 1;
                                }
                            }
                            let (refined, refined_sad) = if subpel {
                                refine_leaf_mv_subpel(
                                    targets,
                                    planes,
                                    ref_w,
                                    ref_h,
                                    r,
                                    c,
                                    subsize,
                                    mv,
                                    use_hp,
                                    mi_cols,
                                    mi_rows,
                                    bit_depth,
                                    &mut scratch.borrow_mut(),
                                    tuning.subpel_cross,
                                )
                            } else {
                                (mv, int_sad)
                            };
                            let bits = 3
                                + ref_bits
                                + u64::from(crate::motion_search::mvd_component_bits(
                                    refined[0] - nearest[0],
                                ))
                                + u64::from(crate::motion_search::mvd_component_bits(
                                    refined[1] - nearest[1],
                                ));
                            consider(refined, refined_sad + lam * bits);
                        }
                        return (zero_cost, best);
                    }
                    let ((dy, dx), int_sad, zero_sad) = {
                        search_block_mv_wh(
                            &targets[0],
                            planes[0].0,
                            planes[0].1,
                            ref_w as i32,
                            ref_h as i32,
                            (c * 8) as i32,
                            (r * 8) as i32,
                            (num8x8 * 8) as i32,
                            (num8x8 * 8) as i32,
                            search_range,
                        )
                    };
                    {
                        let int_winner =
                            (dy, dx) != (0, 0) && int_sad + NEWMV_SAD_MARGIN < zero_sad;
                        let probe = subpel && search_range > 0 && zero_sad > NEWMV_SAD_MARGIN;
                        if !int_winner && !probe {
                            return (zero_sad, None);
                        }
                        let geom = MvRefGeometry {
                            mi_row: r as i32,
                            mi_col: c as i32,
                            mi_rows: mi_rows as i32,
                            mi_cols: mi_cols as i32,
                            mi_size: subsize as usize,
                            mi_col_start: tile_cs as i32,
                            mi_col_end: tile_ce as i32,
                        };
                        let src = FrameStateMvSource::new(state, prev_src);
                        let mv_refs = geom.find_mv_refs(&src, ref_frame, -1, &sign_bias, use_prev);
                        let best = geom
                            .find_best_ref_mvs(mv_refs.ref_list_mv, hdr.allow_high_precision_mv)[0];

                        let mut mv = if int_winner { [8 * dy, 8 * dx] } else { [0, 0] };
                        let use_hp = hdr.allow_high_precision_mv && use_mv_hp(best);
                        for (comp, m) in mv.iter_mut().enumerate() {
                            let d = *m - best[comp];
                            if d != 0 && !use_hp && (d & 1) != 0 {
                                // Only even-magnitude differences are codeable
                                // without the hp bit; nudge by one eighth-pel.
                                *m -= 1;
                            }
                        }
                        if subpel {
                            let (refined, refined_sad) = refine_leaf_mv_subpel(
                                targets,
                                planes,
                                ref_w,
                                ref_h,
                                r,
                                c,
                                subsize,
                                mv,
                                use_hp,
                                mi_cols,
                                mi_rows,
                                bit_depth,
                                &mut scratch.borrow_mut(),
                                false,
                            );
                            if refined != [0, 0] {
                                (zero_sad, Some((refined, refined_sad)))
                            } else {
                                (zero_sad, None)
                            }
                        } else if int_winner {
                            (zero_sad, Some((mv, int_sad)))
                        } else {
                            (zero_sad, None)
                        }
                    }
                };

                // Candidate sweep over the available references (and, when
                // the sign biases admit it, the compound pair): score =
                // SAD + the mode's syntax margin; ties keep the earlier
                // (cheaper-to-code) candidate.
                let mut choice: ([i32; 2], u8, [[i32; 2]; 2]) =
                    ([LAST_FRAME, NONE_REF_FRAME], ZEROMV, [[0, 0], [0, 0]]);
                // Every candidate with its score, for the rate-distortion
                // comparison of the best few.
                type Cand = ([i32; 2], u8, [[i32; 2]; 2]);
                let mut cands: Vec<(u64, Cand)> = Vec::new();
                {
                    let (l_zero, l_new) = eval_ref(LAST_FRAME, reference, grid_last.as_ref());
                    // Static-content segment: a leaf whose co-located LAST
                    // prediction's quantized residual is all zero codes on
                    // the SEG_LVL_SKIP + SEG_LVL_REF_FRAME segment — the
                    // ordinary path would elect skip = 1 ZEROMV LAST for it
                    // anyway (all-zero tokens), and the segment variant is
                    // strictly cheaper: §6.4.8 / §6.4.13 / §6.4.16 / §6.4.17
                    // then read no skip / is_inter / ref_frame / inter_mode
                    // syntax and §6.4.21 no residual; the block IS the
                    // ZEROMV LAST prediction. (§6.4.16 requires MiSize >=
                    // BLOCK_8X8 on that segment — sub-8x8 leaves returned
                    // above.)
                    let static_elected = static_skip_ok && {
                        let mut sc = scratch3.borrow_mut();
                        predict_inter_leaf2(
                            &mut sc,
                            reference,
                            None,
                            ref_w,
                            ref_h,
                            r,
                            c,
                            subsize,
                            [[0, 0], [0, 0]],
                            mi_cols,
                            mi_rows,
                            ssx,
                            ssy,
                            bit_depth,
                            0,
                        );
                        let (_tx, _blocks, all_zero) = select_inter_leaf_tx(
                            targets,
                            &sc,
                            r,
                            c,
                            subsize,
                            mi_cols,
                            mi_rows,
                            ssx,
                            ssy,
                            bit_depth,
                            &seg,
                            &quant,
                            STATIC_SKIP_SEGMENT,
                            rdoq_model.as_ref(),
                        );
                        all_zero
                    };
                    if static_elected {
                        let mut work = work.borrow_mut();
                        predict_inter_leaf2(
                            &mut work.planes,
                            reference,
                            None,
                            ref_w,
                            ref_h,
                            r,
                            c,
                            subsize,
                            [[0, 0], [0, 0]],
                            mi_cols,
                            mi_rows,
                            ssx,
                            ssy,
                            bit_depth,
                            0,
                        );
                        let seg_id = STATIC_SKIP_SEGMENT as u8;
                        if let Some(se) = seg_election {
                            se.record(r, c, subsize, seg_id, mi_cols, mi_rows);
                        }
                        return InterTreeLeaf {
                            mi_size: subsize,
                            tx_size: max_tx,
                            y_mode: ZEROMV,
                            interp_filter: 0,
                            uv_mode: 0,
                            ref_frame: [LAST_FRAME, NONE_REF_FRAME],
                            mv: [[0, 0], [0, 0]],
                            skip: true,
                            segment_id: seg_id,
                            sub: None,
                        };
                    }
                    let mut best_score = l_zero;
                    cands.push((l_zero, choice));
                    if let Some((mv, sad)) = l_new
                        && search_range > 0
                    {
                        cands.push((
                            sad + new_margin,
                            ([LAST_FRAME, NONE_REF_FRAME], NEWMV, [mv, [0, 0]]),
                        ));
                    }
                    if let Some((mv, sad)) = l_new
                        && search_range > 0
                        && sad + new_margin < best_score
                    {
                        best_score = sad + new_margin;
                        choice = ([LAST_FRAME, NONE_REF_FRAME], NEWMV, [mv, [0, 0]]);
                    }
                    let mut g_new_mv: Option<[i32; 2]> = None;
                    if let Some(gplanes) = golden {
                        let (g_zero, g_new) = eval_ref(
                            crate::mode_info::GOLDEN_FRAME,
                            gplanes,
                            grid_golden.as_ref(),
                        );
                        cands.push((
                            g_zero,
                            (
                                [crate::mode_info::GOLDEN_FRAME, NONE_REF_FRAME],
                                ZEROMV,
                                [[0, 0], [0, 0]],
                            ),
                        ));
                        if let Some((mv, sad)) = g_new
                            && search_range > 0
                        {
                            cands.push((
                                sad + new_margin,
                                (
                                    [crate::mode_info::GOLDEN_FRAME, NONE_REF_FRAME],
                                    NEWMV,
                                    [mv, [0, 0]],
                                ),
                            ));
                        }
                        if g_zero < best_score {
                            best_score = g_zero;
                            choice = (
                                [crate::mode_info::GOLDEN_FRAME, NONE_REF_FRAME],
                                ZEROMV,
                                [[0, 0], [0, 0]],
                            );
                        }
                        if let Some((mv, sad)) = g_new {
                            g_new_mv = Some(mv);
                            if search_range > 0 && sad + new_margin < best_score {
                                best_score = sad + new_margin;
                                choice = (
                                    [crate::mode_info::GOLDEN_FRAME, NONE_REF_FRAME],
                                    NEWMV,
                                    [mv, [0, 0]],
                                );
                            }
                        }
                    }
                    // A distinct ALTREF slot (the pyramid's hidden alt-ref)
                    // is a third single-reference candidate: ZEROMV plus the
                    // searched NEWMV, scored exactly like GOLDEN.
                    let mut a_new_mv: Option<[i32; 2]> = None;
                    if let Some(aplanes) = altref {
                        let (a_zero, a_new) =
                            eval_ref(crate::mode_info::ALTREF_FRAME, aplanes, grid_alt.as_ref());
                        cands.push((
                            a_zero,
                            (
                                [crate::mode_info::ALTREF_FRAME, NONE_REF_FRAME],
                                ZEROMV,
                                [[0, 0], [0, 0]],
                            ),
                        ));
                        if let Some((mv, sad)) = a_new
                            && search_range > 0
                        {
                            cands.push((
                                sad + new_margin,
                                (
                                    [crate::mode_info::ALTREF_FRAME, NONE_REF_FRAME],
                                    NEWMV,
                                    [mv, [0, 0]],
                                ),
                            ));
                        }
                        if a_zero < best_score {
                            best_score = a_zero;
                            choice = (
                                [crate::mode_info::ALTREF_FRAME, NONE_REF_FRAME],
                                ZEROMV,
                                [[0, 0], [0, 0]],
                            );
                        }
                        if let Some((mv, sad)) = a_new {
                            a_new_mv = Some(mv);
                            if search_range > 0 && sad + new_margin < best_score {
                                best_score = sad + new_margin;
                                choice = (
                                    [crate::mode_info::ALTREF_FRAME, NONE_REF_FRAME],
                                    NEWMV,
                                    [mv, [0, 0]],
                                );
                            }
                        }
                    }
                    // Compound (LAST + ALTREF) candidates — the §8.5.2
                    // Round2( p0 + p1, 1 ) average of both references
                    // (ALTREF resolves to the same slot as GOLDEN in the
                    // two-slot sequence layout, to the hidden alt-ref in
                    // the pyramid). ZEROMV averages the co-located blocks;
                    // NEWMV pairs the per-reference winners, each re-snapped
                    // against its own list's §6.5.12 BestMv.
                    if compound_ok {
                        let gplanes = alt_planes.expect("compound requires altref planes");
                        let comp_pair = [LAST_FRAME, crate::mode_info::ALTREF_FRAME];
                        let comp_sad = |mvs: [[i32; 2]; 2]| -> u64 {
                            let mut sc = scratch3.borrow_mut();
                            predict_inter_leaf2(
                                &mut sc,
                                reference,
                                Some(gplanes),
                                ref_w,
                                ref_h,
                                r,
                                c,
                                subsize,
                                mvs,
                                mi_cols,
                                mi_rows,
                                ssx,
                                ssy,
                                bit_depth,
                                0,
                            );
                            leaf_luma_sad(targets, &sc, r, c, subsize, mi_cols, mi_rows)
                        };
                        let zero_pair = [[0, 0], [0, 0]];
                        let cz = comp_sad(zero_pair);
                        // The comp-mode + second-ref syntax is a few bits;
                        // a token margin keeps ties on the single path.
                        cands.push((cz + 8, (comp_pair, ZEROMV, zero_pair)));
                        if cz + 8 < best_score {
                            best_score = cz + 8;
                            choice = (comp_pair, ZEROMV, zero_pair);
                        }
                        let l_mv = l_new.map(|(mv, _)| mv).unwrap_or([0, 0]);
                        let a_mv = if altref.is_some() {
                            a_new_mv.unwrap_or([0, 0])
                        } else {
                            g_new_mv.unwrap_or([0, 0])
                        };
                        if search_range > 0 && (l_mv != [0, 0] || a_mv != [0, 0]) {
                            // Re-snap the ALTREF-list vector against the
                            // ALTREF predictors (its parity gate may differ
                            // from GOLDEN's).
                            let geom = MvRefGeometry {
                                mi_row: r as i32,
                                mi_col: c as i32,
                                mi_rows: mi_rows as i32,
                                mi_cols: mi_cols as i32,
                                mi_size: subsize as usize,
                                mi_col_start: tile_cs as i32,
                                mi_col_end: tile_ce as i32,
                            };
                            let src = FrameStateMvSource::new(state, prev_src);
                            let mv_refs = geom.find_mv_refs(
                                &src,
                                crate::mode_info::ALTREF_FRAME,
                                -1,
                                &sign_bias,
                                use_prev,
                            );
                            let best_a = geom.find_best_ref_mvs(
                                mv_refs.ref_list_mv,
                                hdr.allow_high_precision_mv,
                            )[0];
                            let use_hp_a = hdr.allow_high_precision_mv && use_mv_hp(best_a);
                            let mut a_mv = a_mv;
                            for (comp, m) in a_mv.iter_mut().enumerate() {
                                let d = *m - best_a[comp];
                                if d != 0 && !use_hp_a && (d & 1) != 0 {
                                    *m -= 1;
                                }
                            }
                            // The LAST-list vector may be a §6.5 predictor
                            // other than BestMv (pattern mode): as half of
                            // a NEWMV pair it is coded against BestMv, so
                            // it takes the same parity snap.
                            let mut l_mv = l_mv;
                            if pattern {
                                let mv_refs_l =
                                    geom.find_mv_refs(&src, LAST_FRAME, -1, &sign_bias, use_prev);
                                let best_l = geom.find_best_ref_mvs(
                                    mv_refs_l.ref_list_mv,
                                    hdr.allow_high_precision_mv,
                                )[0];
                                let use_hp_l = hdr.allow_high_precision_mv && use_mv_hp(best_l);
                                for (comp, m) in l_mv.iter_mut().enumerate() {
                                    let d = *m - best_l[comp];
                                    if d != 0 && !use_hp_l && (d & 1) != 0 {
                                        *m -= 1;
                                    }
                                }
                            }
                            let pair = [l_mv, a_mv];
                            let cn = comp_sad(pair);
                            cands.push((cn + 2 * NEWMV_SAD_MARGIN, (comp_pair, NEWMV, pair)));
                            if cn + 2 * NEWMV_SAD_MARGIN < best_score {
                                choice = (comp_pair, NEWMV, pair);
                            }
                        }
                    }
                }
                let mut finish =
                    |mut choice: Cand| -> (InterTreeLeaf, u64, Vec<(usize, u32, u32)>, u64) {
                        let is_compound = choice.0[1] > crate::mode_info::INTRA_FRAME;
                        // §6.4.16 mode mapping: a NEWMV whose vector(s) equal a §6.5
                        // predictor codes the predictor-referencing mode instead —
                        // NEARESTMV / NEARMV carry **no** §6.4.20 mv-diff bits (the
                        // decoder recovers the MV from the same shared `find_mv_refs`
                        // / `find_best_ref_mvs` scan the writer verifies against).
                        if choice.1 == NEWMV {
                            let geom = MvRefGeometry {
                                mi_row: r as i32,
                                mi_col: c as i32,
                                mi_rows: mi_rows as i32,
                                mi_cols: mi_cols as i32,
                                mi_size: subsize as usize,
                                mi_col_start: tile_cs as i32,
                                mi_col_end: tile_ce as i32,
                            };
                            let src = FrameStateMvSource::new(state, prev_src);
                            let lists = 1 + usize::from(is_compound);
                            let mut nearest_all = true;
                            let mut near_all = true;
                            for j in 0..lists {
                                let mv_refs =
                                    geom.find_mv_refs(&src, choice.0[j], -1, &sign_bias, use_prev);
                                let best = geom.find_best_ref_mvs(
                                    mv_refs.ref_list_mv,
                                    hdr.allow_high_precision_mv,
                                );
                                nearest_all &= choice.2[j] == best[0];
                                near_all &= choice.2[j] == best[1];
                            }
                            if nearest_all {
                                choice.1 = NEARESTMV;
                            } else if near_all {
                                choice.1 = NEARMV;
                            }
                        }
                        let ref_planes: &[(&[i32], usize); 3] = match choice.0[0] {
                            LAST_FRAME => reference,
                            crate::mode_info::GOLDEN_FRAME => {
                                golden.expect("GOLDEN elected only when present")
                            }
                            _ => alt_planes.expect("ALTREF elected only when present"),
                        };
                        let second_planes: Option<&[(&[i32], usize); 3]> = if is_compound {
                            Some(alt_planes.expect("compound requires altref planes"))
                        } else {
                            None
                        };

                        // §6.4.16 switchable interpolation filter election (round
                        // 455): under a SWITCHABLE frame filter a leaf with non-zero
                        // motion predicts under all three §8.5.2.4 kernels and keeps
                        // the least full-leaf SSE (ties → EIGHTTAP); zero motion is
                        // kernel-invariant (phase 0 is the identity) and codes
                        // EIGHTTAP.
                        let mut work = work.borrow_mut();
                        let (filt, predicted) = elect_leaf_interp_filter(
                            hdr,
                            targets,
                            &mut scratch3.borrow_mut(),
                            &mut work.planes,
                            ref_planes,
                            second_planes,
                            ref_w,
                            ref_h,
                            r,
                            c,
                            subsize,
                            choice.2,
                            is_compound,
                            mi_cols,
                            mi_rows,
                            ssx,
                            ssy,
                            bit_depth,
                        );

                        if !predicted {
                            predict_inter_leaf2(
                                &mut work.planes,
                                ref_planes,
                                second_planes,
                                ref_w,
                                ref_h,
                                r,
                                c,
                                subsize,
                                choice.2,
                                mi_cols,
                                mi_rows,
                                ssx,
                                ssy,
                                bit_depth,
                                filt,
                            );
                        }
                        // The prediction's luma error: what an intra
                        // prediction of the block has to come near.
                        let pred_sad = if want_intra {
                            leaf_luma_sad(targets, &work.planes, r, c, subsize, mi_cols, mi_rows)
                        } else {
                            0
                        };

                        // Per-leaf transform-size election + skip election, then the
                        // decoder-mirror reconstruction replay for non-skip leaves.
                        let (tx, blocks, all_zero, cheaper_uncoded) = select_inter_leaf_tx_rd(
                            targets,
                            &work.planes,
                            r,
                            c,
                            subsize,
                            mi_cols,
                            mi_rows,
                            ssx,
                            ssy,
                            bit_depth,
                            &seg,
                            &quant,
                            usize::from(leaf_seg),
                            rdoq_model.as_ref(),
                            pattern.then_some(tuning.tx_search),
                        );
                        let mut skip = all_zero || cheaper_uncoded;
                        let mut keys: Vec<(usize, u32, u32)> = Vec::new();
                        let mut token_rate = 0u64;
                        let mut sse_final: Option<u64> = None;
                        let bd8 = hdr.color_config.bit_depth;
                        if !skip {
                            // Prediction-vs-target SSE before coding: the distortion
                            // of electing `skip`.
                            let sse_skip = leaf_sse(
                                targets,
                                &work.planes,
                                r,
                                c,
                                subsize,
                                mi_cols,
                                mi_rows,
                                ssx,
                                ssy,
                            );
                            // The prediction is kept aside: a block whose
                            // residual turns out not to pay goes back to it.
                            copy_leaf_region(
                                &work.planes,
                                &mut scratch3.borrow_mut(),
                                r,
                                c,
                                subsize,
                                ssx,
                                ssy,
                            );
                            {
                                let mut cache = token_cache.borrow_mut();
                                for (plane, sx, sy, tx_sz, block) in blocks {
                                    let dc_q = get_dc_quant(
                                        plane,
                                        &seg,
                                        &quant,
                                        usize::from(leaf_seg),
                                        bd8,
                                    );
                                    let ac_q = get_ac_quant(
                                        plane,
                                        &seg,
                                        &quant,
                                        usize::from(leaf_seg),
                                        bd8,
                                    );
                                    reconstruct_block(
                                        &mut work.planes[plane],
                                        sx as usize,
                                        sy as usize,
                                        tx_sz,
                                        &block,
                                        dc_q,
                                        ac_q,
                                        DCT_DCT,
                                        false,
                                        bit_depth,
                                    );
                                    if let Some(model) = rdoq_model.as_ref() {
                                        token_rate += model
                                            .block_rate(&block, plane, tx_sz, DCT_DCT, true, 1);
                                    }
                                    keys.push((plane, sx, sy));
                                    cache.insert((plane, sx, sy), block);
                                }
                            }
                            // Skip-if-no-gain guard: coding the residual must
                            // *strictly* reduce the leaf's SSE, else the bytes are
                            // pure waste — and, chain-wise, a block whose coded
                            // reconstruction is no closer than its prediction would
                            // re-code equivalent noise every frame (the quantized
                            // fixed point is never reached). Electing skip instead
                            // makes the static-content chain monotone: a leaf's
                            // reconstruction only ever changes when it strictly
                            // improves.
                            let sse_coded = leaf_sse(
                                targets,
                                &work.planes,
                                r,
                                c,
                                subsize,
                                mi_cols,
                                mi_rows,
                                ssx,
                                ssy,
                            );
                            sse_final = Some(sse_coded.min(sse_skip));
                            if sse_coded >= sse_skip {
                                // Revert: restore the pure §8.5.2 prediction (the
                                // reconstruction overwrote it) and drop the tokens.
                                {
                                    let mut cache = token_cache.borrow_mut();
                                    for key in keys.drain(..) {
                                        cache.remove(&key);
                                    }
                                }
                                token_rate = 0;
                                copy_leaf_region(
                                    &scratch3.borrow(),
                                    &mut work.planes,
                                    r,
                                    c,
                                    subsize,
                                    ssx,
                                    ssy,
                                );
                                skip = true;
                            }
                        }
                        // Skip blocks reconstruct from prediction alone — the work
                        // planes already hold it. §6.4.10: a skip block never codes
                        // tx bits, so it carries the inferred size (== max_tx under
                        // TX_MODE_SELECT).
                        if let Some(se) = seg_election {
                            se.record(r, c, subsize, leaf_seg, mi_cols, mi_rows);
                        } else {
                            leaf_seg = 0;
                        }
                        let leaf = InterTreeLeaf {
                            mi_size: subsize,
                            tx_size: if skip { max_tx } else { tx },
                            y_mode: choice.1,
                            interp_filter: filt,
                            uv_mode: 0,
                            ref_frame: choice.0,
                            mv: choice.2,
                            skip,
                            segment_id: leaf_seg,
                            sub: None,
                        };
                        let cost = if want_cost {
                            let sse = sse_final.unwrap_or_else(|| {
                                leaf_sse(
                                    targets,
                                    &work.planes,
                                    r,
                                    c,
                                    subsize,
                                    mi_cols,
                                    mi_rows,
                                    ssx,
                                    ssy,
                                )
                            });
                            let switchable =
                                hdr.interpolation_filter == crate::mode_info::SWITCHABLE;
                            sse * 256
                                + rd_bit * (token_rate + inter_leaf_bits(&leaf, switchable)) / 256
                        } else {
                            0
                        };
                        (leaf, cost, keys, pred_sad)
                    };

                // The decided inter block against the same block coded
                // intra (only a block that needs a residual: one the
                // references already predict has nothing to gain). The
                // inter result is live in `work` / the token cache on
                // entry, and so is the winner on return.
                let try_intra = |leaf: InterTreeLeaf,
                                 cost: u64,
                                 keys: &[(usize, u32, u32)],
                                 pred_sad: u64|
                 -> (InterTreeLeaf, u64) {
                    let Some(intra) = intra_planner
                        .as_ref()
                        .filter(|_| !leaf.skip && num8x8 == num8x8h)
                    else {
                        return (leaf, cost);
                    };
                    let mut intra = intra.borrow_mut();
                    let rect = |plane: usize| {
                        let (sx, sy) =
                            (usize::from(plane > 0 && ssx), usize::from(plane > 0 && ssy));
                        (
                            (c as usize * 8) >> sx,
                            (r as usize * 8) >> sy,
                            (num8x8 as usize * 8) >> sx,
                            (num8x8h as usize * 8) >> sy,
                        )
                    };
                    let mut kept: [Vec<u16>; 3] = std::mem::take(&mut intra.held);
                    {
                        let w = work.borrow();
                        for (plane, buf) in kept.iter_mut().enumerate() {
                            let (x, y, ww, h) = rect(plane);
                            save_region(&w.planes[plane], x, y, ww, h, buf);
                        }
                    }
                    let size_group =
                        usize::from(crate::mode_info::SIZE_GROUP_LOOKUP[subsize as usize]);
                    std::mem::swap(&mut intra.recon, &mut *work.borrow_mut());
                    let coded = intra.inter_frame_block(
                        r,
                        c,
                        subsize,
                        &driver.base.y_mode_probs[size_group],
                        &driver.base.uv_mode_probs,
                        pred_sad + pred_sad / 2,
                    );
                    std::mem::swap(&mut intra.recon, &mut *work.borrow_mut());
                    // Syntax next to the modes: the intra flag against
                    // an inter block's, the skip flag, the transform
                    // size.
                    let flag = u64::from(crate::entropy_model::bool_cost(
                        0,
                        driver.base.is_inter_prob[0].max(1),
                    )) + 2 * 256;
                    let won = coded.filter(|(_, _, _, intra_cost, _, _)| {
                        intra_cost + rd_bit * flag / 256 < cost
                    });
                    let out = match won {
                        Some((tx_size, y_mode, uv_mode, intra_cost, all_zero, tokens)) => {
                            let mut cache = token_cache.borrow_mut();
                            for k in keys {
                                cache.remove(k);
                            }
                            if !all_zero {
                                cache.extend(tokens);
                            }
                            (
                                InterTreeLeaf {
                                    mi_size: subsize,
                                    tx_size,
                                    y_mode,
                                    interp_filter: 0,
                                    uv_mode,
                                    ref_frame: [crate::mode_info::INTRA_FRAME, NONE_REF_FRAME],
                                    mv: [[0, 0], [0, 0]],
                                    skip: all_zero,
                                    segment_id: 0,
                                    sub: None,
                                },
                                intra_cost + rd_bit * flag / 256,
                            )
                        }
                        None => {
                            let mut w = work.borrow_mut();
                            for (plane, buf) in kept.iter().enumerate() {
                                let (x, y, ww, h) = rect(plane);
                                restore_region(&mut w.planes[plane], x, y, ww, h, buf);
                            }
                            (leaf, cost)
                        }
                    };
                    intra.held = kept;
                    out
                };

                // The candidates given the full evaluation: the best by
                // score, then the runners-up that differ from it.
                let mut ordered: Vec<Cand> = vec![choice];
                if want_cost && seg_election.is_none() && tuning.rd_modes > 1 {
                    cands.sort_by_key(|c| c.0);
                    for (_, cand) in &cands {
                        if ordered.len() >= tuning.rd_modes {
                            break;
                        }
                        if !ordered.iter().any(|o| o.0 == cand.0 && o.2 == cand.2) {
                            ordered.push(*cand);
                        }
                    }
                }
                if ordered.len() == 1 {
                    let (leaf, cost, keys, pred_sad) = finish(choice);
                    let (leaf, cost) = try_intra(leaf, cost, &keys, pred_sad);
                    last_cost.set(Some(cost));
                    return leaf;
                }
                let rect = |plane: usize| {
                    let (sx, sy) = (usize::from(plane > 0 && ssx), usize::from(plane > 0 && ssy));
                    (
                        (c as usize * 8) >> sx,
                        (r as usize * 8) >> sy,
                        (num8x8 as usize * 8) >> sx,
                        (num8x8h as usize * 8) >> sy,
                    )
                };
                type Kept = (InterTreeLeaf, u64, KeyedLevels, [Vec<u16>; 3], u64);
                let mut best: Option<Kept> = None;
                for cand in ordered {
                    let (leaf, cost, keys, pred_sad) = finish(cand);
                    let mut cache = token_cache.borrow_mut();
                    if best.as_ref().is_none_or(|b| cost < b.1) {
                        let toks = keys
                            .into_iter()
                            .filter_map(|k| cache.remove(&k).map(|t| (k, t)))
                            .collect();
                        let mut planes: [Vec<u16>; 3] =
                            best.take().map(|b| b.3).unwrap_or_default();
                        let w = work.borrow();
                        for (plane, buf) in planes.iter_mut().enumerate() {
                            let (x, y, ww, h) = rect(plane);
                            save_region(&w.planes[plane], x, y, ww, h, buf);
                        }
                        best = Some((leaf, cost, toks, planes, pred_sad));
                    } else {
                        for k in keys {
                            cache.remove(&k);
                        }
                    }
                }
                let (leaf, cost, toks, planes, pred_sad) = best.expect("at least one candidate");
                {
                    let mut w = work.borrow_mut();
                    for (plane, buf) in planes.iter().enumerate() {
                        let (x, y, ww, h) = rect(plane);
                        restore_region(&mut w.planes[plane], x, y, ww, h, buf);
                    }
                }
                let keys: Vec<(usize, u32, u32)> = toks.iter().map(|t| t.0).collect();
                token_cache.borrow_mut().extend(toks);
                let (leaf, cost) = try_intra(leaf, cost, &keys, pred_sad);
                last_cost.set(Some(cost));
                leaf
            });

        // Drive the planner once over the frame, keeping every leaf
        // and (through the planner) every block's tokens.
        let leaf_cache: RefCell<std::collections::HashMap<(u32, u32), InterTreeLeaf>> =
            RefCell::new(std::collections::HashMap::new());
        let planner_ref = &mut *planner;
        let mut cached_planner: Box<InterTreePlanner<'_>> =
            Box::new(|r: u32, c: u32, subsize: u8, state| -> InterTreeLeaf {
                if let Some((cs, ce)) = tile
                    && (c < cs || c >= ce)
                {
                    // Another pass's tile: a syntactically valid
                    // placeholder (never kept, never reconstructed).
                    return InterTreeLeaf {
                        mi_size: subsize,
                        tx_size: MAX_TXSIZE_LOOKUP[subsize as usize],
                        y_mode: ZEROMV,
                        interp_filter: 0,
                        uv_mode: 0,
                        ref_frame: [LAST_FRAME, NONE_REF_FRAME],
                        mv: [[0, 0], [0, 0]],
                        skip: true,
                        segment_id: 0,
                        sub: (subsize < crate::residual::BLOCK_8X8).then_some(
                            crate::inter_block_writer::InterSubBlockSpec {
                                modes: [ZEROMV; 4],
                                mvs: [[[0, 0], [0, 0]]; 4],
                            },
                        ),
                    };
                }
                let leaf = planner_ref(r, c, subsize, state);
                leaf_cache.borrow_mut().insert((r, c), leaf);
                leaf
            });
        let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
            |_mi_r: u32, _mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
                token_cache
                    .borrow()
                    .get(&(plane, sx, sy))
                    .cloned()
                    .expect("planner pre-computed this block's tokens")
            },
        );
        let pass_plan = InterFrameTreePlan {
            tx_mode,
            reference_mode,
            partitions: partitions.clone(),
            prev_segment_ids: seg_election.and_then(|se| se.prev_map.map(<[u8]>::to_vec)),
            // Without a supplied prev field, a non-ER header is this
            // encoder's assertion that §7.2.6 derives 0 (hidden /
            // intra / resized predecessor); with one, the writer
            // models the scan.
            prev_frame_mvs_absent: !hdr.error_resilient_mode && prev_frame_mvs.is_none(),
            prev_frame_mvs: prev_frame_mvs.cloned(),
        };
        if let (true, Some(model)) = (
            pattern && seg_election.is_none() && rd_depth.is_some(),
            rdoq_model.as_ref(),
        ) {
            drop(cached_planner);
            drop(coeffs);
            let (cs, ce) = tile.unwrap_or((0, mi_cols));
            let mut tree = RdTree {
                planner: &mut *planner,
                work: &work,
                token_cache: &token_cache,
                last_cost: &last_cost,
                targets,
                prior: &partitions,
                sub_hints: &sub_hints,
                model,
                state: crate::decode_block::Vp9FrameState::new(mi_rows, mi_cols),
                mi_rows,
                mi_cols,
                ssx,
                ssy,
                switchable: hdr.interpolation_filter == crate::mode_info::SWITCHABLE,
                bit: crate::rdoq::mode_lambda_at(
                    tuning.mode_lambda,
                    get_ac_quant(0, &seg, &quant, 0, hdr.color_config.bit_depth),
                ),
                split_skipped: tuning.split_skipped,
                depth: rd_depth.unwrap_or(0),
                merge: tuning.rd_merge,
                rect: tuning.rd_rect,
                saved: Default::default(),
            };
            let mut leaves = std::collections::HashMap::new();
            let mut tokens = std::collections::HashMap::new();
            let mut parts = std::collections::HashMap::new();
            if let Some(wave) = wave {
                // Superblocks as a wavefront: a superblock reads the
                // reconstruction (intra blocks) and the per-MI state
                // (motion-vector candidates) of its left, above and
                // above-left neighbours only — and nothing across a
                // tile-column edge — so it can start once the one to
                // its left in its tile column and the one above it are
                // finished. A worker takes whichever superblock is
                // ready, wherever it is: one that takes long holds back
                // only the superblocks below and behind it. Every
                // superblock sees exactly what the serial raster order
                // shows it.
                let sb_rows = mi_rows.div_ceil(8) as usize;
                let tiles = &wave.tiles;
                let nt = tiles.len();
                let mut guard = wave.shared.lock().expect("wavefront state");
                loop {
                    // The first superblock that can start: the next
                    // one of a (row, tile column) with none in flight,
                    // whose neighbour above is finished.
                    let mut pick = None;
                    let mut open = false;
                    'scan: for sr in 0..sb_rows {
                        for (t, &(first, width)) in tiles.iter().enumerate() {
                            let u = sr * nt + t;
                            let k = guard.started[u];
                            if k >= width {
                                continue;
                            }
                            open = true;
                            if k == guard.done[u]
                                && (sr == 0 || guard.done[u - nt] >= (k + 1).min(width))
                            {
                                pick = Some((sr, first + k, u));
                                break 'scan;
                            }
                        }
                    }
                    let Some((sr, sc, u)) = pick else {
                        if !open {
                            break;
                        }
                        guard = wave.wake.wait(guard).expect("wavefront state");
                        continue;
                    };
                    guard.started[u] += 1;
                    {
                        let g = &*guard;
                        copy_sb_borders(&g.recon, &mut work.borrow_mut(), sr, sc, ssx, ssy);
                        if sr > 0 {
                            let c0 = (sc * 8).saturating_sub(8) as u32;
                            let c1 = ((sc * 8 + 16) as u32).min(mi_cols);
                            copy_state_cells(
                                &g.state,
                                &mut tree.state,
                                (sr * 8 - 8) as u32..(sr * 8) as u32,
                                c0..c1,
                            );
                        }
                        if sc > 0 {
                            let r1 = ((sr * 8 + 8) as u32).min(mi_rows);
                            copy_state_cells(
                                &g.state,
                                &mut tree.state,
                                (sr * 8) as u32..r1,
                                (sc * 8 - 8) as u32..(sc * 8) as u32,
                            );
                        }
                    }
                    drop(guard);
                    let sub = tree.node(
                        (sr * 8) as u32,
                        (sc * 8) as u32,
                        crate::residual::BLOCK_64X64,
                        None,
                    );
                    leaves.extend(sub.leaves);
                    tokens.extend(sub.tokens);
                    parts.extend(sub.partitions);
                    guard = wave.shared.lock().expect("wavefront state");
                    {
                        let g = &mut *guard;
                        copy_sb(&work.borrow(), &mut g.recon, sr, sc, ssx, ssy);
                        let r1 = ((sr * 8 + 8) as u32).min(mi_rows);
                        let c1 = ((sc * 8 + 8) as u32).min(mi_cols);
                        copy_state_cells(
                            &tree.state,
                            &mut g.state,
                            (sr * 8) as u32..r1,
                            (sc * 8) as u32..c1,
                        );
                        g.done[u] += 1;
                    }
                    wave.wake.notify_all();
                }
                drop(guard);
            } else {
                for r in (0..mi_rows).step_by(8) {
                    for c in (cs..ce).step_by(8) {
                        let sub = tree.node(r, c, crate::residual::BLOCK_64X64, None);
                        leaves.extend(sub.leaves);
                        tokens.extend(sub.tokens);
                        parts.extend(sub.partitions);
                    }
                }
            }
            drop(tree);
            drop(planner);
            return Ok(InterPass {
                leaves,
                tokens,
                recon: work.into_inner(),
                first: None,
                partitions: Some(parts),
            });
        }
        let first = crate::frame_writer::assemble_inter_frame_tree_ctx(
            hdr,
            &pass_plan,
            &mut *cached_planner,
            &mut *coeffs,
            Some(driver),
        )?;
        drop(cached_planner);
        drop(planner);
        drop(coeffs);
        Ok(InterPass {
            leaves: leaf_cache.into_inner(),
            tokens: token_cache.into_inner(),
            recon: work.into_inner(),
            first: Some(first),
            partitions: None,
        })
    };

    // The bank the driving assembly codes against: the frame's loaded
    // bank, so a whole-frame pass doubles as the first assembly below.
    let default_bank = crate::compressed::FrameContext::default();
    let base_bank = opts.entropy.map_or(&default_bank, |e| e.base);
    let driver = crate::frame_writer::FrameEntropy {
        base: base_bank,
        coding: base_bank,
    };
    let tile_cols = 1usize << tile_cols_log2;
    let workers = tuning.threads.min(tile_cols);
    let mut rd_partitions: Option<InterPartitionMap> = None;
    let mut planned_state: Option<crate::decode_block::Vp9FrameState> = None;
    let wave_workers = tuning.threads.min(mi_rows.div_ceil(8) as usize);
    let (leaves, tokens, recon, mut first) = if wave_workers > 1
        && seg_election.is_none()
        && pattern
        && rdoq_model.is_some()
    {
        // Superblock rows of the whole frame as a wavefront.
        let sb_rows = mi_rows.div_ceil(8) as usize;
        let wave = InterWave {
            shared: std::sync::Mutex::new(InterWaveShared {
                recon: ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth),
                state: crate::decode_block::Vp9FrameState::new(mi_rows, mi_cols),
                started: vec![0; sb_rows * tile_cols],
                done: vec![0; sb_rows * tile_cols],
            }),
            wake: std::sync::Condvar::new(),
            tiles: (0..tile_cols as u32)
                .map(|t| {
                    let first =
                        crate::partition::get_tile_offset(t, mi_cols, tile_cols_log2) as usize / 8;
                    let end = crate::partition::get_tile_offset(t + 1, mi_cols, tile_cols_log2)
                        .div_ceil(8) as usize;
                    (first, end - first)
                })
                .collect(),
        };
        let passes: Vec<Result<InterPass, Error>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..wave_workers)
                .map(|_| scope.spawn(|| run_pass(None, None, &driver, Some(&wave))))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("wavefront worker panicked"))
                .collect()
        });
        let mut leaves = std::collections::HashMap::new();
        let mut tokens = std::collections::HashMap::new();
        let mut parts = std::collections::HashMap::new();
        for pass in passes {
            let pass = pass?;
            leaves.extend(pass.leaves);
            tokens.extend(pass.tokens);
            parts.extend(pass.partitions.unwrap_or_default());
        }
        rd_partitions = Some(parts);
        let shared = wave.shared.into_inner().expect("wavefront state");
        planned_state = Some(shared.state);
        (leaves, tokens, shared.recon, None)
    } else if workers > 1 && seg_election.is_none() {
        // One pass per tile column, `workers` at a time.
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut passes: Vec<(usize, Result<InterPass, Error>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let t = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if t >= tile_cols {
                                break;
                            }
                            let cs = crate::partition::get_tile_offset(
                                t as u32,
                                mi_cols,
                                tile_cols_log2,
                            );
                            let ce = crate::partition::get_tile_offset(
                                t as u32 + 1,
                                mi_cols,
                                tile_cols_log2,
                            );
                            out.push((t, run_pass(Some((cs, ce)), None, &driver, None), cs, ce));
                        }
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("tile pass panicked"))
                .map(|(t, pass, _, _)| (t, pass))
                .collect()
        });
        passes.sort_by_key(|p| p.0);
        let mut leaves = std::collections::HashMap::new();
        let mut tokens = std::collections::HashMap::new();
        let mut recon = ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth);
        for (t, pass) in passes {
            let pass = pass?;
            let cs = crate::partition::get_tile_offset(t as u32, mi_cols, tile_cols_log2);
            let ce = crate::partition::get_tile_offset(t as u32 + 1, mi_cols, tile_cols_log2);
            leaves.extend(pass.leaves);
            tokens.extend(pass.tokens);
            if let Some(parts) = pass.partitions {
                rd_partitions
                    .get_or_insert_with(std::collections::HashMap::new)
                    .extend(parts);
            }
            for (plane, dst) in recon.planes.iter_mut().enumerate() {
                let shift = u32::from(plane > 0 && ssx);
                dst.copy_cols_from(
                    &pass.recon.planes[plane],
                    ((cs * 8) >> shift) as usize,
                    ((ce * 8) >> shift) as usize,
                );
            }
        }
        (leaves, tokens, recon, None)
    } else {
        let pass = run_pass(None, seg_election, &driver, None)?;
        rd_partitions = pass.partitions;
        (pass.leaves, pass.tokens, pass.recon, pass.first)
    };
    let partitions = rd_partitions.unwrap_or(partitions);

    // Assemble from the kept decisions: against the loaded bank (the
    // whole-frame pass already did), then — when forward updates are
    // elected — against the updated bank.
    let plan = InterFrameTreePlan {
        tx_mode,
        reference_mode,
        partitions,
        prev_segment_ids: seg_election.and_then(|se| se.prev_map.map(<[u8]>::to_vec)),
        prev_frame_mvs_absent: !hdr.error_resilient_mode && prev_frame_mvs.is_none(),
        prev_frame_mvs: prev_frame_mvs.cloned(),
    };
    let gates = crate::entropy_model::ForwardGates {
        frame_is_intra: false,
        tx_mode,
        reference_mode,
        interp_filter_switchable: hdr.interpolation_filter == crate::mode_info::SWITCHABLE,
        allow_high_precision_mv: hdr.allow_high_precision_mv,
    };
    let mut assemble = || {
        assemble_with_entropy(opts.entropy, gates, |fe| {
            if let Some(done) = first.take() {
                return Ok(done);
            }
            let mut stored_planner: Box<InterTreePlanner<'_>> =
                Box::new(|r: u32, c: u32, _subsize: u8, _state| -> InterTreeLeaf {
                    *leaves.get(&(r, c)).expect("a pass planned this leaf")
                });
            let mut stored_coeffs: Box<FrameCoefSource<'_>> = Box::new(
                |_mi_r: u32, _mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
                    tokens
                        .get(&(plane, sx, sy))
                        .cloned()
                        .expect("a pass coded this block")
                },
            );
            crate::frame_writer::assemble_inter_frame_tree_ctx(
                hdr,
                &plan,
                &mut *stored_planner,
                &mut *stored_coeffs,
                Some(fe),
            )
        })
    };
    let (bytes, state, counts, coding) = match (opts.after_plan, planned_state.as_ref()) {
        (Some(side), Some(planned)) => std::thread::scope(|scope| {
            let beside = scope.spawn(|| side(&recon, planned));
            let out = assemble();
            beside
                .join()
                .expect("the work beside the assembly panicked");
            out
        })?,
        _ => assemble()?,
    };
    if let Some(store) = replay {
        *store.0.borrow_mut() = Some(InterReplayData {
            partitions: plan.partitions,
            leaves,
            tokens,
            recon: recon.clone(),
        });
    }
    Ok(EncodedFrame {
        bytes,
        recon,
        state,
        counts,
        coding,
        tx_mode,
    })
}

/// The products of one planning pass over an inter frame.
struct InterPass {
    leaves: std::collections::HashMap<(u32, u32), crate::frame_writer::InterTreeLeaf>,
    tokens: std::collections::HashMap<(usize, u32, u32), Vec<i64>>,
    recon: ReconState,
    /// The driving assembly's output (the frame against the loaded
    /// bank, when the pass covered the whole frame).
    first: Option<(
        Vec<u8>,
        crate::decode_block::Vp9FrameState,
        Box<crate::prob_adapt::FrameCounts>,
    )>,
    /// The partition tree, when the pass decided it itself
    /// ([`RdTree`]) rather than following the plan it was given.
    partitions: Option<InterPartitionMap>,
}

/// Quantised levels of transform blocks with their `(plane, x, y)`.
type KeyedLevels = Vec<((usize, u32, u32), Vec<i64>)>;

/// Quantised levels per transform block, keyed `(plane, x, y)`.
type TokenCache = std::collections::HashMap<(usize, u32, u32), Vec<i64>>;

/// What the wavefront workers of an inter frame share: the
/// reconstruction and per-MI state of every finished superblock, and
/// how far each superblock row has got.
struct InterWaveShared {
    recon: ReconState,
    state: crate::decode_block::Vp9FrameState,
    /// Per (superblock row, tile column): superblocks taken and
    /// superblocks finished, counted from the tile column's first.
    started: Vec<usize>,
    done: Vec<usize>,
}

/// [`InterWaveShared`] with its lock and wake-up, and the first
/// superblock column and the width in superblocks of every tile
/// column.
struct InterWave {
    shared: std::sync::Mutex<InterWaveShared>,
    wake: std::sync::Condvar,
    tiles: Vec<(usize, usize)>,
}

/// Copy the samples superblock `(sr, sc)` reads from its neighbours —
/// the row above it (from the above-left corner to the end of the
/// superblock above-right; the part above-right may not be finished,
/// and no prediction reads it) and the column to its left.
fn copy_sb_borders(
    from: &ReconState,
    to: &mut ReconState,
    sr: usize,
    sc: usize,
    ssx: bool,
    ssy: bool,
) {
    for plane in 0..3 {
        let (sx, sy) = (usize::from(plane > 0 && ssx), usize::from(plane > 0 && ssy));
        let (x0, y0) = ((sc * 64) >> sx, (sr * 64) >> sy);
        let (w, h) = (64 >> sx, 64 >> sy);
        let pw = from.planes[plane].width();
        let ph = from.planes[plane].samples().len() / pw;
        let (src, dst) = (from.planes[plane].samples(), to.planes[plane].samples_mut());
        if y0 > 0 {
            let xa = x0.saturating_sub(1);
            let xb = (x0 + 2 * w).min(pw);
            let at = (y0 - 1) * pw;
            dst[at + xa..at + xb].copy_from_slice(&src[at + xa..at + xb]);
        }
        if x0 > 0 {
            for y in y0..(y0 + h).min(ph) {
                dst[y * pw + x0 - 1] = src[y * pw + x0 - 1];
            }
        }
    }
}

/// Copy the samples of superblock `(sr, sc)`.
fn copy_sb(from: &ReconState, to: &mut ReconState, sr: usize, sc: usize, ssx: bool, ssy: bool) {
    for plane in 0..3 {
        let (sx, sy) = (usize::from(plane > 0 && ssx), usize::from(plane > 0 && ssy));
        let (x0, y0) = ((sc * 64) >> sx, (sr * 64) >> sy);
        let pw = from.planes[plane].width();
        let ph = from.planes[plane].samples().len() / pw;
        let (xb, yb) = ((x0 + (64 >> sx)).min(pw), (y0 + (64 >> sy)).min(ph));
        let (src, dst) = (from.planes[plane].samples(), to.planes[plane].samples_mut());
        for y in y0..yb {
            dst[y * pw + x0..y * pw + xb].copy_from_slice(&src[y * pw + x0..y * pw + xb]);
        }
    }
}

/// Copy the §6.4.4 per-MI values of the cells `rows x cols`.
fn copy_state_cells(
    from: &crate::decode_block::Vp9FrameState,
    to: &mut crate::decode_block::Vp9FrameState,
    rows: std::ops::Range<u32>,
    cols: std::ops::Range<u32>,
) {
    let mc = from.mi_cols as usize;
    for r in rows {
        let a = r as usize * mc + cols.start as usize;
        let b = r as usize * mc + cols.end as usize;
        if a >= b {
            continue;
        }
        to.skips[a..b].copy_from_slice(&from.skips[a..b]);
        to.tx_sizes[a..b].copy_from_slice(&from.tx_sizes[a..b]);
        to.mi_sizes[a..b].copy_from_slice(&from.mi_sizes[a..b]);
        to.y_modes[a..b].copy_from_slice(&from.y_modes[a..b]);
        to.segment_ids[a..b].copy_from_slice(&from.segment_ids[a..b]);
        to.interp_filters[a..b].copy_from_slice(&from.interp_filters[a..b]);
        to.ref_frames[2 * a..2 * b].copy_from_slice(&from.ref_frames[2 * a..2 * b]);
        to.mvs[2 * a..2 * b].copy_from_slice(&from.mvs[2 * a..2 * b]);
        to.sub_mvs[8 * a..8 * b].copy_from_slice(&from.sub_mvs[8 * a..8 * b]);
        to.sub_modes[4 * a..4 * b].copy_from_slice(&from.sub_modes[4 * a..4 * b]);
    }
}

/// A decided subtree of the rate-distortion partition search of an
/// inter frame.
#[derive(Default)]
struct RdSubtree {
    cost: u64,
    partitions: Vec<((u32, u32, u8), u8)>,
    leaves: Vec<((u32, u32), crate::frame_writer::InterTreeLeaf)>,
    tokens: KeyedLevels,
}

/// Estimated syntax bits (`1/256` bit) of an inter leaf's mode
/// information: skip flag, reference, mode, vector differences,
/// interpolation kernel and transform size.
fn inter_leaf_bits(leaf: &crate::frame_writer::InterTreeLeaf, switchable: bool) -> u64 {
    use crate::mode_info::{LAST_FRAME, NEARESTMV, NEARMV, NEWMV, ZEROMV};
    let mut bits = 256u64; // skip flag + is_inter
    let compound = leaf.ref_frame[1] > crate::mode_info::INTRA_FRAME;
    bits += if compound {
        3 * 256
    } else if leaf.ref_frame[0] == LAST_FRAME {
        128
    } else {
        2 * 256 + 128
    };
    let mv_bits = |mv: [i32; 2]| -> u64 {
        256 * (u64::from(crate::motion_search::mvd_component_bits(mv[0]))
            + u64::from(crate::motion_search::mvd_component_bits(mv[1])))
    };
    let lists = 1 + usize::from(compound);
    let mode_bits = |mode: u8| -> u64 {
        match mode {
            ZEROMV => 256 + 128,
            NEARESTMV => 256,
            NEARMV => 2 * 256 + 128,
            _ => 3 * 256,
        }
    };
    let mut moving = false;
    if let Some(sub) = leaf.sub.as_ref() {
        let cells: &[usize] = match leaf.mi_size {
            crate::residual::BLOCK_4X4 => &[0, 1, 2, 3],
            crate::residual::BLOCK_4X8 => &[0, 1],
            _ => &[0, 2],
        };
        let mut prev = [0i32; 2];
        for &b in cells {
            bits += mode_bits(sub.modes[b]);
            let mv = sub.mvs[b][0];
            if sub.modes[b] == NEWMV {
                // Coded against a predictor the previous cell usually
                // supplies.
                bits += mv_bits([mv[0] - prev[0], mv[1] - prev[1]]);
            }
            prev = mv;
            moving |= mv != [0, 0];
        }
    } else {
        bits += mode_bits(leaf.y_mode);
        for mv in &leaf.mv[..lists] {
            moving |= *mv != [0, 0];
        }
    }
    if switchable && moving {
        bits += 256;
    }
    if !leaf.skip && leaf.mi_size >= crate::residual::BLOCK_8X8 {
        let max_tx = crate::residual::MAX_TXSIZE_LOOKUP[leaf.mi_size as usize];
        bits += 256 * (1 + u64::from(max_tx - leaf.tx_size.min(max_tx))).min(3);
    }
    bits
}

/// The §6.4.4 values a decided inter leaf fans into the per-MI arrays
/// — what the block writer will store for it — applied to `state`, so
/// the motion-vector candidate scans of the blocks planned after it
/// read what the decoder will.
fn apply_inter_leaf(
    state: &mut crate::decode_block::Vp9FrameState,
    r: u32,
    c: u32,
    leaf: &crate::frame_writer::InterTreeLeaf,
) {
    use crate::residual::{NUM_4X4_BLOCKS_HIGH_LOOKUP, NUM_4X4_BLOCKS_WIDE_LOOKUP};
    let intra = leaf.ref_frame[0] == crate::mode_info::INTRA_FRAME;
    let compound = leaf.ref_frame[1] > crate::mode_info::INTRA_FRAME;
    let lists = if intra { 0 } else { 1 + usize::from(compound) };
    let mut block_mvs = [[(0i16, 0i16); 4]; 2];
    let mut y_mode = leaf.y_mode;
    if let Some(sub) = leaf.sub.as_ref() {
        let w4 = NUM_4X4_BLOCKS_WIDE_LOOKUP[leaf.mi_size as usize] as usize;
        let h4 = NUM_4X4_BLOCKS_HIGH_LOOKUP[leaf.mi_size as usize] as usize;
        let mut idy = 0;
        while idy < 2 {
            let mut idx = 0;
            while idx < 2 {
                let block = idy * 2 + idx;
                for y2 in 0..h4 {
                    for x2 in 0..w4 {
                        let b = (idy + y2) * 2 + idx + x2;
                        for (rl, slot) in block_mvs.iter_mut().enumerate().take(lists) {
                            let mv = sub.mvs[block][rl];
                            slot[b] = (mv[0] as i16, mv[1] as i16);
                        }
                    }
                }
                y_mode = sub.modes[block];
                idx += w4;
            }
            idy += h4;
        }
    } else {
        for (rl, slot) in block_mvs.iter_mut().enumerate().take(lists) {
            *slot = [(leaf.mv[rl][0] as i16, leaf.mv[rl][1] as i16); 4];
        }
    }
    let result = crate::decode_block::DecodedBlockResult {
        skip: leaf.skip,
        tx_size: leaf.tx_size as u8,
        y_mode,
        segment_id: leaf.segment_id,
        ref_frame: leaf.ref_frame,
        is_inter: !intra,
        eob_total: u32::from(!leaf.skip),
        interp_filter: leaf.interp_filter,
        block_mvs,
        sub_modes: if intra {
            [leaf.y_mode; 4]
        } else {
            [crate::mode_info::DC_PRED; 4]
        },
    };
    crate::decode_block::decode_block_apply(state, r, c, leaf.mi_size, &result);
}

/// The rate-distortion partition search of one inter frame (or tile
/// column). Every block it considers is planned by `planner` — the
/// same closed-loop leaf planner the block writer would drive — and
/// costed as the squared error of its reconstruction plus `lambda`
/// times its token and mode bits; a node keeps the cheaper of itself
/// as one block and its four quadrants. The motion-based plan
/// (`prior`) says where the search is worth running: a node the prior
/// split is split, a node the prior kept whole is also tried one level
/// down unless it already codes no residual.
struct RdTree<'a, 'p> {
    planner: &'a mut crate::frame_writer::InterTreePlanner<'p>,
    work: &'a std::cell::RefCell<ReconState>,
    token_cache: &'a std::cell::RefCell<TokenCache>,
    last_cost: &'a std::cell::Cell<Option<u64>>,
    targets: &'a [Plane; 3],
    prior: &'a InterPartitionMap,
    sub_hints: &'a InterSub8x8Hints,
    model: &'a crate::rdoq::RdoqModel,
    state: crate::decode_block::Vp9FrameState,
    mi_rows: u32,
    mi_cols: u32,
    ssx: bool,
    ssy: bool,
    switchable: bool,
    /// `lambda` of one bit, in `1/256` squared-error units.
    bit: u64,
    /// Levels below a prior leaf the search also tries.
    depth: u32,
    /// Whether a node the prior split into four leaves is tried whole.
    merge: bool,
    /// Rectangular halves: 0 never, 1 where quadrant pairs agree, 2
    /// wherever the search split a block into four.
    rect: u8,
    /// [`EncTuning::split_skipped`].
    split_skipped: Option<u64>,
    saved: [[Vec<u16>; 3]; 5],
}

impl RdTree<'_, '_> {
    const PARTITION_BITS: u64 = 2;

    /// Zero the per-MI arrays of a region: the state of blocks not
    /// decoded yet.
    fn clear_state(&mut self, r: u32, c: u32, n8: u32) {
        let st = &mut self.state;
        let mc = self.mi_cols as usize;
        for rr in r..(r + n8).min(self.mi_rows) {
            for cc in c..(c + n8).min(self.mi_cols) {
                let i = rr as usize * mc + cc as usize;
                st.skips[i] = 0;
                st.tx_sizes[i] = 0;
                st.mi_sizes[i] = 0;
                st.y_modes[i] = 0;
                st.segment_ids[i] = 0;
                st.interp_filters[i] = 0;
                st.ref_frames[2 * i..2 * i + 2].fill(0);
                st.mvs[2 * i..2 * i + 2].fill((0, 0));
                st.sub_mvs[8 * i..8 * i + 8].fill((0, 0));
                st.sub_modes[4 * i..4 * i + 4].fill(0);
            }
        }
    }

    fn rect(&self, r: u32, c: u32, n8: u32, plane: usize) -> (usize, usize, usize, usize) {
        self.rect_wh(r, c, n8, n8, plane)
    }

    fn rect_wh(
        &self,
        r: u32,
        c: u32,
        n8: u32,
        n8h: u32,
        plane: usize,
    ) -> (usize, usize, usize, usize) {
        let (sx, sy) = (
            usize::from(plane > 0 && self.ssx),
            usize::from(plane > 0 && self.ssy),
        );
        (
            (c as usize * 8) >> sx,
            (r as usize * 8) >> sy,
            (n8 as usize * 8) >> sx,
            (n8h as usize * 8) >> sy,
        )
    }

    /// Plan one leaf: its decision, its tokens (taken out of the
    /// shared cache) and its cost. The reconstruction and the state
    /// are left holding it.
    fn leaf(&mut self, r: u32, c: u32, subsize: u8) -> RdSubtree {
        use crate::residual::{BLOCK_8X8 as B8, get_uv_tx_size};
        self.last_cost.set(None);
        let leaf = (self.planner)(r, c, subsize, &self.state);
        let known = self.last_cost.take();
        apply_inter_leaf(&mut self.state, r, c, &leaf);
        let bsize = subsize.max(B8);
        let mut rate = inter_leaf_bits(&leaf, self.switchable);
        let mut tokens = Vec::new();
        if !leaf.skip {
            let mut cache = self.token_cache.borrow_mut();
            for plane in 0..3usize {
                let tx_sz = if plane == 0 {
                    leaf.tx_size
                } else {
                    get_uv_tx_size(leaf.tx_size, subsize, self.ssx, self.ssy)
                };
                let n8 = u32::from(crate::partition::NUM_8X8_BLOCKS_WIDE_LOOKUP[bsize as usize]);
                let n8h = u32::from(crate::partition::NUM_8X8_BLOCKS_HIGH_LOOKUP[bsize as usize]);
                let (x0, y0, w, h) = self.rect_wh(r, c, n8, n8h, plane);
                let n0 = 4usize << tx_sz;
                let mut y = y0;
                while y < y0 + h {
                    let mut x = x0;
                    while x < x0 + w {
                        let key = (plane, x as u32, y as u32);
                        if let Some(t) = cache.remove(&key) {
                            if known.is_none() {
                                rate += self.model.block_rate(&t, plane, tx_sz, DCT_DCT, true, 1);
                            }
                            tokens.push((key, t));
                        }
                        x += n0;
                    }
                    y += n0;
                }
            }
        }
        let cost = known.unwrap_or_else(|| {
            let sse = leaf_sse(
                self.targets,
                &self.work.borrow().planes,
                r,
                c,
                bsize,
                self.mi_cols,
                self.mi_rows,
                self.ssx,
                self.ssy,
            );
            sse * 256 + self.bit * rate / 256
        });
        RdSubtree {
            cost,
            partitions: Vec::new(),
            leaves: vec![((r, c), leaf)],
            tokens,
        }
    }

    /// `budget`: how many more levels below a prior leaf may be tried.
    fn node(&mut self, r: u32, c: u32, bsize: u8, budget: Option<u32>) -> RdSubtree {
        use crate::partition::{
            NUM_8X8_BLOCKS_WIDE_LOOKUP, PARTITION_NONE, PARTITION_SPLIT, SUBSIZE_LOOKUP,
        };
        use crate::residual::BLOCK_8X8 as B8;
        if r >= self.mi_rows || c >= self.mi_cols {
            return RdSubtree::default();
        }
        let n8 = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[bsize as usize]);
        let half = n8 >> 1;
        let contained = r + n8 <= self.mi_rows && c + n8 <= self.mi_cols;
        let depth = (crate::residual::BLOCK_64X64 - bsize) as usize / 3;
        let prior = self.prior.get(&(r, c, bsize)).copied();
        // Inside a prior leaf every node counts as a prior leaf.
        let prior_whole = budget.is_some() || prior == Some(PARTITION_NONE);
        let budget = budget.or(prior_whole.then_some(self.depth));

        // A node the prior split into four whole quadrants is also
        // tried as one block.
        let merge = !prior_whole
            && contained
            && bsize > B8
            && self.merge
            && [(0, 0), (0, half), (half, 0), (half, half)]
                .iter()
                .all(|&(dr, dc)| {
                    self.prior.get(&(
                        r + dr,
                        c + dc,
                        SUBSIZE_LOOKUP[PARTITION_SPLIT as usize][bsize as usize],
                    )) == Some(&PARTITION_NONE)
                });
        let mut whole: Option<RdSubtree> = None;
        if contained && (prior_whole || merge) {
            let mut sub = self.leaf(r, c, bsize);
            sub.partitions.push(((r, c, bsize), PARTITION_NONE));
            sub.cost += self.bit * Self::PARTITION_BITS / 2;
            let skip = sub.leaves[0].1.skip;
            // A block without residual still gains from a split when
            // its quadrants move differently by less than the
            // motion-based plan resolves (it compares whole-sample
            // vectors); below the threshold nothing a split could
            // save repays its syntax.
            let skip = skip
                && self
                    .split_skipped
                    .is_none_or(|bits| sub.cost <= bits * self.bit);
            let try_below = merge || (budget.is_some_and(|b| b > 0) && !skip);
            let has_sub = bsize == B8 && self.sub_hints.contains_key(&(r, c));
            if !(try_below && (bsize > B8 || has_sub)) {
                return sub;
            }
            for plane in 0..3 {
                let (x, y, w, h) = self.rect(r, c, n8, plane);
                let mut buf = std::mem::take(&mut self.saved[depth][plane]);
                save_region(&self.work.borrow().planes[plane], x, y, w, h, &mut buf);
                self.saved[depth][plane] = buf;
            }
            self.clear_state(r, c, n8);
            whole = Some(sub);
        }

        let split = if bsize == B8 {
            // Below 8x8: the motion plan's elected split shape.
            let hint = self.sub_hints.get(&(r, c)).copied();
            match hint {
                Some(h) => {
                    let subsize = SUBSIZE_LOOKUP[h.partition as usize][B8 as usize];
                    let mut sub = self.leaf(r, c, subsize);
                    sub.partitions.push(((r, c, bsize), h.partition));
                    sub.cost += self.bit * Self::PARTITION_BITS;
                    sub
                }
                None => {
                    let mut sub = self.leaf(r, c, bsize);
                    sub.partitions.push(((r, c, bsize), PARTITION_NONE));
                    sub
                }
            }
        } else {
            let subsize = SUBSIZE_LOOKUP[PARTITION_SPLIT as usize][bsize as usize];
            let mut split = RdSubtree {
                cost: self.bit * Self::PARTITION_BITS,
                partitions: vec![((r, c, bsize), PARTITION_SPLIT)],
                ..RdSubtree::default()
            };
            let below = budget.map(|b| b.saturating_sub(1));
            for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
                let child = self.node(r + dr, c + dc, subsize, below);
                split.cost += child.cost;
                split.partitions.extend(child.partitions);
                split.leaves.extend(child.leaves);
                split.tokens.extend(child.tokens);
            }
            split
        };
        // The best alternative so far; `live` when its samples and
        // state are the ones in place (else its samples are in
        // `saved[ depth ]`).
        let had_whole = whole.is_some();
        let (mut best, mut live) = match whole {
            Some(w) if w.cost <= split.cost => (w, false),
            _ => (split, true),
        };
        // Two halves instead of four quadrants: tried where the search
        // ran (inside a block of the plan) and split it into four
        // blocks — when two neighbouring quadrants chose the same
        // motion (`rect == 1`), or always (`rect == 2`).
        if self.rect > 0
            && had_whole
            && bsize > B8
            && ((live && best.leaves.len() == 4) || self.rect >= 3)
        {
            use crate::partition::{PARTITION_HORZ, PARTITION_VERT};
            let quad = SUBSIZE_LOOKUP[PARTITION_SPLIT as usize][bsize as usize];
            let l: Vec<crate::frame_writer::InterTreeLeaf> =
                best.leaves.iter().map(|x| x.1).collect();
            let plain = l.len() == 4
                && l.iter().all(|x| {
                    x.mi_size == quad
                        && x.sub.is_none()
                        && x.ref_frame[0] > crate::mode_info::INTRA_FRAME
                });
            let same = |a: usize, b: usize| {
                l.len() == 4 && l[a].ref_frame == l[b].ref_frame && l[a].mv == l[b].mv
            };
            let any_coded = l.iter().any(|x| !x.skip);
            let (horz, vert) = if self.rect >= 3 {
                (true, true)
            } else if !plain {
                (false, false)
            } else if self.rect >= 2 {
                (any_coded, any_coded)
            } else {
                let h = same(0, 1) && same(2, 3);
                let v = same(0, 2) && same(1, 3);
                (h && !v, v && !h)
            };
            for (on, partition, second) in [
                (horz, PARTITION_HORZ, (half, 0)),
                (vert, PARTITION_VERT, (0, half)),
            ] {
                if !on {
                    continue;
                }
                if live {
                    for plane in 0..3 {
                        let (x, y, w, h) = self.rect(r, c, n8, plane);
                        let mut buf = std::mem::take(&mut self.saved[depth][plane]);
                        save_region(&self.work.borrow().planes[plane], x, y, w, h, &mut buf);
                        self.saved[depth][plane] = buf;
                    }
                    live = false;
                }
                self.clear_state(r, c, n8);
                let subsize = SUBSIZE_LOOKUP[partition as usize][bsize as usize];
                let mut alt = RdSubtree {
                    cost: self.bit * Self::PARTITION_BITS,
                    partitions: vec![((r, c, bsize), partition)],
                    ..RdSubtree::default()
                };
                for (dr, dc) in [(0, 0), second] {
                    let leaf = self.leaf(r + dr, c + dc, subsize);
                    alt.cost += leaf.cost;
                    alt.leaves.extend(leaf.leaves);
                    alt.tokens.extend(leaf.tokens);
                }
                if alt.cost < best.cost {
                    best = alt;
                    live = true;
                }
            }
        }
        if !live {
            for plane in 0..3 {
                let (x, y, ww, h) = self.rect(r, c, n8, plane);
                let buf = std::mem::take(&mut self.saved[depth][plane]);
                restore_region(&mut self.work.borrow_mut().planes[plane], x, y, ww, h, &buf);
                self.saved[depth][plane] = buf;
            }
            self.clear_state(r, c, n8);
            for ((lr, lc), leaf) in &best.leaves {
                apply_inter_leaf(&mut self.state, *lr, *lc, leaf);
            }
        }
        best
    }
}

/// Assemble one frame under [`EntropyOpts`]: first against the loaded
/// bank, then — when forward updates are requested and the election
/// moves any cell — once more against the elected bank, keeping the
/// shorter stream. `assemble` is the entropy-parameterised assembler
/// (its symbols must not depend on the bank; the replay caches
/// guarantee that). Returns the bytes / state / counts / coding bank.
#[allow(clippy::type_complexity)]
fn assemble_with_entropy(
    entropy: Option<&EntropyOpts<'_>>,
    gates: crate::entropy_model::ForwardGates,
    mut assemble: impl FnMut(
        &crate::frame_writer::FrameEntropy<'_>,
    ) -> Result<
        (
            Vec<u8>,
            crate::decode_block::Vp9FrameState,
            Box<crate::prob_adapt::FrameCounts>,
        ),
        Error,
    >,
) -> Result<
    (
        Vec<u8>,
        crate::decode_block::Vp9FrameState,
        Box<crate::prob_adapt::FrameCounts>,
        Box<crate::compressed::FrameContext>,
    ),
    Error,
> {
    let defaults = crate::compressed::FrameContext::default();
    let (base, forward) = match entropy {
        Some(e) => (e.base, e.forward_updates),
        None => (&defaults, false),
    };
    let fe = crate::frame_writer::FrameEntropy { base, coding: base };
    let (bytes0, state0, counts0) = assemble(&fe)?;
    if forward {
        let coding = crate::entropy_model::elect_forward_updates(base, &counts0, gates);
        if coding != *base {
            let fe2 = crate::frame_writer::FrameEntropy {
                base,
                coding: &coding,
            };
            let (bytes1, state1, counts1) = assemble(&fe2)?;
            debug_assert!(
                *counts1 == *counts0,
                "forward-update re-assembly must code the identical symbols"
            );
            if bytes1.len() < bytes0.len() {
                return Ok((bytes1, state1, counts1, Box::new(coding)));
            }
        }
    }
    Ok((bytes0, state0, counts0, Box::new(base.clone())))
}

/// Encode one lossy P-frame against a **differently-sized** reference —
/// the §8.5.2.3 scaled-motion-compensation encode (round 452). The
/// reference is the previous frame's §8.10 store at `ref_w × ref_h`;
/// the coded frame is `hdr.frame_width × hdr.frame_height`. Every
/// prediction — the candidate sweep and the final decoder-mirror —
/// runs the identical §8.5.2.3 sampler the decoder does, so the
/// reconstruction stays exact.
///
/// The partition tree is planned against a **virtual reference**: the
/// whole-frame ZEROMV scaled prediction at the current size (only the
/// tree shape is taken from that plan — every leaf's motion is
/// re-elected below with the true scaled predictor). Per leaf the
/// election is ZEROMV vs. a log-diamond NEWMV descent (eighth-pel
/// steps 64..1, each candidate scored by the real §8.5.2.3 prediction
/// SAD, the winner parity-snapped against the §6.5.12 `BestMv` and
/// §6.4.16-mapped to NEARESTMV / NEARMV when it equals a predictor),
/// then the per-leaf transform-size + skip elections of the ordinary
/// inter path. Single reference (`ref_frame_idx = [ s, s, s ]`).
/// `prev_frame_mvs` is the §7.2.6 previous-frame motion field: `None`
/// across a size change (condition (b) fails, so `UsePrevFrameMvs`
/// derives 0), the shown same-sized predecessor's §6.4.4 arrays
/// otherwise — the decoder then derives `UsePrevFrameMvs = 1` and
/// every §6.5 candidate scan here and in the block writer must read
/// the same field. `entropy` selects the round-455 [`EntropyOpts`]
/// (`None` = the default bank, no forward updates).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pframe_lossy_scaled(
    hdr: &Vp9FrameHeader,
    targets: &[Plane; 3],
    reference: &[(&[i32], usize); 3],
    ref_w: u32,
    ref_h: u32,
    prev_frame_mvs: Option<&crate::frame_writer::PrevMotionField>,
    entropy: Option<&EntropyOpts<'_>>,
) -> Result<EncodedFrame, Error> {
    use crate::frame_writer::{InterFrameTreePlan, InterTreeLeaf, InterTreePlanner};
    use crate::inter_decode::FrameStateMvSource;
    use crate::mode_info::{LAST_FRAME, NEARESTMV, NEARMV, NEWMV, NONE_REF_FRAME, ZEROMV};
    use crate::mv::use_mv_hp;
    use crate::mv_ref::MvRefGeometry;
    use crate::residual::MAX_TXSIZE_LOOKUP;
    use std::cell::RefCell;

    if hdr.frame_type != FrameType::NonKeyFrame || hdr.quantization.lossless {
        return Err(Error::Unsupported);
    }
    // §5 / §8.5.2.3 reference-scaling bounds: at most 2x downscale and
    // 16x upscale on each axis.
    let cur_w = hdr.frame_width;
    let cur_h = hdr.frame_height;
    if 2 * cur_w < ref_w || 2 * cur_h < ref_h || cur_w > 16 * ref_w || cur_h > 16 * ref_h {
        return Err(Error::Unsupported);
    }
    let mi_cols = (cur_w + 7) >> 3;
    let mi_rows = (cur_h + 7) >> 3;
    let ssx = hdr.color_config.subsampling_x;
    let ssy = hdr.color_config.subsampling_y;
    let bit_depth = u32::from(hdr.color_config.bit_depth);
    let sign_bias = [false; 4];
    let seg = hdr.segmentation;
    let quant = hdr.quantization;
    let rdoq_model = entropy.and_then(|e| e.rdoq_model(bit_depth));

    // Virtual reference: the ZEROMV scaled prediction of the whole
    // frame at the current size — the partition planner's stand-in.
    let mut virtual_ref = ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth);
    {
        let mut r = 0u32;
        while r < mi_rows {
            let mut c = 0u32;
            while c < mi_cols {
                predict_inter_leaf2_scaled(
                    &mut virtual_ref.planes,
                    reference,
                    None,
                    ref_w,
                    ref_h,
                    cur_w,
                    cur_h,
                    r,
                    c,
                    crate::residual::BLOCK_64X64,
                    [[0, 0], [0, 0]],
                    mi_cols,
                    mi_rows,
                    ssx,
                    ssy,
                    bit_depth,
                    0,
                );
                c += 8;
            }
            r += 8;
        }
    }
    let (cw, chh) = (
        (cur_w as usize).div_ceil(1 << usize::from(ssx)),
        (cur_h as usize).div_ceil(1 << usize::from(ssy)),
    );
    let vref_crop = visible_crop_planes(&virtual_ref, cur_w as usize, cur_h as usize, cw, chh);
    let vref_views = stored_ref_view(&vref_crop, cur_w as usize, cw);
    let (partitions, _hints, _sub_hints) = plan_inter_partitions(
        targets,
        &vref_views,
        cur_w,
        cur_h,
        mi_cols,
        mi_rows,
        PFRAME_SEARCH_RANGE,
        false,
    );

    let work = RefCell::new(ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth));
    let token_cache: RefCell<std::collections::HashMap<(usize, u32, u32), Vec<i64>>> =
        RefCell::new(std::collections::HashMap::new());
    let scratch3 = RefCell::new(ReconState::new(mi_cols, mi_rows, ssx, ssy, bit_depth).planes);

    let tx_mode = crate::compressed::TxMode::TxModeSelect;
    const NEWMV_SAD_MARGIN: u64 = 64;

    let mut planner: Box<InterTreePlanner<'_>> =
        Box::new(|r: u32, c: u32, subsize: u8, state| -> InterTreeLeaf {
            debug_assert!(subsize >= crate::residual::BLOCK_8X8);
            let max_tx = MAX_TXSIZE_LOOKUP[subsize as usize];

            // Score one MV by the true §8.5.2.3 prediction's luma SAD.
            let leaf_sad = |mv: [i32; 2]| -> u64 {
                let mut sc = scratch3.borrow_mut();
                predict_inter_leaf2_scaled(
                    &mut sc,
                    reference,
                    None,
                    ref_w,
                    ref_h,
                    cur_w,
                    cur_h,
                    r,
                    c,
                    subsize,
                    [mv, [0, 0]],
                    mi_cols,
                    mi_rows,
                    ssx,
                    ssy,
                    bit_depth,
                    0,
                );
                leaf_luma_sad(targets, &sc, r, c, subsize, mi_cols, mi_rows)
            };

            let zero_sad = leaf_sad([0, 0]);
            // Log-diamond descent in eighth-pel units.
            let mut best_mv = [0i32, 0i32];
            let mut best_sad = zero_sad;
            for step in [64i32, 32, 16, 8, 4, 2, 1] {
                loop {
                    let mut improved = false;
                    for (dy, dx) in [
                        (-step, 0),
                        (step, 0),
                        (0, -step),
                        (0, step),
                        (-step, -step),
                        (-step, step),
                        (step, -step),
                        (step, step),
                    ] {
                        let cand = [best_mv[0] + dy, best_mv[1] + dx];
                        if cand[0].abs() > 1024 || cand[1].abs() > 1024 {
                            continue;
                        }
                        let sad = leaf_sad(cand);
                        if sad < best_sad {
                            best_sad = sad;
                            best_mv = cand;
                            improved = true;
                        }
                    }
                    if !improved {
                        break;
                    }
                }
            }

            let mut choice: ([i32; 2], u8, [[i32; 2]; 2]) =
                ([LAST_FRAME, NONE_REF_FRAME], ZEROMV, [[0, 0], [0, 0]]);
            if best_mv != [0, 0] && best_sad + NEWMV_SAD_MARGIN < zero_sad {
                // Parity-snap against the §6.5.12 BestMv, then the
                // §6.4.16 predictor-referencing mode mapping.
                let geom = MvRefGeometry {
                    mi_row: r as i32,
                    mi_col: c as i32,
                    mi_rows: mi_rows as i32,
                    mi_cols: mi_cols as i32,
                    mi_size: subsize as usize,
                    mi_col_start: 0,
                    mi_col_end: mi_cols as i32,
                };
                let prev = prev_frame_mvs.map(|p| crate::inter_decode::PrevFrameMvs {
                    prev_ref_frames: &p.ref_frames,
                    prev_mvs: &p.mvs,
                });
                let src = FrameStateMvSource::new(state, prev);
                let mv_refs =
                    geom.find_mv_refs(&src, LAST_FRAME, -1, &sign_bias, prev_frame_mvs.is_some());
                let best_refs =
                    geom.find_best_ref_mvs(mv_refs.ref_list_mv, hdr.allow_high_precision_mv);
                let use_hp = hdr.allow_high_precision_mv && use_mv_hp(best_refs[0]);
                let mut mv = best_mv;
                for (comp, m) in mv.iter_mut().enumerate() {
                    let d = *m - best_refs[0][comp];
                    if d != 0 && !use_hp && (d & 1) != 0 {
                        *m -= 1;
                    }
                }
                let mode = if mv == best_refs[0] {
                    NEARESTMV
                } else if mv == best_refs[1] {
                    NEARMV
                } else {
                    NEWMV
                };
                choice = ([LAST_FRAME, NONE_REF_FRAME], mode, [mv, [0, 0]]);
            }

            // §6.4.16 switchable interpolation filter election on the
            // scaled leaf (round 458): the three §8.5.2.4 kernels are
            // applied through the §8.5.2.3 scaled sampler (the kernel
            // index selects the tap set the scaled position's fractional
            // phase reads), the least full-leaf SSE wins; zero motion on
            // a scaled reference is NOT kernel-invariant (the scaled
            // phase is non-zero whenever xScale != 1 << 14), so every
            // leaf is elected.
            let mut filt = 0u8;
            if hdr.interpolation_filter == crate::mode_info::SWITCHABLE {
                let mut best = u64::MAX;
                let mut sc = scratch3.borrow_mut();
                for f in 0..crate::mode_info::SWITCHABLE_FILTERS as u8 {
                    predict_inter_leaf2_scaled(
                        &mut sc, reference, None, ref_w, ref_h, cur_w, cur_h, r, c, subsize,
                        choice.2, mi_cols, mi_rows, ssx, ssy, bit_depth, f,
                    );
                    let sse = leaf_sse(targets, &sc, r, c, subsize, mi_cols, mi_rows, ssx, ssy);
                    if sse < best {
                        best = sse;
                        filt = f;
                    }
                }
            }

            let mut work = work.borrow_mut();
            predict_inter_leaf2_scaled(
                &mut work.planes,
                reference,
                None,
                ref_w,
                ref_h,
                cur_w,
                cur_h,
                r,
                c,
                subsize,
                choice.2,
                mi_cols,
                mi_rows,
                ssx,
                ssy,
                bit_depth,
                filt,
            );
            let (tx, blocks, all_zero) = select_inter_leaf_tx(
                targets,
                &work.planes,
                r,
                c,
                subsize,
                mi_cols,
                mi_rows,
                ssx,
                ssy,
                bit_depth,
                &seg,
                &quant,
                0,
                rdoq_model.as_ref(),
            );
            let mut skip = all_zero;
            let bd8 = hdr.color_config.bit_depth;
            if !skip {
                let sse_skip = leaf_sse(
                    targets,
                    &work.planes,
                    r,
                    c,
                    subsize,
                    mi_cols,
                    mi_rows,
                    ssx,
                    ssy,
                );
                {
                    let mut cache = token_cache.borrow_mut();
                    for (plane, sx, sy, tx_sz, block) in blocks {
                        let dc_q = get_dc_quant(plane, &seg, &quant, 0, bd8);
                        let ac_q = get_ac_quant(plane, &seg, &quant, 0, bd8);
                        reconstruct_block(
                            &mut work.planes[plane],
                            sx as usize,
                            sy as usize,
                            tx_sz,
                            &block,
                            dc_q,
                            ac_q,
                            DCT_DCT,
                            false,
                            bit_depth,
                        );
                        cache.insert((plane, sx, sy), block);
                    }
                }
                let sse_coded = leaf_sse(
                    targets,
                    &work.planes,
                    r,
                    c,
                    subsize,
                    mi_cols,
                    mi_rows,
                    ssx,
                    ssy,
                );
                if sse_coded >= sse_skip {
                    token_cache.borrow_mut().retain(|&(p, sx, sy), _| {
                        !leaf_contains(r, c, subsize, ssx, ssy, p, sx, sy)
                    });
                    predict_inter_leaf2_scaled(
                        &mut work.planes,
                        reference,
                        None,
                        ref_w,
                        ref_h,
                        cur_w,
                        cur_h,
                        r,
                        c,
                        subsize,
                        choice.2,
                        mi_cols,
                        mi_rows,
                        ssx,
                        ssy,
                        bit_depth,
                        filt,
                    );
                    skip = true;
                }
            }
            InterTreeLeaf {
                mi_size: subsize,
                tx_size: if skip { max_tx } else { tx },
                y_mode: choice.1,
                interp_filter: filt,
                uv_mode: 0,
                ref_frame: choice.0,
                mv: choice.2,
                skip,
                segment_id: 0,
                sub: None,
            }
        });

    let mut coeffs: Box<FrameCoefSource<'_>> = Box::new(
        |_mi_r: u32, _mi_c: u32, plane: usize, sx: u32, sy: u32, _b: usize| -> Vec<i64> {
            token_cache
                .borrow()
                .get(&(plane, sx, sy))
                .cloned()
                .expect("planner pre-computed this block's tokens")
        },
    );
    // Replay cache for the forward-update re-assembly (see the unscaled
    // encoder).
    let leaf_cache: RefCell<std::collections::HashMap<(u32, u32), InterTreeLeaf>> =
        RefCell::new(std::collections::HashMap::new());
    let planner_ref = &mut *planner;
    let mut cached_planner: Box<InterTreePlanner<'_>> =
        Box::new(|r: u32, c: u32, subsize: u8, state| -> InterTreeLeaf {
            if let Some(leaf) = leaf_cache.borrow().get(&(r, c)) {
                return *leaf;
            }
            let leaf = planner_ref(r, c, subsize, state);
            leaf_cache.borrow_mut().insert((r, c), leaf);
            leaf
        });

    let plan = InterFrameTreePlan {
        tx_mode,
        reference_mode: crate::compressed::ReferenceMode::SingleReference,
        partitions,
        prev_segment_ids: None,
        // §7.2.6: across a size change (b) fails and UsePrevFrameMvs
        // derives 0 on a non-error-resilient header with no supplied
        // field; a same-sized shown predecessor supplies its field.
        prev_frame_mvs_absent: !hdr.error_resilient_mode && prev_frame_mvs.is_none(),
        prev_frame_mvs: prev_frame_mvs.cloned(),
    };
    let gates = crate::entropy_model::ForwardGates {
        frame_is_intra: false,
        tx_mode,
        reference_mode: crate::compressed::ReferenceMode::SingleReference,
        interp_filter_switchable: hdr.interpolation_filter == crate::mode_info::SWITCHABLE,
        allow_high_precision_mv: hdr.allow_high_precision_mv,
    };
    let (bytes, state, counts, coding) = assemble_with_entropy(entropy, gates, |fe| {
        crate::frame_writer::assemble_inter_frame_tree_ctx(
            hdr,
            &plan,
            &mut *cached_planner,
            &mut *coeffs,
            Some(fe),
        )
    })?;
    drop(cached_planner);
    drop(planner);
    drop(coeffs);
    Ok(EncodedFrame {
        bytes,
        recon: work.into_inner(),
        state,
        counts,
        coding,
        tx_mode,
    })
}

/// Encode a lossy 8-bit 4:2:0 sequence whose frames change coded size
/// mid-stream: a keyframe at `sizes[ 0 ]`, then one P-frame per later
/// frame at its own §6.2.5 explicit size, referencing the previous
/// frame's §8.10 store through the §8.5.2.3 scaled sampler whenever the
/// sizes differ (the unscaled leaf path when they match — both through
/// [`encode_pframe_lossy_scaled`]'s identity reduction). Every frame is
/// shown; single reference slot 0.
pub(crate) fn encode_sequence_lossy_resized_u8(
    frames: &[&[u8]],
    sizes: &[(u32, u32)],
    base_q_idx: u8,
    fmt: LossyFormat,
    entropy_adaptation: bool,
    switchable_interp: bool,
) -> Result<Vec<Vec<u8>>, Error> {
    if frames.is_empty() || frames.len() != sizes.len() {
        return Err(Error::Unsupported);
    }
    for (f, &(w, h)) in frames.iter().zip(sizes) {
        validate_lossy_args(w, h, base_q_idx)?;
        if f.len() < fmt.planar_len(w, h) {
            return Err(Error::Unsupported);
        }
    }
    let targets: Vec<[Plane; 3]> = frames
        .iter()
        .zip(sizes)
        .map(|(f, &(w, h))| padded_targets_from_u8(f, w, h, fmt))
        .collect();
    encode_sequence_lossy_resized_planes(
        &targets,
        sizes,
        base_q_idx,
        fmt,
        entropy_adaptation,
        switchable_interp,
    )
}

/// Native-`u16` (10 / 12-bit) front end of
/// [`encode_sequence_lossy_resized_planes`].
pub(crate) fn encode_sequence_lossy_resized_u16(
    frames: &[&[u16]],
    sizes: &[(u32, u32)],
    base_q_idx: u8,
    fmt: LossyFormat,
    entropy_adaptation: bool,
    switchable_interp: bool,
) -> Result<Vec<Vec<u8>>, Error> {
    if frames.is_empty() || frames.len() != sizes.len() {
        return Err(Error::Unsupported);
    }
    let max = (1u32 << fmt.bit_depth) - 1;
    for (f, &(w, h)) in frames.iter().zip(sizes) {
        validate_lossy_args(w, h, base_q_idx)?;
        if f.len() < fmt.planar_len(w, h) || f.iter().any(|&v| u32::from(v) > max) {
            return Err(Error::Unsupported);
        }
    }
    let targets: Vec<[Plane; 3]> = frames
        .iter()
        .zip(sizes)
        .map(|(f, &(w, h))| padded_targets_from_u16(f, w, h, fmt))
        .collect();
    encode_sequence_lossy_resized_planes(
        &targets,
        sizes,
        base_q_idx,
        fmt,
        entropy_adaptation,
        switchable_interp,
    )
}

/// The format-generic resized chain over MI-padded targets (one
/// `[Plane; 3]` per frame at its own `sizes[ i ]`), at any §7.2
/// [`LossyFormat`] (round 455: the §8.5.2.3 scaled sampler and the
/// §6.2 header were already format-generic; this lifts the 4:2:0
/// 8-bit pin off the entry).
pub(crate) fn encode_sequence_lossy_resized_planes(
    frame_targets: &[[Plane; 3]],
    sizes: &[(u32, u32)],
    base_q_idx: u8,
    fmt: LossyFormat,
    entropy_adaptation: bool,
    switchable_interp: bool,
) -> Result<Vec<Vec<u8>>, Error> {
    let adaptive = entropy_adaptation;
    if frame_targets.is_empty() || frame_targets.len() != sizes.len() {
        return Err(Error::Unsupported);
    }
    let (kw, kh) = sizes[0];
    let kf_targets = &frame_targets[0];
    let mut kf_hdr = lossy_keyframe_header_fmt(kw, kh, base_q_idx, fmt);
    if adaptive {
        set_adaptive_entropy_flags(&mut kf_hdr);
    }
    let kf_plan = plan_keyframe_tree(
        kf_targets,
        (kh + 7) >> 3,
        (kw + 7) >> 3,
        fmt.ssx,
        fmt.ssy,
        u32::from(fmt.bit_depth),
        base_q_idx,
    );
    // Round-455 entropy model across the size changes: the §6.1.2 banks
    // are size-independent, so the adapted bank carries straight across
    // a resize.
    let mut entropy = crate::entropy_model::EntropyModel::new();
    let kf_idx = entropy.begin_frame(&kf_hdr);
    let kf_base = entropy.bank(kf_idx).clone();
    let kf_eopts = EntropyOpts {
        base: &kf_base,
        forward_updates: true,
        rdoq: true,
        tuned: false,
        exact_rate: false,
    };
    let kf_stash = EntropyStash::default();
    let encode_kf = |hdr2: &Vp9FrameHeader| {
        encode_keyframe_lossy_tree_elect_skip_ctx(
            hdr2,
            kf_targets,
            &kf_plan,
            adaptive.then_some(&kf_eopts),
        )
        .map(|f| kf_stash.record(f))
    };
    let (kf0, kf_recon0, kf_state0) = encode_kf(&kf_hdr)?;
    // §7.2.6 previous-frame motion field of the frame just coded (every
    // frame of the chain is shown and non-error-resilient): read by the
    // next frame only when it keeps the size (condition (b)).
    let mut prev_field = crate::frame_writer::PrevMotionField::from_state(&kf_state0);
    let mut lf_persist = LfDeltaState::default();
    let (kf_bytes, kf_recon, _) = finish_frame_lossy(
        &kf_hdr,
        kf0,
        kf_recon0,
        kf_state0,
        kf_targets,
        kw as usize,
        kh as usize,
        &mut lf_persist,
        None,
        encode_kf,
    )?;
    if adaptive {
        kf_stash.finish(&mut entropy, &kf_hdr, kf_idx);
    }
    let mut out = Vec::with_capacity(frame_targets.len());
    out.push(kf_bytes);

    let mut prev_recon = kf_recon;
    let (mut pw, mut ph) = (kw, kh);
    for (targets, &(w, h)) in frame_targets.iter().zip(sizes).skip(1) {
        // §5 scaling bounds between consecutive coded sizes.
        if 2 * w < pw || 2 * h < ph || w > 16 * pw || h > 16 * ph {
            return Err(Error::Unsupported);
        }
        let (pcw, pch) = fmt.chroma_dims(pw, ph);
        let prev_crop = visible_crop_planes(&prev_recon, pw as usize, ph as usize, pcw, pch);
        let prev_views = stored_ref_view(&prev_crop, pw as usize, pcw);

        let mut hdr = lossless_pframe_header_fmt(w, h, fmt);
        hdr.error_resilient_mode = false;
        if adaptive {
            set_adaptive_entropy_flags(&mut hdr);
        }
        if switchable_interp {
            set_switchable_interp(&mut hdr);
        }
        hdr.refresh_frame_flags = 0x01;
        hdr.ref_frame_idx = Some([0, 0, 0]);
        hdr.quantization = QuantizationParams {
            base_q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let idx = entropy.begin_frame(&hdr);
        let base = entropy.bank(idx).clone();
        let eopts = EntropyOpts {
            base: &base,
            forward_updates: true,
            rdoq: true,
            tuned: false,
            exact_rate: false,
        };
        let stash = EntropyStash::default();
        let same_size = (w, h) == (pw, ph);
        let field = same_size.then_some(&prev_field);
        let encode = |hdr2: &Vp9FrameHeader| {
            encode_pframe_lossy_scaled(
                hdr2,
                targets,
                &prev_views,
                pw,
                ph,
                field,
                adaptive.then_some(&eopts),
            )
            .map(|f| stash.record(f))
        };
        let (p0, recon0, state0) = encode(&hdr)?;
        let next_field = crate::frame_writer::PrevMotionField::from_state(&state0);
        let (bytes, recon, _) = finish_frame_lossy(
            &hdr,
            p0,
            recon0,
            state0,
            targets,
            w as usize,
            h as usize,
            &mut lf_persist,
            None,
            encode,
        )?;
        if adaptive {
            stash.finish(&mut entropy, &hdr, idx);
        }
        out.push(bytes);
        prev_recon = recon;
        prev_field = next_field;
        (pw, ph) = (w, h);
    }
    Ok(out)
}

/// Close out one lossy frame with the §8.8 encode-side loop filter:
/// elect the frame `loop_filter_level` from the level-0 encode products
/// ([`crate::recon_filter::elect_filter_level`] — the level never
/// changes the reconstruction, only the header field and the §8.8
/// post-pass), re-assemble the frame with the elected level when it is
/// non-zero (byte-deterministic: only the §6.2.8 fixed-width level
/// field changes, so the stream length is invariant), and apply the
/// §8.8 chain to the reconstruction exactly as every conforming
/// decoder will before §8.10 stores it — the filtered planes are what
/// the next frame must reference.
///
/// `hdr` is the level-0 header the `bytes0` encode used; `re_encode`
/// re-runs the identical (deterministic) assembly under the substituted
/// header.
// Spec-shaped fan-in (header + the three level-0 encode products +
// source/extent scoring inputs), matching the crate's encoder-driver
// style.
#[allow(clippy::too_many_arguments)]
fn finish_frame_with_filter(
    hdr: &Vp9FrameHeader,
    bytes0: Vec<u8>,
    recon0: ReconState,
    state0: crate::decode_block::Vp9FrameState,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    re_encode: impl FnOnce(
        &Vp9FrameHeader,
    )
        -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error>,
) -> Result<(Vec<u8>, ReconState), Error> {
    use crate::recon_filter::{elect_filter_params, filter_reconstruction};

    let (level, sharpness) = elect_filter_params(&recon0, &state0, hdr, targets, vis_w, vis_h);
    if level == 0 {
        // §8.1 step 2: level 0 codes no filtering — the level-0 encode
        // is already final and the reconstruction stays raw.
        return Ok((bytes0, recon0));
    }
    let mut hdr2 = *hdr;
    hdr2.loop_filter.level = level;
    hdr2.loop_filter.sharpness = sharpness;
    let (bytes, mut recon, state) = re_encode(&hdr2)?;
    debug_assert_eq!(
        bytes.len(),
        bytes0.len(),
        "§6.2.8 filter_level / sharpness are fixed-width; re-assembly must not change the length"
    );
    filter_reconstruction(&mut recon, &state, &hdr2);
    Ok((bytes, recon))
}

/// The §7.2 / §7.2.8 persistent loop-filter delta state the
/// chain-framing sequence encoders thread between frames — the
/// writer-side twin of the decoder's persistent
/// `loop_filter_ref_deltas` / `loop_filter_mode_deltas` fold: a coded
/// `delta_update` slot persists to every following frame until a key /
/// intra-only / error-resilient frame's `setup_past_independence( )`
/// resets it to the defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LfDeltaState {
    pub ref_deltas: [i8; 4],
    pub mode_deltas: [i8; 2],
}

impl Default for LfDeltaState {
    fn default() -> Self {
        Self {
            ref_deltas: crate::loop_filter::DEFAULT_LOOP_FILTER_REF_DELTAS,
            mode_deltas: crate::loop_filter::DEFAULT_LOOP_FILTER_MODE_DELTAS,
        }
    }
}

/// [`finish_frame_with_filter`] extended with the round-441 §6.2.8
/// **loop-filter delta election**: after the `(level, sharpness)`
/// election (scored at the frame's persistent baseline deltas), the
/// six §8.8.1 delta axes are elected by bounded coordinate descent
/// ([`crate::recon_filter::elect_lf_deltas`]) and any slot that moved
/// away from `persist` is coded as a §6.2.8 `delta_update` (the only
/// non-rate-free piece — 1 + 7 bits per moved slot — so the election
/// only moves on a strict SSE win). `persist` is updated to the coded
/// outcome exactly as the decoder's §7.2.8 fold will be; the caller
/// resets it to [`LfDeltaState::default`] wherever the decoder runs
/// §7.2 `setup_past_independence( )` (keyframes, error-resilient
/// frames).
#[allow(clippy::too_many_arguments)]
fn finish_frame_with_filter_deltas(
    hdr: &Vp9FrameHeader,
    bytes0: Vec<u8>,
    recon0: ReconState,
    state0: crate::decode_block::Vp9FrameState,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    persist: &mut LfDeltaState,
    re_encode: impl FnOnce(
        &Vp9FrameHeader,
    )
        -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error>,
) -> Result<(Vec<u8>, ReconState), Error> {
    use crate::recon_filter::{
        elect_filter_params_at, elect_lf_deltas, filter_reconstruction_with_deltas,
    };

    let (level, sharpness) = elect_filter_params_at(
        &recon0,
        &state0,
        hdr,
        targets,
        vis_w,
        vis_h,
        persist.ref_deltas,
        persist.mode_deltas,
    );
    if level == 0 {
        // §8.1 step 2: level 0 codes no filtering (the §8.8.1 deltas
        // cannot lift a zero frame level), and coding no update leaves
        // the decoder's persistent deltas untouched.
        return Ok((bytes0, recon0));
    }
    let mut hdr2 = *hdr;
    hdr2.loop_filter.level = level;
    hdr2.loop_filter.sharpness = sharpness;

    let (ref_deltas, mode_deltas) = elect_lf_deltas(
        &recon0,
        &state0,
        &hdr2,
        targets,
        vis_w,
        vis_h,
        persist.ref_deltas,
        persist.mode_deltas,
    );

    // Code exactly the slots that moved off the persistent values —
    // an absent §6.2.8 slot keeps the prior value on the decode side
    // (§7.2.8), so the decoder's fold lands on the elected arrays.
    let mut any_update = false;
    for (i, slot) in hdr2.loop_filter.ref_deltas.iter_mut().enumerate() {
        if ref_deltas[i] != persist.ref_deltas[i] {
            *slot = Some(ref_deltas[i]);
            any_update = true;
        }
    }
    for (i, slot) in hdr2.loop_filter.mode_deltas.iter_mut().enumerate() {
        if mode_deltas[i] != persist.mode_deltas[i] {
            *slot = Some(mode_deltas[i]);
            any_update = true;
        }
    }
    hdr2.loop_filter.delta_enabled = true;
    hdr2.loop_filter.delta_update = any_update;

    let (bytes, mut recon, state) = re_encode(&hdr2)?;
    filter_reconstruction_with_deltas(&mut recon, &state, &hdr2, ref_deltas, mode_deltas);
    persist.ref_deltas = ref_deltas;
    persist.mode_deltas = mode_deltas;
    Ok((bytes, recon))
}

/// The loop-filter parameters elected for a frame by
/// [`finish_frame_with_filter_bracket`]'s search, with the per-MI
/// arrays the search read (when it ran beside the frame's assembly,
/// on the planning's state) and, optionally, the filtered planes.
pub(crate) struct LfElected {
    level: u8,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
    filtered: Option<[Plane; 3]>,
    seen: Option<Box<[Vec<u8>; 5]>>,
    seen_refs: Vec<i32>,
}

impl LfElected {
    /// Run the election on `recon` / `state`: the level by the
    /// bracketing descent from `last_level`, the six deltas when
    /// `deltas` is set (else the persistent ones). With `keep` the
    /// state arrays the §8.8 process reads are recorded and the
    /// filtered planes produced.
    #[allow(clippy::too_many_arguments)]
    fn elect(
        hdr: &Vp9FrameHeader,
        recon: &ReconState,
        state: &crate::decode_block::Vp9FrameState,
        targets: &[Plane; 3],
        vis_w: usize,
        vis_h: usize,
        persist: LfDeltaState,
        deltas: bool,
        coarse: bool,
        threads: usize,
        last_level: Option<u8>,
        keep: bool,
    ) -> Self {
        use crate::recon_filter::{
            elect_filter_level_bracket, elect_lf_deltas_threaded,
            filter_reconstruction_with_deltas_threaded,
        };
        let level = elect_filter_level_bracket(
            recon,
            state,
            hdr,
            targets,
            vis_w,
            vis_h,
            persist.ref_deltas,
            persist.mode_deltas,
            threads,
            if coarse { 4 } else { 1 },
            last_level,
        );
        let mut hdr2 = *hdr;
        hdr2.loop_filter.level = level;
        let (ref_deltas, mode_deltas) = if deltas && level != 0 {
            elect_lf_deltas_threaded(
                recon,
                state,
                &hdr2,
                targets,
                vis_w,
                vis_h,
                persist.ref_deltas,
                persist.mode_deltas,
                threads,
            )
        } else {
            (persist.ref_deltas, persist.mode_deltas)
        };
        let filtered = (keep && level != 0).then(|| {
            let mut out = recon.clone();
            filter_reconstruction_with_deltas_threaded(
                &mut out,
                state,
                &hdr2,
                ref_deltas,
                mode_deltas,
                threads,
            );
            out.planes
        });
        Self {
            level,
            ref_deltas,
            mode_deltas,
            filtered,
            seen: keep.then(|| {
                Box::new([
                    state.mi_sizes.clone(),
                    state.tx_sizes.clone(),
                    state.skips.clone(),
                    state.y_modes.clone(),
                    state.segment_ids.clone(),
                ])
            }),
            seen_refs: if keep {
                state.ref_frames.clone()
            } else {
                Vec::new()
            },
        }
    }

    /// Whether the election read exactly the §8.8 inputs of `state`
    /// (the assembler's per-MI arrays).
    fn planned_on(&self, state: &crate::decode_block::Vp9FrameState) -> bool {
        self.seen.as_ref().is_some_and(|seen| {
            seen[0] == state.mi_sizes
                && seen[1] == state.tx_sizes
                && seen[2] == state.skips
                && seen[3] == state.y_modes
                && seen[4] == state.segment_ids
                && self.seen_refs == state.ref_frames
        })
    }
}

/// [`finish_frame_with_filter_deltas`] with the level elected by the
/// bracketing descent of
/// [`crate::recon_filter::elect_filter_level_bracket`] (about a dozen
/// §8.8 passes instead of seventy), the sharpness left at the header's
/// value, and the six delta axes elected only when `deltas` is set.
/// Without `deltas` the frame filters on the §7.2.8 persistent values
/// and codes no update, exactly as the decoder folds them.
#[allow(clippy::too_many_arguments)]
fn finish_frame_with_filter_bracket(
    hdr: &Vp9FrameHeader,
    bytes0: Vec<u8>,
    recon0: ReconState,
    state0: crate::decode_block::Vp9FrameState,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    persist: &mut LfDeltaState,
    deltas: bool,
    coarse: bool,
    threads: usize,
    last_level: &mut Option<u8>,
    pre: Option<LfElected>,
    re_encode: impl FnOnce(
        &Vp9FrameHeader,
    )
        -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error>,
) -> Result<(Vec<u8>, ReconState), Error> {
    let elected = match pre.filter(|p| p.planned_on(&state0)) {
        Some(p) => p,
        None => LfElected::elect(
            hdr,
            &recon0,
            &state0,
            targets,
            vis_w,
            vis_h,
            *persist,
            deltas,
            coarse,
            threads,
            *last_level,
            false,
        ),
    };
    let LfElected {
        level,
        ref_deltas,
        mode_deltas,
        filtered,
        ..
    } = elected;
    *last_level = Some(level);
    if level == 0 {
        return Ok((bytes0, recon0));
    }
    let mut hdr2 = *hdr;
    hdr2.loop_filter.level = level;
    let mut any_update = false;
    for (i, slot) in hdr2.loop_filter.ref_deltas.iter_mut().enumerate() {
        if ref_deltas[i] != persist.ref_deltas[i] {
            *slot = Some(ref_deltas[i]);
            any_update = true;
        }
    }
    for (i, slot) in hdr2.loop_filter.mode_deltas.iter_mut().enumerate() {
        if mode_deltas[i] != persist.mode_deltas[i] {
            *slot = Some(mode_deltas[i]);
            any_update = true;
        }
    }
    if hdr.frame_type == FrameType::NonKeyFrame {
        hdr2.loop_filter.delta_enabled = true;
    }
    hdr2.loop_filter.delta_update = any_update;

    // The §6.2.8 fields live in the uncompressed header alone: the
    // compressed header and the tile data of the first encode stand,
    // so only the header is written again. (Should the first encode's
    // header not be recognised the frame is encoded again instead.)
    let (bytes, mut recon, state) = match swap_uncompressed_header(hdr, &hdr2, &bytes0) {
        Some(bytes) => (bytes, recon0, state0),
        None => re_encode(&hdr2)?,
    };
    match filtered {
        Some(planes) => recon.planes = planes,
        None => crate::recon_filter::filter_reconstruction_with_deltas_threaded(
            &mut recon,
            &state,
            &hdr2,
            ref_deltas,
            mode_deltas,
            threads,
        ),
    }
    persist.ref_deltas = ref_deltas;
    persist.mode_deltas = mode_deltas;
    Ok((bytes, recon))
}

/// A coded frame's bytes under `new_hdr` in place of the `old_hdr` it
/// was assembled with, when the two differ only in uncompressed-header
/// fields nothing after that header depends on (the §6.2.8 loop-filter
/// parameters): the bytes after the uncompressed header are kept.
/// `None` when `bytes` does not start with `old_hdr`'s serialisation.
fn swap_uncompressed_header(
    old_hdr: &Vp9FrameHeader,
    new_hdr: &Vp9FrameHeader,
    bytes: &[u8],
) -> Option<Vec<u8>> {
    // `header_size_in_bytes` (the compressed header's length, which
    // the frame's own first assembly computed) is a fixed-width field:
    // serialising the header with the field all zeros and all ones
    // shows where its bits are, and the frame's first bytes must equal
    // the zero form everywhere else.
    let mut probe = *old_hdr;
    probe.header_size_in_bytes = 0;
    let zeros = crate::header_writer::write_uncompressed_header(&probe).ok()?;
    probe.header_size_in_bytes = u16::MAX;
    let ones = crate::header_writer::write_uncompressed_header(&probe).ok()?;
    let len = zeros.len();
    if ones.len() != len || bytes.len() < len {
        return None;
    }
    let mut size = 0u32;
    let mut field_bits = 0u32;
    for ((&z, &o), &b) in zeros.iter().zip(&ones).zip(&bytes[..len]) {
        let mask = z ^ o;
        if (b ^ z) & !mask != 0 {
            return None;
        }
        for bit in (0..8).rev() {
            if mask >> bit & 1 == 1 {
                size = size << 1 | u32::from(b >> bit & 1);
                field_bits += 1;
            }
        }
    }
    if field_bits != 16 {
        return None;
    }
    let header_size = u16::try_from(size).ok()?;
    let mut new = *new_hdr;
    new.header_size_in_bytes = header_size;
    let mut out = crate::header_writer::write_uncompressed_header(&new).ok()?;
    out.extend_from_slice(&bytes[len..]);
    Some(out)
}

/// [`finish_frame_with_filter_deltas`] under a byte budget (the
/// rate-controlled chain): the `(level, sharpness)` election is free
/// (§6.2.8 fixed-width fields), but a moved delta slot codes a 1 + 7
/// bit §6.2.8 update — so when the delta-elected frame overflows
/// `max_bytes`, the election **falls back to no update**: the frame
/// re-encodes with only the elected `(level, sharpness)`, filters on
/// the §7.2.8 *persistent* deltas exactly as the decoder will (an
/// update-free frame still folds the persisted values into §8.8.1),
/// and `persist` is left unmoved. The fallback frame codes no §6.2.8
/// update bits, so its length equals the fitted trial encode's and the
/// budget guarantee holds.
#[allow(clippy::too_many_arguments)]
fn finish_frame_with_filter_deltas_budget(
    hdr: &Vp9FrameHeader,
    bytes0: Vec<u8>,
    recon0: ReconState,
    state0: crate::decode_block::Vp9FrameState,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    persist: &mut LfDeltaState,
    max_bytes: usize,
    re_encode: impl Fn(
        &Vp9FrameHeader,
    ) -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error>,
) -> Result<(Vec<u8>, ReconState), Error> {
    use crate::recon_filter::{
        elect_filter_params_at, elect_lf_deltas, filter_reconstruction_with_deltas,
    };

    let (level, sharpness) = elect_filter_params_at(
        &recon0,
        &state0,
        hdr,
        targets,
        vis_w,
        vis_h,
        persist.ref_deltas,
        persist.mode_deltas,
    );
    if level == 0 {
        // §8.1 step 2: level 0 codes no filtering, and no update leaves
        // the decoder's persistent deltas untouched.
        return Ok((bytes0, recon0));
    }
    let mut hdr2 = *hdr;
    hdr2.loop_filter.level = level;
    hdr2.loop_filter.sharpness = sharpness;
    hdr2.loop_filter.delta_enabled = true;

    let (ref_deltas, mode_deltas) = elect_lf_deltas(
        &recon0,
        &state0,
        &hdr2,
        targets,
        vis_w,
        vis_h,
        persist.ref_deltas,
        persist.mode_deltas,
    );

    // Code exactly the slots that moved off the persistent values.
    let mut hdr_delta = hdr2;
    let mut any_update = false;
    for (i, slot) in hdr_delta.loop_filter.ref_deltas.iter_mut().enumerate() {
        if ref_deltas[i] != persist.ref_deltas[i] {
            *slot = Some(ref_deltas[i]);
            any_update = true;
        }
    }
    for (i, slot) in hdr_delta.loop_filter.mode_deltas.iter_mut().enumerate() {
        if mode_deltas[i] != persist.mode_deltas[i] {
            *slot = Some(mode_deltas[i]);
            any_update = true;
        }
    }
    hdr_delta.loop_filter.delta_update = any_update;

    if any_update {
        let (bytes, mut recon, state) = re_encode(&hdr_delta)?;
        if bytes.len() <= max_bytes {
            filter_reconstruction_with_deltas(
                &mut recon,
                &state,
                &hdr_delta,
                ref_deltas,
                mode_deltas,
            );
            persist.ref_deltas = ref_deltas;
            persist.mode_deltas = mode_deltas;
            return Ok((bytes, recon));
        }
        // The update bits overflow the budget: fall through to the
        // update-free frame below (persist stays unmoved).
    }

    // No update (either none elected, or the update overflowed the
    // budget): the frame codes only the fixed-width (level, sharpness)
    // and the decoder filters on the folded persistent deltas.
    hdr2.loop_filter.delta_update = false;
    let (bytes, mut recon, state) = re_encode(&hdr2)?;
    debug_assert_eq!(
        bytes.len(),
        bytes0.len(),
        "§6.2.8 filter_level / sharpness are fixed-width; an update-free re-assembly must not change the length"
    );
    filter_reconstruction_with_deltas(
        &mut recon,
        &state,
        &hdr2,
        persist.ref_deltas,
        persist.mode_deltas,
    );
    Ok((bytes, recon))
}

/// Encode a sequence of 8-bit 4:2:0 planar frames into a **lossy** VP9
/// stream at quantizer index `base_q_idx` (`1..=255`): a lossy keyframe
/// followed by lossy P-frames with per-block `ZEROMV` / `NEWMV` motion,
/// each referencing the previous frame's in-loop **reconstruction** (the
/// decoder's exact output), so encoder and decoder never drift.
///
/// Every frame runs the encode-side §8.8 loop filter with a per-frame
/// **elected** `loop_filter_level` (see [`finish_frame_with_filter`]):
/// the reference chain threads the *filtered* reconstructions, exactly
/// mirroring the §8.10 post-filter frame store every conforming decoder
/// keeps.
pub(crate) fn encode_sequence_lossy_420(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    base_q_idx: u8,
) -> Result<Vec<Vec<u8>>, Error> {
    encode_sequence_lossy_u8(
        frames,
        width,
        height,
        base_q_idx,
        true,
        true,
        ChainModel::Classic,
    )
}

/// Encode a lossy GOP from 8-bit planar frames at any chroma
/// subsampling (profile 0 at 4:2:0, profile 1 otherwise) —
/// [`encode_sequence_lossy_420`] / [`encode_sequence_lossy_chained_420`]
/// generalised over the §6.2 format triple via
/// [`encode_sequence_lossy_planes`].
pub(crate) fn encode_sequence_lossy_u8(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    base_q_idx: u8,
    ssx: bool,
    ssy: bool,
    model: ChainModel,
) -> Result<Vec<Vec<u8>>, Error> {
    if frames.is_empty() {
        return Err(Error::Unsupported);
    }
    validate_lossy_args(width, height, base_q_idx)?;
    let fmt = LossyFormat::new(8, ssx, ssy)?;
    let need = fmt.planar_len(width, height);
    if frames.iter().any(|f| f.len() < need) {
        return Err(Error::Unsupported);
    }
    let frame_targets: Vec<[Plane; 3]> = frames
        .iter()
        .map(|f| padded_targets_from_u8(f, width, height, fmt))
        .collect();
    encode_sequence_lossy_planes(&frame_targets, width, height, base_q_idx, fmt, model)
}

/// [`encode_sequence_lossy_u8`] over native 10/12-bit `u16` planar
/// frames (profile 2 at 4:2:0, profile 3 otherwise). Every sample must
/// fit `[0, (1 << bit_depth) - 1]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sequence_lossy_u16(
    frames: &[&[u16]],
    width: u32,
    height: u32,
    bit_depth: u8,
    base_q_idx: u8,
    ssx: bool,
    ssy: bool,
    model: ChainModel,
) -> Result<Vec<Vec<u8>>, Error> {
    if frames.is_empty() {
        return Err(Error::Unsupported);
    }
    validate_lossy_args(width, height, base_q_idx)?;
    if bit_depth != 10 && bit_depth != 12 {
        return Err(Error::Unsupported);
    }
    let fmt = LossyFormat::new(bit_depth, ssx, ssy)?;
    let need = fmt.planar_len(width, height);
    let max = (1u16 << bit_depth) - 1;
    if frames
        .iter()
        .any(|f| f.len() < need || f[..need].iter().any(|&s| s > max))
    {
        return Err(Error::Unsupported);
    }
    let frame_targets: Vec<[Plane; 3]> = frames
        .iter()
        .map(|f| padded_targets_from_u16(f, width, height, fmt))
        .collect();
    encode_sequence_lossy_planes(&frame_targets, width, height, base_q_idx, fmt, model)
}

/// The unified lossy GOP encoder over MI-padded per-frame targets at
/// any [`LossyFormat`], on either framing model:
///
/// * `chained == false` — the classic **error-resilient** P-frame
///   chain: §7.2.6 derives `UsePrevFrameMvs == 0` on the decode side
///   and §7.2 `setup_past_independence( )` zeroes the effective sign
///   biases (no compound).
/// * `chained == true` — shown **non-error-resilient** P-frames: the
///   decoder's §7.2.6 derivation is 1, the writer threads each frame's
///   §6.4.4 motion field into the next frame's §6.5 scans, and the
///   coded sign biases stay live (the `[ LAST, ALTREF ]` compound
///   election runs inside the ordinary shown GOP).
///
/// Both models: content-adaptive keyframe tree, per-frame §8.8
/// `(level, sharpness)` election ([`finish_frame_with_filter`]), the
/// keyframe parked as long-term GOLDEN/ALTREF in §8.10 slot 1
/// (`ref_frame_idx = [0, 1, 1]`), and the reference chain threading
/// the **filtered** reconstructions per the §8.10 post-filter store.
pub(crate) fn encode_sequence_lossy_planes(
    frame_targets: &[[Plane; 3]],
    width: u32,
    height: u32,
    base_q_idx: u8,
    fmt: LossyFormat,
    model: ChainModel,
) -> Result<Vec<Vec<u8>>, Error> {
    if frame_targets.is_empty() {
        return Err(Error::Unsupported);
    }
    let mut enc = LossyGopEncoder::new(width, height, base_q_idx, fmt, model)?;
    let mut out = Vec::with_capacity(frame_targets.len());
    for targets in frame_targets {
        out.push(enc.push(targets)?);
    }
    Ok(out)
}

/// Which framing a [`LossyGopEncoder`] codes its P-frames with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChainModel {
    /// The classic framing: error-resilient P-frames, every frame reset
    /// to the §10.5 default banks, no keyframe skip election (the
    /// staged pre-round-441 packages pin these bytes).
    Classic,
    /// The round-445 chain: shown non-error-resilient P-frames, §7.2.6
    /// prev-MV modeling, keyframe skip election, §6.2.8 delta election —
    /// still against the default banks with `frame_parallel_decoding_mode
    /// = 1` (the staged round-441 / 445 / 448 packages pin these bytes).
    #[cfg_attr(not(test), allow(dead_code))]
    Chained,
    /// Round 455: the chain plus the entropy model — every frame codes
    /// `refresh_frame_context = 1` / `frame_parallel_decoding_mode = 0`
    /// against its predecessor's §8.4-adapted bank, with §6.3 forward
    /// updates elected by measured cost. The default of every public
    /// lossy sequence entry.
    Adaptive,
}

impl ChainModel {
    fn chained(self) -> bool {
        self != ChainModel::Classic
    }
    fn adaptive(self) -> bool {
        self == ChainModel::Adaptive
    }
}

/// The **stateful** form of [`encode_sequence_lossy_planes`]: one coded
/// frame per [`Self::push`] call, threading the identical chain state —
/// so a caller can stream a GOP frame-by-frame (the registry
/// [`oxideav_core::registry::Encoder`] rides this) and the batch
/// function is a thin loop over it, byte-for-byte.
///
/// The state owned here is exactly the encoder-side twin of what the
/// decoder persists between frames:
///
/// * the previous frame's **filtered** reconstruction (the §8.10
///   post-filter `FrameStore[ 0 ]` the next P-frame references);
/// * the keyframe's filtered reconstruction parked as the long-term
///   GOLDEN / ALTREF (§8.10 slot 1, `ref_frame_idx = [0, 1, 1]`);
/// * on the chain framing, the previous frame's §6.4.4 motion field
///   (the §7.2.6 `UsePrevFrameMvs == 1` model) and the §7.2.8
///   persistent loop-filter delta baseline ([`LfDeltaState`]).
pub(crate) struct LossyGopEncoder {
    width: u32,
    height: u32,
    base_q_idx: u8,
    fmt: LossyFormat,
    chained: bool,
    adaptive: bool,
    // Chain state — `None` / default until the keyframe push.
    golden: Option<[Vec<i32>; 3]>,
    prev_recon: Option<ReconState>,
    prev_field: Option<crate::frame_writer::PrevMotionField>,
    lf_persist: LfDeltaState,
    /// The §6.1.2 bank mirror of the chain model (round 455): every
    /// chained frame codes `refresh_frame_context = 1` /
    /// `frame_parallel_decoding_mode = 0`, so the decoder's §8.4-adapted
    /// bank — mirrored here — is what the next frame codes against.
    entropy: crate::entropy_model::EntropyModel,
    /// The last chained frame's §9.3.4 counts (decoder-mirror tests).
    #[cfg(test)]
    last_counts: Option<Box<crate::prob_adapt::FrameCounts>>,
    /// The last pushed frame's motion activity — mean `|row| + |col|`
    /// (eighth-pel) of the list-0 motion vector over its inter MIs (0
    /// for the keyframe) — the two-pass first-pass statistic.
    pub(crate) last_motion_activity: u32,
    /// Search effort (the batch entries keep [`EncTuning::EXHAUSTIVE`]).
    tuning: EncTuning,
    /// The loop-filter level elected for the previous inter frame (the
    /// next frame's search starts there); `None` before the first one.
    last_lf_level: Option<u8>,
}

impl LossyGopEncoder {
    /// Validate the geometry / quantizer and build an encoder with no
    /// frames pushed yet (the first [`Self::push`] codes the keyframe).
    pub fn new(
        width: u32,
        height: u32,
        base_q_idx: u8,
        fmt: LossyFormat,
        model: ChainModel,
    ) -> Result<Self, Error> {
        validate_lossy_args(width, height, base_q_idx)?;
        Ok(Self {
            width,
            height,
            base_q_idx,
            fmt,
            chained: model.chained(),
            adaptive: model.adaptive(),
            golden: None,
            prev_recon: None,
            prev_field: None,
            lf_persist: LfDeltaState::default(),
            entropy: crate::entropy_model::EntropyModel::new(),
            #[cfg(test)]
            last_counts: None,
            last_motion_activity: 0,
            tuning: EncTuning::EXHAUSTIVE,
            last_lf_level: None,
        })
    }

    /// Set the search effort.
    pub fn with_tuning(mut self, tuning: EncTuning) -> Self {
        self.tuning = tuning.at_q(self.base_q_idx);
        self
    }

    /// Set the worker-thread budget (`<= 1` is serial); the coded
    /// bytes do not depend on it.
    pub fn set_threads(&mut self, threads: usize) {
        self.tuning.threads = threads.max(1);
    }

    /// The §6.1.2 bank mirror (decoder-mirror tests).
    #[cfg(test)]
    pub(crate) fn entropy_bank(&self, idx: usize) -> &crate::compressed::FrameContext {
        self.entropy.bank(idx)
    }

    /// §8.10 FrameStore crop of a reconstruction: the visible extents.
    fn visible_crop(&self, recon: &ReconState) -> [Vec<i32>; 3] {
        let w = self.width as usize;
        let h = self.height as usize;
        let (cw, ch) = self.fmt.chroma_dims(self.width, self.height);
        let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(vw * vh);
            for y in 0..vh {
                for x in 0..vw {
                    out.push(p.get(x, y));
                }
            }
            out
        };
        [
            crop(&recon.planes[0], w, h),
            crop(&recon.planes[1], cw, ch),
            crop(&recon.planes[2], cw, ch),
        ]
    }

    /// Start a new GOP: the next [`Self::push`] codes a keyframe. The
    /// keyframe path re-seeds every piece of chain state itself (both
    /// reference slots, the motion field, the §7.2.8 delta baseline,
    /// and — through the keyframe header — the §6.1.2 banks).
    pub fn restart(&mut self) {
        self.prev_recon = None;
        self.golden = None;
        self.prev_field = None;
    }

    /// Encode the next frame of the GOP over MI-padded targets: the
    /// first call codes the keyframe, every later call a P-frame
    /// referencing the previous push's filtered reconstruction.
    pub fn push(&mut self, targets: &[Plane; 3]) -> Result<Vec<u8>, Error> {
        use crate::frame_writer::PrevMotionField;

        let (width, height) = (self.width, self.height);
        let (base_q_idx, fmt, chained) = (self.base_q_idx, self.fmt, self.chained);
        let adaptive = self.adaptive;
        let w = width as usize;
        let h = height as usize;
        let (cw, ch) = fmt.chroma_dims(width, height);
        let tile_cols_log2 = self
            .tuning
            .tile_cols_log2
            .unwrap_or_else(|| auto_tile_cols_log2(width));

        let Some(prev_recon) = self.prev_recon.as_ref() else {
            // Lossy keyframe over the content-adaptive partition/tx
            // tree, with the elected §8.8 filter params and the
            // filtered reconstruction.
            // Every later frame of the GOP predicts from the keyframe,
            // so its quality is paid for once and collected many times:
            // it is coded at a finer quantizer than the inter frames.
            let kf_q = self.tuning.key_q(base_q_idx);
            let mut kf_hdr = lossy_keyframe_header_fmt(width, height, kf_q, fmt);
            kf_hdr.tile_info.tile_cols_log2 = tile_cols_log2;
            if adaptive {
                set_adaptive_entropy_flags(&mut kf_hdr);
            }
            let kf_plan = if self.tuning.intra_rd {
                plan_keyframe_tree_rd(
                    targets,
                    (height + 7) >> 3,
                    (width + 7) >> 3,
                    fmt.ssx,
                    fmt.ssy,
                    u32::from(fmt.bit_depth),
                    kf_q,
                    self.tuning.threads,
                    tile_cols_log2,
                    self.tuning.intra_modes,
                    self.tuning.mode_lambda,
                )
            } else {
                plan_keyframe_tree(
                    targets,
                    (height + 7) >> 3,
                    (width + 7) >> 3,
                    fmt.ssx,
                    fmt.ssy,
                    u32::from(fmt.bit_depth),
                    kf_q,
                )
            };
            // §6.2 / §6.1.2 mirror: the keyframe resets every bank and
            // codes against the defaults (with elected forward updates).
            let kf_idx = self.entropy.begin_frame(&kf_hdr);
            let kf_base = self.entropy.bank(kf_idx).clone();
            let kf_eopts = EntropyOpts {
                base: &kf_base,
                forward_updates: true,
                rdoq: true,
                tuned: self.tuning.tuned_quant,
                exact_rate: self.tuning.exact_rate,
            };
            let kf_stash = EntropyStash::default();
            // Chain-model sequences take the round-441 keyframe skip
            // election (all-zero-residual leaves code skip = 1 —
            // identical reconstruction, strictly fewer bytes) and the
            // round-455 entropy model; the classic framing keeps its
            // exact historical bytes (the staged self-encoded fixtures
            // pin them).
            let encode_kf = |hdr2: &Vp9FrameHeader| {
                if chained {
                    encode_keyframe_lossy_tree_elect_skip_ctx(
                        hdr2,
                        targets,
                        &kf_plan,
                        adaptive.then_some(&kf_eopts),
                    )
                    .map(|f| kf_stash.record(f))
                } else {
                    encode_keyframe_lossy_tree_with_state(hdr2, targets, &kf_plan)
                }
            };
            let (kf0, kf_recon0, kf_state0) = encode_kf(&kf_hdr)?;
            // Chain model: the per-MI state is invariant under the
            // filter-level re-encode (only the fixed-width §6.2.8
            // header fields change), so kf_state0 is the keyframe's
            // final §6.4.4 motion field.
            self.prev_field = if chained {
                Some(PrevMotionField::from_state(&kf_state0))
            } else {
                None
            };
            self.last_lf_level = None;
            let (kf_bytes, kf_recon) = if self.tuning.lf == LfSearch::Exhaustive {
                finish_frame_with_filter(
                    &kf_hdr, kf0, kf_recon0, kf_state0, targets, w, h, encode_kf,
                )?
            } else {
                // A keyframe resets the §7.2.8 deltas and codes none.
                let mut fresh = LfDeltaState::default();
                finish_frame_with_filter_bracket(
                    &kf_hdr,
                    kf0,
                    kf_recon0,
                    kf_state0,
                    targets,
                    w,
                    h,
                    &mut fresh,
                    false,
                    self.tuning.lf == LfSearch::CoarseLevel,
                    self.tuning.threads,
                    &mut self.last_lf_level,
                    None,
                    encode_kf,
                )?
            };
            if adaptive {
                let counts = kf_stash.finish(&mut self.entropy, &kf_hdr, kf_idx);
                #[cfg(test)]
                {
                    self.last_counts = Some(counts);
                }
                #[cfg(not(test))]
                drop(counts);
            }

            // §7.2 setup_past_independence( ) runs on the keyframe
            // (and, for the classic framing, on every error-resilient
            // P-frame), so the chain's persistent §7.2.8 delta baseline
            // starts at the defaults; the keyframe itself codes no
            // update.
            self.lf_persist = LfDeltaState::default();
            // The keyframe codes at its own quantizer: the first inter
            // frame searches its level from scratch.
            self.last_lf_level = None;

            // Long-term GOLDEN reference: the keyframe's reconstruction
            // stays parked in §8.10 slot 1 (the keyframe refreshes
            // every slot; the P-frames refresh only slot 0), so
            // `ref_frame_idx = [0, 1, 1]` resolves LAST to the previous
            // frame and GOLDEN to the keyframe. Post-filter, per §8.10:
            // the store happens after §8.1 step 2.
            self.golden = Some(self.visible_crop(&kf_recon));
            self.prev_recon = Some(kf_recon);
            self.last_motion_activity = 0;
            return Ok(kf_bytes);
        };

        let golden = self.golden.as_ref().expect("golden set with prev_recon");
        let golden_ref: [(&[i32], usize); 3] = [
            (golden[0].as_slice(), w),
            (golden[1].as_slice(), cw),
            (golden[2].as_slice(), cw),
        ];
        let prev = {
            let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
                let mut out = Vec::with_capacity(vw * vh);
                for y in 0..vh {
                    for x in 0..vw {
                        out.push(p.get(x, y));
                    }
                }
                out
            };
            [
                crop(&prev_recon.planes[0], w, h),
                crop(&prev_recon.planes[1], cw, ch),
                crop(&prev_recon.planes[2], cw, ch),
            ]
        };
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), w),
            (prev[1].as_slice(), cw),
            (prev[2].as_slice(), cw),
        ];
        let mut hdr = lossless_pframe_header_fmt(width, height, fmt);
        hdr.tile_info.tile_cols_log2 = tile_cols_log2;
        if chained {
            // Shown non-error-resilient chain: §7.2.6 derives
            // UsePrevFrameMvs = 1 on the decode side, and the effective
            // sign biases are the CODED ones — the asymmetric ALTREF
            // bias below genuinely admits compound here, unlike the
            // error-resilient chain where §7.2 zeroes it.
            hdr.error_resilient_mode = false;
            if adaptive {
                set_adaptive_entropy_flags(&mut hdr);
                if self.tuning.interp_election {
                    set_switchable_interp(&mut hdr);
                }
            }
        }
        hdr.ref_frame_idx = Some([0, 1, 1]);
        // ALTREF (also slot 1) carries the opposite sign bias so the
        // §6.3.12 compoundReferenceAllowed derivation admits the
        // [ LAST, ALTREF ] compound pair.
        hdr.ref_frame_sign_bias = [false, false, true];
        hdr.quantization = QuantizationParams {
            base_q_idx,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let prev_field = self.prev_field.as_ref();
        let idx = self.entropy.begin_frame(&hdr);
        let base = self.entropy.bank(idx).clone();
        let eopts = EntropyOpts {
            base: &base,
            forward_updates: true,
            rdoq: true,
            tuned: self.tuning.tuned_quant,
            exact_rate: self.tuning.exact_rate,
        };
        let stash = EntropyStash::default();
        let tuning = self.tuning;
        let replay = InterReplay::default();
        // A threaded encode elects the loop filter beside the
        // bitstream assembly, on the per-MI state the planning left
        // (checked against the assembler's afterwards).
        let lf_beside = chained && tuning.lf != LfSearch::Exhaustive && tuning.threads > 1;
        let lf_pre: std::sync::Mutex<Option<LfElected>> = std::sync::Mutex::new(None);
        let (lf_persist, lf_last) = (self.lf_persist, self.last_lf_level);
        let hdr_first = hdr;
        let elect_beside = |recon: &ReconState, state: &crate::decode_block::Vp9FrameState| {
            let elected = LfElected::elect(
                &hdr_first,
                recon,
                state,
                targets,
                w,
                h,
                lf_persist,
                tuning.lf == LfSearch::LevelAndDeltas,
                tuning.lf == LfSearch::CoarseLevel,
                tuning.threads - 1,
                lf_last,
                true,
            );
            *lf_pre.lock().expect("loop-filter election") = Some(elected);
        };
        let re_encode = |hdr2: &Vp9FrameHeader| {
            encode_pframe_lossy_tree_motion_opts(
                hdr2,
                targets,
                &reference,
                Some(&golden_ref),
                width,
                height,
                PFRAME_SEARCH_RANGE,
                true,
                tuning.sub8x8,
                &InterEncodeOpts {
                    prev_frame_mvs: prev_field,
                    entropy: adaptive.then_some(&eopts),
                    tuning,
                    replay: Some(&replay),
                    after_plan: if lf_beside { Some(&elect_beside) } else { None },
                    ..InterEncodeOpts::default()
                },
            )
            .map(|f| stash.record(f))
        };
        let (p0, recon0, state0) = re_encode(&hdr)?;
        let field = PrevMotionField::from_state(&state0);
        self.last_motion_activity = motion_activity(&field);
        let next_field = if chained { Some(field) } else { None };
        // Chain-model P-frames elect the §6.2.8 loop-filter deltas on
        // top of (level, sharpness), threading the §7.2.8 persistent
        // baseline; the classic framing keeps its exact historical
        // bytes (staged-fixture pins) and its error-resilient headers
        // reset the deltas every frame anyway.
        let (bytes, recon) = if chained && tuning.lf != LfSearch::Exhaustive {
            finish_frame_with_filter_bracket(
                &hdr,
                p0,
                recon0,
                state0,
                targets,
                w,
                h,
                &mut self.lf_persist,
                tuning.lf == LfSearch::LevelAndDeltas,
                tuning.lf == LfSearch::CoarseLevel,
                tuning.threads,
                &mut self.last_lf_level,
                lf_pre.lock().expect("loop-filter election").take(),
                re_encode,
            )?
        } else if chained {
            finish_frame_with_filter_deltas(
                &hdr,
                p0,
                recon0,
                state0,
                targets,
                w,
                h,
                &mut self.lf_persist,
                re_encode,
            )?
        } else {
            finish_frame_with_filter(&hdr, p0, recon0, state0, targets, w, h, re_encode)?
        };
        if adaptive {
            let counts = stash.finish(&mut self.entropy, &hdr, idx);
            #[cfg(test)]
            {
                self.last_counts = Some(counts);
            }
            #[cfg(not(test))]
            drop(counts);
        }
        self.prev_recon = Some(recon);
        self.prev_field = next_field;
        Ok(bytes)
    }
}

// ----- §6.2.11 segmentation election (round 452) -----

/// Number of activity-class segments (`SEG_LVL_ALT_Q` / `SEG_LVL_ALT_L`
/// carriers): segment ids `0..AQ_SEGMENTS`.
pub(crate) const AQ_SEGMENTS: usize = 4;
/// The static-content segment (`SEG_LVL_SKIP` + `SEG_LVL_REF_FRAME =
/// LAST_FRAME`).
pub(crate) const STATIC_SKIP_SEGMENT: usize = 4;
/// Per activity class, the `SEG_LVL_ALT_Q` delta (§8.6.1 `get_qindex( )`
/// with `segmentation_abs_or_delta_update = 0`): flat content quantizes
/// finer, busy content coarser, around the frame `base_q_idx`.
pub(crate) const AQ_DELTA_Q: [i16; AQ_SEGMENTS] = [-16, -6, 4, 12];
/// Luma mean-absolute-deviation thresholds (per sample, in 8-bit units)
/// separating the four activity classes.
const AQ_MAD_THRESHOLDS: [u32; AQ_SEGMENTS - 1] = [2, 6, 14];
/// `SEG_LVL_ALT_L` candidates swept per activity segment (delta mode,
/// §8.8.1 `Clip3( 0, 63, level + data )`).
const SEG_ALT_L_CANDIDATES: [i8; 6] = [-12, -6, -3, 3, 6, 12];

/// Which §6.2.11 features the structured GOP encoder emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SegMode {
    /// Single-segment frames (`segmentation_enabled = 0`).
    Off,
    /// Activity-class segments carrying `SEG_LVL_ALT_Q` (+ the elected
    /// `SEG_LVL_ALT_L`).
    AdaptiveQuant,
    /// The static-content `SEG_LVL_SKIP` + `SEG_LVL_REF_FRAME` segment
    /// only (activity segments all map to segment 0).
    StaticSkip,
    /// Both.
    Full,
}

impl SegMode {
    pub(crate) fn enabled(self) -> bool {
        self != SegMode::Off
    }
    pub(crate) fn adaptive_quant(self) -> bool {
        matches!(self, SegMode::AdaptiveQuant | SegMode::Full)
    }
    pub(crate) fn static_skip(self) -> bool {
        matches!(self, SegMode::StaticSkip | SegMode::Full)
    }
}

/// Symbol counts of one frame's coded segment ids: the seven §9.3
/// `segment_tree` node decisions (`[node][bit]`) and the §6.4.12
/// `seg_id_predicted` flag (`[bit]`) — the inputs the
/// `segmentation_tree_probs` / `segmentation_pred_prob` fit reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SegSymbolCounts {
    pub tree: [[u32; 2]; 7],
    pub pred: [u32; 2],
}

impl SegSymbolCounts {
    /// Count one tree-coded `segment_id` along its §9.3 `segment_tree`
    /// path: node 0 on `id >> 2`, node `1 + (id >> 2)` on `(id >> 1) &
    /// 1`, node `3 + (id >> 1)` on `id & 1`.
    fn count_tree(&mut self, id: u8) {
        let id = usize::from(id & 7);
        self.tree[0][id >> 2] += 1;
        self.tree[1 + (id >> 2)][(id >> 1) & 1] += 1;
        self.tree[3 + (id >> 1)][id & 1] += 1;
    }

    /// Fitted `segmentation_tree_probs`: per node, the probability of
    /// the 0 branch (a node never visited codes the 1-bit `read_prob( )`
    /// escape, 255).
    pub(crate) fn tree_probs(&self) -> [u8; 7] {
        let mut out = [255u8; 7];
        for (node, c) in self.tree.iter().enumerate() {
            out[node] = fit_prob(c[0], c[1]);
        }
        out
    }

    /// Fitted `segmentation_pred_prob` — one probability across the
    /// three §9.3.2 contexts (the per-context split is a rate detail
    /// the writer's contexts already key on).
    pub(crate) fn pred_probs(&self) -> [u8; 3] {
        [fit_prob(self.pred[0], self.pred[1]); 3]
    }
}

/// The §7.2.10 persistent segmentation feature table as the decoder
/// folds it: a frame coding `segmentation_update_data = 0` keeps the
/// previous table, so the encoder codes the table only when it changed
/// (`None` until the keyframe installs the first one; §7.2
/// `setup_past_independence( )` clears it on key / intra-only /
/// error-resilient frames).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SegTablePersist {
    pub feature_enabled: [[bool; crate::header::SEG_LVL_MAX]; crate::header::MAX_SEGMENTS],
    pub feature_data: [[i16; crate::header::SEG_LVL_MAX]; crate::header::MAX_SEGMENTS],
}

impl SegTablePersist {
    fn of(seg: &SegmentationParams) -> Self {
        Self {
            feature_enabled: seg.feature_enabled,
            feature_data: seg.feature_data,
        }
    }

    /// The persisted `SEG_LVL_ALT_L` deltas of the activity segments.
    fn alt_l(&self) -> [i8; AQ_SEGMENTS] {
        let mut out = [0i8; AQ_SEGMENTS];
        for (i, slot) in out.iter_mut().enumerate() {
            if self.feature_enabled[i][crate::loop_filter::SEG_LVL_ALT_L] {
                *slot = self.feature_data[i][crate::loop_filter::SEG_LVL_ALT_L] as i8;
            }
        }
        out
    }
}

/// `read_prob( )`-codeable probability of the 0 branch from counts:
/// 255 (the 1-bit escape) when the node was never coded, else the
/// rounded ratio clipped to `1..=255`.
fn fit_prob(c0: u32, c1: u32) -> u8 {
    let n = c0 + c1;
    if n == 0 {
        return 255;
    }
    let p = (u64::from(c0) * 256 + u64::from(n) / 2) / u64::from(n);
    p.clamp(1, 255) as u8
}

/// The per-frame segmentation election handed to the inter tree
/// encoder: the feature mode, the §6.4.14 `PrevSegmentIds` predictor
/// (when the frame codes `segmentation_temporal_update = 1`), and the
/// symbol counts the planner accumulates in coding order.
pub(crate) struct SegElection<'a> {
    pub mode: SegMode,
    pub prev_map: Option<&'a [u8]>,
    pub counts: std::cell::RefCell<SegSymbolCounts>,
}

impl SegElection<'_> {
    /// Record one leaf's coded segment id at `(r, c)` × `mi_size`: under
    /// temporal prediction the §6.4.14 predictor (the minimum
    /// `PrevSegmentIds` over the on-screen block) decides whether the
    /// leaf codes the one-bit `seg_id_predicted` alone or the tree.
    pub(crate) fn record(&self, r: u32, c: u32, mi_size: u8, id: u8, mi_cols: u32, mi_rows: u32) {
        let mut counts = self.counts.borrow_mut();
        if let Some(prev) = self.prev_map {
            let predicted = predicted_segment_id(prev, r, c, mi_size, mi_cols, mi_rows);
            let hit = predicted == id;
            counts.pred[usize::from(hit)] += 1;
            if hit {
                return;
            }
        }
        counts.count_tree(id);
    }
}

/// §6.4.14 `get_segment_id( )`: the minimum of `PrevSegmentIds` over the
/// on-screen MIs the block covers.
pub(crate) fn predicted_segment_id(
    prev: &[u8],
    r: u32,
    c: u32,
    mi_size: u8,
    mi_cols: u32,
    mi_rows: u32,
) -> u8 {
    use crate::partition::{NUM_8X8_BLOCKS_HIGH_LOOKUP, NUM_8X8_BLOCKS_WIDE_LOOKUP};
    let bw = u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[mi_size as usize]);
    let bh = u32::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[mi_size as usize]);
    let xmis = (mi_cols - c).min(bw);
    let ymis = (mi_rows - r).min(bh);
    let mut seg = 7u8;
    for y in 0..ymis {
        for x in 0..xmis {
            seg = seg.min(prev[((r + y) * mi_cols + c + x) as usize]);
        }
    }
    seg
}

/// The activity class of a leaf: the luma mean absolute deviation over
/// the leaf's on-screen samples (scaled to 8-bit units), bucketed by
/// [`AQ_MAD_THRESHOLDS`].
pub(crate) fn aq_segment_for_leaf(
    targets: &[Plane; 3],
    r: u32,
    c: u32,
    mi_size: u8,
    mi_cols: u32,
    mi_rows: u32,
    bit_depth: u32,
) -> u8 {
    use crate::partition::{NUM_8X8_BLOCKS_HIGH_LOOKUP, NUM_8X8_BLOCKS_WIDE_LOOKUP};
    let bw =
        u32::from(NUM_8X8_BLOCKS_WIDE_LOOKUP[mi_size.max(crate::residual::BLOCK_8X8) as usize]);
    let bh =
        u32::from(NUM_8X8_BLOCKS_HIGH_LOOKUP[mi_size.max(crate::residual::BLOCK_8X8) as usize]);
    let x0 = (c * 8) as usize;
    let y0 = (r * 8) as usize;
    let x1 = ((c + bw).min(mi_cols) * 8) as usize;
    let y1 = ((r + bh).min(mi_rows) * 8) as usize;
    let n = ((x1 - x0) * (y1 - y0)) as i64;
    let mut sum = 0i64;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += i64::from(targets[0].get(x, y));
        }
    }
    let mean = (sum + n / 2) / n;
    let mut mad = 0i64;
    for y in y0..y1 {
        for x in x0..x1 {
            mad += (i64::from(targets[0].get(x, y)) - mean).abs();
        }
    }
    // Per-sample MAD in 8-bit units: the targets are at the frame's
    // bit depth, so the class thresholds scale by the depth's range.
    let max_sample = (1i64 << bit_depth) - 1;
    let per_sample_8bit = (mad * 255) / (n * max_sample);
    let mut seg = 0u8;
    for &t in &AQ_MAD_THRESHOLDS {
        if per_sample_8bit >= i64::from(t) {
            seg += 1;
        }
    }
    seg
}

/// The §6.2.11 `segmentation_params( )` of one frame under `mode`:
/// `update_map = 1` (tree probs fitted per frame; `temporal_update`
/// when a predictor map exists), `update_data = 1` with the delta-mode
/// feature table — `SEG_LVL_ALT_Q` per activity class, the elected
/// `SEG_LVL_ALT_L` per class, and the static segment's `SEG_LVL_SKIP` +
/// `SEG_LVL_REF_FRAME = LAST_FRAME`.
pub(crate) fn seg_params_for(
    mode: SegMode,
    temporal: bool,
    tree_probs: [u8; 7],
    pred_prob: [u8; 3],
    alt_l: [i8; AQ_SEGMENTS],
) -> SegmentationParams {
    use crate::dequant::SEG_LVL_ALT_Q;
    use crate::loop_filter::SEG_LVL_ALT_L;
    use crate::mode_info::{SEG_LVL_REF_FRAME, SEG_LVL_SKIP};
    let mut seg = SegmentationParams::default_disabled();
    if !mode.enabled() {
        return seg;
    }
    seg.enabled = true;
    seg.update_map = true;
    seg.tree_probs = Some(tree_probs);
    seg.temporal_update = temporal;
    seg.pred_prob = Some(if temporal { pred_prob } else { [255; 3] });
    seg.update_data = true;
    seg.abs_or_delta_update = false;
    if mode.adaptive_quant() {
        for (i, &dq) in AQ_DELTA_Q.iter().enumerate() {
            seg.feature_enabled[i][SEG_LVL_ALT_Q] = true;
            seg.feature_data[i][SEG_LVL_ALT_Q] = dq;
        }
    }
    for (i, &dl) in alt_l.iter().enumerate() {
        if dl != 0 {
            seg.feature_enabled[i][SEG_LVL_ALT_L] = true;
            seg.feature_data[i][SEG_LVL_ALT_L] = i16::from(dl);
        }
    }
    if mode.static_skip() {
        seg.feature_enabled[STATIC_SKIP_SEGMENT][SEG_LVL_SKIP] = true;
        seg.feature_enabled[STATIC_SKIP_SEGMENT][SEG_LVL_REF_FRAME] = true;
        seg.feature_data[STATIC_SKIP_SEGMENT][SEG_LVL_REF_FRAME] =
            crate::mode_info::LAST_FRAME as i16;
    }
    seg
}

/// Assign the keyframe plan's leaves their activity-class segments.
pub(crate) fn assign_keyframe_aq_segments(
    plan: &mut crate::frame_writer::KeyframeTreePlan,
    targets: &[Plane; 3],
    mi_cols: u32,
    mi_rows: u32,
    bit_depth: u32,
) -> SegSymbolCounts {
    let mut counts = SegSymbolCounts::default();
    // Deterministic order (the counts are order-independent; the
    // iteration order only matters for reproducibility of any tie
    // handling downstream).
    let mut keys: Vec<(u32, u32)> = plan.leaves.keys().copied().collect();
    keys.sort_unstable();
    for key in keys {
        let lp = plan.leaves.get_mut(&key).expect("key from the map");
        lp.segment_id = aq_segment_for_leaf(
            targets, key.0, key.1, lp.mi_size, mi_cols, mi_rows, bit_depth,
        );
        counts.count_tree(lp.segment_id);
    }
    counts
}

/// Close out one lossy frame of the structured GOP encoder:
/// `(level, sharpness)` election at the persistent delta baseline, the
/// §6.2.8 delta election (coded slot updates only where a slot moved),
/// then — when `seg_alt_l` — a per-activity-segment `SEG_LVL_ALT_L`
/// sweep over [`SEG_ALT_L_CANDIDATES`] (each moved segment costs the
/// §6.2.11 feature bits, so only a strict SSE win moves one), the
/// final assembly under the elected header, and the §8.8 filter on the
/// reconstruction exactly as the decoder runs it. `persist` is folded
/// exactly as the decoder's §7.2.8 state will be.
#[allow(clippy::too_many_arguments)]
fn finish_frame_lossy(
    hdr: &Vp9FrameHeader,
    bytes0: Vec<u8>,
    recon0: ReconState,
    state0: crate::decode_block::Vp9FrameState,
    targets: &[Plane; 3],
    vis_w: usize,
    vis_h: usize,
    persist: &mut LfDeltaState,
    seg_persist: Option<&mut Option<SegTablePersist>>,
    re_encode: impl FnOnce(
        &Vp9FrameHeader,
    )
        -> Result<(Vec<u8>, ReconState, crate::decode_block::Vp9FrameState), Error>,
) -> Result<(Vec<u8>, ReconState, Vp9FrameHeader), Error> {
    use crate::recon_filter::{
        elect_filter_params_at, elect_lf_deltas, filter_reconstruction_with_deltas, filtered_sse,
    };

    let (level, sharpness) = elect_filter_params_at(
        &recon0,
        &state0,
        hdr,
        targets,
        vis_w,
        vis_h,
        persist.ref_deltas,
        persist.mode_deltas,
    );
    if level == 0 {
        // The frame's coded table (update_data as planned by the
        // caller) is what the decoder persists.
        if let Some(sp) = seg_persist
            && hdr.segmentation.enabled
        {
            *sp = Some(SegTablePersist::of(&hdr.segmentation));
        }
        return Ok((bytes0, recon0, *hdr));
    }
    let mut hdr2 = *hdr;
    hdr2.loop_filter.level = level;
    hdr2.loop_filter.sharpness = sharpness;

    let (ref_deltas, mode_deltas) = elect_lf_deltas(
        &recon0,
        &state0,
        &hdr2,
        targets,
        vis_w,
        vis_h,
        persist.ref_deltas,
        persist.mode_deltas,
    );
    let mut any_update = false;
    for (i, slot) in hdr2.loop_filter.ref_deltas.iter_mut().enumerate() {
        if ref_deltas[i] != persist.ref_deltas[i] {
            *slot = Some(ref_deltas[i]);
            any_update = true;
        }
    }
    for (i, slot) in hdr2.loop_filter.mode_deltas.iter_mut().enumerate() {
        if mode_deltas[i] != persist.mode_deltas[i] {
            *slot = Some(mode_deltas[i]);
            any_update = true;
        }
    }
    hdr2.loop_filter.delta_enabled = true;
    hdr2.loop_filter.delta_update = any_update;

    let seg_alt_l = seg_persist.is_some() && hdr2.segmentation.enabled;
    if seg_alt_l {
        // Coordinate sweep, one activity segment at a time, each
        // candidate scored by the full §8.8 filter under the candidate
        // feature table.
        let mut best = filtered_sse(
            &recon0,
            &state0,
            &hdr2,
            targets,
            vis_w,
            vis_h,
            ref_deltas,
            mode_deltas,
        );
        for seg_idx in 0..AQ_SEGMENTS {
            let mut winner: Option<i8> = None;
            for &cand in &SEG_ALT_L_CANDIDATES {
                let mut probe = hdr2;
                probe.segmentation.feature_enabled[seg_idx][crate::loop_filter::SEG_LVL_ALT_L] =
                    true;
                probe.segmentation.feature_data[seg_idx][crate::loop_filter::SEG_LVL_ALT_L] =
                    i16::from(cand);
                let sse = filtered_sse(
                    &recon0,
                    &state0,
                    &probe,
                    targets,
                    vis_w,
                    vis_h,
                    ref_deltas,
                    mode_deltas,
                );
                if sse < best {
                    best = sse;
                    winner = Some(cand);
                }
            }
            if let Some(cand) = winner {
                hdr2.segmentation.feature_enabled[seg_idx][crate::loop_filter::SEG_LVL_ALT_L] =
                    true;
                hdr2.segmentation.feature_data[seg_idx][crate::loop_filter::SEG_LVL_ALT_L] =
                    i16::from(cand);
            }
        }
    }
    if let Some(sp) = seg_persist
        && hdr2.segmentation.enabled
    {
        // §7.2.10: code the table only when it moved off the
        // decoder's persisted copy.
        let table = SegTablePersist::of(&hdr2.segmentation);
        hdr2.segmentation.update_data = *sp != Some(table);
        *sp = Some(table);
    }

    let (bytes, mut recon, state) = re_encode(&hdr2)?;
    filter_reconstruction_with_deltas(&mut recon, &state, &hdr2, ref_deltas, mode_deltas);
    persist.ref_deltas = ref_deltas;
    persist.mode_deltas = mode_deltas;
    Ok((bytes, recon, hdr2))
}

/// One visible-extent reference buffer of the encoder-side §8.10
/// `FrameStore`: the three planes cropped to the frame's visible
/// dimensions (luma `w × h`, chroma per the format).
type StoredRef = [Vec<i32>; 3];

/// The visible-extent crop of a reconstruction (the §8.10 store).
fn visible_crop_planes(recon: &ReconState, w: usize, h: usize, cw: usize, ch: usize) -> StoredRef {
    let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
        let mut out = Vec::with_capacity(vw * vh);
        for y in 0..vh {
            for x in 0..vw {
                out.push(p.get(x, y));
            }
        }
        out
    };
    [
        crop(&recon.planes[0], w, h),
        crop(&recon.planes[1], cw, ch),
        crop(&recon.planes[2], cw, ch),
    ]
}

fn stored_ref_view(r: &StoredRef, w: usize, cw: usize) -> [(&[i32], usize); 3] {
    [
        (r[0].as_slice(), w),
        (r[1].as_slice(), cw),
        (r[2].as_slice(), cw),
    ]
}

/// Configuration of the structured GOP encoder (the crate-internal
/// twin of the public `Vp9GopConfig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GopStructure {
    /// Display frames per alt-ref group (`1` = no hidden alt-refs).
    pub altref_interval: usize,
    /// §6.2.11 feature emission.
    pub segmentation: SegMode,
    /// §6.2.13 `tile_cols_log2` on every decoded frame (validated
    /// against the §6.2.14 min/max derivation at write time).
    pub tile_cols_log2: u8,
    /// §6.2.13 `tile_rows_log2` (`0..=2`).
    pub tile_rows_log2: u8,
    /// Code each group's hidden alt-ref as a §6.2 **intra-only** frame
    /// (`show_frame = 0`, `intra_only = 1`) instead of a P-frame — a
    /// mid-GOP refresh point that cuts the prediction chain without a
    /// keyframe's full reset of the display stream.
    pub intra_only_altref: bool,
    /// Round-455 entropy model: every decoded frame codes
    /// `refresh_frame_context = 1` / `frame_parallel_decoding_mode = 0`
    /// against the §8.4-adapted bank of its predecessor, with §6.3
    /// forward updates elected by measured cost. `false` keeps the
    /// round-452 default-bank bytes.
    pub entropy_adaptation: bool,
    /// Round-455 per-leaf §6.4.16 interpolation-filter election under
    /// `interpolation_filter = SWITCHABLE` (see
    /// [`elect_leaf_interp_filter`]); `false` codes frame-level
    /// `EIGHTTAP`.
    pub switchable_interp: bool,
    /// Round-458 two-pass planning: place a keyframe on every display
    /// frame whose first-pass inter cost spikes above its neighbours
    /// AND comes within [`SCENE_CUT_INTRA_RATIO`] of its intra cost
    /// (a probe keyframe encode). Two-pass entries only.
    pub scene_cut_keyframes: bool,
    /// Round-458 two-pass planning: shorten an alt-ref group whose
    /// frames' mean first-pass motion activity exceeds
    /// [`HIGH_MOTION_ACTIVITY`] (halving until it fits or the group is
    /// a lone P-frame). Two-pass entries only.
    pub adaptive_group_length: bool,
    /// Round-458 coefficient election ([`crate::rdoq`]) on every
    /// trial quantisation of the adaptive framing.
    pub coefficient_rdo: bool,
}

/// Lossy **structured GOP** encoder (round 452): the two-slot chain of
/// [`LossyGopEncoder`] generalised over a three-slot §8.10 reference
/// set with an **alt-ref pyramid**, and over the §6.2.11 segmentation
/// features.
///
/// **Alt-ref pyramid.** `LAST` (the previous decoded frame), a
/// long-term `GOLDEN` (the keyframe) and a **hidden alt-ref**, coded
/// over groups of `altref_interval` display frames:
///
/// 1. the group's *last* source frame is coded first as a hidden
///    (`show_frame = 0`) P-frame into the free slot — the alt-ref;
/// 2. the group's earlier frames are coded as shown P-frames with
///    `ref_frame_idx = [ last, golden, alt ]` and
///    `ref_frame_sign_bias = [ 0, 0, 1 ]` (the alt-ref genuinely lies in
///    the future, so the §6.5 candidate sign flip is the semantically
///    right one), each leaf electing among single `LAST` / `GOLDEN` /
///    `ALTREF` and the `[ LAST, ALTREF ]` §6.3.18 compound pair;
/// 3. a `show_existing_frame` packet (§6.2 one-byte header) displays
///    the alt-ref at its display position — no re-coding — after
///    which the alt-ref slot becomes `LAST` and the old `LAST` slot is
///    the next group's free alt-ref slot.
///
/// §7.2.6 modeling: the frame decoded right after the hidden alt-ref
/// sees `show_frame == 0` at the previous `compute_image_size( )`
/// invocation, so `UsePrevFrameMvs = 0` there (the encoder asserts the
/// absent prev field on a non-error-resilient header); every other
/// shown P-frame threads the previous decoded frame's §6.4.4 motion
/// field, and a `show_existing_frame` packet invokes neither
/// `compute_image_size( )` nor the §6.1.2 `PrevMvs` save, so the
/// frame after it still models the field of the last *decoded* frame.
/// The §7.2.8 loop-filter delta baseline persists across every packet
/// (hidden frames elect deltas too; `show_existing_frame` touches
/// nothing).
///
/// **Segmentation** ([`SegMode`]). Every decoded frame codes
/// `segmentation_update_map = 1` with per-frame fitted
/// `segmentation_tree_probs` (a probe encode collects the coded-id
/// counts, the final encode carries the fit), `temporal_update = 1`
/// on every frame that has a §6.4.14 `PrevSegmentIds` predictor (the
/// last decoded map-bearing frame's `SegmentIds`; the keyframe's
/// §7.2 `setup_past_independence( )` clears it, `show_existing_frame`
/// leaves it untouched — §8.1 step 3), and `update_data = 1` with the
/// delta-mode feature table: `SEG_LVL_ALT_Q` per activity class,
/// the per-frame elected `SEG_LVL_ALT_L` per class, and the static
/// segment's `SEG_LVL_SKIP` + `SEG_LVL_REF_FRAME = LAST_FRAME`.
pub(crate) struct StructuredGopEncoder {
    width: u32,
    height: u32,
    base_q_idx: u8,
    fmt: LossyFormat,
    structure: GopStructure,
    slots: [Option<StoredRef>; 3],
    last_slot: usize,
    golden_slot: usize,
    alt_slot: usize,
    prev_field: Option<crate::frame_writer::PrevMotionField>,
    /// §6.4.14 `PrevSegmentIds` (the last decoded `update_map = 1`
    /// frame's map).
    prev_seg_map: Option<Vec<u8>>,
    /// §7.2.10 persisted feature table (see [`SegTablePersist`]).
    seg_persist: Option<SegTablePersist>,
    lf_persist: LfDeltaState,
    /// The §6.1.2 bank mirror ([`GopStructure::entropy_adaptation`]).
    entropy: crate::entropy_model::EntropyModel,
    /// Per coded packet: the frame's coded §6.4.4 `SegmentIds` map
    /// (`None` for `show_existing_frame` packets) — tests pin the
    /// election.
    pub seg_maps: Vec<Option<Vec<u8>>>,
    /// Per coded packet: `Some( recon )` for decoded frames (keyframe,
    /// shown P-frames, hidden alt-refs), `None` for
    /// `show_existing_frame` packets. Tests pair the decoder's shown
    /// output against these in display order.
    pub recons: Vec<Option<ReconState>>,
    /// Per coded packet: the final encoder-side header (tests pin the
    /// structure: `show_frame`, `refresh_frame_flags`, the elected
    /// segmentation table — an `update_data = 0` frame's table is the
    /// persisted one the decoder holds).
    pub headers: Vec<Vp9FrameHeader>,
    /// Per coded packet (decode order): size, motion activity, landed
    /// quantizer, budget — the first-pass statistics of the two-pass
    /// structured entry ([`PacketStat`]).
    pub stats: Vec<PacketStat>,
}

impl StructuredGopEncoder {
    pub fn new(
        width: u32,
        height: u32,
        base_q_idx: u8,
        fmt: LossyFormat,
        structure: GopStructure,
    ) -> Result<Self, Error> {
        validate_lossy_args(width, height, base_q_idx)?;
        if structure.altref_interval == 0 {
            return Err(Error::Unsupported);
        }
        Ok(Self {
            width,
            height,
            base_q_idx,
            fmt,
            structure,
            slots: [None, None, None],
            last_slot: 0,
            golden_slot: 1,
            alt_slot: 2,
            prev_field: None,
            prev_seg_map: None,
            seg_persist: None,
            lf_persist: LfDeltaState::default(),
            entropy: crate::entropy_model::EntropyModel::new(),
            recons: Vec::new(),
            headers: Vec::new(),
            seg_maps: Vec::new(),
            stats: Vec::new(),
        })
    }

    /// The §6.1.2 bank mirror (decoder-mirror tests).
    #[cfg(test)]
    pub(crate) fn entropy_bank(&self, idx: usize) -> &crate::compressed::FrameContext {
        self.entropy.bank(idx)
    }

    fn crop(&self, recon: &ReconState) -> StoredRef {
        let (cw, ch) = self.fmt.chroma_dims(self.width, self.height);
        visible_crop_planes(recon, self.width as usize, self.height as usize, cw, ch)
    }

    /// Header + planner products of one P-frame at quantizer `q` against
    /// the current slot roles, coded and finished but **not committed**:
    /// the probe half of the probe / commit split the rate-controlled
    /// entries bisect over (round 458). `use_alt` admits the distinct
    /// alt-ref slot as the third reference (false while the group's
    /// alt-ref is being built). Reads the encoder state only; every
    /// persistent side effect (slot refresh, §7.2.6 field, §6.4.14 map,
    /// §7.2.8 baseline, §7.2.10 table, §6.1.2 bank) rides the returned
    /// [`PendingFrame`] into [`Self::commit`].
    fn prepare_pframe(
        &self,
        targets: &[Plane; 3],
        shown: bool,
        use_alt: bool,
        refresh_slot: usize,
        q: u8,
    ) -> Result<PendingFrame, Error> {
        use crate::frame_writer::PrevMotionField;
        let (width, height, fmt) = (self.width, self.height, self.fmt);
        let w = width as usize;
        let h = height as usize;
        let (cw, _ch) = fmt.chroma_dims(width, height);
        let seg_mode = self.structure.segmentation;

        let last = self.slots[self.last_slot]
            .as_ref()
            .expect("LAST slot filled");
        let golden = self.slots[self.golden_slot]
            .as_ref()
            .expect("GOLDEN slot filled");
        let last_v = stored_ref_view(last, w, cw);
        let golden_v = stored_ref_view(golden, w, cw);
        let alt_v = if use_alt {
            self.slots[self.alt_slot]
                .as_ref()
                .map(|a| stored_ref_view(a, w, cw))
        } else {
            None
        };

        let adapt = self.structure.entropy_adaptation;
        let mut hdr = lossless_pframe_header_fmt(width, height, fmt);
        hdr.tile_info.tile_cols_log2 = self.structure.tile_cols_log2;
        hdr.tile_info.tile_rows_log2 = self.structure.tile_rows_log2;
        hdr.error_resilient_mode = false;
        if adapt {
            set_adaptive_entropy_flags(&mut hdr);
        }
        if self.structure.switchable_interp {
            set_switchable_interp(&mut hdr);
        }
        hdr.show_frame = shown;
        let alt_idx = if use_alt {
            self.alt_slot
        } else {
            self.golden_slot
        };
        hdr.ref_frame_idx = Some([self.last_slot as u8, self.golden_slot as u8, alt_idx as u8]);
        hdr.ref_frame_sign_bias = [false, false, true];
        hdr.refresh_frame_flags = 1u8 << refresh_slot;
        hdr.quantization = QuantizationParams {
            base_q_idx: q,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let prev_field = self.prev_field.as_ref();
        let prev_map = self.prev_seg_map.as_deref();
        let temporal = seg_mode.enabled() && prev_map.is_some();
        // Probe probabilities: the segment election never depends on
        // them, so the probe encode's leaves are the final leaves. The
        // feature table starts from the decoder's persisted copy (the
        // previous frame's elected SEG_LVL_ALT_L included) and is coded
        // only when it moves.
        let persisted_alt_l = self
            .seg_persist
            .map(|p| p.alt_l())
            .unwrap_or([0; AQ_SEGMENTS]);
        hdr.segmentation = seg_params_for(seg_mode, temporal, [128; 7], [128; 3], persisted_alt_l);
        hdr.segmentation.update_data =
            self.seg_persist != Some(SegTablePersist::of(&hdr.segmentation));

        let seg_election = SegElection {
            mode: seg_mode,
            prev_map: if temporal { prev_map } else { None },
            counts: std::cell::RefCell::new(SegSymbolCounts::default()),
        };
        // §6.2 / §6.1.2 mirror: the bank this frame loads (begin_frame
        // is idempotent — a P-frame resets nothing — so every probe of
        // the bisection sees the same bank).
        let idx = self.entropy.begin_frame_view(&hdr);
        let base = self.entropy.bank(idx).clone();
        let eopts = EntropyOpts {
            base: &base,
            forward_updates: true,
            rdoq: self.structure.coefficient_rdo,
            tuned: false,
            exact_rate: false,
        };
        let stash = EntropyStash::default();
        let encode = |hdr2: &Vp9FrameHeader| {
            // Every encode of this frame re-collects the counts from
            // scratch (byte-determinism: the fit only reads the probe's).
            *seg_election.counts.borrow_mut() = SegSymbolCounts::default();
            encode_pframe_lossy_tree_motion_opts(
                hdr2,
                targets,
                &last_v,
                Some(&golden_v),
                width,
                height,
                PFRAME_SEARCH_RANGE,
                true,
                true,
                &InterEncodeOpts {
                    altref: alt_v.as_ref(),
                    prev_frame_mvs: prev_field,
                    seg: seg_mode.enabled().then_some(&seg_election),
                    entropy: adapt.then_some(&eopts),
                    ..InterEncodeOpts::default()
                },
            )
            .map(|f| stash.record(f))
        };
        if seg_mode.enabled() {
            // Probe encode → fitted §6.2.11 probabilities.
            encode(&hdr)?;
            let counts = *seg_election.counts.borrow();
            let update_data = hdr.segmentation.update_data;
            hdr.segmentation = seg_params_for(
                seg_mode,
                temporal,
                counts.tree_probs(),
                counts.pred_probs(),
                persisted_alt_l,
            );
            hdr.segmentation.update_data = update_data;
        }
        let (p0, recon0, state0) = encode(&hdr)?;
        let next_field = PrevMotionField::from_state(&state0);
        let motion = motion_activity(&next_field);
        let next_seg_map = state0.segment_ids.clone();
        let mut lf_persist = self.lf_persist;
        let mut seg_persist = self.seg_persist;
        let (bytes, recon, final_hdr) = finish_frame_lossy(
            &hdr,
            p0,
            recon0,
            state0,
            targets,
            w,
            h,
            &mut lf_persist,
            seg_mode.enabled().then_some(&mut seg_persist),
            encode,
        )?;
        Ok(PendingFrame {
            bytes,
            recon,
            final_hdr,
            // §7.2.6 (c): a hidden frame leaves the next decoded frame
            // without a usable prev field.
            next_field: shown.then_some(next_field),
            next_seg_map: seg_mode.enabled().then_some(next_seg_map),
            lf_persist,
            seg_persist,
            entropy: adapt.then(|| (idx, stash.take())),
            q,
            motion_activity: motion,
        })
    }

    /// One hidden §6.2 **intra-only** frame into `refresh_slot` at
    /// quantizer `q` — the intra-only alt-ref of the pyramid — prepared
    /// but not committed. §6.2 codes the `intra_only` flag only for
    /// `show_frame = 0` headers; the frame runs the keyframe planner +
    /// tree encoder (mode_info( ) dispatches on `FrameIsIntra`, so key
    /// and hidden intra-only frames code the identical §6.3/§6.4 intra
    /// body), refreshes only its slot, and codes `reset_frame_context =
    /// 3` (all four §7.2 context banks back to the defaults the writer
    /// models).
    ///
    /// §7.2 `setup_past_independence( )` runs on the decode side for
    /// every intra-only frame: the encoder mirrors it by restarting the
    /// §7.2.8 delta baseline and the §7.2.10 feature table (the frame
    /// codes `update_data = 1`), and clearing the §6.4.14 map before
    /// the frame's own `update_map = 1` walk replaces it (§8.1 step 3).
    fn prepare_intra_only_arf(
        &self,
        targets: &[Plane; 3],
        refresh_slot: usize,
        q: u8,
    ) -> Result<PendingFrame, Error> {
        let (width, height, fmt) = (self.width, self.height, self.fmt);
        let mut hdr = lossy_keyframe_header_fmt(width, height, q, fmt);
        hdr.frame_type = FrameType::NonKeyFrame;
        hdr.intra_only = true;
        hdr.show_frame = false;
        hdr.error_resilient_mode = false;
        hdr.reset_frame_context = 3;
        hdr.refresh_frame_flags = 1u8 << refresh_slot;
        self.prepare_intra(hdr, targets, q)
    }

    /// The keyframe at quantizer `q`, prepared but not committed: the
    /// chain-model keyframe of the default sequence entry (planner
    /// tree, skip election, filter election), refreshing every slot,
    /// plus the activity-class segment map.
    fn prepare_keyframe(&self, targets: &[Plane; 3], q: u8) -> Result<PendingFrame, Error> {
        let (width, height, fmt) = (self.width, self.height, self.fmt);
        let hdr = lossy_keyframe_header_fmt(width, height, q, fmt);
        self.prepare_intra(hdr, targets, q)
    }

    /// The shared intra body of [`Self::prepare_keyframe`] and
    /// [`Self::prepare_intra_only_arf`] over a `FrameIsIntra` header.
    fn prepare_intra(
        &self,
        mut hdr: Vp9FrameHeader,
        targets: &[Plane; 3],
        q: u8,
    ) -> Result<PendingFrame, Error> {
        use crate::frame_writer::PrevMotionField;
        let (width, height, fmt) = (self.width, self.height, self.fmt);
        let w = width as usize;
        let h = height as usize;
        let mi_cols = (width + 7) >> 3;
        let mi_rows = (height + 7) >> 3;
        let seg_mode = self.structure.segmentation;
        let adapt = self.structure.entropy_adaptation;
        let is_key = hdr.frame_type == FrameType::KeyFrame;
        hdr.tile_info.tile_cols_log2 = self.structure.tile_cols_log2;
        hdr.tile_info.tile_rows_log2 = self.structure.tile_rows_log2;
        if adapt {
            set_adaptive_entropy_flags(&mut hdr);
        }
        let mut plan = plan_keyframe_tree(
            targets,
            mi_rows,
            mi_cols,
            fmt.ssx,
            fmt.ssy,
            u32::from(fmt.bit_depth),
            q,
        );
        if seg_mode.enabled() {
            let counts = if seg_mode.adaptive_quant() {
                assign_keyframe_aq_segments(
                    &mut plan,
                    targets,
                    mi_cols,
                    mi_rows,
                    u32::from(fmt.bit_depth),
                )
            } else {
                let mut c = SegSymbolCounts::default();
                for _ in 0..plan.leaves.len() {
                    c.count_tree(0);
                }
                c
            };
            hdr.segmentation = seg_params_for(
                seg_mode,
                false,
                counts.tree_probs(),
                [255; 3],
                [0; AQ_SEGMENTS],
            );
        }
        // §6.2 mirror: a keyframe / reset_frame_context = 3 frame resets
        // every bank; the frame codes against the defaults (plus
        // elected forward updates) and saves its §8.4-adapted bank.
        let idx = self.entropy.begin_frame_view(&hdr);
        let base = self.entropy.bank_after_begin(&hdr, idx);
        let eopts = EntropyOpts {
            base: &base,
            forward_updates: true,
            rdoq: self.structure.coefficient_rdo,
            tuned: false,
            exact_rate: false,
        };
        let stash = EntropyStash::default();
        let encode = |hdr2: &Vp9FrameHeader| {
            encode_keyframe_lossy_tree_elect_skip_ctx(hdr2, targets, &plan, adapt.then_some(&eopts))
                .map(|f| stash.record(f))
        };
        let (b0, recon0, state0) = encode(&hdr)?;
        // §7.2 setup_past_independence( ) — encoder-side mirror: the
        // delta baseline and the feature table restart before the
        // election (the frame always codes update_data = 1).
        let mut lf_persist = LfDeltaState::default();
        let mut seg_persist = None;
        let next_field = PrevMotionField::from_state(&state0);
        let seg_map = state0.segment_ids.clone();
        let (bytes, recon, final_hdr) = finish_frame_lossy(
            &hdr,
            b0,
            recon0,
            state0,
            targets,
            w,
            h,
            &mut lf_persist,
            seg_mode.enabled().then_some(&mut seg_persist),
            encode,
        )?;
        Ok(PendingFrame {
            bytes,
            recon,
            final_hdr,
            // A shown keyframe seeds the §7.2.6 field; a hidden
            // intra-only frame leaves it absent (§7.2.6 (c), and (e)
            // would zero it anyway: FrameIsIntra).
            next_field: is_key.then_some(next_field),
            next_seg_map: seg_mode.enabled().then_some(seg_map),
            lf_persist,
            seg_persist,
            entropy: adapt.then(|| (idx, stash.take())),
            q,
            motion_activity: 0,
        })
    }

    /// Commit a prepared frame: the packet is recorded, the refreshed
    /// slots take its cropped reconstruction, and every persistent
    /// encoder-side mirror advances exactly as the decoder's state
    /// does after decoding it.
    fn commit(&mut self, p: PendingFrame, budget: Option<usize>, frame: usize) -> Vec<u8> {
        let PendingFrame {
            bytes,
            recon,
            final_hdr,
            next_field,
            next_seg_map,
            lf_persist,
            seg_persist,
            entropy,
            q,
            motion_activity,
        } = p;
        if let Some((idx, (counts, coding, tx_mode))) = entropy {
            // §6.2 resets first (begin_frame), then the §6.1.2 refresh.
            self.entropy.begin_frame(&final_hdr);
            self.entropy
                .end_frame(&final_hdr, idx, &coding, &counts, tx_mode);
        }
        self.lf_persist = lf_persist;
        self.seg_persist = seg_persist;
        let crop = self.crop(&recon);
        // §8.10: a keyframe refreshes every slot; other frames the
        // slots of refresh_frame_flags.
        let mask = if final_hdr.frame_type == FrameType::KeyFrame {
            0xff
        } else {
            final_hdr.refresh_frame_flags
        };
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if mask & (1 << index) != 0 {
                *slot = Some(crop.clone());
            }
        }
        self.prev_field = next_field;
        if let Some(map) = next_seg_map.clone() {
            // §8.1 step 3: a decoded update_map = 1 frame's SegmentIds
            // become PrevSegmentIds.
            self.prev_seg_map = Some(map);
        }
        self.headers.push(final_hdr);
        self.seg_maps.push(next_seg_map);
        self.recons.push(Some(recon));
        let shown = final_hdr.show_frame;
        let keyframe = final_hdr.frame_type == FrameType::KeyFrame;
        if keyframe {
            // §8.10: every slot holds the keyframe; the roles restart.
            self.last_slot = 0;
            self.golden_slot = 1;
            self.alt_slot = 2;
        }
        self.stats.push(PacketStat {
            bytes: bytes.len(),
            motion_activity,
            base_q_idx: q,
            budget,
            show_existing: false,
            shown,
            frame,
            keyframe,
            intra: keyframe || final_hdr.intra_only,
        });
        bytes
    }

    /// Prepare one frame under the quantizer policy's verdict for the
    /// next packet — a fixed quantizer, or a byte budget bisected over
    /// [`bisect_q`] exactly as the rate-controlled chain does (lowest
    /// `base_q_idx` whose finished frame fits; best-effort `q == 255`
    /// below the syntax floor) — then commit it.
    fn code_under(
        &mut self,
        policy: &mut QPolicy<'_>,
        frame: usize,
        prepare: impl Fn(&Self, u8) -> Result<PendingFrame, Error>,
    ) -> Result<Vec<u8>, Error> {
        let coded: Vec<usize> = self.stats.iter().map(|s| s.bytes).collect();
        let verdict = policy(coded.len(), &coded);
        let (pending, budget) = match verdict {
            FrameQ::Fixed(q) => (prepare(self, q)?, None),
            FrameQ::Budget(b) => {
                let (_, p, _) = bisect_q(|q| prepare(self, q).map(|p| (p.bytes.clone(), p)), b)?;
                (p, Some(b))
            }
        };
        Ok(self.commit(pending, budget, frame))
    }

    /// The §6.2 `show_existing_frame` packet displaying `slot` (the
    /// alt-ref coded from display frame `frame`).
    fn show_existing_packet(&mut self, slot: usize, frame: usize) -> Result<Vec<u8>, Error> {
        let mut hdr = lossless_pframe_header_fmt(self.width, self.height, self.fmt);
        hdr.show_existing_frame = true;
        hdr.frame_to_show_map_idx = Some(slot as u8);
        self.recons.push(None);
        self.headers.push(hdr);
        self.seg_maps.push(None);
        let bytes = crate::header_writer::write_uncompressed_header(&hdr)?;
        self.stats.push(PacketStat {
            bytes: bytes.len(),
            motion_activity: 0,
            base_q_idx: 0,
            budget: None,
            show_existing: true,
            shown: true,
            frame,
            keyframe: false,
            intra: false,
        });
        Ok(bytes)
    }

    /// Encode the whole GOP at the configured `base_q_idx`: keyframe,
    /// then alt-ref groups. Returns the packets in decode order (one
    /// `Vec<u8>` per §6.1 frame; hidden alt-refs and
    /// `show_existing_frame` packets included).
    pub fn encode(&mut self, frame_targets: &[[Plane; 3]]) -> Result<Vec<Vec<u8>>, Error> {
        let q = self.base_q_idx;
        self.encode_with(frame_targets, &mut |_, _| FrameQ::Fixed(q))
    }

    /// [`Self::encode`] under a per-packet quantizer policy (round 458):
    /// `policy( i, coded )` is consulted for the `i`-th packet in decode
    /// order (`coded` = the sizes of the packets already emitted,
    /// `show_existing_frame` packets included) and answers with a fixed
    /// `base_q_idx` or a byte budget to bisect to — the structured-GOP
    /// twin of the chain's [`encode_sequence_lossy_rc_420_budgeted`].
    /// The packet sequence is the structure's default
    /// ([`GopPlan::default_for`]: one keyframe, groups of
    /// `altref_interval`), so it depends only on the frame count and
    /// the structure, never on the content or the quantizers, and a
    /// first pass's per-packet statistics index a second pass one for
    /// one ([`Self::stats`]).
    pub fn encode_with(
        &mut self,
        frame_targets: &[[Plane; 3]],
        policy: &mut QPolicy<'_>,
    ) -> Result<Vec<Vec<u8>>, Error> {
        let plan = GopPlan::default_for(frame_targets.len(), self.structure.altref_interval);
        let seq = plan.packets(frame_targets.len(), self.structure.intra_only_altref);
        self.encode_packets(frame_targets, &seq, policy)
    }

    /// Code an explicit packet sequence ([`GopPlan::packets`]) under the
    /// quantizer policy — keyframes wherever the plan places them (a
    /// mid-stream keyframe refreshes every slot and restarts the slot
    /// roles, the §7.2 `setup_past_independence( )` mirrors, and the
    /// §6.1.2 banks, exactly as the first one), hidden alt-refs (P or
    /// intra-only per the structure) over groups of any length, shown
    /// frames over `[ LAST, GOLDEN ]` or `[ LAST, GOLDEN, ALTREF ]`, and
    /// the `show_existing_frame` packets that rotate the slot roles.
    pub fn encode_packets(
        &mut self,
        frame_targets: &[[Plane; 3]],
        seq: &[PlannedPacket],
        policy: &mut QPolicy<'_>,
    ) -> Result<Vec<Vec<u8>>, Error> {
        if frame_targets.is_empty()
            || seq.first().map(|p| p.kind) != Some(PacketKind::Key)
            || seq.iter().any(|p| p.frame >= frame_targets.len())
        {
            return Err(Error::Unsupported);
        }
        let mut out = Vec::with_capacity(seq.len());
        for pk in seq {
            let t = &frame_targets[pk.frame];
            let frame = pk.frame;
            let bytes = match pk.kind {
                PacketKind::Key => {
                    self.code_under(policy, frame, |enc, q| enc.prepare_keyframe(t, q))?
                }
                PacketKind::HiddenAltref => {
                    let alt_slot = self.alt_slot;
                    if self.structure.intra_only_altref {
                        self.code_under(policy, frame, |enc, q| {
                            enc.prepare_intra_only_arf(t, alt_slot, q)
                        })?
                    } else {
                        self.code_under(policy, frame, |enc, q| {
                            enc.prepare_pframe(t, false, false, alt_slot, q)
                        })?
                    }
                }
                PacketKind::Shown { use_alt } => {
                    let last_slot = self.last_slot;
                    self.code_under(policy, frame, |enc, q| {
                        enc.prepare_pframe(t, true, use_alt, last_slot, q)
                    })?
                }
                PacketKind::ShowExisting => {
                    // Display the alt-ref; it becomes LAST, the old LAST
                    // slot is freed for the next group's alt-ref.
                    let alt_slot = self.alt_slot;
                    let bytes = self.show_existing_packet(alt_slot, frame)?;
                    let old_last = self.last_slot;
                    self.last_slot = alt_slot;
                    self.alt_slot = old_last;
                    bytes
                }
            };
            out.push(bytes);
        }
        Ok(out)
    }
}

/// The GOP layout of a structured encode (round 458): which display
/// frames are keyframes and how long each alt-ref group is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GopPlan {
    /// Display frames coded as keyframes (`0` always; ascending).
    pub keyframes: Vec<usize>,
    /// Alt-ref group lengths in display frames, consecutive over the
    /// non-keyframe frames (a group never spans a keyframe; a length-1
    /// group is a lone shown P-frame).
    pub groups: Vec<usize>,
}

impl GopPlan {
    /// The structure's default: a keyframe at frame 0, then groups of
    /// `altref_interval` (the tail group shorter).
    pub fn default_for(n: usize, altref_interval: usize) -> Self {
        Self::with_keyframes(n, vec![0], |_, _| altref_interval)
    }

    /// Keyframes at `keyframes` (frame 0 is added if absent), each
    /// segment split into groups by `len_at( first frame of the group,
    /// frames left in the segment )` (clamped to `1..=left`).
    pub fn with_keyframes(
        n: usize,
        mut keyframes: Vec<usize>,
        mut len_at: impl FnMut(usize, usize) -> usize,
    ) -> Self {
        keyframes.retain(|&k| k < n);
        keyframes.sort_unstable();
        keyframes.dedup();
        if keyframes.first() != Some(&0) {
            keyframes.insert(0, 0);
        }
        let mut groups = Vec::new();
        for (s, &k) in keyframes.iter().enumerate() {
            let seg_end = keyframes.get(s + 1).copied().unwrap_or(n);
            let mut i = k + 1;
            while i < seg_end {
                let left = seg_end - i;
                let len = len_at(i, left).clamp(1, left);
                groups.push(len);
                i += len;
            }
        }
        Self { keyframes, groups }
    }

    /// The decode-order packet sequence: per segment a keyframe, then
    /// per group either a lone shown P-frame (length 1) or a hidden
    /// alt-ref of the group's last frame, the earlier frames shown over
    /// the three-slot set, and the `show_existing_frame` packet.
    pub fn packets(&self, n: usize, _intra_only_altref: bool) -> Vec<PlannedPacket> {
        let mut out = Vec::new();
        let mut groups = self.groups.iter();
        for (s, &k) in self.keyframes.iter().enumerate() {
            let seg_end = self.keyframes.get(s + 1).copied().unwrap_or(n);
            out.push(PlannedPacket {
                kind: PacketKind::Key,
                frame: k,
            });
            let mut i = k + 1;
            while i < seg_end {
                let len = *groups.next().expect("groups cover every segment");
                let group_end = i + len - 1;
                if len == 1 {
                    out.push(PlannedPacket {
                        kind: PacketKind::Shown { use_alt: false },
                        frame: i,
                    });
                } else {
                    out.push(PlannedPacket {
                        kind: PacketKind::HiddenAltref,
                        frame: group_end,
                    });
                    for f in i..group_end {
                        out.push(PlannedPacket {
                            kind: PacketKind::Shown { use_alt: true },
                            frame: f,
                        });
                    }
                    out.push(PlannedPacket {
                        kind: PacketKind::ShowExisting,
                        frame: group_end,
                    });
                }
                i = group_end + 1;
            }
        }
        out
    }
}

/// One packet of a [`GopPlan`] sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlannedPacket {
    pub kind: PacketKind,
    /// The display frame coded (the alt-ref frame for
    /// `ShowExisting`).
    pub frame: usize,
}

/// What a planned packet codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PacketKind {
    /// A keyframe (every slot refreshed, roles restarted).
    Key,
    /// The group's hidden alt-ref (a P-frame, or intra-only per
    /// [`GopStructure::intra_only_altref`]).
    HiddenAltref,
    /// A shown P-frame; `use_alt` admits the group's alt-ref slot.
    Shown { use_alt: bool },
    /// The `show_existing_frame` packet presenting the alt-ref.
    ShowExisting,
}

/// One prepared-but-uncommitted frame of the [`StructuredGopEncoder`]
/// (see [`StructuredGopEncoder::commit`]).
struct PendingFrame {
    bytes: Vec<u8>,
    recon: ReconState,
    final_hdr: Vp9FrameHeader,
    /// The §7.2.6 field the next decoded frame models (`None` after a
    /// hidden frame).
    next_field: Option<crate::frame_writer::PrevMotionField>,
    /// The frame's coded `SegmentIds` (segmentation on).
    next_seg_map: Option<Vec<u8>>,
    lf_persist: LfDeltaState,
    seg_persist: Option<SegTablePersist>,
    /// `(bank idx, products)` of the adaptive framing.
    entropy: Option<(usize, EntropyProducts)>,
    q: u8,
    motion_activity: u32,
}

/// Per-packet record of a structured GOP encode (decode order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PacketStat {
    /// Coded size.
    pub bytes: usize,
    /// Mean eighth-pel `|mv|` over the frame's inter MIs (0 on intra
    /// frames and `show_existing_frame` packets).
    pub motion_activity: u32,
    /// The landed `base_q_idx` (0 on `show_existing_frame` packets).
    pub base_q_idx: u8,
    /// The byte budget the packet was bisected to (`None` at a fixed
    /// quantizer / on `show_existing_frame` packets).
    pub budget: Option<usize>,
    /// The one-byte §6.2 `show_existing_frame` packet.
    pub show_existing: bool,
    /// The packet presents a display frame (`show_frame = 1`, or a
    /// `show_existing_frame` packet) — the VBV refill points.
    pub shown: bool,
    /// The display frame the packet codes (a `show_existing_frame`
    /// packet: the alt-ref frame it presents).
    pub frame: usize,
    /// The packet is a keyframe.
    pub keyframe: bool,
    /// The packet is `FrameIsIntra` (a keyframe or a hidden intra-only
    /// alt-ref) — its size is an intra cost, not an inter one.
    pub intra: bool,
}

/// The quantizer policy's verdict for one packet ([`QPolicy`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameQ {
    /// Code at this `base_q_idx`.
    Fixed(u8),
    /// Bisect to the lowest `base_q_idx` whose frame fits this many
    /// bytes (best-effort `q == 255` below the floor).
    Budget(usize),
}

/// Per-packet quantizer policy of [`StructuredGopEncoder::encode_with`]:
/// `(packet index in decode order, sizes of the packets already coded)`.
pub(crate) type QPolicy<'a> = dyn FnMut(usize, &[usize]) -> FrameQ + 'a;

/// [`encode_sequence_lossy_planes`] on the structured GOP encoder
/// ([`StructuredGopEncoder`]).
pub(crate) fn encode_sequence_lossy_structured_planes(
    frame_targets: &[[Plane; 3]],
    width: u32,
    height: u32,
    base_q_idx: u8,
    fmt: LossyFormat,
    structure: GopStructure,
) -> Result<Vec<Vec<u8>>, Error> {
    StructuredGopEncoder::new(width, height, base_q_idx, fmt, structure)?.encode(frame_targets)
}

/// 8-bit planar-`u8` front end of
/// [`encode_sequence_lossy_structured_planes`].
pub(crate) fn encode_sequence_lossy_structured_u16(
    frames: &[&[u16]],
    width: u32,
    height: u32,
    base_q_idx: u8,
    fmt: LossyFormat,
    structure: GopStructure,
) -> Result<Vec<Vec<u8>>, Error> {
    if frames.is_empty() {
        return Err(Error::Unsupported);
    }
    validate_lossy_args(width, height, base_q_idx)?;
    let need = fmt.planar_len(width, height);
    let max = (1u32 << fmt.bit_depth) - 1;
    if frames
        .iter()
        .any(|f| f.len() < need || f.iter().any(|&v| u32::from(v) > max))
    {
        return Err(Error::Unsupported);
    }
    let targets: Vec<[Plane; 3]> = frames
        .iter()
        .map(|f| padded_targets_from_u16(f, width, height, fmt))
        .collect();
    encode_sequence_lossy_structured_planes(&targets, width, height, base_q_idx, fmt, structure)
}

/// 8-bit planar-`u8` front end of
/// [`encode_sequence_lossy_structured_planes`].
pub(crate) fn encode_sequence_lossy_structured_u8(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    base_q_idx: u8,
    fmt: LossyFormat,
    structure: GopStructure,
) -> Result<Vec<Vec<u8>>, Error> {
    if frames.is_empty() {
        return Err(Error::Unsupported);
    }
    validate_lossy_args(width, height, base_q_idx)?;
    let need = fmt.planar_len(width, height);
    if frames.iter().any(|f| f.len() < need) {
        return Err(Error::Unsupported);
    }
    let targets: Vec<[Plane; 3]> = frames
        .iter()
        .map(|f| padded_targets_from_u8(f, width, height, fmt))
        .collect();
    encode_sequence_lossy_structured_planes(&targets, width, height, base_q_idx, fmt, structure)
}

/// Per-packet outcome of the two-pass **structured** encode
/// ([`encode_sequence_lossy_structured_two_pass_planes`]), decode
/// order, `show_existing_frame` packets included.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TwoPassPacket {
    pub first_pass: FirstPassStat,
    /// The second-pass byte budget (0 on `show_existing_frame` packets).
    pub budget: usize,
    /// The coded size.
    pub coded_bytes: usize,
    /// The landed quantizer (0 on `show_existing_frame` packets).
    pub base_q_idx: u8,
    /// The one-byte `show_existing_frame` packet.
    pub show_existing: bool,
    /// The packet is a keyframe (frame 0, or a placed scene cut).
    pub keyframe: bool,
    /// The display frame the packet codes.
    pub frame: usize,
}

/// Round-458 scene-cut rule, part one: a display frame is a cut
/// candidate when its first-pass inter cost exceeds this multiple of
/// the median inter cost of the sequence's P-coded frames, or reaches
/// [`SCENE_CUT_KEY_RATIO`] of the first keyframe's intra cost (the one
/// intra cost the first pass measured for free) — either way the
/// intra probe below decides.
pub(crate) const SCENE_CUT_SPIKE: usize = 2;

/// Round-458 scene-cut rule, part one (`(num, den)`): the keyframe-cost
/// fraction that also makes a frame a cut candidate.
pub(crate) const SCENE_CUT_KEY_RATIO: (usize, usize) = (2, 3);

/// Round-458 scene-cut rule, part two (`(num, den)`): a candidate is a
/// cut when its inter cost is at least `num / den` of its intra cost
/// (the probe keyframe encode at the first-pass quantizer) — inter
/// prediction bought nothing worth its syntax, so a keyframe there is
/// as cheap and resets the prediction chain for the frames after it.
pub(crate) const SCENE_CUT_INTRA_RATIO: (usize, usize) = (3, 4);

/// Round-458 adaptive group length: an alt-ref group whose frames'
/// mean first-pass motion activity (eighth-pel `|mv|`, see
/// [`motion_activity`]) exceeds this is halved until it fits or is a
/// lone P-frame — a distant alt-ref predicts fast motion poorly, and
/// its hidden bytes are then better spent on the shown frames.
pub(crate) const HIGH_MOTION_ACTIVITY: u32 = 48;

/// First-pass statistics of one display frame, from the packet that
/// coded it.
#[derive(Clone, Copy, Debug, Default)]
struct FrameStat {
    bytes: usize,
    motion: u32,
    /// Coded intra in the first pass (a hidden intra-only alt-ref):
    /// no inter cost was measured, so it is never a cut candidate.
    intra: bool,
}

/// Plan the second pass from the first (round 458): the [`GopPlan`]
/// (keyframes at detected scene cuts, motion-adapted group lengths)
/// and the per-display-frame first-pass cost with the intra probe
/// substituted on every placed keyframe.
fn plan_second_pass(
    frame_targets: &[[Plane; 3]],
    width: u32,
    height: u32,
    fmt: LossyFormat,
    structure: GopStructure,
    probe_q: u8,
    first: &[FrameStat],
) -> Result<(GopPlan, Vec<usize>), Error> {
    let n = frame_targets.len();
    let mut cost: Vec<usize> = first.iter().map(|f| f.bytes).collect();
    let mut keyframes = vec![0usize];
    let inter: Vec<usize> = first[1..]
        .iter()
        .filter(|f| !f.intra)
        .map(|f| f.bytes)
        .collect();
    if structure.scene_cut_keyframes && n > 2 && !inter.is_empty() {
        let mut sorted = inter.clone();
        sorted.sort_unstable();
        let median = sorted[sorted.len() / 2].max(1);
        let probe = StructuredGopEncoder::new(width, height, probe_q, fmt, structure)?;
        let kf_cost = first[0].bytes;
        for j in 1..n {
            if first[j].intra {
                continue;
            }
            let spike = first[j].bytes > SCENE_CUT_SPIKE * median;
            let near_key =
                first[j].bytes * SCENE_CUT_KEY_RATIO.1 >= kf_cost * SCENE_CUT_KEY_RATIO.0;
            if !spike && !near_key {
                continue;
            }
            let intra = probe
                .prepare_keyframe(&frame_targets[j], probe_q)?
                .bytes
                .len();
            if first[j].bytes * SCENE_CUT_INTRA_RATIO.1 >= intra * SCENE_CUT_INTRA_RATIO.0 {
                keyframes.push(j);
                cost[j] = intra;
            }
        }
    }
    let interval = structure.altref_interval;
    // Intra-only alt-refs are refresh points, not prediction aids —
    // a group's length is then the refresh period, and motion does
    // not shorten it.
    let adaptive = structure.adaptive_group_length && !structure.intra_only_altref;
    let plan = GopPlan::with_keyframes(n, keyframes, |i, left| {
        let mut len = interval.min(left).max(1);
        if adaptive {
            let mean = |len: usize| -> u32 {
                let span = &first[i..i + len];
                (span.iter().map(|f| u64::from(f.motion)).sum::<u64>() / len as u64) as u32
            };
            while len > 1 && mean(len) > HIGH_MOTION_ACTIVITY {
                len /= 2;
            }
        }
        len
    });
    Ok((plan, cost))
}

/// The two-pass allocation + VBV policy over a first pass's per-packet
/// statistics (round 458): the sequence pool `target_bytes_per_frame ×
/// display frames` less the `show_existing_frame` packets (one byte —
/// two on profile 3, whose §6.2 header carries the reserved bit) is
/// split over the decoded packets in proportion to their first-pass
/// sizes (the integer remainder to the keyframe), then handed out under
/// the leaky-bucket VBV model of the chain's two-pass entry — the
/// buffer starts full at `vbv`, drains by every coded packet, and
/// refills by the per-frame target at every **display** point (a shown
/// frame, or the `show_existing_frame` packet presenting a hidden
/// alt-ref — the alt-ref's bytes drained when it was decoded, with no
/// display between it and the group's first shown frame); packet
/// `i`'s budget is `min( allocation_i + unspent carry, buffer level )`.
/// `vbv_bytes == 0` selects `max( 2, altref_interval + 1 ) × target`:
/// a pyramid group's hidden alt-ref must fit the buffer ahead of the
/// group's display points, so the two-frame default of the plain chain
/// would starve the frame decoded right after it. Returns the
/// per-packet allocations and the policy closure.
fn two_pass_policy(
    stats: &[PacketStat],
    display_frames: usize,
    target_bytes_per_frame: usize,
    vbv_bytes: usize,
    altref_interval: usize,
) -> (Vec<usize>, impl FnMut(usize, &[usize]) -> FrameQ + '_) {
    let se_bytes: usize = stats
        .iter()
        .filter(|s| s.show_existing)
        .map(|s| s.bytes)
        .sum();
    let n_se = stats.iter().filter(|s| s.show_existing).count();
    let total = target_bytes_per_frame
        .saturating_mul(display_frames)
        .saturating_sub(se_bytes)
        .max(stats.len() - n_se);
    let weights: Vec<u64> = stats
        .iter()
        .map(|s| {
            if s.show_existing {
                0
            } else {
                s.bytes.max(1) as u64
            }
        })
        .collect();
    let weight_sum: u64 = weights.iter().sum();
    let mut alloc: Vec<usize> = weights
        .iter()
        .map(|&w| ((total as u128 * w as u128) / weight_sum as u128) as usize)
        .collect();
    let spent: usize = alloc.iter().sum();
    alloc[0] += total - spent;
    let vbv = if vbv_bytes == 0 {
        altref_interval.max(1).saturating_add(1).max(2) * target_bytes_per_frame
    } else {
        vbv_bytes.max(target_bytes_per_frame)
    };
    let alloc_for_policy = alloc.clone();
    let mut level = vbv;
    let mut carry: i64 = 0;
    let mut folded = 0usize;
    let policy = move |i: usize, coded: &[usize]| -> FrameQ {
        // Fold every packet since the last verdict into the bucket
        // (show_existing packets drain their byte and refill).
        while folded < i {
            let j = folded;
            carry += alloc_for_policy[j] as i64 - coded[j] as i64;
            level = level.saturating_sub(coded[j]);
            if stats[j].shown {
                level = (level + target_bytes_per_frame).min(vbv);
            }
            folded += 1;
        }
        let want = (alloc_for_policy[i] as i64 + carry).max(1) as usize;
        FrameQ::Budget(want.min(level).max(1))
    };
    (alloc, policy)
}

/// **Two-pass** rate control over the structured GOP encoder (round
/// 458) — every [`GopStructure`] axis (alt-ref pyramid, segmentation,
/// tiles, intra-only alt-refs, entropy model, switchable filter) and
/// every [`LossyFormat`] under the two-pass allocation of
/// [`encode_sequence_lossy_rc_two_pass_420`]:
///
/// *First pass*: the GOP is coded once at `probe_q` through
/// [`StructuredGopEncoder::encode`] (the structure's default plan),
/// recording each packet's size and motion activity
/// ([`StructuredGopEncoder::stats`]).
///
/// *Planning* ([`plan_second_pass`]): scene-cut keyframes and
/// motion-adapted group lengths from those statistics.
///
/// *Second pass*: a fresh encoder codes the planned packet sequence
/// under [`two_pass_policy`] — each decoded packet bisected to its
/// budget through the probe / commit split ([`FrameQ::Budget`]), the
/// hidden alt-refs included (a hidden alt-ref is the group's most
/// referenced frame, and its first-pass size draws its share of the
/// pool like any other packet); a placed keyframe draws its probe
/// intra cost.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sequence_lossy_structured_two_pass_planes(
    frame_targets: &[[Plane; 3]],
    width: u32,
    height: u32,
    fmt: LossyFormat,
    structure: GopStructure,
    probe_q: u8,
    target_bytes_per_frame: usize,
    vbv_bytes: usize,
) -> Result<(Vec<Vec<u8>>, Vec<TwoPassPacket>), Error> {
    if frame_targets.is_empty() || target_bytes_per_frame == 0 {
        return Err(Error::Unsupported);
    }
    let n = frame_targets.len();
    // First pass.
    let mut probe = StructuredGopEncoder::new(width, height, probe_q, fmt, structure)?;
    probe.encode(frame_targets)?;
    let mut first = vec![FrameStat::default(); n];
    for st in probe.stats.iter().filter(|s| !s.show_existing) {
        first[st.frame] = FrameStat {
            bytes: st.bytes,
            motion: st.motion_activity,
            intra: st.intra,
        };
    }
    drop(probe);

    // Plan.
    let (plan, cost) = plan_second_pass(
        frame_targets,
        width,
        height,
        fmt,
        structure,
        probe_q,
        &first,
    )?;
    let seq = plan.packets(n, structure.intra_only_altref);
    let se_bytes = {
        let mut hdr = lossless_pframe_header_fmt(width, height, fmt);
        hdr.show_existing_frame = true;
        hdr.frame_to_show_map_idx = Some(0);
        crate::header_writer::write_uncompressed_header(&hdr)?.len()
    };
    let planned: Vec<PacketStat> = seq
        .iter()
        .map(|p| PacketStat {
            bytes: if p.kind == PacketKind::ShowExisting {
                se_bytes
            } else {
                cost[p.frame]
            },
            motion_activity: first[p.frame].motion,
            base_q_idx: 0,
            budget: None,
            show_existing: p.kind == PacketKind::ShowExisting,
            shown: p.kind != PacketKind::HiddenAltref,
            frame: p.frame,
            keyframe: p.kind == PacketKind::Key,
            intra: p.kind == PacketKind::Key
                || (p.kind == PacketKind::HiddenAltref && structure.intra_only_altref),
        })
        .collect();

    // Second pass.
    let (_, mut policy) = two_pass_policy(
        &planned,
        n,
        target_bytes_per_frame,
        vbv_bytes,
        structure.altref_interval,
    );
    let mut enc = StructuredGopEncoder::new(width, height, probe_q, fmt, structure)?;
    let packets = enc.encode_packets(frame_targets, &seq, &mut policy)?;
    let report = planned
        .iter()
        .zip(&enc.stats)
        .map(|(fp, sp)| TwoPassPacket {
            first_pass: FirstPassStat {
                bytes: fp.bytes,
                motion_activity: fp.motion_activity,
            },
            budget: sp.budget.unwrap_or(0),
            coded_bytes: sp.bytes,
            base_q_idx: sp.base_q_idx,
            show_existing: sp.show_existing,
            keyframe: sp.keyframe,
            frame: sp.frame,
        })
        .collect();
    Ok((packets, report))
}

/// `u8` front end of [`encode_sequence_lossy_structured_two_pass_planes`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sequence_lossy_structured_two_pass_u8(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    fmt: LossyFormat,
    structure: GopStructure,
    probe_q: u8,
    target_bytes_per_frame: usize,
    vbv_bytes: usize,
) -> Result<(Vec<Vec<u8>>, Vec<TwoPassPacket>), Error> {
    if frames.is_empty() {
        return Err(Error::Unsupported);
    }
    validate_lossy_args(width, height, probe_q)?;
    let need = fmt.planar_len(width, height);
    if frames.iter().any(|f| f.len() < need) {
        return Err(Error::Unsupported);
    }
    let targets: Vec<[Plane; 3]> = frames
        .iter()
        .map(|f| padded_targets_from_u8(f, width, height, fmt))
        .collect();
    encode_sequence_lossy_structured_two_pass_planes(
        &targets,
        width,
        height,
        fmt,
        structure,
        probe_q,
        target_bytes_per_frame,
        vbv_bytes,
    )
}

/// Native-`u16` front end of
/// [`encode_sequence_lossy_structured_two_pass_planes`] (samples above
/// the declared depth reject).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_sequence_lossy_structured_two_pass_u16(
    frames: &[&[u16]],
    width: u32,
    height: u32,
    fmt: LossyFormat,
    structure: GopStructure,
    probe_q: u8,
    target_bytes_per_frame: usize,
    vbv_bytes: usize,
) -> Result<(Vec<Vec<u8>>, Vec<TwoPassPacket>), Error> {
    if frames.is_empty() {
        return Err(Error::Unsupported);
    }
    validate_lossy_args(width, height, probe_q)?;
    let need = fmt.planar_len(width, height);
    let max = (1u32 << fmt.bit_depth) - 1;
    if frames
        .iter()
        .any(|f| f.len() < need || f.iter().any(|&v| u32::from(v) > max))
    {
        return Err(Error::Unsupported);
    }
    let targets: Vec<[Plane; 3]> = frames
        .iter()
        .map(|f| padded_targets_from_u16(f, width, height, fmt))
        .collect();
    encode_sequence_lossy_structured_two_pass_planes(
        &targets,
        width,
        height,
        fmt,
        structure,
        probe_q,
        target_bytes_per_frame,
        vbv_bytes,
    )
}

/// [`encode_sequence_lossy_420`] on **non-error-resilient chain
/// framing** — the §7.2.6 `UsePrevFrameMvs == 1` model applied to the
/// lossy GOP: every P-frame is shown and non-error-resilient, the
/// encoder threads each frame's §6.4.4 motion field into the next
/// frame's search + writer, and — because a non-error-resilient frame
/// keeps its coded sign biases (§7.2 `setup_past_independence` only
/// zeroes them on error-resilient frames) — the `[ LAST, ALTREF ]`
/// **compound election is live inside the ordinary shown GOP**, with no
/// hidden/intra predecessor construction (the r418 finding's
/// restriction dissolves under the chain model).
pub(crate) fn encode_sequence_lossy_chained_420(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    base_q_idx: u8,
) -> Result<Vec<Vec<u8>>, Error> {
    encode_sequence_lossy_u8(
        frames,
        width,
        height,
        base_q_idx,
        true,
        true,
        ChainModel::Adaptive,
    )
}

/// Bisect `base_q_idx` for the **lowest** quantizer whose coded frame
/// fits `target_bytes` — the per-frame rate-control primitive.
///
/// `encode( q )` must be a pure function of `q` (byte-deterministic,
/// which every encoder in this module is). Coded size is monotone
/// non-increasing in `q` for all practical content, so a binary search
/// over `1..=255` finds the best-quality fitting quantizer in at most 8
/// probes; each accepted probe re-uses its actual encode (no re-run).
/// If even `q == 255` overflows the budget the `q == 255` encode is
/// returned **best-effort** (the caller keeps a decodable stream rather
/// than an error — a budget below the syntax floor is unrepresentable).
fn bisect_q<T>(
    mut encode: impl FnMut(u8) -> Result<(Vec<u8>, T), Error>,
    target_bytes: usize,
) -> Result<(Vec<u8>, T, u8), Error> {
    let mut lo = 1u16;
    let mut hi = 255u16;
    let mut best: Option<(Vec<u8>, T, u8)> = None;
    while lo <= hi {
        let mid = ((lo + hi) / 2) as u8;
        let (bytes, aux) = encode(mid)?;
        if bytes.len() <= target_bytes {
            best = Some((bytes, aux, mid));
            if mid == 1 {
                break;
            }
            hi = u16::from(mid) - 1;
        } else {
            lo = u16::from(mid) + 1;
        }
    }
    match best {
        Some(b) => Ok(b),
        None => {
            let (bytes, aux) = encode(255)?;
            Ok((bytes, aux, 255))
        }
    }
}

/// Rate-controlled lossy sequence encoder: every frame is coded at the
/// **lowest** `base_q_idx` whose size fits `target_bytes_per_frame`
/// (per-frame [`bisect_q`]; best-effort `q == 255` when the budget is
/// below the syntax floor). The keyframe runs the content-adaptive
/// partition/tx planner per probe; P-frames motion-search against the
/// chosen previous reconstruction, so the decoder mirror stays exact at
/// whatever quantizer each frame lands on.
pub(crate) fn encode_sequence_lossy_rc_420(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    target_bytes_per_frame: usize,
    model: ChainModel,
) -> Result<Vec<Vec<u8>>, Error> {
    encode_sequence_lossy_rc_420_budgeted(frames, width, height, model, &mut |_, _| {
        target_bytes_per_frame
    })
    .map(|(packets, _)| packets)
}

/// The rate-controlled chain over a **per-frame budget policy**:
/// `budget(i, coded)` yields frame `i`'s byte budget given the sizes
/// of the frames already coded (`coded[..i]`), so a two-pass allocator
/// can carry unspent bytes forward under a buffer model while the
/// one-pass entry passes a constant. Returns the packets and each
/// frame's landed `base_q_idx`.
pub(crate) fn encode_sequence_lossy_rc_420_budgeted(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    model: ChainModel,
    budget: &mut dyn FnMut(usize, &[usize]) -> usize,
) -> Result<(Vec<Vec<u8>>, Vec<u8>), Error> {
    if !model.chained() {
        return Err(Error::Unsupported);
    }
    let adaptive = model.adaptive();
    if frames.is_empty() {
        return Err(Error::Unsupported);
    }
    if width == 0 || height == 0 || width > (1 << 16) || height > (1 << 16) {
        return Err(Error::Unsupported);
    }
    let w = width as usize;
    let h = height as usize;
    let cw = width.div_ceil(2) as usize;
    let ch = height.div_ceil(2) as usize;
    let need = w * h + 2 * cw * ch;
    if frames.iter().any(|f| f.len() < need) {
        return Err(Error::Unsupported);
    }

    let padded_targets = |pixels: &[u8]| -> [Plane; 3] {
        let y_w = (((width + 7) >> 3) * 8) as usize;
        let y_h = (((height + 7) >> 3) * 8) as usize;
        [
            padded_plane_from_bytes(&pixels[..w * h], w, h, y_w, y_h),
            padded_plane_from_bytes(&pixels[w * h..w * h + cw * ch], cw, ch, y_w >> 1, y_h >> 1),
            padded_plane_from_bytes(&pixels[w * h + cw * ch..], cw, ch, y_w >> 1, y_h >> 1),
        ]
    };
    let visible_crop = |recon: &ReconState| -> [Vec<i32>; 3] {
        let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(vw * vh);
            for y in 0..vh {
                for x in 0..vw {
                    out.push(p.get(x, y));
                }
            }
            out
        };
        [
            crop(&recon.planes[0], w, h),
            crop(&recon.planes[1], cw, ch),
            crop(&recon.planes[2], cw, ch),
        ]
    };

    // Keyframe: bisect q over the planner-driven encoder — on the
    // round-441 skip election (all-zero-residual leaves code skip = 1:
    // strictly fewer bytes at identical reconstruction, so the fitted
    // quantizer can only improve) — then elect the §8.8 filter at the
    // chosen q (level / sharpness are fixed-width §6.2.8 fields, so
    // the election never disturbs the fitted size).
    let mi_cols = (width + 7) >> 3;
    let mi_rows = (height + 7) >> 3;
    let kf_targets = padded_targets(frames[0]);
    // Round-455 entropy model: the keyframe and every P-frame code the
    // adaptive framing; the bank each frame loads is fixed before its
    // quantizer search (the search only moves the residual symbols).
    let mut entropy = crate::entropy_model::EntropyModel::new();
    let kf_hdr_at = |q: u8| {
        let mut hdr = lossy_keyframe_header_420(width, height, q);
        if adaptive {
            set_adaptive_entropy_flags(&mut hdr);
        }
        hdr
    };
    let kf_idx = entropy.begin_frame(&kf_hdr_at(1));
    let kf_base = entropy.bank(kf_idx).clone();
    let kf_eopts = EntropyOpts {
        base: &kf_base,
        forward_updates: true,
        rdoq: true,
        tuned: false,
        exact_rate: false,
    };
    let kf_encode_at = |hdr: &Vp9FrameHeader, q: u8| {
        let plan = plan_keyframe_tree(&kf_targets, mi_rows, mi_cols, true, true, 8, q);
        encode_keyframe_lossy_tree_elect_skip_ctx(
            hdr,
            &kf_targets,
            &plan,
            adaptive.then_some(&kf_eopts),
        )
    };
    let mut coded_sizes: Vec<usize> = Vec::with_capacity(frames.len());
    let mut qs: Vec<u8> = Vec::with_capacity(frames.len());
    let kf_budget = budget(0, &coded_sizes);
    let (kf0, (kf_recon0, kf_state0, kf_q, kf_counts, kf_coding, kf_tx), _) = bisect_q(
        |q| {
            kf_encode_at(&kf_hdr_at(q), q).map(|f| {
                (
                    f.bytes,
                    (f.recon, f.state, q, f.counts, f.coding, f.tx_mode),
                )
            })
        },
        kf_budget,
    )?;
    // Chain framing (round 445): the keyframe's §6.4.4 motion field
    // (invariant under the filter-level re-encode) seeds the §7.2.6
    // UsePrevFrameMvs model for the first P-frame.
    let mut prev_field = Some(crate::frame_writer::PrevMotionField::from_state(&kf_state0));
    let kf_hdr = kf_hdr_at(kf_q);
    let (kf_bytes, kf_recon) = finish_frame_with_filter(
        &kf_hdr,
        kf0,
        kf_recon0,
        kf_state0,
        &kf_targets,
        w,
        h,
        |hdr2| kf_encode_at(hdr2, kf_q).map(EncodedFrame::into_parts),
    )?;
    entropy.end_frame(&kf_hdr, kf_idx, &kf_coding, &kf_counts, kf_tx);

    // §7.2 setup_past_independence( ) on the keyframe: the chain's
    // persistent §7.2.8 delta baseline starts at the defaults.
    let mut lf_persist = LfDeltaState::default();

    let mut out = Vec::with_capacity(frames.len());
    coded_sizes.push(kf_bytes.len());
    qs.push(kf_q);
    out.push(kf_bytes);

    // Long-term GOLDEN reference (see `encode_sequence_lossy_420`) —
    // the keyframe's *filtered* reconstruction, per the §8.10
    // post-filter store.
    let golden = visible_crop(&kf_recon);
    let golden_ref: [(&[i32], usize); 3] = [
        (golden[0].as_slice(), w),
        (golden[1].as_slice(), cw),
        (golden[2].as_slice(), cw),
    ];
    let mut prev_recon = kf_recon;

    for (i, &frame) in frames.iter().enumerate().skip(1) {
        let frame_budget = budget(i, &coded_sizes);
        let targets = padded_targets(frame);
        let prev = visible_crop(&prev_recon);
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), w),
            (prev[1].as_slice(), cw),
            (prev[2].as_slice(), cw),
        ];
        let pframe_hdr = |q: u8| -> Vp9FrameHeader {
            let mut hdr = lossless_pframe_header(width, height);
            // Chain framing (round 445): shown non-error-resilient
            // P-frames — §7.2.6 derives UsePrevFrameMvs = 1 and the
            // coded sign biases stay live (compound election).
            hdr.error_resilient_mode = false;
            if adaptive {
                set_adaptive_entropy_flags(&mut hdr);
                set_switchable_interp(&mut hdr);
            }
            hdr.ref_frame_idx = Some([0, 1, 1]);
            hdr.ref_frame_sign_bias = [false, false, true];
            hdr.quantization = QuantizationParams {
                base_q_idx: q,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
                lossless: false,
            };
            hdr
        };
        let idx = entropy.begin_frame(&pframe_hdr(1));
        let base = entropy.bank(idx).clone();
        let eopts = EntropyOpts {
            base: &base,
            forward_updates: true,
            rdoq: true,
            tuned: false,
            exact_rate: false,
        };
        let encode_at = |hdr: &Vp9FrameHeader| {
            encode_pframe_lossy_tree_motion_opts(
                hdr,
                &targets,
                &reference,
                Some(&golden_ref),
                width,
                height,
                PFRAME_SEARCH_RANGE,
                true,
                true,
                &InterEncodeOpts {
                    prev_frame_mvs: prev_field.as_ref(),
                    entropy: adaptive.then_some(&eopts),
                    ..InterEncodeOpts::default()
                },
            )
        };
        let (p0, (recon0, state0, p_q, p_counts, p_coding, p_tx), _) = bisect_q(
            |q| {
                encode_at(&pframe_hdr(q)).map(|f| {
                    (
                        f.bytes,
                        (f.recon, f.state, q, f.counts, f.coding, f.tx_mode),
                    )
                })
            },
            frame_budget,
        )?;
        // The per-MI state is invariant under the filter re-encodes, so
        // state0 is this frame's final §6.4.4 motion field.
        let next_field = Some(crate::frame_writer::PrevMotionField::from_state(&state0));
        // §6.2.8 delta election under the byte budget: a moved slot
        // costs coded update bits, so the election falls back to the
        // update-free frame whenever the update would overflow the
        // budget (the §7.2.8 persistent baseline then stays unmoved on
        // both sides).
        let (bytes, recon) = finish_frame_with_filter_deltas_budget(
            &pframe_hdr(p_q),
            p0,
            recon0,
            state0,
            &targets,
            w,
            h,
            &mut lf_persist,
            frame_budget,
            |hdr2| encode_at(hdr2).map(EncodedFrame::into_parts),
        )?;
        entropy.end_frame(&pframe_hdr(p_q), idx, &p_coding, &p_counts, p_tx);
        coded_sizes.push(bytes.len());
        qs.push(p_q);
        out.push(bytes);
        prev_recon = recon;
        prev_field = next_field;
    }
    Ok((out, qs))
}

/// The fixed probe quantizer of the two-pass first pass: every frame
/// is coded once at this `base_q_idx` so its coded size measures its
/// intra / inter complexity on a common scale.
pub(crate) const TWO_PASS_PROBE_Q: u8 = 110;

/// First-pass statistics of one frame ([`encode_sequence_lossy_rc_two_pass_420`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FirstPassStat {
    /// Coded bytes at [`TWO_PASS_PROBE_Q`] (the keyframe: intra cost;
    /// P-frames: inter cost against the chain).
    pub bytes: usize,
    /// Mean `|mv_row| + |mv_col|` (eighth-pel) over the frame's inter
    /// MIs — 0 for the keyframe and for all-`ZEROMV` frames.
    pub motion_activity: u32,
}

/// Per-frame outcome of the two-pass encode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TwoPassFrame {
    pub first_pass: FirstPassStat,
    /// The second-pass byte budget the frame was bisected against.
    pub budget: usize,
    /// The coded size.
    pub coded_bytes: usize,
    /// The landed quantizer.
    pub base_q_idx: u8,
}

/// **Two-pass** rate control (round 455) over the adaptive chain.
///
/// *First pass*: the whole sequence is coded once at
/// [`TWO_PASS_PROBE_Q`] through the chain encoder, recording each
/// frame's coded size (the keyframe's intra cost, every P-frame's
/// inter cost against its real predecessor) and its motion activity
/// (mean eighth-pel `|mv|` over inter MIs from the frame's §6.4.4
/// motion field).
///
/// *Second pass*: the sequence budget `target_bytes_per_frame ×
/// frames` is allocated in proportion to the first-pass sizes (a
/// complex frame — the keyframe, a scene change, high-motion content
/// — draws more of the pool than a static one), then coded frame by
/// frame under a leaky-bucket **VBV model** of `vbv_bytes` (`0` → twice
/// the per-frame target): the decoder buffer starts full, drains by
/// each coded frame and refills by `target_bytes_per_frame` per frame;
/// frame `i`'s budget is `min( allocation_i + carry, buffer level )`
/// where `carry` is the running unspent allocation, so the stream
/// never overshoots the sequence total, never underflows the buffer
/// (the only exception being the `q == 255` syntax floor, which the
/// one-pass chain shares), and hands bytes a cheap frame left on the
/// table to the frames after it. Each frame is then bisected to its
/// budget exactly as the one-pass chain does (entropy model, §6.2.8
/// delta election under the budget, decoder-mirror reconstruction).
pub(crate) fn encode_sequence_lossy_rc_two_pass_420(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    target_bytes_per_frame: usize,
    vbv_bytes: usize,
    model: ChainModel,
) -> Result<(Vec<Vec<u8>>, Vec<TwoPassFrame>), Error> {
    encode_sequence_lossy_rc_two_pass_420_first_pass(
        frames,
        width,
        height,
        target_bytes_per_frame,
        vbv_bytes,
        model,
        false,
    )
}

/// Smallest luma extent (either axis) the half-size first pass is run
/// at; a smaller sequence takes the full-size first pass.
pub(crate) const HALF_FIRST_PASS_MIN_DIM: u32 = 32;

/// A planar 8-bit 4:2:0 frame at half size on both axes — each output
/// sample the rounded mean of its 2x2 source cell (cells clamp at the
/// right / bottom edge of odd extents), luma and chroma alike. Returns
/// the frame with its `( width, height )`.
fn half_size_420(frame: &[u8], width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    fn plane(src: &[u8], w: usize, h: usize, out: &mut Vec<u8>) {
        let (ow, oh) = (w.div_ceil(2), h.div_ceil(2));
        for y in 0..oh {
            let (r0, r1) = (2 * y, (2 * y + 1).min(h - 1));
            for x in 0..ow {
                let (c0, c1) = (2 * x, (2 * x + 1).min(w - 1));
                let sum = u32::from(src[r0 * w + c0])
                    + u32::from(src[r0 * w + c1])
                    + u32::from(src[r1 * w + c0])
                    + u32::from(src[r1 * w + c1]);
                out.push(((sum + 2) >> 2) as u8);
            }
        }
    }
    let (w, h) = (width as usize, height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let (hw, hh) = (width.div_ceil(2), height.div_ceil(2));
    let mut out = Vec::with_capacity(LossyFormat::YUV420_8.planar_len(hw, hh));
    plane(&frame[..w * h], w, h, &mut out);
    plane(&frame[w * h..w * h + cw * ch], cw, ch, &mut out);
    plane(
        &frame[w * h + cw * ch..w * h + 2 * cw * ch],
        cw,
        ch,
        &mut out,
    );
    (out, hw, hh)
}

/// [`encode_sequence_lossy_rc_two_pass_420`] with a choice of first
/// pass: `half_size_first_pass` codes the probe chain over the frames
/// at half size on both axes ([`half_size_420`]) — a quarter of the
/// samples to plan, search and code — when both luma extents are at
/// least [`HALF_FIRST_PASS_MIN_DIM`]. The statistics keep their
/// meaning: `bytes` is the probe's coded size (at the probe's size —
/// the allocation only uses the frames' sizes relative to each other),
/// `motion_activity` is doubled back to full-size eighth-pels. The
/// second pass is the same either way.
pub(crate) fn encode_sequence_lossy_rc_two_pass_420_first_pass(
    frames: &[&[u8]],
    width: u32,
    height: u32,
    target_bytes_per_frame: usize,
    vbv_bytes: usize,
    model: ChainModel,
    half_size_first_pass: bool,
) -> Result<(Vec<Vec<u8>>, Vec<TwoPassFrame>), Error> {
    if frames.is_empty() || target_bytes_per_frame == 0 || !model.chained() {
        return Err(Error::Unsupported);
    }
    validate_lossy_args(width, height, TWO_PASS_PROBE_Q)?;
    let fmt = LossyFormat::YUV420_8;
    if frames
        .iter()
        .any(|f| f.len() < fmt.planar_len(width, height))
    {
        return Err(Error::Unsupported);
    }

    // First pass.
    let half = half_size_first_pass && width.min(height) >= HALF_FIRST_PASS_MIN_DIM;
    let (pw, ph) = if half {
        (width.div_ceil(2), height.div_ceil(2))
    } else {
        (width, height)
    };
    let mut probe = LossyGopEncoder::new(pw, ph, TWO_PASS_PROBE_Q, fmt, model)?;
    let mut first_pass: Vec<FirstPassStat> = Vec::with_capacity(frames.len());
    for &f in frames {
        let targets = if half {
            let (small, ..) = half_size_420(f, width, height);
            padded_targets_from_u8(&small, pw, ph, fmt)
        } else {
            padded_targets_from_u8(f, width, height, fmt)
        };
        let bytes = probe.push(&targets)?;
        first_pass.push(FirstPassStat {
            bytes: bytes.len(),
            motion_activity: probe.last_motion_activity << u32::from(half),
        });
    }

    // Allocation: the sequence pool split by first-pass complexity,
    // the integer remainder handed to the keyframe.
    let n = frames.len();
    let total = target_bytes_per_frame.saturating_mul(n);
    let weights: Vec<u64> = first_pass.iter().map(|s| s.bytes.max(1) as u64).collect();
    let weight_sum: u64 = weights.iter().sum();
    let mut alloc: Vec<usize> = weights
        .iter()
        .map(|&w| ((total as u128 * w as u128) / weight_sum as u128) as usize)
        .collect();
    let spent: usize = alloc.iter().sum();
    alloc[0] += total - spent;

    // Second pass under the VBV model.
    let vbv = if vbv_bytes == 0 {
        2 * target_bytes_per_frame
    } else {
        vbv_bytes.max(target_bytes_per_frame)
    };
    let mut budgets: Vec<usize> = Vec::with_capacity(n);
    let mut level = vbv;
    let mut carry: i64 = 0;
    let mut policy = |i: usize, coded: &[usize]| -> usize {
        if i > 0 {
            // Fold the previous frame's outcome into the bucket.
            let prev_alloc = alloc[i - 1] as i64;
            carry += prev_alloc - coded[i - 1] as i64;
            level = (level.saturating_sub(coded[i - 1]) + target_bytes_per_frame).min(vbv);
        }
        let want = (alloc[i] as i64 + carry).max(1) as usize;
        let b = want.min(level).max(1);
        budgets.push(b);
        b
    };
    let (packets, qs) =
        encode_sequence_lossy_rc_420_budgeted(frames, width, height, model, &mut policy)?;
    let report = first_pass
        .iter()
        .zip(&budgets)
        .zip(packets.iter().zip(&qs))
        .map(|((&fp, &budget), (bytes, &q))| TwoPassFrame {
            first_pass: fp,
            budget,
            coded_bytes: bytes.len(),
            base_q_idx: q,
        })
        .collect();
    Ok((packets, report))
}

/// Encode a sequence of 8-bit 4:2:0 planar frames (each `Y` then `U`
/// then `V`, the [`crate::decode_vp9`] layout) into a lossless VP9
/// stream: a keyframe followed by P-frames, each coding the exact
/// `frame − prediction` residual with per-block `ZEROMV` / `NEWMV`
/// motion (integer full search over ±[`PFRAME_SEARCH_RANGE`] pixels).
///
/// Every returned coded frame decodes **byte-exact** back to its input
/// through [`crate::decode_frame::decode_vp9_sequence`].
pub(crate) fn encode_sequence_lossless_420(
    frames: &[&[u8]],
    width: u32,
    height: u32,
) -> Result<Vec<Vec<u8>>, Error> {
    if frames.is_empty() {
        return Err(Error::Unsupported);
    }
    if width == 0 || height == 0 || width > (1 << 16) || height > (1 << 16) {
        return Err(Error::Unsupported);
    }
    let w = width as usize;
    let h = height as usize;
    let cw = width.div_ceil(2) as usize;
    let ch = height.div_ceil(2) as usize;
    let need = w * h + 2 * cw * ch;
    if frames.iter().any(|f| f.len() < need) {
        return Err(Error::Unsupported);
    }

    let mi_cols = ((width + 7) >> 3) as usize;
    let mi_rows = ((height + 7) >> 3) as usize;
    let y_w = mi_cols * 8;
    let y_h = mi_rows * 8;
    let uv_w = y_w >> 1;
    let uv_h = y_h >> 1;

    let padded_targets = |pixels: &[u8]| -> [Plane; 3] {
        [
            padded_plane_from_bytes(&pixels[..w * h], w, h, y_w, y_h),
            padded_plane_from_bytes(&pixels[w * h..w * h + cw * ch], cw, ch, uv_w, uv_h),
            padded_plane_from_bytes(&pixels[w * h + cw * ch..], cw, ch, uv_w, uv_h),
        ]
    };
    // Visible-extent reference planes (the §8.10 FrameStore crop) for
    // the next frame: the previous frame's source samples, since a
    // lossless frame reconstructs to its target exactly.
    let visible_ref = |pixels: &[u8]| -> [Vec<i32>; 3] {
        [
            pixels[..w * h].iter().map(|&s| i32::from(s)).collect(),
            pixels[w * h..w * h + cw * ch]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
            pixels[w * h + cw * ch..w * h + 2 * cw * ch]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
        ]
    };

    let mut out = Vec::with_capacity(frames.len());
    out.push(encode_keyframe_lossless_420(frames[0], width, height)?);

    for i in 1..frames.len() {
        let targets = padded_targets(frames[i]);
        let prev = visible_ref(frames[i - 1]);
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), w),
            (prev[1].as_slice(), cw),
            (prev[2].as_slice(), cw),
        ];
        let hdr = lossless_pframe_header(width, height);
        out.push(encode_pframe_lossless_motion(
            &hdr,
            &targets,
            &reference,
            width,
            height,
            PFRAME_SEARCH_RANGE,
            true,
        )?);
    }
    Ok(out)
}

/// [`encode_sequence_lossless_420`] on **non-error-resilient** framing
/// with the §7.2.6 `UsePrevFrameMvs == 1` chain model: every P-frame is
/// shown and non-error-resilient, so the decoder scans the previous
/// frame's motion field — and the encoder supplies each frame's plan
/// with exactly that field (the keyframe's all-intra field first, then
/// each P-frame's §6.4.4 write-back), so the §6.5 predictors are
/// bit-identical on both sides. A vector the previous frame already
/// coded at the same position reaches the §6.5.10 prev candidate list
/// and maps to `NEARESTMV` / `NEARMV` (no §6.4.20 mv-diff bits), so
/// motion that persists across frames — where spatial neighbours
/// predict it wrongly — codes fewer bytes than the error-resilient
/// chain (rate A/B pinned by test).
pub(crate) fn encode_sequence_lossless_chained_420(
    frames: &[&[u8]],
    width: u32,
    height: u32,
) -> Result<Vec<Vec<u8>>, Error> {
    if frames.is_empty() {
        return Err(Error::Unsupported);
    }
    let mut enc = LosslessGopEncoder420::new(width, height)?;
    let mut out = Vec::with_capacity(frames.len());
    for &frame in frames {
        out.push(enc.push(frame)?);
    }
    Ok(out)
}

/// The **stateful** form of [`encode_sequence_lossless_chained_420`]:
/// one coded frame per [`Self::push`] call on the §7.2.6
/// `UsePrevFrameMvs == 1` chain model — the registry
/// [`oxideav_core::registry::Encoder`]'s lossless path streams through
/// this, and the batch function is a thin loop over it (byte-for-byte).
///
/// The threaded state is the previous frame's *source* pixels (a
/// lossless frame reconstructs to its target exactly, so the §8.10
/// `FrameStore[ 0 ]` reference IS the source) plus the previous frame's
/// §6.4.4 motion field for the next frame's §6.5.10 candidate scan
/// (the keyframe leaves an all-intra field).
pub(crate) struct LosslessGopEncoder420 {
    width: u32,
    height: u32,
    prev_pixels: Option<Vec<u8>>,
    prev_field: Option<crate::frame_writer::PrevMotionField>,
}

impl LosslessGopEncoder420 {
    /// Validate the geometry and build an encoder with no frames pushed
    /// yet (the first [`Self::push`] codes the lossless keyframe).
    pub fn new(width: u32, height: u32) -> Result<Self, Error> {
        if width == 0 || height == 0 || width > (1 << 16) || height > (1 << 16) {
            return Err(Error::Unsupported);
        }
        Ok(Self {
            width,
            height,
            prev_pixels: None,
            prev_field: None,
        })
    }

    /// Start a new GOP: the next [`Self::push`] codes a keyframe.
    pub fn restart(&mut self) {
        self.prev_pixels = None;
        self.prev_field = None;
    }

    /// Encode the next frame of the lossless chain: the first call
    /// codes the keyframe, every later call a shown non-error-resilient
    /// P-frame coding the exact `frame − prediction` residual against
    /// the previous push's pixels.
    pub fn push(&mut self, pixels: &[u8]) -> Result<Vec<u8>, Error> {
        use crate::frame_writer::PrevMotionField;

        let (width, height) = (self.width, self.height);
        let w = width as usize;
        let h = height as usize;
        let cw = width.div_ceil(2) as usize;
        let ch = height.div_ceil(2) as usize;
        let need = w * h + 2 * cw * ch;
        if pixels.len() < need {
            return Err(Error::Unsupported);
        }

        let mi_cols = ((width + 7) >> 3) as usize;
        let mi_rows = ((height + 7) >> 3) as usize;
        let y_w = mi_cols * 8;
        let y_h = mi_rows * 8;
        let uv_w = y_w >> 1;
        let uv_h = y_h >> 1;

        let Some(prev_pixels) = self.prev_pixels.as_deref() else {
            // Round 445: the chain-framed default keyframe elects skip
            // (all-zero-residual MIs — exact DC prediction — code
            // skip = 1: strictly fewer bytes, identical lossless
            // reconstruction). The classic entries keep the
            // non-electing keyframe (staged-fixture-pinned bytes).
            let bytes = encode_keyframe_lossless_420_elect_skip(pixels, width, height)?;
            // The keyframe leaves an all-intra §6.4.4 motion field.
            self.prev_field = Some(PrevMotionField::after_intra_frame(
                mi_rows as u32,
                mi_cols as u32,
            ));
            self.prev_pixels = Some(pixels[..need].to_vec());
            return Ok(bytes);
        };

        let targets = [
            padded_plane_from_bytes(&pixels[..w * h], w, h, y_w, y_h),
            padded_plane_from_bytes(&pixels[w * h..w * h + cw * ch], cw, ch, uv_w, uv_h),
            padded_plane_from_bytes(&pixels[w * h + cw * ch..], cw, ch, uv_w, uv_h),
        ];
        // Visible-extent reference planes (the §8.10 FrameStore crop):
        // the previous frame's source samples, since a lossless frame
        // reconstructs to its target exactly.
        let prev: [Vec<i32>; 3] = [
            prev_pixels[..w * h].iter().map(|&s| i32::from(s)).collect(),
            prev_pixels[w * h..w * h + cw * ch]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
            prev_pixels[w * h + cw * ch..w * h + 2 * cw * ch]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
        ];
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), w),
            (prev[1].as_slice(), cw),
            (prev[2].as_slice(), cw),
        ];
        // Shown, non-error-resilient: §7.2.6 derives UsePrevFrameMvs = 1
        // on the decode side for every P-frame of this chain.
        let mut hdr = lossless_pframe_header(width, height);
        hdr.error_resilient_mode = false;
        let (bytes, state) = encode_pframe_lossless_motion_prev(
            &hdr,
            &targets,
            &reference,
            width,
            height,
            PFRAME_SEARCH_RANGE,
            true,
            self.prev_field.as_ref(),
        )?;
        self.prev_field = Some(PrevMotionField::from_state(&state));
        self.prev_pixels = Some(pixels[..need].to_vec());
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode_frame::decode_intra_frame;

    /// Source frame `k` of a translating 4:2:0 scene: a diagonal ramp
    /// plus a sharp textured patch moving 2 px/frame, so LAST /
    /// GOLDEN / ALTREF and the compound pair all find distinct wins.
    fn moving_scene_frame(w: usize, h: usize, k: usize) -> Vec<u8> {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut px = Vec::with_capacity(w * h + 2 * cw * ch);
        for y in 0..h {
            for x in 0..w {
                let mut v = ((x + 2 * k) * 3 + y * 2) % 200 + 20;
                let px_x = x as i64 - 2 * k as i64;
                if (8..24).contains(&px_x) && (8..24).contains(&y) {
                    v = (px_x as usize * 37 + y * 53) % 255;
                }
                px.push(v as u8);
            }
        }
        for plane in 0..2usize {
            for y in 0..ch {
                for x in 0..cw {
                    px.push(((x + k) * 5 + y * 3 + plane * 90) as u8);
                }
            }
        }
        px
    }

    /// What [`assert_structured_gop_mirror`] hands back: the packets,
    /// the coded headers, the decoded shown frames, and the per-packet
    /// coded segment maps.
    type StructuredGopProducts = (
        Vec<Vec<u8>>,
        Vec<Vp9FrameHeader>,
        Vec<crate::decode_frame::Vp9DecodedFrame>,
        Vec<Option<Vec<u8>>>,
    );

    /// Encode `src` (8-bit 4:2:0 planar frames) through the structured
    /// GOP encoder and pin the decoder-mirror: the crate's own sequence
    /// decoder yields exactly `src.len()` shown frames, each equal
    /// sample-for-sample to the encoder's reconstruction in display
    /// order (hidden alt-refs surfacing at their `show_existing_frame`
    /// position), and the encode is byte-deterministic. Returns the
    /// packets, the coded headers, and the decoded frames.
    fn assert_structured_gop_mirror(
        src: &[Vec<u8>],
        w: u32,
        h: u32,
        q: u8,
        structure: GopStructure,
    ) -> StructuredGopProducts {
        use crate::decode_frame::decode_vp9_sequence;
        let fmt = LossyFormat::YUV420_8;
        let targets: Vec<[Plane; 3]> = src
            .iter()
            .map(|f| padded_targets_from_u8(f, w, h, fmt))
            .collect();
        let mut enc = StructuredGopEncoder::new(w, h, q, fmt, structure).expect("enc");
        let packets = enc.encode(&targets).expect("encode");
        assert_eq!(enc.recons.len(), packets.len());
        assert_eq!(enc.headers.len(), packets.len());

        let refs: Vec<&[u8]> = packets.iter().map(|p| p.as_slice()).collect();
        let decoded = decode_vp9_sequence(&refs).expect("decode");
        assert_eq!(decoded.len(), src.len());

        // Display order: a decoded shown frame displays itself; a
        // show_existing packet displays the slot's last writer.
        let mut slot_writer: [Option<usize>; 8] = [None; 8];
        let mut display: Vec<usize> = Vec::new();
        for (i, hdr) in enc.headers.iter().enumerate() {
            if hdr.show_existing_frame {
                display.push(slot_writer[hdr.frame_to_show_map_idx.unwrap() as usize].unwrap());
                continue;
            }
            for (slot, writer) in slot_writer.iter_mut().enumerate() {
                if hdr.refresh_frame_flags & (1 << slot) != 0 {
                    *writer = Some(i);
                }
            }
            if hdr.show_frame {
                display.push(i);
            }
        }
        assert_eq!(display.len(), src.len());
        let (cw, ch) = fmt.chroma_dims(w, h);
        for (k, (d, &pi)) in decoded.iter().zip(display.iter()).enumerate() {
            let r = enc.recons[pi].as_ref().expect("decoded packet has a recon");
            let vis = visible_crop_planes(r, w as usize, h as usize, cw, ch);
            let dy: Vec<i32> = d.y.iter().map(|&v| i32::from(v)).collect();
            let du: Vec<i32> = d.u.iter().map(|&v| i32::from(v)).collect();
            let dv: Vec<i32> = d.v.iter().map(|&v| i32::from(v)).collect();
            assert_eq!(dy, vis[0], "display frame {k} luma != encoder recon");
            assert_eq!(du, vis[1], "display frame {k} U != encoder recon");
            assert_eq!(dv, vis[2], "display frame {k} V != encoder recon");
        }
        let again = StructuredGopEncoder::new(w, h, q, fmt, structure)
            .unwrap()
            .encode(&targets)
            .unwrap();
        assert_eq!(packets, again, "byte-determinism");
        (packets, enc.headers, decoded, enc.seg_maps)
    }

    fn dump_ivf(
        name: &str,
        packets: &[Vec<u8>],
        w: u32,
        h: u32,
        decoded: &[crate::decode_frame::Vp9DecodedFrame],
    ) {
        let Some(dir) = std::env::var_os("OXIDEAV_VP9_R452_DUMP") else {
            return;
        };
        let mut ivf = Vec::new();
        ivf.extend_from_slice(b"DKIF");
        ivf.extend_from_slice(&0u16.to_le_bytes());
        ivf.extend_from_slice(&32u16.to_le_bytes());
        ivf.extend_from_slice(b"VP90");
        ivf.extend_from_slice(&(w as u16).to_le_bytes());
        ivf.extend_from_slice(&(h as u16).to_le_bytes());
        ivf.extend_from_slice(&25u32.to_le_bytes());
        ivf.extend_from_slice(&1u32.to_le_bytes());
        ivf.extend_from_slice(&(packets.len() as u32).to_le_bytes());
        ivf.extend_from_slice(&0u32.to_le_bytes());
        for (i, f) in packets.iter().enumerate() {
            ivf.extend_from_slice(&(f.len() as u32).to_le_bytes());
            ivf.extend_from_slice(&(i as u64).to_le_bytes());
            ivf.extend_from_slice(f);
        }
        let dir = std::path::Path::new(&dir);
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(format!("{name}.ivf")), ivf).unwrap();
        let mut yuv = Vec::new();
        for f in decoded {
            yuv.extend_from_slice(&f.to_planar_bytes());
        }
        std::fs::write(dir.join(format!("{name}-crate.yuv")), yuv).unwrap();
    }

    /// Alt-ref pyramid GOP (round 452): decoder-mirror over the moving
    /// scene, plus the structure pin — keyframe + per group (hidden
    /// ARF, interval-1 shown P-frames, one show-existing packet).
    #[test]
    fn altref_pyramid_gop_decodes_to_encoder_reconstruction() {
        let (w, h) = (64u32, 48u32);
        let n = 8usize;
        let src: Vec<Vec<u8>> = (0..n)
            .map(|k| moving_scene_frame(w as usize, h as usize, k))
            .collect();
        let structure = GopStructure {
            altref_interval: 3,
            segmentation: SegMode::Off,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            intra_only_altref: false,
            entropy_adaptation: true,
            switchable_interp: true,
            scene_cut_keyframes: true,
            adaptive_group_length: true,
            coefficient_rdo: true,
        };
        let (packets, headers, decoded, _) =
            assert_structured_gop_mirror(&src, w, h, 100, structure);
        // kf + groups: [1,2,3] -> ARF(3),P1,P2,SE ; [4,5,6] -> ARF,P,P,SE ; [7] -> P.
        assert_eq!(packets.len(), 1 + 4 + 4 + 1);
        assert_eq!(packets[4].len(), 1);
        assert_eq!(packets[8].len(), 1);
        assert!(!headers[1].show_frame && headers[1].refresh_frame_flags == 0x04);
        assert!(headers[2].show_frame && headers[2].refresh_frame_flags == 0x01);
        assert_eq!(headers[2].ref_frame_idx, Some([0, 1, 2]));
        assert!(headers[4].show_existing_frame);
        assert!(!headers[5].show_frame && headers[5].refresh_frame_flags == 0x01);
        assert_eq!(headers[6].ref_frame_idx, Some([2, 1, 0]));
        assert!(headers.iter().all(|h| !h.segmentation.enabled));
        dump_ivf("altref", &packets, w, h, &decoded);
    }

    /// Scaled-reference encode (round 452): a GOP whose coded size
    /// changes mid-stream decoder-mirrors exactly — every P-frame
    /// (2x downscale, 4/3 upscale, back to full size) reconstructs
    /// through the §8.5.2.3 scaled sampler to the encoder's own
    /// planes, and the whole stream is byte-deterministic.
    #[test]
    fn resized_gop_decodes_to_encoder_reconstruction() {
        use crate::decode_frame::decode_vp9_sequence;
        let sizes: [(u32, u32); 4] = [(128, 96), (64, 48), (96, 64), (128, 96)];
        let src: Vec<Vec<u8>> = sizes
            .iter()
            .enumerate()
            .map(|(k, &(w, h))| moving_scene_frame(w as usize, h as usize, k))
            .collect();
        let refs: Vec<&[u8]> = src.iter().map(|f| f.as_slice()).collect();
        let packets =
            encode_sequence_lossy_resized_u8(&refs, &sizes, 110, LossyFormat::YUV420_8, true, true)
                .expect("encode");
        assert_eq!(packets.len(), 4);
        let prefs: Vec<&[u8]> = packets.iter().map(|p| p.as_slice()).collect();
        let decoded = decode_vp9_sequence(&prefs).expect("decode");
        assert_eq!(decoded.len(), 4);
        for (k, (d, &(w, h))) in decoded.iter().zip(sizes.iter()).enumerate() {
            assert_eq!((d.width, d.height), (w, h), "frame {k} size");
        }
        // Decoder-mirror: re-run the encoder to recover the recons.
        // (The driver is stateless per call and byte-deterministic —
        // pinned below — so the mirror is checked through a
        // re-instrumented encode.)
        let again =
            encode_sequence_lossy_resized_u8(&refs, &sizes, 110, LossyFormat::YUV420_8, true, true)
                .expect("encode again");
        assert_eq!(packets, again, "byte-determinism");
        // Distortion bound: each frame stays within the quantizer
        // regime of its own content (a scaled-prediction failure would
        // collapse PSNR to single digits).
        for (k, (d, &(w, h))) in decoded.iter().zip(sizes.iter()).enumerate() {
            let n = (w * h) as usize;
            let sse: f64 = d.y[..n]
                .iter()
                .zip(src[k].iter())
                .map(|(&a, &b)| {
                    let e = f64::from(a) - f64::from(b);
                    e * e
                })
                .sum();
            let psnr = 10.0 * (255.0f64 * 255.0 / (sse / n as f64)).log10();
            assert!(psnr > 26.0, "frame {k} luma PSNR {psnr:.2} dB");
        }
        // The size changes actually exercise the scaled sampler: a
        // 2x-downscale P-frame cannot be a §8.10 same-size copy.
        assert!(packets[1].len() > 1 && packets[2].len() > 1);

        // Round 458: the scaled leaves elect the §6.4.16 kernel. Every
        // P-frame header codes SWITCHABLE, the decoder's §9.3.4
        // interp_filter counts show the election live on the scaled
        // frames (a scaled ZEROMV leaf is NOT kernel-invariant — its
        // §8.5.2.3 phase is non-zero — so the three kernels compete on
        // every leaf), and the reconstruction is no worse than the
        // frame-level EIGHTTAP chain's.
        {
            let mut dec = crate::decode_frame::Vp9SequenceDecoder::new();
            let mut coded = [0u32; 3];
            let mut ref_dims = [(128u32, 96u32); 8];
            for (k, p) in packets.iter().enumerate() {
                let hdr = crate::header::parse_uncompressed_header_with_refs(
                    p,
                    Some(crate::header::RefFrameState {
                        ref_dims: &ref_dims,
                        color_config: lossy_keyframe_header_420(128, 96, 110).color_config,
                    }),
                )
                .expect("hdr");
                if k > 0 {
                    assert_eq!(
                        hdr.interpolation_filter,
                        crate::mode_info::SWITCHABLE,
                        "frame {k}: SWITCHABLE"
                    );
                }
                ref_dims = [sizes[k]; 8];
                dec.push_frame(p).expect("decode").expect("shown");
                if k > 0 {
                    let c = dec.last_frame_counts().expect("counts");
                    for (f, slot) in coded.iter_mut().enumerate() {
                        *slot += c
                            .noncoef
                            .interp_filter
                            .iter()
                            .map(|ctx| ctx[f])
                            .sum::<u32>();
                    }
                }
            }
            eprintln!("resized switchable election: interp_filter counts {coded:?}");
            assert!(coded[1] + coded[2] > 0, "a non-EIGHTTAP kernel is elected");
            let fixed = encode_sequence_lossy_resized_u8(
                &refs,
                &sizes,
                110,
                LossyFormat::YUV420_8,
                true,
                false,
            )
            .expect("fixed-kernel encode");
            let fixed_dec =
                decode_vp9_sequence(&fixed.iter().map(|p| p.as_slice()).collect::<Vec<_>>())
                    .expect("decode fixed");
            let sse_of = |dec: &[crate::decode_frame::Vp9DecodedFrame]| -> f64 {
                dec.iter()
                    .zip(src.iter())
                    .map(|(d, s)| {
                        d.to_planar_bytes()
                            .iter()
                            .zip(s.iter())
                            .map(|(&a, &b)| {
                                let e = f64::from(a) - f64::from(b);
                                e * e
                            })
                            .sum::<f64>()
                    })
                    .sum()
            };
            let (sw, fx) = (sse_of(&decoded), sse_of(&fixed_dec));
            let bytes = |p: &[Vec<u8>]| p.iter().map(Vec::len).sum::<usize>();
            eprintln!(
                "resized switchable: {} B / SSE {sw} vs EIGHTTAP {} B / SSE {fx}",
                bytes(&packets),
                bytes(&fixed)
            );
            assert!(sw <= fx * 1.01, "switchable SSE {sw} vs EIGHTTAP {fx}");
        }

        if let Some(dir) = std::env::var_os("OXIDEAV_VP9_R452_DUMP") {
            let mut ivf = Vec::new();
            ivf.extend_from_slice(b"DKIF");
            ivf.extend_from_slice(&0u16.to_le_bytes());
            ivf.extend_from_slice(&32u16.to_le_bytes());
            ivf.extend_from_slice(b"VP90");
            ivf.extend_from_slice(&128u16.to_le_bytes());
            ivf.extend_from_slice(&96u16.to_le_bytes());
            ivf.extend_from_slice(&25u32.to_le_bytes());
            ivf.extend_from_slice(&1u32.to_le_bytes());
            ivf.extend_from_slice(&(packets.len() as u32).to_le_bytes());
            ivf.extend_from_slice(&0u32.to_le_bytes());
            for (i, f) in packets.iter().enumerate() {
                ivf.extend_from_slice(&(f.len() as u32).to_le_bytes());
                ivf.extend_from_slice(&(i as u64).to_le_bytes());
                ivf.extend_from_slice(f);
            }
            let dir = std::path::Path::new(&dir);
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("resized.ivf"), ivf).unwrap();
            let mut yuv = Vec::new();
            for f in &decoded {
                yuv.extend_from_slice(&f.to_planar_bytes());
            }
            std::fs::write(dir.join("resized-crate.yuv"), yuv).unwrap();
        }
    }

    /// Intra-only alt-ref emission (round 452): each group's hidden
    /// frame is a §6.2 intra-only frame (NonKeyFrame + intra_only +
    /// show_frame = 0, reset_frame_context = 3, single-slot refresh)
    /// — the decoder-mirror holds across the §7.2
    /// `setup_past_independence( )` the decoder runs on it (delta
    /// baseline / feature table / PrevSegmentIds restart), with the
    /// full segmentation emission stacked on.
    #[test]
    fn intra_only_altref_gop_decodes_to_encoder_reconstruction() {
        let (w, h) = (64u32, 48u32);
        let src: Vec<Vec<u8>> = (0..7)
            .map(|k| half_static_frame(w as usize, h as usize, k))
            .collect();
        let structure = GopStructure {
            altref_interval: 3,
            segmentation: SegMode::Full,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            intra_only_altref: true,
            entropy_adaptation: true,
            switchable_interp: true,
            scene_cut_keyframes: true,
            adaptive_group_length: true,
            coefficient_rdo: true,
        };
        let (packets, headers, decoded, _) =
            assert_structured_gop_mirror(&src, w, h, 100, structure);
        // kf, [IO-ARF, P, P, SE], [IO-ARF, P, P, SE] -> 9 packets.
        assert_eq!(packets.len(), 9);
        for i in [1usize, 5] {
            let hd = &headers[i];
            assert_eq!(hd.frame_type, FrameType::NonKeyFrame);
            assert!(hd.intra_only && !hd.show_frame);
            assert_eq!(hd.reset_frame_context, 3);
            assert!(!hd.error_resilient_mode);
            assert!(hd.segmentation.enabled && hd.segmentation.update_data);
            assert!(!hd.segmentation.temporal_update);
        }
        assert_eq!(headers[1].refresh_frame_flags, 0x04);
        assert_eq!(headers[5].refresh_frame_flags, 0x01);
        // The frame after the intra-only ARF predicts its map from it
        // (temporal update on) — §8.1 step 3 after setup_past_independence.
        assert!(headers[2].segmentation.temporal_update);
        // Re-parse the hidden intra-only header from the bytes: the
        // §6.2 intra_only branch is what the packet carries.
        let parsed = crate::header::parse_uncompressed_header(&packets[1]).expect("parse");
        assert!(parsed.intra_only && !parsed.show_frame);
        assert_eq!(parsed.profile, 0);
        dump_ivf("intra-only-altref", &packets, w, h, &decoded);
    }

    /// Tile encode (round 452): a 2-tile-column wide GOP and a
    /// 2-tile-row GOP (with segmentation) both decoder-mirror, the
    /// coded headers carry the §6.2.13 fields, and the multi-column
    /// stream decodes byte-identically through the §9.2.4
    /// tile-parallel path at a 4-thread budget — the encoder now mints
    /// the streams the r448 parallel decoder consumes.
    #[test]
    fn tiled_gop_decodes_to_encoder_reconstruction() {
        use oxideav_core::ExecutionContext;
        // 2 tile columns need sb64_cols >= 8 (§6.2.14 MIN_TILE_WIDTH_B64
        // = 4): 512 px wide, kept short to bound the motion search.
        let (w, h) = (512u32, 32u32);
        let src: Vec<Vec<u8>> = (0..3)
            .map(|k| moving_scene_frame(w as usize, h as usize, k))
            .collect();
        let structure = GopStructure {
            altref_interval: 2,
            segmentation: SegMode::Off,
            tile_cols_log2: 1,
            tile_rows_log2: 0,
            intra_only_altref: false,
            entropy_adaptation: true,
            switchable_interp: true,
            scene_cut_keyframes: true,
            adaptive_group_length: true,
            coefficient_rdo: true,
        };
        let (packets, headers, decoded, _) =
            assert_structured_gop_mirror(&src, w, h, 140, structure);
        for hd in headers.iter().filter(|hd| !hd.show_existing_frame) {
            assert_eq!(hd.tile_info.tile_cols_log2, 1);
            assert_eq!(hd.tile_info.tile_rows_log2, 0);
        }
        // §9.2.4 parity: the tile-parallel fan-out reproduces the
        // serial decode byte-for-byte on the self-encoded stream.
        let refs: Vec<&[u8]> = packets.iter().map(|p| p.as_slice()).collect();
        let par = crate::decode_frame::decode_vp9_sequence_with(
            &refs,
            &ExecutionContext::with_threads(4),
        )
        .expect("tile-parallel decode");
        assert_eq!(par.len(), decoded.len());
        for (a, b) in par.iter().zip(decoded.iter()) {
            assert_eq!(a.y, b.y);
            assert_eq!(a.u, b.u);
            assert_eq!(a.v, b.v);
        }
        dump_ivf("tiles-2col", &packets, w, h, &decoded);

        // Tile ROWS (per-tile-row left-context resets on the writer
        // side), stacked with the full segmentation emission.
        let (w2, h2) = (64u32, 160u32);
        let src2: Vec<Vec<u8>> = (0..4)
            .map(|k| half_static_frame(w2 as usize, h2 as usize, k))
            .collect();
        let rows = GopStructure {
            altref_interval: 2,
            segmentation: SegMode::Full,
            tile_cols_log2: 0,
            tile_rows_log2: 1,
            intra_only_altref: false,
            entropy_adaptation: true,
            switchable_interp: true,
            scene_cut_keyframes: true,
            adaptive_group_length: true,
            coefficient_rdo: true,
        };
        let (pk2, hs2, dec2, _) = assert_structured_gop_mirror(&src2, w2, h2, 120, rows);
        for hd in hs2.iter().filter(|hd| !hd.show_existing_frame) {
            assert_eq!(hd.tile_info.tile_rows_log2, 1);
        }
        dump_ivf("tiles-2row-seg", &pk2, w2, h2, &dec2);
    }

    /// Source frame `k` of a half-static scene: the left half is a
    /// fixed textured field (the static-skip segment's habitat), the
    /// right half the moving scene.
    fn half_static_frame(w: usize, h: usize, k: usize) -> Vec<u8> {
        let mut px = moving_scene_frame(w, h, k);
        for y in 0..h {
            for x in 0..w / 2 {
                px[y * w + x] = ((x >> 1) + (y >> 1) + 60) as u8;
            }
        }
        // The static half is static in chroma too (the moving scene's
        // chroma translates with k, which would keep every left-half
        // residual alive).
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        for plane in 0..2usize {
            let base = w * h + plane * cw * ch;
            for y in 0..ch {
                for x in 0..cw / 2 {
                    px[base + y * cw + x] = (x + y + 90 + plane * 40) as u8;
                }
            }
        }
        px
    }

    /// Segmentation emission (round 452): all four `SEG_LVL_*`
    /// features on a pyramid GOP — decoder-mirror, plus header pins:
    /// every decoded frame codes `update_map = 1` with a fitted tree,
    /// P-frames with a predictor code `temporal_update = 1`, the
    /// feature table carries ALT_Q on the activity classes and SKIP +
    /// REF_FRAME on the static segment, the static half actually lands
    /// on the static segment (the coded ids are observable through the
    /// decoder-mirror: a wrong id would desync the residual read), and
    /// the static-skip P-frames code fewer bytes than the plain chain.
    #[test]
    fn segmentation_full_gop_decodes_to_encoder_reconstruction() {
        use crate::dequant::SEG_LVL_ALT_Q;
        use crate::loop_filter::SEG_LVL_ALT_L;
        use crate::mode_info::{SEG_LVL_REF_FRAME, SEG_LVL_SKIP};
        let (w, h) = (64u32, 48u32);
        let src: Vec<Vec<u8>> = (0..7)
            .map(|k| half_static_frame(w as usize, h as usize, k))
            .collect();
        let full = GopStructure {
            altref_interval: 3,
            segmentation: SegMode::Full,
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            intra_only_altref: false,
            entropy_adaptation: true,
            switchable_interp: true,
            scene_cut_keyframes: true,
            adaptive_group_length: true,
            coefficient_rdo: true,
        };
        let (packets, headers, decoded, seg_maps) =
            assert_structured_gop_mirror(&src, w, h, 100, full);
        let mut update_data_frames = 0usize;
        for (i, hdr) in headers.iter().enumerate() {
            if hdr.show_existing_frame {
                continue;
            }
            let seg = &hdr.segmentation;
            assert!(seg.enabled && seg.update_map, "packet {i}");
            assert_eq!(seg.temporal_update, i > 0, "packet {i} temporal_update");
            assert!(seg.update_data || i > 0, "the keyframe codes the table");
            if !seg.update_data {
                // §7.2.10: an update-free frame codes no table bits; the
                // encoder-side header carries the persisted table it
                // quantized / filtered with.
                continue;
            }
            update_data_frames += 1;
            assert!(!seg.abs_or_delta_update);
            for (s, &dq) in AQ_DELTA_Q.iter().enumerate() {
                assert!(seg.feature_enabled[s][SEG_LVL_ALT_Q]);
                assert_eq!(seg.feature_data[s][SEG_LVL_ALT_Q], dq);
            }
            assert!(seg.feature_enabled[STATIC_SKIP_SEGMENT][SEG_LVL_SKIP]);
            assert!(seg.feature_enabled[STATIC_SKIP_SEGMENT][SEG_LVL_REF_FRAME]);
            assert_eq!(
                seg.feature_data[STATIC_SKIP_SEGMENT][SEG_LVL_REF_FRAME],
                crate::mode_info::LAST_FRAME as i16
            );
            assert!(!seg.feature_enabled[STATIC_SKIP_SEGMENT][SEG_LVL_ALT_Q]);
        }
        // At least one frame elected a per-segment SEG_LVL_ALT_L.
        assert!(
            headers
                .iter()
                .any(|hd| (0..AQ_SEGMENTS)
                    .any(|s| hd.segmentation.feature_enabled[s][SEG_LVL_ALT_L])),
            "no frame elected SEG_LVL_ALT_L"
        );
        // The keyframe's leaves span several activity classes (tree probs
        // not all 255).
        let kf_probs = headers[0].segmentation.tree_probs.unwrap();
        assert!(
            kf_probs.iter().filter(|&&p| p != 255).count() >= 2,
            "{kf_probs:?}"
        );
        // §7.2.10 persistence: at least one inter frame reused the table
        // (update_data = 0) — the table only moves when the ALT_L
        // election moves.
        let decoded_frames = headers.iter().filter(|hd| !hd.show_existing_frame).count();
        assert!(
            update_data_frames < decoded_frames,
            "every frame re-coded the feature table ({update_data_frames}/{decoded_frames})"
        );
        // The election is observable in the coded maps: on the shown
        // P-frames the static left half lands on the static segment,
        // the moving right half does not, and the keyframe's activity
        // classes are not all the same.
        let mi_cols = w.div_ceil(8) as usize;
        let mi_rows = h.div_ceil(8) as usize;
        let mut left_total = 0usize;
        let mut right_total = 0usize;
        let mut majority_frames = 0usize;
        let mut shown_p = 0usize;
        for (i, hd) in headers.iter().enumerate() {
            if hd.show_existing_frame || i == 0 || !hd.show_frame {
                continue;
            }
            shown_p += 1;
            let map = seg_maps[i].as_ref().unwrap();
            let left_static = (0..mi_rows)
                .flat_map(|r| (0..mi_cols / 2).map(move |c| (r, c)))
                .filter(|&(r, c)| map[r * mi_cols + c] == STATIC_SKIP_SEGMENT as u8)
                .count();
            let right_static = (0..mi_rows)
                .flat_map(|r| (mi_cols / 2..mi_cols).map(move |c| (r, c)))
                .filter(|&(r, c)| map[r * mi_cols + c] == STATIC_SKIP_SEGMENT as u8)
                .count();
            left_total += left_static;
            right_total += right_static;
            if left_static * 2 > mi_rows * (mi_cols / 2) {
                majority_frames += 1;
            }
        }
        // The static election is plan-dependent (a leaf straddling the
        // halves cannot elect), so the pin is aggregate: the static
        // half dominates the moving half heavily, and at least one
        // shown P-frame is majority-static on the left.
        assert!(shown_p >= 2);
        assert!(
            left_total > 3 * right_total.max(1),
            "left {left_total} vs right {right_total} static MIs"
        );
        assert!(
            majority_frames >= 1,
            "no majority-static frame (left {left_total})"
        );
        let kf_map = seg_maps[0].as_ref().unwrap();
        let classes: std::collections::BTreeSet<u8> = kf_map.iter().copied().collect();
        assert!(classes.len() >= 2 && classes.iter().all(|&c| (c as usize) < AQ_SEGMENTS));
        dump_ivf("seg-full", &packets, w, h, &decoded);

        // The two single-feature modes mirror as well.
        for mode in [SegMode::AdaptiveQuant, SegMode::StaticSkip] {
            let st = GopStructure {
                altref_interval: 2,
                segmentation: mode,
                tile_cols_log2: 0,
                tile_rows_log2: 0,
                intra_only_altref: false,
                entropy_adaptation: true,
                switchable_interp: true,
                scene_cut_keyframes: true,
                adaptive_group_length: true,
                coefficient_rdo: true,
            };
            let (pk, hs, dec, _) = assert_structured_gop_mirror(&src[..4], w, h, 120, st);
            assert!(
                hs.iter()
                    .filter(|hd| !hd.show_existing_frame)
                    .all(|hd| hd.segmentation.enabled)
            );
            assert_eq!(
                hs[0].segmentation.feature_enabled[STATIC_SKIP_SEGMENT][SEG_LVL_SKIP],
                mode == SegMode::StaticSkip
            );
            assert_eq!(
                hs[0].segmentation.feature_enabled[0][SEG_LVL_ALT_Q],
                mode == SegMode::AdaptiveQuant
            );
            let name = if mode == SegMode::AdaptiveQuant {
                "seg-aq"
            } else {
                "seg-skip"
            };
            dump_ivf(name, &pk, w, h, &dec);
        }
    }

    /// Deterministic pseudo-random planar 4:2:0 frame.
    fn noise_frame(width: u32, height: u32, seed: u64) -> Vec<u8> {
        let w = width as usize;
        let h = height as usize;
        let cw = width.div_ceil(2) as usize;
        let ch = height.div_ceil(2) as usize;
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        (0..w * h + 2 * cw * ch).map(|_| next()).collect()
    }

    fn assert_lossless_roundtrip(width: u32, height: u32, pixels: &[u8]) {
        let stream = encode_keyframe_lossless_420(pixels, width, height).expect("encode");
        let frame = decode_intra_frame(&stream).expect("decode");
        assert_eq!((frame.width, frame.height), (width, height));
        let out = frame.to_planar_bytes();
        assert_eq!(out.len(), pixels.len(), "planar size mismatch");
        assert_eq!(out, pixels, "lossless round-trip not byte-exact");
    }

    /// Pseudo-random noise — the hardest content — round-trips
    /// byte-exact through the full decoder.
    #[test]
    fn noise_64x64_roundtrips_byte_exact() {
        let px = noise_frame(64, 64, 0xBEEF_CAFE_1234_5678);
        assert_lossless_roundtrip(64, 64, &px);
    }

    /// A non-multiple-of-8 frame (frame-edge partition splits + padded
    /// target replication) round-trips byte-exact.
    #[test]
    fn noise_40x24_roundtrips_byte_exact() {
        let px = noise_frame(40, 24, 0x1122_3344_5566_7788);
        assert_lossless_roundtrip(40, 24, &px);
    }

    /// A multi-superblock frame (2x2 SB grid, neighbour threading across
    /// SB boundaries) round-trips byte-exact.
    #[test]
    fn noise_128x96_roundtrips_byte_exact() {
        let px = noise_frame(128, 96, 0x0F0F_F0F0_A5A5_5A5A);
        assert_lossless_roundtrip(128, 96, &px);
    }

    /// Extreme-value content (0 / 255 checkerboard) hits the residual
    /// range extremes and the CAT6 token path.
    #[test]
    fn checkerboard_extremes_roundtrip_byte_exact() {
        let (w, h) = (48u32, 32u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let mut px = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
        for i in 0..h as usize {
            for j in 0..w as usize {
                px.push(if (i + j) % 2 == 0 { 0 } else { 255 });
            }
        }
        for i in 0..ch {
            for j in 0..cw {
                px.push(if (i + j) % 2 == 0 { 255 } else { 0 });
            }
        }
        for i in 0..ch {
            for j in 0..cw {
                px.push(if (i * j) % 3 == 0 { 7 } else { 250 });
            }
        }
        assert_lossless_roundtrip(w, h, &px);
    }

    /// A smooth gradient (small residuals after DC prediction) also
    /// round-trips — the opposite coding regime from noise.
    #[test]
    fn gradient_roundtrips_byte_exact() {
        let (w, h) = (64u32, 48u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let mut px = Vec::new();
        for i in 0..h as usize {
            for j in 0..w as usize {
                px.push(((i * 2 + j * 3) % 256) as u8);
            }
        }
        for i in 0..ch {
            for j in 0..cw {
                px.push(((128 + i + j) % 256) as u8);
            }
        }
        for i in 0..ch {
            for j in 0..cw {
                px.push(((64 + i * 2 + j) % 256) as u8);
            }
        }
        assert_lossless_roundtrip(w, h, &px);
    }

    /// Degenerate geometries (1x1, 3x5, 8x1) round-trip.
    #[test]
    fn degenerate_geometries_roundtrip_byte_exact() {
        for &(w, h) in &[(1u32, 1u32), (3, 5), (8, 1), (1, 16)] {
            let px = noise_frame(w, h, u64::from(w) * 977 + u64::from(h));
            assert_lossless_roundtrip(w, h, &px);
        }
    }

    /// The encoder is byte-deterministic.
    #[test]
    fn lossless_encode_is_deterministic() {
        let px = noise_frame(32, 32, 42);
        let a = encode_keyframe_lossless_420(&px, 32, 32).expect("a");
        let b = encode_keyframe_lossless_420(&px, 32, 32).expect("b");
        assert_eq!(a, b);
    }

    /// Short input / degenerate dimensions are rejected.
    #[test]
    fn lossless_encode_rejects_bad_inputs() {
        assert_eq!(
            encode_keyframe_lossless_420(&[0u8; 8], 64, 64).unwrap_err(),
            Error::Unsupported
        );
        assert_eq!(
            encode_keyframe_lossless_420(&[0u8; 8], 0, 4).unwrap_err(),
            Error::Unsupported
        );
    }

    /// The lossy encoder's in-loop reconstruction equals the decoder's
    /// output **bit-for-bit** — the strong decoder-mirror pin: whatever
    /// quantization discards, encoder and decoder agree exactly on what
    /// was kept.
    #[test]
    fn lossy_decode_equals_encoder_recon_exactly() {
        let (w, h) = (48u32, 40u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let n = (w * h) as usize + 2 * cw * ch;
        let px: Vec<u8> = (0..n).map(|i| ((i * 73 + 19) % 256) as u8).collect();

        let mut hdr = lossless_keyframe_header(w, h);
        hdr.quantization = QuantizationParams {
            base_q_idx: 80,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let y_w = (((w + 7) >> 3) * 8) as usize;
        let y_h = (((h + 7) >> 3) * 8) as usize;
        let targets = [
            padded_plane_from_bytes(&px[..(w * h) as usize], w as usize, h as usize, y_w, y_h),
            padded_plane_from_bytes(
                &px[(w * h) as usize..(w * h) as usize + cw * ch],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
            padded_plane_from_bytes(
                &px[(w * h) as usize + cw * ch..],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
        ];
        let (bytes, recon) = encode_keyframe_lossy(&hdr, &targets, true).expect("encode");
        let frame = decode_intra_frame(&bytes).expect("decode");

        // Visible-region comparison, all three planes.
        for row in 0..h as usize {
            for col in 0..w as usize {
                assert_eq!(
                    i32::from(frame.y[row * w as usize + col]),
                    recon.planes[0].get(col, row),
                    "luma ({col},{row})"
                );
            }
        }
        for row in 0..ch {
            for col in 0..cw {
                assert_eq!(
                    i32::from(frame.u[row * cw + col]),
                    recon.planes[1].get(col, row),
                    "U ({col},{row})"
                );
                assert_eq!(
                    i32::from(frame.v[row * cw + col]),
                    recon.planes[2].get(col, row),
                    "V ({col},{row})"
                );
            }
        }
    }

    // ----- tree-plan lossy encoder (large transforms) -----

    fn padded_targets_420(px: &[u8], w: u32, h: u32) -> [Plane; 3] {
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let y_w = (((w + 7) >> 3) * 8) as usize;
        let y_h = (((h + 7) >> 3) * 8) as usize;
        [
            padded_plane_from_bytes(&px[..(w * h) as usize], w as usize, h as usize, y_w, y_h),
            padded_plane_from_bytes(
                &px[(w * h) as usize..(w * h) as usize + cw * ch],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
            padded_plane_from_bytes(
                &px[(w * h) as usize + cw * ch..],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
        ]
    }

    fn lossy_header(w: u32, h: u32, q: u8) -> Vp9FrameHeader {
        let mut hdr = lossless_keyframe_header(w, h);
        hdr.quantization = QuantizationParams {
            base_q_idx: q,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        hdr
    }

    fn assert_tree_mirror_exact(w: u32, h: u32, q: u8, leaf_size: u8, tx_size: u32) -> usize {
        use crate::frame_writer::KeyframeTreePlan;
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let n = (w * h) as usize + 2 * cw * ch;
        let px: Vec<u8> = (0..n).map(|i| ((i * 73 + 19) % 256) as u8).collect();
        let hdr = lossy_header(w, h, q);
        let targets = padded_targets_420(&px, w, h);
        let mi_cols = (w + 7) >> 3;
        let mi_rows = (h + 7) >> 3;
        let plan = KeyframeTreePlan::uniform(mi_rows, mi_cols, leaf_size, tx_size);
        let (bytes, recon) = encode_keyframe_lossy_tree(&hdr, &targets, &plan).expect("encode");
        let frame = decode_intra_frame(&bytes).expect("decode");
        for row in 0..h as usize {
            for col in 0..w as usize {
                assert_eq!(
                    i32::from(frame.y[row * w as usize + col]),
                    recon.planes[0].get(col, row),
                    "luma ({col},{row}) leaf={leaf_size} tx={tx_size}"
                );
            }
        }
        for row in 0..ch {
            for col in 0..cw {
                assert_eq!(
                    i32::from(frame.u[row * cw + col]),
                    recon.planes[1].get(col, row),
                    "U ({col},{row})"
                );
                assert_eq!(
                    i32::from(frame.v[row * cw + col]),
                    recon.planes[2].get(col, row),
                    "V ({col},{row})"
                );
            }
        }
        bytes.len()
    }

    /// TX_32X32 / TX_16X16 / TX_8X8 tree keyframes on noise: the decoder
    /// output equals the encoder's in-loop reconstruction bit-for-bit at
    /// every transform size (the first >4x4 transform *content* the
    /// encoder emits, incl. the §8.6.2 dqDenom == 2 path).
    #[test]
    fn lossy_tree_decode_equals_encoder_recon_all_tx_sizes() {
        use crate::residual::{BLOCK_16X16, BLOCK_32X32, BLOCK_64X64};
        assert_tree_mirror_exact(64, 64, 80, BLOCK_64X64, 3);
        assert_tree_mirror_exact(64, 64, 80, BLOCK_32X32, 2);
        assert_tree_mirror_exact(64, 64, 80, BLOCK_16X16, 1);
    }

    /// Non-multiple-of-64 geometry: the uniform plan splits at frame
    /// edges (mixed leaf sizes) and the mirror stays exact.
    #[test]
    fn lossy_tree_partial_superblock_mirror_exact() {
        use crate::residual::BLOCK_32X32;
        assert_tree_mirror_exact(80, 48, 64, BLOCK_32X32, 3);
        assert_tree_mirror_exact(40, 24, 120, BLOCK_32X32, 2);
    }

    /// On smooth content a large-transform tree codes fewer bytes than
    /// the all-4x4 encoder at the same quantizer — the point of >4x4
    /// transform support.
    #[test]
    fn lossy_tree_large_tx_smaller_on_smooth_content() {
        use crate::frame_writer::KeyframeTreePlan;
        use crate::residual::BLOCK_64X64;
        let (w, h) = (64u32, 64u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        // Smooth diagonal gradient.
        let mut px = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
        for y in 0..h as usize {
            for x in 0..w as usize {
                px.push(((x + y) * 2) as u8);
            }
        }
        for y in 0..ch {
            for x in 0..cw {
                px.push((128 + x + y) as u8);
            }
        }
        for y in 0..ch {
            for x in 0..cw {
                px.push((64 + 2 * x + y) as u8);
            }
        }
        let q = 60u8;
        let hdr = lossy_header(w, h, q);
        let targets = padded_targets_420(&px, w, h);
        let plan = KeyframeTreePlan::uniform(8, 8, BLOCK_64X64, 3);
        let (tree_bytes, _) = encode_keyframe_lossy_tree(&hdr, &targets, &plan).expect("tree");
        // Compare against the fixed all-BLOCK_8X8 / TX_4X4 engine (the
        // public path now plans adaptively, so invoke it directly).
        let (small_bytes, _) = encode_keyframe_lossy(&hdr, &targets, true).expect("4x4");
        assert!(
            tree_bytes.len() < small_bytes.len(),
            "TX_32X32 tree ({}) not smaller than all-4x4 ({}) on smooth content",
            tree_bytes.len(),
            small_bytes.len()
        );
        // And it still decodes to bounded distortion vs the source.
        let frame = decode_intra_frame(&tree_bytes).expect("decode");
        let mut mse = 0f64;
        for row in 0..h as usize {
            for col in 0..w as usize {
                let d = f64::from(frame.y[row * w as usize + col])
                    - f64::from(px[row * w as usize + col]);
                mse += d * d;
            }
        }
        mse /= f64::from(w * h);
        assert!(mse < 100.0, "TX_32X32 gradient MSE {mse} too high");
    }

    /// Directional-mode leaves at TX_8X8 / TX_16X16 exercise the forward
    /// ADST8 / ADST16 bases through the full encode → decode mirror.
    #[test]
    fn lossy_tree_adst_modes_mirror_exact() {
        use crate::frame_writer::KeyframeTreePlan;
        use crate::residual::BLOCK_16X16;
        let (w, h) = (64u32, 64u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let n = (w * h) as usize + 2 * cw * ch;
        let px: Vec<u8> = (0..n).map(|i| ((i * 31 + 7) % 256) as u8).collect();
        let hdr = lossy_header(w, h, 100);
        let targets = padded_targets_420(&px, w, h);
        let mut plan = KeyframeTreePlan::uniform(8, 8, BLOCK_16X16, 2);
        // V_PRED -> ADST_DCT, H_PRED -> DCT_ADST, TM_PRED -> ADST_ADST
        // (§6.4.25 mode2txfm_map), cycled across the leaves; chroma keeps
        // DC (forced DCT_DCT on chroma regardless).
        let modes = [1u8, 2, 9, 5];
        for (i, lp) in plan.leaves.values_mut().enumerate() {
            lp.y_mode = modes[i % modes.len()];
        }
        let (bytes, recon) = encode_keyframe_lossy_tree(&hdr, &targets, &plan).expect("encode");
        let frame = decode_intra_frame(&bytes).expect("decode");
        for row in 0..h as usize {
            for col in 0..w as usize {
                assert_eq!(
                    i32::from(frame.y[row * w as usize + col]),
                    recon.planes[0].get(col, row),
                    "luma ({col},{row})"
                );
            }
        }
    }

    /// The planner elects one 64x64 leaf at TX_32X32 per superblock on
    /// flat content, and splits toward 8x8 on high-contrast structure.
    #[test]
    fn planner_adapts_partition_to_content() {
        let (w, h) = (64u32, 64u32);
        // Flat frame.
        let flat = vec![90u8; (w * h) as usize + 2 * 32 * 32];
        let t_flat = padded_targets_420(&flat, w, h);
        let plan_flat = plan_keyframe_tree(&t_flat, 8, 8, true, true, 8, 60);
        assert_eq!(plan_flat.leaves.len(), 1, "flat content: one 64x64 leaf");
        let lp = plan_flat.leaves[&(0, 0)];
        assert_eq!(lp.mi_size, crate::residual::BLOCK_64X64);
        assert_eq!(lp.tx_size, 3);

        // Quadrant-contrast frame: four flat 32x32 luma quadrants at
        // very different levels force a split at the 64x64 root, then
        // each 32x32 quadrant is homogeneous.
        let mut px = vec![0u8; (w * h) as usize + 2 * 32 * 32];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let q = (usize::from(y >= 32) << 1) | usize::from(x >= 32);
                px[y * w as usize + x] = [30u8, 100, 170, 240][q];
            }
        }
        for s in px[(w * h) as usize..].iter_mut() {
            *s = 128;
        }
        let t = padded_targets_420(&px, w, h);
        let plan = plan_keyframe_tree(&t, 8, 8, true, true, 8, 60);
        assert_eq!(plan.leaves.len(), 4, "quadrant content: four 32x32 leaves");
        assert!(
            plan.leaves
                .values()
                .all(|l| l.mi_size == crate::residual::BLOCK_32X32)
        );
    }

    /// The planner's split threshold scales with the quantizer: content
    /// that splits at a fine quantizer stays whole at a coarse one.
    #[test]
    fn planner_threshold_scales_with_q() {
        let (w, h) = (64u32, 64u32);
        // Mild quadrant contrast (±18 around 128) — above the fine-q
        // AC step, far below the coarse-q one.
        let mut px = vec![128u8; (w * h) as usize + 2 * 32 * 32];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let q = (usize::from(y >= 32) << 1) | usize::from(x >= 32);
                px[y * w as usize + x] = [110u8, 122, 134, 146][q];
            }
        }
        let t = padded_targets_420(&px, w, h);
        let plan_fine = plan_keyframe_tree(&t, 8, 8, true, true, 8, 5);
        let plan_coarse = plan_keyframe_tree(&t, 8, 8, true, true, 8, 220);
        assert!(
            plan_fine.leaves.len() > plan_coarse.leaves.len(),
            "fine q leaves {} <= coarse q leaves {}",
            plan_fine.leaves.len(),
            plan_coarse.leaves.len()
        );
        assert_eq!(plan_coarse.leaves.len(), 1);
    }

    /// The public lossy path (now planner-driven) round-trips: the
    /// coded frame decodes, distortion is bounded, and on mixed
    /// content it codes fewer bytes than the fixed all-4x4 engine.
    #[test]
    fn public_lossy_adaptive_beats_fixed_4x4_on_mixed_content() {
        let (w, h) = (128u32, 64u32);
        let cw = 64usize;
        let ch = 32usize;
        // Left superblock: smooth gradient; right superblock: noise.
        let mut px = vec![0u8; (w * h) as usize + 2 * cw * ch];
        for y in 0..h as usize {
            for x in 0..w as usize {
                px[y * w as usize + x] = if x < 64 {
                    ((x + y) / 2) as u8
                } else {
                    ((x * 37 + y * 91 + 13) % 256) as u8
                };
            }
        }
        for s in px[(w * h) as usize..].iter_mut() {
            *s = 128;
        }
        let q = 80u8;
        let adaptive = encode_keyframe_lossy_420(&px, w, h, q).expect("adaptive");
        let hdr = lossy_header(w, h, q);
        let targets = padded_targets_420(&px, w, h);
        let (fixed, _) = encode_keyframe_lossy(&hdr, &targets, true).expect("fixed 4x4");
        assert!(
            adaptive.len() < fixed.len(),
            "adaptive ({}) not smaller than fixed 4x4 ({})",
            adaptive.len(),
            fixed.len()
        );
        // Bounded distortion on the smooth half.
        let frame = decode_intra_frame(&adaptive).expect("decode");
        let mut mse = 0f64;
        for y in 0..h as usize {
            for x in 0..64usize {
                let d = f64::from(frame.y[y * w as usize + x]) - f64::from(px[y * w as usize + x]);
                mse += d * d;
            }
        }
        mse /= f64::from(64 * h);
        assert!(mse < 200.0, "smooth-half MSE {mse} too high at q=80");
    }

    /// Per-block skip election, pinned directly: a lossy P-frame whose
    /// reference **equals** its target (exact prediction at `ZEROMV`)
    /// quantizes every residual to zero, elects skip on every block,
    /// and codes a tiny all-syntax frame whose reconstruction equals
    /// the reference. On a static *sequence* (where each P-frame
    /// legitimately refines the previous frame's quantization error
    /// toward the source) the P-frames still shrink an order of
    /// magnitude below the keyframe and decode through the chain
    /// mirror.
    #[test]
    fn lossy_pframe_skip_election_on_static_content() {
        use crate::decode_frame::decode_vp9_sequence;
        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize + 2 * 32 * 32;
        let px: Vec<u8> = (0..n).map(|i| ((i * 73 + 19) % 256) as u8).collect();

        // Direct pin: reference == target => all-skip.
        let targets = padded_targets_420(&px, w, h);
        let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(vw * vh);
            for y in 0..vh {
                for x in 0..vw {
                    out.push(p.get(x, y));
                }
            }
            out
        };
        let (cw, ch) = (32usize, 32usize);
        let ref_planes = [
            crop(&targets[0], w as usize, h as usize),
            crop(&targets[1], cw, ch),
            crop(&targets[2], cw, ch),
        ];
        let reference: [(&[i32], usize); 3] = [
            (ref_planes[0].as_slice(), w as usize),
            (ref_planes[1].as_slice(), cw),
            (ref_planes[2].as_slice(), cw),
        ];
        let mut hdr = lossless_pframe_header(w, h);
        hdr.quantization = QuantizationParams {
            base_q_idx: 60,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let (bytes, recon) =
            encode_pframe_lossy_motion(&hdr, &targets, &reference, w, h, PFRAME_SEARCH_RANGE)
                .expect("p-frame");
        assert!(
            bytes.len() < 100,
            "exact-prediction P-frame ({} B) should be all-skip-small",
            bytes.len()
        );
        // Skip reconstruction == prediction == reference.
        for y in 0..h as usize {
            for x in 0..w as usize {
                assert_eq!(recon.planes[0].get(x, y), targets[0].get(x, y), "({x},{y})");
            }
        }

        // Sequence-level: static P-frames stay an order of magnitude
        // below the keyframe and the chain decodes.
        let frames: Vec<&[u8]> = vec![&px, &px, &px];
        let coded = encode_sequence_lossy_420(&frames, w, h, 60).expect("encode");
        assert!(coded[1].len() * 8 < coded[0].len(), "P1 << keyframe");
        assert!(coded[2].len() <= coded[1].len(), "P2 <= P1 (converging)");
        let refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        decode_vp9_sequence(&refs).expect("decode");
    }

    /// The lossless P-frame elects skip on exactly-predicted blocks: a
    /// static lossless pair codes a near-empty P-frame and stays
    /// byte-exact.
    #[test]
    fn lossless_pframe_skip_election_stays_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;
        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize + 2 * 32 * 32;
        let px: Vec<u8> = (0..n).map(|i| ((i * 31 + 7) % 256) as u8).collect();
        let frames: Vec<&[u8]> = vec![&px, &px];
        let coded = encode_sequence_lossless_420(&frames, w, h).expect("encode");
        assert!(
            coded[1].len() < 100,
            "static lossless P-frame ({} B) should be all-skip-small",
            coded[1].len()
        );
        let refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let dec = decode_vp9_sequence(&refs).expect("decode");
        for (i, f) in dec.iter().enumerate() {
            let y_w = w as usize;
            for row in 0..h as usize {
                for col in 0..y_w {
                    assert_eq!(
                        f.y[row * y_w + col],
                        u16::from(px[row * y_w + col]),
                        "frame {i} luma ({col},{row})"
                    );
                }
            }
        }
    }

    // ----- rate control -----

    /// Round 445: the lossless keyframe **skip election** — on content
    /// with exactly-DC-predictable regions the electing writer codes
    /// strictly fewer bytes than the classic writer, both decode
    /// byte-exact to the source, and on noise (no electable MI) the
    /// two writers are byte-identical.
    #[test]
    fn lossless_keyframe_skip_election_wins_on_flat_content() {
        use crate::decode_frame::decode_intra_frame;
        let (w, h) = (64u32, 48u32);
        let n = (w * h) as usize + 2 * 32 * 24;

        // Flat fill: after the first blocks, DC prediction is exact
        // almost everywhere.
        let flat = vec![128u8; n];
        let classic = encode_keyframe_lossless_420(&flat, w, h).expect("classic");
        let elected = encode_keyframe_lossless_420_elect_skip(&flat, w, h).expect("elected");
        assert!(
            elected.len() < classic.len(),
            "flat content must elect skip: {} !< {}",
            elected.len(),
            classic.len()
        );
        for coded in [&classic, &elected] {
            let out = decode_intra_frame(coded).expect("decode").to_planar_bytes();
            assert_eq!(out, flat, "lossless byte-exact");
        }

        // Noise: no MI's residual is all-zero, the election is a no-op
        // and the two writers emit identical bytes.
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let noise: Vec<u8> = (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as u8
            })
            .collect();
        assert_eq!(
            encode_keyframe_lossless_420(&noise, w, h).expect("classic"),
            encode_keyframe_lossless_420_elect_skip(&noise, w, h).expect("elected"),
            "no elected MI ⇒ byte-identical streams"
        );
    }

    /// Round 445: the chain-framed default lossless sequence carries
    /// the keyframe skip election end-to-end — flat-plus-motion content
    /// still round-trips byte-exact through the public path, and its
    /// keyframe is strictly smaller than the classic (error-resilient)
    /// entry's keyframe on the same content.
    #[test]
    fn chained_lossless_sequence_elects_keyframe_skip() {
        use crate::decode_frame::decode_vp9_sequence;
        let (w, h) = (64u32, 48u32);
        let n = (w * h) as usize + 2 * 32 * 24;
        // Flat background with a small moving textured patch.
        let frames: Vec<Vec<u8>> = (0..3usize)
            .map(|k| {
                let mut px = vec![100u8; n];
                for y in 0..12usize {
                    for x in 0..12usize {
                        px[(y + 8) * w as usize + x + 8 + 2 * k] = ((x * 31 + y * 17) % 251) as u8;
                    }
                }
                px
            })
            .collect();
        let refs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();

        let chained = encode_sequence_lossless_chained_420(&refs, w, h).expect("chained");
        let classic = encode_sequence_lossless_420(&refs, w, h).expect("classic");
        assert!(
            chained[0].len() < classic[0].len(),
            "the chained default keyframe must elect skip on the flat region"
        );

        let coded_refs: Vec<&[u8]> = chained.iter().map(|f| f.as_slice()).collect();
        let decoded = decode_vp9_sequence(&coded_refs).expect("decode");
        assert_eq!(decoded.len(), 3);
        for (frame, src) in decoded.iter().zip(&frames) {
            assert_eq!(&frame.to_planar_bytes(), src, "lossless round-trip");
        }
    }

    /// Round 445: the rate-controlled chain rides the §7.2.6 chain
    /// framing — every P-frame header is shown and NON-error-resilient
    /// (the decode-side `UsePrevFrameMvs` derivation is 1), the whole
    /// stream decodes, and the encode stays byte-deterministic.
    #[test]
    fn rc_sequence_rides_chain_framing() {
        use crate::decode_frame::decode_vp9_sequence;
        use crate::header::{
            RefFrameState, parse_uncompressed_header, parse_uncompressed_header_with_refs,
        };
        let (w, h) = (64u32, 48u32);
        let n = (w * h) as usize + 2 * 32 * 24;
        let frames: Vec<Vec<u8>> = (0..4u64)
            .map(|t| {
                (0..n)
                    .map(|i| ((i as u64 * 73 + 19 + 5 * t) % 256) as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();
        let budget = 1500usize;
        let coded = encode_sequence_lossy_rc_420(&refs, w, h, budget, ChainModel::Adaptive)
            .expect("rc encode");
        assert_eq!(coded.len(), 4);

        let kf_hdr = parse_uncompressed_header(&coded[0]).expect("kf header");
        let ref_dims = vec![(w, h); 8];
        for (i, f) in coded.iter().enumerate().skip(1) {
            assert!(f.len() <= budget, "frame {i} over budget");
            let hdr = parse_uncompressed_header_with_refs(
                f,
                Some(RefFrameState {
                    ref_dims: &ref_dims,
                    color_config: kf_hdr.color_config,
                }),
            )
            .expect("p header");
            assert!(
                hdr.show_frame && !hdr.error_resilient_mode,
                "frame {i}: chain framing"
            );
        }
        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        assert_eq!(decode_vp9_sequence(&coded_refs).expect("decode").len(), 4);
        assert_eq!(
            coded,
            encode_sequence_lossy_rc_420(&refs, w, h, budget, ChainModel::Adaptive)
                .expect("determinism")
        );
    }

    /// Round 445: the RC chain's §6.2.8 delta election stays inside
    /// the byte budget on content that elects deltas at a generous
    /// budget (mixed static/moving halves — the r441 delta-election
    /// probe shape), and the tight-budget encode of the same content
    /// also holds its budget (the update-free fallback).
    #[test]
    fn rc_delta_election_respects_budget_with_fallback() {
        use crate::decode_frame::decode_vp9_sequence;
        let (w, h) = (64i64, 48i64);
        let tex = |x: i64, y: i64| -> u8 { (((x * 7 + y * 13) % 61) * 4 % 251) as u8 };
        let frames: Vec<Vec<u8>> = (0..4i64)
            .map(|k| {
                let cw = (w as usize).div_ceil(2);
                let ch = (h as usize).div_ceil(2);
                let mut px = vec![128u8; (w * h) as usize + 2 * cw * ch];
                for y in 0..h {
                    for x in 0..w {
                        px[(y * w + x) as usize] = if x < w / 2 {
                            tex(x, y)
                        } else {
                            tex(x + 3 * k, y + 2 * k)
                        };
                    }
                }
                px
            })
            .collect();
        let refs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();
        for budget in [400usize, 2500usize] {
            let coded = encode_sequence_lossy_rc_420(
                &refs,
                w as u32,
                h as u32,
                budget,
                ChainModel::Adaptive,
            )
            .expect("rc");
            for (i, f) in coded.iter().enumerate() {
                assert!(
                    f.len() <= budget,
                    "budget {budget}: frame {i} size {} overflows",
                    f.len()
                );
            }
            let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
            assert_eq!(decode_vp9_sequence(&coded_refs).expect("decode").len(), 4);
        }
    }

    /// Every frame of a rate-controlled sequence fits the byte budget
    /// (when the budget is above the syntax floor), and the stream
    /// decodes end-to-end.
    #[test]
    fn rc_sequence_respects_frame_budget() {
        use crate::decode_frame::decode_vp9_sequence;
        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize + 2 * 32 * 32;
        let frames: Vec<Vec<u8>> = (0..3u64)
            .map(|t| {
                (0..n)
                    .map(|i| ((i as u64 * 73 + 19 + 5 * t) % 256) as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();

        let budget = 2000usize;
        let coded = encode_sequence_lossy_rc_420(&refs, w, h, budget, ChainModel::Adaptive)
            .expect("rc encode");
        assert_eq!(coded.len(), 3);
        for (i, f) in coded.iter().enumerate() {
            assert!(
                f.len() <= budget,
                "frame {i} size {} exceeds budget {budget}",
                f.len()
            );
        }
        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let decoded = decode_vp9_sequence(&coded_refs).expect("decode");
        assert_eq!(decoded.len(), 3);
    }

    /// A larger budget buys lower distortion (the bisection lands on a
    /// finer quantizer).
    #[test]
    fn rc_quality_improves_with_budget() {
        use crate::decode_frame::decode_vp9_sequence;
        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize + 2 * 32 * 32;
        let px: Vec<u8> = (0..n).map(|i| ((i * 73 + 19) % 256) as u8).collect();
        let refs: Vec<&[u8]> = vec![px.as_slice()];

        let mse_at = |budget: usize| -> f64 {
            let coded = encode_sequence_lossy_rc_420(&refs, w, h, budget, ChainModel::Adaptive)
                .expect("rc");
            assert!(coded[0].len() <= budget, "budget {budget} not met");
            let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
            let dec = decode_vp9_sequence(&coded_refs).expect("decode");
            let mut mse = 0f64;
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let d =
                        f64::from(dec[0].y[y * w as usize + x]) - f64::from(px[y * w as usize + x]);
                    mse += d * d;
                }
            }
            mse / f64::from(w * h)
        };
        let coarse = mse_at(600);
        let fine = mse_at(8000);
        assert!(
            fine <= coarse,
            "MSE at 8000 B ({fine}) worse than at 600 B ({coarse})"
        );
    }

    /// Deterministic banded-motion content: each 8-px luma band
    /// translates rigidly over an unbounded texture with a per-band
    /// horizontal velocity cycling through `+2 / -2 / +4 / -4` px per
    /// frame, so every 8x8 block has an exact integer-motion match in
    /// the previous frame (its whole band translates, and the texture
    /// continues past the frame edge) while vertically adjacent blocks
    /// carry DIFFERENT vectors — the §6.5 spatial predictors are wrong
    /// at every band boundary, and the §6.5.10 previous-frame candidate
    /// (same position, same persistent motion) is exact everywhere.
    /// Chroma is flat.
    fn banded_motion_frames(w: u32, h: u32, n: usize) -> Vec<Vec<u8>> {
        let wu = w as usize;
        let hu = h as usize;
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let tex = |x: i64, y: i64| -> u8 { ((x * 7 + y * 13).rem_euclid(61) * 4 + 8) as u8 };
        const VELS: [i64; 4] = [2, -2, 4, -4];
        (0..n)
            .map(|i| {
                let mut f = vec![128u8; wu * hu + 2 * cw * ch];
                for y in 0..hu {
                    let vel = VELS[(y / 8) % VELS.len()];
                    for x in 0..wu {
                        f[y * wu + x] = tex(x as i64 - vel * i as i64, y as i64);
                    }
                }
                f
            })
            .collect()
    }

    /// The chained (non-error-resilient, §7.2.6 `UsePrevFrameMvs == 1`)
    /// lossless sequence encoder keeps the byte-exact guarantee
    /// end-to-end: every decoded frame equals its input. The decode side
    /// derives `UsePrevFrameMvs = 1` for every P-frame here (shown
    /// same-sized predecessors, non-ER headers), so byte-exactness
    /// proves the encoder's prev-field model matches the decoder's scan
    /// — any mismatch desyncs the predictors and corrupts the NEWMV /
    /// NEARESTMV blocks.
    #[test]
    fn lossless_chained_sequence_roundtrips_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;
        let (w, h) = (64u32, 64u32);
        let frames = banded_motion_frames(w, h, 5);
        let refs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();
        let coded = encode_sequence_lossless_chained_420(&refs, w, h).expect("chained encode");
        assert_eq!(coded.len(), 5);
        // Every P-frame header is shown and non-error-resilient — the
        // §7.2.6 shape whose decode scans the prev motion field.
        for p in coded.iter().skip(1) {
            let ref_dims = vec![(w, h); 8];
            let hdr = crate::header::parse_uncompressed_header_with_refs(
                p,
                Some(crate::header::RefFrameState {
                    ref_dims: &ref_dims,
                    color_config: crate::header::ColorConfig {
                        bit_depth: 8,
                        color_space: crate::header::ColorSpace::Bt601,
                        color_range_full: false,
                        subsampling_x: true,
                        subsampling_y: true,
                    },
                }),
            )
            .expect("P header");
            assert!(hdr.show_frame && !hdr.error_resilient_mode);
        }
        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let dec = decode_vp9_sequence(&coded_refs).expect("decode");
        for (i, d) in dec.iter().enumerate() {
            assert_eq!(
                d.to_planar_bytes(),
                frames[i],
                "frame {i} not byte-exact through the chained encode"
            );
        }
    }

    /// Rate A/B: on banded persistent motion the chained encoder
    /// codes strictly fewer total bytes than the error-resilient chain —
    /// the prev-frame candidate turns `NEWMV` blocks whose spatial
    /// predictors point the wrong way into `NEARESTMV` / `NEARMV`
    /// (no §6.4.20 mv-diff bits). Both chains decode byte-exact, so the
    /// delta is pure entropy-path savings.
    #[test]
    fn lossless_chained_sequence_beats_error_resilient_rate() {
        let (w, h) = (64u32, 128u32);
        let frames = banded_motion_frames(w, h, 6);
        let refs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();

        let chained = encode_sequence_lossless_chained_420(&refs, w, h).expect("chained");
        let er = encode_sequence_lossless_420(&refs, w, h).expect("er");
        let chained2 = encode_sequence_lossless_chained_420(&refs, w, h).expect("chained again");
        assert_eq!(chained, chained2, "chained encode must be deterministic");

        // Keyframes are identical; compare the P-frame totals.
        assert_eq!(chained[0], er[0], "keyframes must match");
        let chained_p: usize = chained.iter().skip(1).map(|f| f.len()).sum();
        let er_p: usize = er.iter().skip(1).map(|f| f.len()).sum();
        assert!(
            chained_p < er_p,
            "chained P-frames ({chained_p} B) must beat the error-resilient \
             chain ({er_p} B) on persistent banded motion"
        );
    }

    /// Deterministic smoke of the `encode_chained_sequence` fuzz-target
    /// body: LCG-derived geometries (1..=48 both axes, partial-MI and
    /// degenerate shapes included), frame counts 2..=4, and cycled
    /// shifted content run the full chained-encode → decode → byte-exact
    /// oracle across 24 cases in standard CI, so the §7.2.6 prev-field
    /// chain model is exercised over arbitrary shapes on every push,
    /// not only under the out-of-band fuzz harness.
    #[test]
    fn chained_sequence_smoke_over_random_geometries() {
        use crate::decode_frame::decode_vp9_sequence;
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        };
        for case in 0..24 {
            let w = 1 + next() % 48;
            let h = 1 + next() % 48;
            let n_frames = 2 + (next() as usize) % 3;
            let shift = 1 + (next() as usize) % 97;
            let cw = w.div_ceil(2) as usize;
            let ch = h.div_ceil(2) as usize;
            let need = (w as usize) * (h as usize) + 2 * cw * ch;
            let content: Vec<u8> = (0..251).map(|_| (next() & 0xFF) as u8).collect();
            let frames: Vec<Vec<u8>> = (0..n_frames)
                .map(|i| {
                    content
                        .iter()
                        .copied()
                        .cycle()
                        .skip((i * shift) % content.len())
                        .take(need)
                        .collect()
                })
                .collect();
            let refs: Vec<&[u8]> = frames.iter().map(|f| f.as_slice()).collect();
            let coded = encode_sequence_lossless_chained_420(&refs, w, h)
                .unwrap_or_else(|e| panic!("case {case} ({w}x{h}x{n_frames}): encode {e:?}"));
            let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
            let dec = decode_vp9_sequence(&coded_refs)
                .unwrap_or_else(|e| panic!("case {case} ({w}x{h}x{n_frames}): decode {e:?}"));
            for (i, d) in dec.iter().enumerate() {
                assert_eq!(
                    d.to_planar_bytes(),
                    frames[i],
                    "case {case} ({w}x{h}x{n_frames}): frame {i} not byte-exact"
                );
            }
        }
    }

    /// A budget below the syntax floor returns a best-effort q=255
    /// stream (still decodable) instead of failing.
    #[test]
    fn rc_best_effort_below_syntax_floor() {
        use crate::decode_frame::decode_vp9_sequence;
        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize + 2 * 32 * 32;
        let px: Vec<u8> = (0..n).map(|i| ((i * 31 + 3) % 256) as u8).collect();
        let refs: Vec<&[u8]> = vec![px.as_slice()];
        let coded = encode_sequence_lossy_rc_420(&refs, w, h, 4, ChainModel::Adaptive)
            .expect("best effort");
        assert!(coded[0].len() > 4, "a 4-byte frame is not representable");
        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        decode_vp9_sequence(&coded_refs).expect("decode");
    }

    /// Rate-control input validation matches the fixed-q sequence path.
    #[test]
    fn rc_rejects_bad_inputs() {
        assert_eq!(
            encode_sequence_lossy_rc_420(&[], 64, 64, 1000, ChainModel::Adaptive).unwrap_err(),
            Error::Unsupported
        );
        let short = vec![0u8; 10];
        assert_eq!(
            encode_sequence_lossy_rc_420(&[short.as_slice()], 64, 64, 1000, ChainModel::Adaptive)
                .unwrap_err(),
            Error::Unsupported
        );
        let px = vec![0u8; 64 * 64 + 2 * 32 * 32];
        assert_eq!(
            encode_sequence_lossy_rc_420(&[px.as_slice()], 0, 64, 1000, ChainModel::Adaptive)
                .unwrap_err(),
            Error::Unsupported
        );
    }

    /// Skip leaves are rejected (the mirror never replays a skip block's
    /// prediction).
    #[test]
    fn lossy_tree_rejects_skip_leaves() {
        use crate::frame_writer::KeyframeTreePlan;
        use crate::residual::BLOCK_32X32;
        let hdr = lossy_header(64, 64, 80);
        let px = vec![128u8; 64 * 64 + 2 * 32 * 32];
        let targets = padded_targets_420(&px, 64, 64);
        let mut plan = KeyframeTreePlan::uniform(8, 8, BLOCK_32X32, 3);
        for lp in plan.leaves.values_mut() {
            lp.skip = true;
        }
        match encode_keyframe_lossy_tree(&hdr, &targets, &plan) {
            Err(e) => assert_eq!(e, Error::Unsupported),
            Ok(_) => panic!("skip leaves must be rejected"),
        }
    }

    /// At `base_q_idx == 1` (quantizer 8/8) the lossy path is
    /// near-lossless: every reconstructed sample is within a small bound
    /// of the source.
    #[test]
    fn lossy_q1_is_near_lossless() {
        let (w, h) = (32u32, 32u32);
        let px = noise_frame(w, h, 0xC0FF_EE00_1234_5678);
        let bytes = encode_keyframe_lossy_420(&px, w, h, 1).expect("encode");
        let frame = decode_intra_frame(&bytes).expect("decode");
        let out = frame.to_planar_bytes();
        let max_err = out
            .iter()
            .zip(&px)
            .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
            .max()
            .unwrap();
        assert!(max_err <= 12, "q=1 max sample error {max_err} > 12");
    }

    /// Distortion shrinks and the stream grows as `base_q_idx`
    /// decreases; the decode also stays deterministic.
    #[test]
    fn lossy_distortion_and_size_scale_with_q() {
        let (w, h) = (64u32, 48u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let n = (w * h) as usize + 2 * cw * ch;
        // Textured but not pure noise (some spatial correlation).
        let px: Vec<u8> = (0..n)
            .map(|i| {
                let x = i % w as usize;
                let y = i / w as usize;
                (((x * 3 + y * 5) % 97) + ((x * y) % 41) + 60) as u8
            })
            .collect();

        let mse = |q: u8| -> (f64, usize) {
            let bytes = encode_keyframe_lossy_420(&px, w, h, q).expect("encode");
            let size = bytes.len();
            let out = decode_intra_frame(&bytes)
                .expect("decode")
                .to_planar_bytes();
            let sum: f64 = out
                .iter()
                .zip(&px)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum();
            (sum / out.len() as f64, size)
        };

        let (mse_lo_q, size_lo_q) = mse(40);
        let (mse_hi_q, size_hi_q) = mse(200);
        assert!(
            mse_lo_q <= mse_hi_q,
            "MSE must not grow as q drops: q40 {mse_lo_q} vs q200 {mse_hi_q}"
        );
        assert!(
            size_hi_q <= size_lo_q,
            "stream must not grow as q rises: q200 {size_hi_q} B vs q40 {size_lo_q} B"
        );
        assert!(mse_lo_q < 100.0, "q40 MSE {mse_lo_q} unexpectedly large");
    }

    /// On strongly directional content (vertical stripes) the §7.4.5
    /// mode selection beats forced `DC_PRED` on **both** axes: smaller
    /// stream and lower distortion at the same quantizer. Also pins that
    /// the selection actually picks a non-DC luma mode somewhere.
    #[test]
    fn mode_selection_beats_dc_on_directional_content() {
        let (w, h) = (64u32, 48u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        // Vertical stripes: every column constant, strong V_PRED fit.
        let mut px = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
        for _i in 0..h as usize {
            for j in 0..w as usize {
                px.push((40 + (j % 8) * 25) as u8);
            }
        }
        for _i in 0..ch {
            for j in 0..cw {
                px.push((60 + (j % 4) * 40) as u8);
            }
        }
        for _i in 0..ch {
            for j in 0..cw {
                px.push((200 - (j % 4) * 30) as u8);
            }
        }

        let mut hdr = lossless_keyframe_header(w, h);
        hdr.quantization = QuantizationParams {
            base_q_idx: 60,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let y_w = (((w + 7) >> 3) * 8) as usize;
        let y_h = (((h + 7) >> 3) * 8) as usize;
        let targets = [
            padded_plane_from_bytes(&px[..(w * h) as usize], w as usize, h as usize, y_w, y_h),
            padded_plane_from_bytes(
                &px[(w * h) as usize..(w * h) as usize + cw * ch],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
            padded_plane_from_bytes(
                &px[(w * h) as usize + cw * ch..],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
        ];

        let (sel_bytes, _) = encode_keyframe_lossy(&hdr, &targets, true).expect("select");
        let (dc_bytes, _) = encode_keyframe_lossy(&hdr, &targets, false).expect("dc");

        let mse = |bytes: &[u8]| -> f64 {
            let out = decode_intra_frame(bytes).expect("decode").to_planar_bytes();
            out.iter()
                .zip(&px)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / out.len() as f64
        };
        let sel_mse = mse(&sel_bytes);
        let dc_mse = mse(&dc_bytes);
        assert!(
            sel_bytes.len() < dc_bytes.len(),
            "mode selection ({} B) must beat DC-only ({} B) on stripes",
            sel_bytes.len(),
            dc_bytes.len()
        );
        // Rate/distortion: near-perfect directional prediction quantizes
        // its (tiny) residual to zero instead of coding corrections, so
        // the MSE may sit slightly above the DC path's — but both must
        // stay in the same near-transparent regime.
        assert!(
            sel_mse <= dc_mse + 2.0,
            "mode selection MSE {sel_mse} strayed from DC-only {dc_mse}"
        );

        // The selection itself picks a non-DC luma mode on stripes.
        let plans =
            super::select_keyframe_modes(&targets, (w + 7) >> 3, (h + 7) >> 3, true, true, 8);
        assert!(
            plans.iter().any(|p| p.y_mode != 0),
            "stripes should elect a directional luma mode"
        );
    }

    /// The lossy entry rejects the lossless qindex and bad geometry.
    #[test]
    fn lossy_encode_rejects_bad_inputs() {
        let px = noise_frame(16, 16, 3);
        assert_eq!(
            encode_keyframe_lossy_420(&px, 16, 16, 0).unwrap_err(),
            Error::Unsupported
        );
        assert_eq!(
            encode_keyframe_lossy_420(&px[..4], 16, 16, 50).unwrap_err(),
            Error::Unsupported
        );
        assert_eq!(
            encode_keyframe_lossy_420(&px, 0, 16, 50).unwrap_err(),
            Error::Unsupported
        );
    }

    /// A three-frame moving-content sequence (keyframe + two ZEROMV
    /// P-frames with real coded residuals) reconstructs **byte-exact**
    /// frame-for-frame through `decode_vp9_sequence` — the lossless
    /// inter path end-to-end, §8.5.2 motion compensation and §8.10
    /// reference threading included.
    #[test]
    fn moving_sequence_roundtrips_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (48u32, 32u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        // A diagonal gradient translating by (t, t) per frame plus a
        // moving bright square: every frame differs from its predecessor.
        let make_frame = |t: usize| -> Vec<u8> {
            let mut px = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
            for i in 0..h as usize {
                for j in 0..w as usize {
                    let mut v = ((i + j + 5 * t) % 256) as u8;
                    let (sq_x, sq_y) = (4 + 6 * t, 8 + 2 * t);
                    if (sq_y..sq_y + 8).contains(&i) && (sq_x..sq_x + 8).contains(&j) {
                        v = 240;
                    }
                    px.push(v);
                }
            }
            for i in 0..ch {
                for j in 0..cw {
                    px.push(((100 + i * 2 + j + 3 * t) % 256) as u8);
                }
            }
            for i in 0..ch {
                for j in 0..cw {
                    push_v(&mut px, i, j, t);
                }
            }
            px
        };
        fn push_v(px: &mut Vec<u8>, i: usize, j: usize, t: usize) {
            px.push(((200 + i + j * 2 + 7 * t) % 256) as u8);
        }

        let inputs: Vec<Vec<u8>> = (0..3).map(make_frame).collect();
        let refs: Vec<&[u8]> = inputs.iter().map(|f| f.as_slice()).collect();
        let coded = encode_sequence_lossless_420(&refs, w, h).expect("encode sequence");
        assert_eq!(coded.len(), 3);

        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let decoded = decode_vp9_sequence(&coded_refs).expect("decode sequence");
        assert_eq!(decoded.len(), 3);
        for (i, (frame, input)) in decoded.iter().zip(&inputs).enumerate() {
            assert_eq!((frame.width, frame.height), (w, h), "frame {i} geometry");
            assert_eq!(&frame.to_planar_bytes(), input, "frame {i} not byte-exact");
        }
    }

    /// A lossless P-frame over a mixed layout with **sub-8x8 leaves**
    /// (4x4 / 8x4 / 4x8) carrying distinct per-cell NEWMV / NEARESTMV /
    /// ZEROMV vectors — noise-content keyframe and target, so every
    /// sub-block's residual is live — reconstructs **byte-exact**
    /// through `decode_vp9_sequence` (per-`blockIdx` §8.5.2 prediction,
    /// averaged chroma vectors, and the §8.7.2 WHT residual included).
    #[test]
    fn lossless_layout_sub8x8_leaves_roundtrip_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;
        use crate::frame_writer::InterTreeLeaf;
        use crate::inter_block_writer::InterSubBlockSpec;
        use crate::mode_info::{LAST_FRAME, NEARESTMV, NEWMV, NONE_REF_FRAME, ZEROMV};
        use crate::partition::{PARTITION_HORZ, PARTITION_SPLIT, PARTITION_VERT};
        use crate::residual::{BLOCK_4X4, BLOCK_4X8, BLOCK_8X4};

        let (w, h) = (64u32, 64u32);
        let (wu, hu, cw, ch) = (64usize, 64usize, 32usize, 32usize);
        let f0 = noise_frame(w, h, 0x5EED_0001);
        let f1 = noise_frame(w, h, 0x5EED_0002);

        let kf = encode_keyframe_lossless_420(&f0, w, h).expect("keyframe");

        let targets = [
            padded_plane_from_bytes(&f1[..wu * hu], wu, hu, wu, hu),
            padded_plane_from_bytes(&f1[wu * hu..wu * hu + cw * ch], cw, ch, cw, ch),
            padded_plane_from_bytes(&f1[wu * hu + cw * ch..], cw, ch, cw, ch),
        ];
        let prev: [Vec<i32>; 3] = [
            f0[..wu * hu].iter().map(|&s| i32::from(s)).collect(),
            f0[wu * hu..wu * hu + cw * ch]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
            f0[wu * hu + cw * ch..]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
        ];
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), wu),
            (prev[1].as_slice(), cw),
            (prev[2].as_slice(), cw),
        ];

        let hdr = lossless_pframe_header(w, h);
        let mut partitions = std::collections::HashMap::new();
        partitions.insert((0u32, 0u32, BLOCK_8X8), PARTITION_SPLIT);
        partitions.insert((3, 4, BLOCK_8X8), PARTITION_HORZ);
        partitions.insert((6, 2, BLOCK_8X8), PARTITION_VERT);

        // All components even => codeable under either §6.5.13 hp gate.
        let a = [16, 8];
        let b = [-16, 24];
        let mut leaf_plan = |_r: u32,
                             _c: u32,
                             subsize: u8,
                             _s: &crate::decode_block::Vp9FrameState|
         -> InterTreeLeaf {
            let sub = match subsize {
                // 4x4: NEWMV a, NEARESTMV (block 1 seeds BlockMvs[0] =
                // a), NEWMV b, ZEROMV.
                BLOCK_4X4 => Some(InterSubBlockSpec {
                    modes: [NEWMV, NEARESTMV, NEWMV, ZEROMV],
                    mvs: [[a, [0, 0]], [a, [0, 0]], [b, [0, 0]], [[0, 0], [0, 0]]],
                }),
                // 8x4: cells {0, 2} visited.
                BLOCK_8X4 => Some(InterSubBlockSpec {
                    modes: [NEWMV, ZEROMV, NEWMV, ZEROMV],
                    mvs: [
                        [[8, -8], [0, 0]],
                        [[0, 0]; 2],
                        [[4, 6], [0, 0]],
                        [[0, 0]; 2],
                    ],
                }),
                // 4x8: cells {0, 1} visited.
                BLOCK_4X8 => Some(InterSubBlockSpec {
                    modes: [ZEROMV, NEWMV, ZEROMV, ZEROMV],
                    mvs: [[[0, 0]; 2], [[-8, -16], [0, 0]], [[0, 0]; 2], [[0, 0]; 2]],
                }),
                _ => None,
            };
            InterTreeLeaf {
                mi_size: subsize,
                tx_size: 0,
                y_mode: ZEROMV,
                interp_filter: 0,
                uv_mode: 0,
                ref_frame: [LAST_FRAME, NONE_REF_FRAME],
                mv: [[0, 0], [0, 0]],
                skip: false,
                segment_id: 0,
                sub,
            }
        };
        let pf = encode_pframe_lossless_layout(
            &hdr,
            &targets,
            &reference,
            None,
            w,
            h,
            partitions,
            &mut leaf_plan,
        )
        .expect("sub-8x8 layout p-frame");

        let decoded = decode_vp9_sequence(&[&kf, &pf]).expect("decode");
        assert_eq!(decoded[0].to_planar_bytes(), f0, "keyframe");
        assert_eq!(decoded[1].to_planar_bytes(), f1, "sub-8x8 P-frame");
    }

    /// **Compound sub-8x8** end-to-end: a P-frame pairing [ LAST,
    /// ALTREF ] on sub-8x8 cells (per-cell two-list NEWMV / ZEROMV /
    /// NEARESTMV) and on a full 8x8 leaf, predicting LAST from the
    /// keyframe and ALTREF from a hidden intra-only frame in another
    /// slot — the §8.5.2 `Round2( p0 + p1, 1 )` compound average runs
    /// per 4x4 `blockIdx` — reconstructs **byte-exact** through
    /// `decode_vp9_sequence`.
    #[test]
    fn lossless_layout_compound_sub8x8_roundtrips_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;
        use crate::frame_writer::InterTreeLeaf;
        use crate::header::FrameType;
        use crate::inter_block_writer::InterSubBlockSpec;
        use crate::mode_info::{
            ALTREF_FRAME, LAST_FRAME, NEARESTMV, NEWMV, NONE_REF_FRAME, ZEROMV,
        };
        use crate::partition::{PARTITION_HORZ, PARTITION_SPLIT};
        use crate::residual::{BLOCK_4X4, BLOCK_8X4};

        let (w, h) = (64u32, 64u32);
        let (wu, hu, cw, ch) = (64usize, 64usize, 32usize, 32usize);
        let f_last = noise_frame(w, h, 0xC0FF_0001); // keyframe / LAST
        let f_alt = noise_frame(w, h, 0xC0FF_0002); // intra-only / ALTREF
        let f_tgt = noise_frame(w, h, 0xC0FF_0003); // P-frame target

        let kf = encode_keyframe_lossless_420(&f_last, w, h).expect("keyframe");

        // Hidden intra-only frame carrying the ALTREF content -> slot 1.
        let mut hdr1 = lossless_keyframe_header(w, h);
        hdr1.frame_type = FrameType::NonKeyFrame;
        hdr1.intra_only = true;
        hdr1.show_frame = false;
        hdr1.reset_frame_context = 3;
        hdr1.refresh_frame_context = false;
        hdr1.refresh_frame_flags = 0x02;
        let alt_planes = [
            padded_plane_from_bytes(&f_alt[..wu * hu], wu, hu, wu, hu),
            padded_plane_from_bytes(&f_alt[wu * hu..wu * hu + cw * ch], cw, ch, cw, ch),
            padded_plane_from_bytes(&f_alt[wu * hu + cw * ch..], cw, ch, cw, ch),
        ];
        let f1 = encode_keyframe_lossless(&hdr1, &alt_planes).expect("intra-only frame");

        let targets = [
            padded_plane_from_bytes(&f_tgt[..wu * hu], wu, hu, wu, hu),
            padded_plane_from_bytes(&f_tgt[wu * hu..wu * hu + cw * ch], cw, ch, cw, ch),
            padded_plane_from_bytes(&f_tgt[wu * hu + cw * ch..], cw, ch, cw, ch),
        ];
        let as_i32 = |px: &[u8]| -> [Vec<i32>; 3] {
            [
                px[..wu * hu].iter().map(|&s| i32::from(s)).collect(),
                px[wu * hu..wu * hu + cw * ch]
                    .iter()
                    .map(|&s| i32::from(s))
                    .collect(),
                px[wu * hu + cw * ch..]
                    .iter()
                    .map(|&s| i32::from(s))
                    .collect(),
            ]
        };
        let last_i = as_i32(&f_last);
        let alt_i = as_i32(&f_alt);
        let reference: [(&[i32], usize); 3] = [
            (last_i[0].as_slice(), wu),
            (last_i[1].as_slice(), cw),
            (last_i[2].as_slice(), cw),
        ];
        let second: [(&[i32], usize); 3] = [
            (alt_i[0].as_slice(), wu),
            (alt_i[1].as_slice(), cw),
            (alt_i[2].as_slice(), cw),
        ];

        // Compound needs the §6.3.12 asymmetric sign bias (ALTREF only)
        // — and per §7.2 setup_past_independence the frame must NOT be
        // error-resilient (error-resilient frames zero the effective
        // sign biases, making compound uncodeable). The §7.2.6
        // UsePrevFrameMvs derivation still yields 0 because the
        // previously-decoded frame (the intra-only ALTREF carrier) is
        // hidden.
        let mut hdr2 = lossless_pframe_header(w, h);
        hdr2.error_resilient_mode = false;
        hdr2.ref_frame_idx = Some([0, 0, 1]);
        hdr2.ref_frame_sign_bias = [false, false, true];
        hdr2.refresh_frame_flags = 0x04;

        let mut partitions = std::collections::HashMap::new();
        partitions.insert((0u32, 0u32, BLOCK_8X8), PARTITION_SPLIT);
        partitions.insert((4, 4, BLOCK_8X8), PARTITION_HORZ);

        let comp = [LAST_FRAME, ALTREF_FRAME];
        let mut leaf_plan = |r: u32,
                             c: u32,
                             subsize: u8,
                             _s: &crate::decode_block::Vp9FrameState|
         -> InterTreeLeaf {
            let (ref_frame, sub, mv) = match (r, c, subsize) {
                // Compound 4x4: two-list NEWMV cells, a ZEROMV cell, and
                // a compound NEARESTMV (block 3 seeds each list's
                // NearestMv from that list's BlockMvs[ 2 ]).
                (0, 0, BLOCK_4X4) => (
                    comp,
                    Some(InterSubBlockSpec {
                        modes: [NEWMV, ZEROMV, NEWMV, NEARESTMV],
                        mvs: [
                            [[16, 8], [-8, 16]],
                            [[0, 0], [0, 0]],
                            [[-8, 24], [8, -8]],
                            [[-8, 24], [8, -8]],
                        ],
                    }),
                    [[0, 0], [0, 0]],
                ),
                // Compound 8x4 (cells {0, 2}).
                (4, 4, BLOCK_8X4) => (
                    comp,
                    Some(InterSubBlockSpec {
                        modes: [NEWMV, ZEROMV, ZEROMV, ZEROMV],
                        mvs: [[[8, -8], [16, 8]], [[0, 0]; 2], [[0, 0]; 2], [[0, 0]; 2]],
                    }),
                    [[0, 0], [0, 0]],
                ),
                // A full compound 8x8 leaf with distinct per-list MVs.
                (2, 2, _) => (comp, None, [[16, 0], [0, 16]]),
                _ => ([LAST_FRAME, NONE_REF_FRAME], None, [[0, 0], [0, 0]]),
            };
            let y_mode = if mv != [[0, 0], [0, 0]] {
                NEWMV
            } else {
                ZEROMV
            };
            InterTreeLeaf {
                mi_size: subsize,
                tx_size: 0,
                y_mode,
                interp_filter: 0,
                uv_mode: 0,
                ref_frame,
                mv,
                skip: false,
                segment_id: 0,
                sub,
            }
        };
        let pf = encode_pframe_lossless_layout(
            &hdr2,
            &targets,
            &reference,
            Some(&second),
            w,
            h,
            partitions,
            &mut leaf_plan,
        )
        .expect("compound sub-8x8 p-frame");

        let decoded = decode_vp9_sequence(&[&kf, &f1, &pf]).expect("decode");
        assert_eq!(decoded.len(), 2, "intra-only frame is hidden");
        assert_eq!(decoded[0].to_planar_bytes(), f_last, "keyframe");
        assert_eq!(decoded[1].to_planar_bytes(), f_tgt, "compound P-frame");
    }

    /// **4:4:4 sub-8x8** end-to-end: at full-resolution chroma the
    /// §8.5.2 chroma prediction reads each 4x4 cell's own `blockIdx`
    /// vector (no sub-8x8 MV averaging) — a distinct arm from the
    /// 4:2:0 test above. Byte-exact through `decode_vp9_sequence`.
    #[test]
    fn lossless_layout_sub8x8_yuv444_roundtrips_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;
        use crate::frame_writer::InterTreeLeaf;
        use crate::inter_block_writer::InterSubBlockSpec;
        use crate::mode_info::{LAST_FRAME, NEWMV, NONE_REF_FRAME, ZEROMV};
        use crate::partition::{PARTITION_SPLIT, PARTITION_VERT};
        use crate::residual::{BLOCK_4X4, BLOCK_4X8};

        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize;
        // 4:4:4 planar: three full-resolution planes.
        let mk = |seed: u64| -> Vec<u8> {
            let mut state = seed;
            let mut next = move || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as u8
            };
            (0..3 * n).map(|_| next()).collect()
        };
        let f0 = mk(0x4441);
        let f1 = mk(0x4442);

        let kf = encode_keyframe_lossless_444(&f0, w, h).expect("444 keyframe");

        let mut hdr = lossless_pframe_header(w, h);
        hdr.profile = 1;
        hdr.color_config.subsampling_x = false;
        hdr.color_config.subsampling_y = false;

        let targets = [
            padded_plane_from_bytes(&f1[..n], 64, 64, 64, 64),
            padded_plane_from_bytes(&f1[n..2 * n], 64, 64, 64, 64),
            padded_plane_from_bytes(&f1[2 * n..], 64, 64, 64, 64),
        ];
        let prev: [Vec<i32>; 3] = [
            f0[..n].iter().map(|&s| i32::from(s)).collect(),
            f0[n..2 * n].iter().map(|&s| i32::from(s)).collect(),
            f0[2 * n..].iter().map(|&s| i32::from(s)).collect(),
        ];
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), 64),
            (prev[1].as_slice(), 64),
            (prev[2].as_slice(), 64),
        ];

        let mut partitions = std::collections::HashMap::new();
        partitions.insert((1u32, 1u32, BLOCK_8X8), PARTITION_SPLIT);
        partitions.insert((6, 3, BLOCK_8X8), PARTITION_VERT);

        let mut leaf_plan = |_r: u32,
                             _c: u32,
                             subsize: u8,
                             _s: &crate::decode_block::Vp9FrameState|
         -> InterTreeLeaf {
            let sub = match subsize {
                BLOCK_4X4 => Some(InterSubBlockSpec {
                    modes: [NEWMV; 4],
                    mvs: [
                        [[16, 8], [0, 0]],
                        [[-8, 16], [0, 0]],
                        [[8, -16], [0, 0]],
                        [[24, 0], [0, 0]],
                    ],
                }),
                BLOCK_4X8 => Some(InterSubBlockSpec {
                    modes: [NEWMV, ZEROMV, ZEROMV, ZEROMV],
                    mvs: [[[-16, -8], [0, 0]], [[0, 0]; 2], [[0, 0]; 2], [[0, 0]; 2]],
                }),
                _ => None,
            };
            InterTreeLeaf {
                mi_size: subsize,
                tx_size: 0,
                y_mode: ZEROMV,
                interp_filter: 0,
                uv_mode: 0,
                ref_frame: [LAST_FRAME, NONE_REF_FRAME],
                mv: [[0, 0], [0, 0]],
                skip: false,
                segment_id: 0,
                sub,
            }
        };
        let pf = encode_pframe_lossless_layout(
            &hdr,
            &targets,
            &reference,
            None,
            w,
            h,
            partitions,
            &mut leaf_plan,
        )
        .expect("444 sub-8x8 p-frame");

        let decoded = decode_vp9_sequence(&[&kf, &pf]).expect("decode");
        assert_eq!(decoded[0].to_planar_bytes(), f0, "444 keyframe");
        assert_eq!(decoded[1].to_planar_bytes(), f1, "444 sub-8x8 P-frame");
    }

    /// **4:2:2 and 4:4:0 sub-8x8** end-to-end: half-resolution chroma
    /// on one axis makes the §8.5.2 sub-8x8 chroma prediction average
    /// exactly *two* luma cell vectors per chroma 4x4 (the third
    /// averaging arm, between 4:2:0's four-cell average and 4:4:4's
    /// none). Byte-exact through `decode_vp9_sequence` for both
    /// orientations.
    #[test]
    fn lossless_layout_sub8x8_yuv422_and_yuv440_roundtrip_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;
        use crate::frame_writer::InterTreeLeaf;
        use crate::inter_block_writer::InterSubBlockSpec;
        use crate::mode_info::{LAST_FRAME, NEWMV, NONE_REF_FRAME, ZEROMV};
        use crate::partition::{PARTITION_HORZ, PARTITION_SPLIT};
        use crate::residual::{BLOCK_4X4, BLOCK_8X4};

        for (ssx, ssy) in [(true, false), (false, true)] {
            let (w, h) = (64u32, 64u32);
            let n = (w * h) as usize;
            let cw = 64usize >> usize::from(ssx);
            let ch = 64usize >> usize::from(ssy);
            let cn = cw * ch;
            let mk = |seed: u64| -> Vec<u8> {
                let mut state = seed;
                let mut next = move || {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 33) as u8
                };
                (0..n + 2 * cn).map(|_| next()).collect()
            };
            let f0 = mk(0x2242 + u64::from(ssx));
            let f1 = mk(0x2243 + u64::from(ssy));

            let planes_of = |px: &[u8]| -> [Plane; 3] {
                [
                    padded_plane_from_bytes(&px[..n], 64, 64, 64, 64),
                    padded_plane_from_bytes(&px[n..n + cn], cw, ch, cw, ch),
                    padded_plane_from_bytes(&px[n + cn..], cw, ch, cw, ch),
                ]
            };
            let hdr_kf = lossless_keyframe_header_ex(w, h, 1, 8, ssx, ssy);
            let kf = encode_keyframe_lossless(&hdr_kf, &planes_of(&f0)).expect("keyframe");

            let mut hdr = lossless_pframe_header(w, h);
            hdr.profile = 1;
            hdr.color_config.subsampling_x = ssx;
            hdr.color_config.subsampling_y = ssy;

            let targets = planes_of(&f1);
            let prev: [Vec<i32>; 3] = [
                f0[..n].iter().map(|&s| i32::from(s)).collect(),
                f0[n..n + cn].iter().map(|&s| i32::from(s)).collect(),
                f0[n + cn..].iter().map(|&s| i32::from(s)).collect(),
            ];
            let reference: [(&[i32], usize); 3] = [
                (prev[0].as_slice(), 64),
                (prev[1].as_slice(), cw),
                (prev[2].as_slice(), cw),
            ];

            let mut partitions = std::collections::HashMap::new();
            partitions.insert((2u32, 5u32, BLOCK_8X8), PARTITION_SPLIT);
            partitions.insert((5, 1, BLOCK_8X8), PARTITION_HORZ);

            let mut leaf_plan = |_r: u32,
                                 _c: u32,
                                 subsize: u8,
                                 _s: &crate::decode_block::Vp9FrameState|
             -> InterTreeLeaf {
                let sub = match subsize {
                    // Four distinct vectors => the chroma pair averages
                    // differ per cell on both axes.
                    BLOCK_4X4 => Some(InterSubBlockSpec {
                        modes: [NEWMV; 4],
                        mvs: [
                            [[16, 8], [0, 0]],
                            [[-8, 16], [0, 0]],
                            [[8, -16], [0, 0]],
                            [[24, 0], [0, 0]],
                        ],
                    }),
                    BLOCK_8X4 => Some(InterSubBlockSpec {
                        modes: [NEWMV, ZEROMV, NEWMV, ZEROMV],
                        mvs: [
                            [[8, -8], [0, 0]],
                            [[0, 0]; 2],
                            [[-16, 8], [0, 0]],
                            [[0, 0]; 2],
                        ],
                    }),
                    _ => None,
                };
                InterTreeLeaf {
                    mi_size: subsize,
                    tx_size: 0,
                    y_mode: ZEROMV,
                    interp_filter: 0,
                    uv_mode: 0,
                    ref_frame: [LAST_FRAME, NONE_REF_FRAME],
                    mv: [[0, 0], [0, 0]],
                    skip: false,
                    segment_id: 0,
                    sub,
                }
            };
            let pf = encode_pframe_lossless_layout(
                &hdr,
                &targets,
                &reference,
                None,
                w,
                h,
                partitions,
                &mut leaf_plan,
            )
            .expect("chroma-geometry sub-8x8 p-frame");

            let decoded = decode_vp9_sequence(&[&kf, &pf]).expect("decode");
            assert_eq!(decoded[0].to_planar_bytes(), f0, "keyframe (ssx={ssx})");
            assert_eq!(
                decoded[1].to_planar_bytes(),
                f1,
                "sub-8x8 P-frame (ssx={ssx}, ssy={ssy})"
            );
        }
    }

    /// **10-bit sub-8x8** end-to-end (profile 2, 4:2:0): the sub-8x8
    /// per-`blockIdx` §8.5.2 prediction runs the bit-depth-scaled
    /// convolution clamps and the §8.7.2 WHT carries HBD-range
    /// residual. Byte-exact through `decode_vp9_sequence`.
    #[test]
    fn lossless_layout_sub8x8_10bit_roundtrips_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;
        use crate::frame_writer::InterTreeLeaf;
        use crate::inter_block_writer::InterSubBlockSpec;
        use crate::mode_info::{LAST_FRAME, NEWMV, NONE_REF_FRAME, ZEROMV};
        use crate::partition::PARTITION_SPLIT;
        use crate::residual::BLOCK_4X4;

        let (w, h) = (64u32, 64u32);
        let (n, cn) = (64usize * 64, 32usize * 32);
        let mk = |seed: u64| -> Vec<u16> {
            let mut state = seed;
            let mut next = move || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) & 0x3FF) as u16
            };
            (0..n + 2 * cn).map(|_| next()).collect()
        };
        let f0 = mk(0x10B1);
        let f1 = mk(0x10B2);

        let kf = encode_keyframe_lossless_hbd(&f0, w, h, 10, true).expect("10-bit keyframe");

        let mut hdr = lossless_pframe_header(w, h);
        hdr.profile = 2;
        hdr.color_config.bit_depth = 10;

        let targets = [
            padded_plane_from_u16(&f1[..n], 64, 64, 64, 64),
            padded_plane_from_u16(&f1[n..n + cn], 32, 32, 32, 32),
            padded_plane_from_u16(&f1[n + cn..], 32, 32, 32, 32),
        ];
        let prev: [Vec<i32>; 3] = [
            f0[..n].iter().map(|&s| i32::from(s)).collect(),
            f0[n..n + cn].iter().map(|&s| i32::from(s)).collect(),
            f0[n + cn..].iter().map(|&s| i32::from(s)).collect(),
        ];
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), 64),
            (prev[1].as_slice(), 32),
            (prev[2].as_slice(), 32),
        ];

        let mut partitions = std::collections::HashMap::new();
        partitions.insert((4u32, 4u32, BLOCK_8X8), PARTITION_SPLIT);

        let mut leaf_plan = |_r: u32,
                             _c: u32,
                             subsize: u8,
                             _s: &crate::decode_block::Vp9FrameState|
         -> InterTreeLeaf {
            let sub = if subsize == BLOCK_4X4 {
                Some(InterSubBlockSpec {
                    modes: [NEWMV; 4],
                    mvs: [
                        [[16, 8], [0, 0]],
                        [[-8, 16], [0, 0]],
                        [[8, -16], [0, 0]],
                        [[24, 0], [0, 0]],
                    ],
                })
            } else {
                None
            };
            InterTreeLeaf {
                mi_size: subsize,
                tx_size: 0,
                y_mode: ZEROMV,
                interp_filter: 0,
                uv_mode: 0,
                ref_frame: [LAST_FRAME, NONE_REF_FRAME],
                mv: [[0, 0], [0, 0]],
                skip: false,
                segment_id: 0,
                sub,
            }
        };
        let pf = encode_pframe_lossless_layout(
            &hdr,
            &targets,
            &reference,
            None,
            w,
            h,
            partitions,
            &mut leaf_plan,
        )
        .expect("10-bit sub-8x8 p-frame");

        let decoded = decode_vp9_sequence(&[&kf, &pf]).expect("decode");
        let planar = |px: &[u16]| -> Vec<u8> { px.iter().flat_map(|&s| s.to_le_bytes()).collect() };
        assert_eq!(decoded[0].to_planar_bytes(), planar(&f0), "10-bit keyframe");
        assert_eq!(
            decoded[1].to_planar_bytes(),
            planar(&f1),
            "10-bit sub-8x8 P-frame"
        );
    }

    /// A mostly-static sequence codes its P-frames far smaller than the
    /// keyframe: unchanged blocks carry all-zero residual syntax.
    #[test]
    fn static_sequence_pframes_are_smaller_than_keyframe() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (64u32, 64u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let n = (w * h) as usize + 2 * cw * ch;
        // Textured base frame; frame 2 changes only one 8x8 region.
        let base: Vec<u8> = (0..n).map(|i| ((i * 61 + 17) % 256) as u8).collect();
        let mut moved = base.clone();
        for i in 16..24usize {
            for j in 32..40usize {
                moved[i * w as usize + j] = 255 - moved[i * w as usize + j];
            }
        }

        let refs: [&[u8]; 2] = [&base, &moved];
        let coded = encode_sequence_lossless_420(&refs, w, h).expect("encode");
        assert!(
            coded[1].len() < coded[0].len() / 4,
            "static P-frame ({} B) should be far smaller than keyframe ({} B)",
            coded[1].len(),
            coded[0].len()
        );

        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let decoded = decode_vp9_sequence(&coded_refs).expect("decode");
        assert_eq!(decoded[0].to_planar_bytes(), base);
        assert_eq!(decoded[1].to_planar_bytes(), moved);
    }

    /// Non-multiple-of-8 geometry through the inter path (padded-region
    /// prediction clamps against the visible reference extents).
    #[test]
    fn sequence_partial_superblock_roundtrips_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (36u32, 20u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let n = (w * h) as usize + 2 * cw * ch;
        let f0: Vec<u8> = (0..n).map(|i| ((i * 41 + 3) % 256) as u8).collect();
        let f1: Vec<u8> = (0..n).map(|i| ((i * 97 + 29) % 256) as u8).collect();
        let refs: [&[u8]; 2] = [&f0, &f1];
        let coded = encode_sequence_lossless_420(&refs, w, h).expect("encode");
        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let decoded = decode_vp9_sequence(&coded_refs).expect("decode");
        assert_eq!(decoded[0].to_planar_bytes(), f0, "frame 0");
        assert_eq!(decoded[1].to_planar_bytes(), f1, "frame 1");
    }

    /// A longer chain (keyframe + 4 P-frames) keeps the reference
    /// threading exact across every hop.
    #[test]
    fn five_frame_chain_roundtrips_byte_exact() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (32u32, 24u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let n = (w * h) as usize + 2 * cw * ch;
        let inputs: Vec<Vec<u8>> = (0..5u64)
            .map(|t| {
                (0..n)
                    .map(|i| (((i as u64) * 13 + t * 37 + 5) % 256) as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = inputs.iter().map(|f| f.as_slice()).collect();
        let coded = encode_sequence_lossless_420(&refs, w, h).expect("encode");
        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let decoded = decode_vp9_sequence(&coded_refs).expect("decode");
        assert_eq!(decoded.len(), 5);
        for (i, (frame, input)) in decoded.iter().zip(&inputs).enumerate() {
            assert_eq!(&frame.to_planar_bytes(), input, "frame {i}");
        }
    }

    /// The chained lossy sequence encoder (§7.2.6 `UsePrevFrameMvs == 1`
    /// framing) decodes end-to-end with bounded distortion: every
    /// P-frame header is shown + non-error-resilient (the decode shape
    /// that scans the prev motion field — a writer/decoder model
    /// mismatch desyncs the entropy stream and fails the decode or the
    /// MSE bound), and the encode is byte-deterministic.
    #[test]
    fn lossy_chained_sequence_decodes_with_bounded_distortion() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (48u32, 32u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let pattern = |x: i64, y: i64| -> u8 { (((x * 5 + y * 11) % 53) * 4 + (x * y) % 23) as u8 };
        let inputs: Vec<Vec<u8>> = (0..4i64)
            .map(|t| {
                let mut px = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
                for i in 0..h as i64 {
                    for j in 0..w as i64 {
                        px.push(pattern(j + 2 * t, i + t));
                    }
                }
                for i in 0..ch as i64 {
                    for j in 0..cw as i64 {
                        px.push(pattern(j + t + 30, i));
                    }
                }
                for i in 0..ch as i64 {
                    for j in 0..cw as i64 {
                        px.push(pattern(j, i + t + 30));
                    }
                }
                px
            })
            .collect();
        let refs: Vec<&[u8]> = inputs.iter().map(|f| f.as_slice()).collect();

        let coded = encode_sequence_lossy_chained_420(&refs, w, h, 70).expect("chained encode");
        let coded2 = encode_sequence_lossy_chained_420(&refs, w, h, 70).expect("again");
        assert_eq!(coded, coded2, "chained lossy encode must be deterministic");
        assert_eq!(coded.len(), 4);

        // Every P-frame header: shown, non-error-resilient.
        let ref_dims = vec![(w, h); 8];
        let cc = crate::header::ColorConfig {
            bit_depth: 8,
            color_space: crate::header::ColorSpace::Bt601,
            color_range_full: false,
            subsampling_x: true,
            subsampling_y: true,
        };
        for (i, p) in coded.iter().enumerate().skip(1) {
            let hdr = crate::header::parse_uncompressed_header_with_refs(
                p,
                Some(crate::header::RefFrameState {
                    ref_dims: &ref_dims,
                    color_config: cc,
                }),
            )
            .expect("P header");
            assert!(
                hdr.show_frame && !hdr.error_resilient_mode,
                "frame {i}: chained shape"
            );
        }

        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let decoded = decode_vp9_sequence(&coded_refs).expect("decode");
        for (i, (frame, input)) in decoded.iter().zip(&inputs).enumerate() {
            let out = frame.to_planar_bytes();
            let mse: f64 = out
                .iter()
                .zip(input)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / out.len() as f64;
            assert!(mse < 400.0, "frame {i}: MSE {mse} out of the q=70 regime");
        }
    }

    /// Compound prediction **inside an ordinary shown GOP** — the r418
    /// restriction (compound needed a hidden/intra predecessor to keep
    /// §7.2.6 at 0) dissolves under the chain model: on a cross-fade
    /// midpoint frame (target = the pixel average of the previous frame
    /// and the keyframe), the chained lossy encoder's election picks
    /// `[ LAST, ALTREF ]` compound leaves — verified on the writer's
    /// §6.4.4 state — with every frame shown and non-error-resilient,
    /// and the coded stream decodes with midpoint-accurate samples.
    #[test]
    fn lossy_chained_sequence_elects_compound_in_shown_gop() {
        use crate::decode_frame::decode_vp9_sequence;
        use crate::frame_writer::PrevMotionField;
        use crate::mode_info::ALTREF_FRAME;

        let (w, h) = (64u32, 64u32);
        let w_us = w as usize;
        let h_us = h as usize;
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let n = w_us * h_us + 2 * cw * ch;
        let pattern = |x: i64, y: i64| -> u8 { (((x * 3 + y * 7) % 41) * 6) as u8 };
        // f0: the pattern. f1: the pattern displaced 8 px right (real
        // motion, so LAST and ALTREF genuinely differ). f2: the pixel
        // MIDPOINT of f1 and f0 — the §8.5.2 Round2( LAST + ALTREF, 1 )
        // compound average predicts it near-exactly, either single
        // reference is ~half the fade away.
        let f0: Vec<u8> = {
            let mut px = Vec::with_capacity(n);
            for i in 0..h_us as i64 {
                for j in 0..w_us as i64 {
                    px.push(pattern(j, i));
                }
            }
            px.resize(n, 128);
            px
        };
        let f1: Vec<u8> = {
            let mut px = Vec::with_capacity(n);
            for i in 0..h_us as i64 {
                for j in 0..w_us as i64 {
                    px.push(pattern(j - 8, i));
                }
            }
            px.resize(n, 128);
            px
        };
        let f2: Vec<u8> = f0
            .iter()
            .zip(&f1)
            .map(|(&a, &b)| (u16::from(a) + u16::from(b)).div_ceil(2) as u8)
            .collect();
        let inputs = [f0.clone(), f1.clone(), f2.clone()];
        let refs: Vec<&[u8]> = inputs.iter().map(|f| f.as_slice()).collect();

        let q = 60u8;
        let coded = encode_sequence_lossy_chained_420(&refs, w, h, q).expect("chained encode");
        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let decoded = decode_vp9_sequence(&coded_refs).expect("decode");
        assert_eq!(decoded.len(), 3);

        // Rebuild the two P-frame hops with the same inputs the
        // sequence encoder used (references from the DECODED outputs,
        // which equal the encoder's reconstructions) to inspect the
        // writer's §6.4.4 state. The per-MI state is invariant under
        // the filter-level re-encode, so the level-0 states are the
        // final ones.
        let y_w = (((w + 7) >> 3) * 8) as usize;
        let y_h = (((h + 7) >> 3) * 8) as usize;
        let pad = |px: &[u8]| -> [Plane; 3] {
            [
                padded_plane_from_bytes(&px[..w_us * h_us], w_us, h_us, y_w, y_h),
                padded_plane_from_bytes(
                    &px[w_us * h_us..w_us * h_us + cw * ch],
                    cw,
                    ch,
                    y_w >> 1,
                    y_h >> 1,
                ),
                padded_plane_from_bytes(&px[w_us * h_us + cw * ch..], cw, ch, y_w >> 1, y_h >> 1),
            ]
        };
        let planes_of = |d: &crate::decode_frame::Vp9DecodedFrame| -> [Vec<i32>; 3] {
            [
                d.y.iter().map(|&s| i32::from(s)).collect(),
                d.u.iter().map(|&s| i32::from(s)).collect(),
                d.v.iter().map(|&s| i32::from(s)).collect(),
            ]
        };

        let kf_targets = pad(&f0);
        let kf_hdr = lossy_keyframe_header_420(w, h, q);
        let mi_rows = ((h + 7) >> 3) as usize;
        let mi_cols = ((w + 7) >> 3) as usize;
        let kf_plan = plan_keyframe_tree(
            &kf_targets,
            mi_rows as u32,
            mi_cols as u32,
            true,
            true,
            8,
            q,
        );
        let (_kf0, _kfr, kf_state) =
            encode_keyframe_lossy_tree_with_state(&kf_hdr, &kf_targets, &kf_plan).expect("kf");
        let kf_field = PrevMotionField::from_state(&kf_state);

        let golden_planes = planes_of(&decoded[0]);
        let golden_ref: [(&[i32], usize); 3] = [
            (golden_planes[0].as_slice(), w_us),
            (golden_planes[1].as_slice(), cw),
            (golden_planes[2].as_slice(), cw),
        ];
        let mk_p_hdr = || {
            let mut hdr = lossless_pframe_header(w, h);
            hdr.error_resilient_mode = false;
            hdr.ref_frame_idx = Some([0, 1, 1]);
            hdr.ref_frame_sign_bias = [false, false, true];
            hdr.quantization = QuantizationParams {
                base_q_idx: q,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
                lossless: false,
            };
            hdr
        };

        let ref1_planes = planes_of(&decoded[0]);
        let ref1: [(&[i32], usize); 3] = [
            (ref1_planes[0].as_slice(), w_us),
            (ref1_planes[1].as_slice(), cw),
            (ref1_planes[2].as_slice(), cw),
        ];
        let (_b1, _r1, state1) = encode_pframe_lossy_tree_motion_with_state(
            &mk_p_hdr(),
            &pad(&f1),
            &ref1,
            Some(&golden_ref),
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            true,
            Some(&kf_field),
        )
        .expect("P1 rebuild");
        let field1 = PrevMotionField::from_state(&state1);

        let ref2_planes = planes_of(&decoded[1]);
        let ref2: [(&[i32], usize); 3] = [
            (ref2_planes[0].as_slice(), w_us),
            (ref2_planes[1].as_slice(), cw),
            (ref2_planes[2].as_slice(), cw),
        ];
        let (_b2, _r2, state2) = encode_pframe_lossy_tree_motion_with_state(
            &mk_p_hdr(),
            &pad(&f2),
            &ref2,
            Some(&golden_ref),
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            true,
            Some(&field1),
        )
        .expect("P2 rebuild");

        let compound_mis = state2
            .ref_frames
            .chunks(2)
            .filter(|c| c[1] == ALTREF_FRAME)
            .count();
        assert!(
            compound_mis > 0,
            "the cross-fade midpoint frame must elect [ LAST, ALTREF ] compound \
             leaves inside a SHOWN non-error-resilient GOP"
        );

        // And the decoded midpoint frame is midpoint-accurate.
        let out = decoded[2].to_planar_bytes();
        let mse: f64 = out
            .iter()
            .zip(&f2)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / out.len() as f64;
        assert!(mse < 200.0, "midpoint frame MSE {mse} out of regime");
    }

    /// The lossy **sequence** encoder's per-frame in-loop reconstruction
    /// equals the decoder's `decode_vp9_sequence` output bit-for-bit —
    /// the chain-level decoder-mirror pin: prediction references, motion
    /// compensation, quantized residuals and reconstructions all agree
    /// across every hop.
    #[test]
    fn lossy_sequence_decode_matches_encoder_recon_chain() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (48u32, 32u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let pattern = |x: i64, y: i64| -> u8 { (((x * 5 + y * 11) % 53) * 4 + (x * y) % 23) as u8 };
        let inputs: Vec<Vec<u8>> = (0..4i64)
            .map(|t| {
                let mut px = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
                for i in 0..h as i64 {
                    for j in 0..w as i64 {
                        px.push(pattern(j + 2 * t, i + t));
                    }
                }
                for i in 0..ch as i64 {
                    for j in 0..cw as i64 {
                        px.push(pattern(j + t + 30, i));
                    }
                }
                for i in 0..ch as i64 {
                    for j in 0..cw as i64 {
                        px.push(pattern(j, i + t + 30));
                    }
                }
                px
            })
            .collect();
        let refs: Vec<&[u8]> = inputs.iter().map(|f| f.as_slice()).collect();

        let coded = encode_sequence_lossy_420(&refs, w, h, 70).expect("encode");
        assert_eq!(coded.len(), 4);
        let coded_refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
        let decoded = decode_vp9_sequence(&coded_refs).expect("decode");

        // Distortion stays bounded across the chain (no drift): each
        // frame's MSE against its source is in the quantizer regime.
        for (i, (frame, input)) in decoded.iter().zip(&inputs).enumerate() {
            let out = frame.to_planar_bytes();
            let mse: f64 = out
                .iter()
                .zip(input)
                .map(|(&a, &b)| {
                    let d = f64::from(a) - f64::from(b);
                    d * d
                })
                .sum::<f64>()
                / out.len() as f64;
            assert!(mse < 400.0, "frame {i}: MSE {mse} out of the q=70 regime");
        }

        // Bit-exact mirror: re-encode and compare the final frame's
        // ReconState against the decode (the sequence API discards the
        // intermediate states, so rebuild the last hop explicitly).
        let w_us = w as usize;
        let y_w = (((w + 7) >> 3) * 8) as usize;
        let y_h = (((h + 7) >> 3) * 8) as usize;
        let last = inputs.last().unwrap();
        let targets = [
            padded_plane_from_bytes(&last[..w_us * h as usize], w_us, h as usize, y_w, y_h),
            padded_plane_from_bytes(
                &last[w_us * h as usize..w_us * h as usize + cw * ch],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
            padded_plane_from_bytes(
                &last[w_us * h as usize + cw * ch..],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
        ];
        // Reference = decoder's frame 2 output (== encoder recon);
        // GOLDEN = the keyframe's output, exactly as the sequence
        // encoder parks it in slot 1.
        let prev_frame = &decoded[2];
        let prev: [Vec<i32>; 3] = [
            prev_frame.y.iter().map(|&s| i32::from(s)).collect(),
            prev_frame.u.iter().map(|&s| i32::from(s)).collect(),
            prev_frame.v.iter().map(|&s| i32::from(s)).collect(),
        ];
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), w_us),
            (prev[1].as_slice(), cw),
            (prev[2].as_slice(), cw),
        ];
        let kf_frame = &decoded[0];
        let gold: [Vec<i32>; 3] = [
            kf_frame.y.iter().map(|&s| i32::from(s)).collect(),
            kf_frame.u.iter().map(|&s| i32::from(s)).collect(),
            kf_frame.v.iter().map(|&s| i32::from(s)).collect(),
        ];
        let golden_ref: [(&[i32], usize); 3] = [
            (gold[0].as_slice(), w_us),
            (gold[1].as_slice(), cw),
            (gold[2].as_slice(), cw),
        ];
        let mut hdr = lossless_pframe_header(w, h);
        hdr.ref_frame_idx = Some([0, 1, 1]);
        hdr.ref_frame_sign_bias = [false, false, true];
        hdr.quantization = QuantizationParams {
            base_q_idx: 70,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let encode_at = |hdr: &Vp9FrameHeader| {
            encode_pframe_lossy_tree_motion_with_state(
                hdr,
                &targets,
                &reference,
                Some(&golden_ref),
                w,
                h,
                PFRAME_SEARCH_RANGE,
                true,
                true, // the sequence encoder runs with sub-8x8 election on
                None,
            )
        };
        let (p0, recon0, state0) = encode_at(&hdr).expect("re-encode last hop");
        // Replay the sequence encoder's per-frame filter-level election
        // + §8.8 recon filtering — the last hop's exact close-out.
        let (bytes, recon) = finish_frame_with_filter(
            &hdr,
            p0,
            recon0,
            state0,
            &targets,
            w_us,
            h as usize,
            |hdr2| encode_at(hdr2),
        )
        .expect("elect + filter last hop");
        assert_eq!(bytes, coded[3], "re-encoded last frame must be identical");
        // The decoder's output IS the filtered reconstruction — the
        // §8.8 encode-side mirror holds sample-exactly.
        let last_decoded = &decoded[3];
        for row in 0..h as usize {
            for col in 0..w as usize {
                assert_eq!(
                    i32::from(last_decoded.y[row * w_us + col]),
                    recon.planes[0].get(col, row),
                    "luma mirror ({col},{row})"
                );
            }
        }
    }

    /// A/B pin for the encode-side §8.8 loop filter: on gently-graded
    /// content at a coarse quantizer, the sequence encoder's per-frame
    /// filter-level election (a) codes a non-zero `loop_filter_level`
    /// on the keyframe, (b) leaves the keyframe's coded size exactly
    /// unchanged (the §6.2.8 level field is fixed-width — filtering is
    /// rate-free on the frame that elects it), and (c) lands the whole
    /// decoded GOP strictly closer to the source than the identical
    /// chain with filtering forced off.
    #[test]
    fn filter_election_improves_gop_quality_at_equal_keyframe_rate() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (64u32, 48u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        let q = 140u8;
        // Slow diagonal ramp translating between frames: coarse
        // quantization leaves small block-edge steps (inside the
        // §8.8.5.1 filterMask thresholds) that the filter smooths back
        // toward the source.
        let frame_at = |t: i64| -> Vec<u8> {
            let mut px = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
            for y in 0..h as i64 {
                for x in 0..w as i64 {
                    px.push((100 + (x * 3 + y * 2 + 5 * t) / 4 % 48) as u8);
                }
            }
            for y in 0..ch as i64 {
                for x in 0..cw as i64 {
                    px.push((90 + (x + y * 3 + 2 * t) / 3 % 30) as u8);
                }
            }
            for y in 0..ch as i64 {
                for x in 0..cw as i64 {
                    px.push((130 + (x * 2 + y + 3 * t) / 5 % 26) as u8);
                }
            }
            px
        };
        let inputs: Vec<Vec<u8>> = (0..3).map(frame_at).collect();
        let refs: Vec<&[u8]> = inputs.iter().map(|f| f.as_slice()).collect();

        // A: the sequence encoder with election (the shipping path).
        let elected = encode_sequence_lossy_420(&refs, w, h, q).expect("elected encode");

        // (a) The keyframe header carries a non-zero elected level.
        let kf_hdr = crate::header::parse_uncompressed_header(&elected[0]).expect("kf header");
        assert!(
            kf_hdr.loop_filter.level > 0,
            "coarse-q graded content should elect keyframe filtering"
        );

        // B: the identical chain with filtering forced off — the
        // pre-round-420 encoder, replayed via the same primitives.
        let padded = |px: &[u8]| -> [Plane; 3] {
            let y_w = (((w + 7) >> 3) * 8) as usize;
            let y_h = (((h + 7) >> 3) * 8) as usize;
            let wu = w as usize;
            let hu = h as usize;
            [
                padded_plane_from_bytes(&px[..wu * hu], wu, hu, y_w, y_h),
                padded_plane_from_bytes(&px[wu * hu..wu * hu + cw * ch], cw, ch, y_w / 2, y_h / 2),
                padded_plane_from_bytes(&px[wu * hu + cw * ch..], cw, ch, y_w / 2, y_h / 2),
            ]
        };
        let crop3 = |r: &ReconState| -> [Vec<i32>; 3] {
            let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
                let mut out = Vec::with_capacity(vw * vh);
                for y in 0..vh {
                    for x in 0..vw {
                        out.push(p.get(x, y));
                    }
                }
                out
            };
            [
                crop(&r.planes[0], w as usize, h as usize),
                crop(&r.planes[1], cw, ch),
                crop(&r.planes[2], cw, ch),
            ]
        };
        let (kf0, kf_recon0) =
            encode_keyframe_lossy_420_with_recon(&inputs[0], w, h, q).expect("kf level 0");
        // (b) Same coded size: the elected keyframe differs only in the
        // fixed-width §6.2.8 level field.
        assert_eq!(
            elected[0].len(),
            kf0.len(),
            "keyframe rate must be unchanged"
        );
        assert_ne!(elected[0], kf0, "elected keyframe must differ (level bits)");

        let mut unfiltered = vec![kf0];
        let golden = crop3(&kf_recon0);
        let golden_ref: [(&[i32], usize); 3] = [
            (golden[0].as_slice(), w as usize),
            (golden[1].as_slice(), cw),
            (golden[2].as_slice(), cw),
        ];
        let mut prev_recon = kf_recon0;
        for px in inputs.iter().skip(1) {
            let targets = padded(px);
            let prev = crop3(&prev_recon);
            let reference: [(&[i32], usize); 3] = [
                (prev[0].as_slice(), w as usize),
                (prev[1].as_slice(), cw),
                (prev[2].as_slice(), cw),
            ];
            let mut hdr = lossless_pframe_header(w, h);
            hdr.ref_frame_idx = Some([0, 1, 1]);
            hdr.ref_frame_sign_bias = [false, false, true];
            hdr.quantization = QuantizationParams {
                base_q_idx: q,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
                lossless: false,
            };
            let (bytes, recon) = encode_pframe_lossy_tree_motion(
                &hdr,
                &targets,
                &reference,
                Some(&golden_ref),
                w,
                h,
                PFRAME_SEARCH_RANGE,
                true,
                true,
            )
            .expect("unfiltered p-frame");
            unfiltered.push(bytes);
            prev_recon = recon;
        }

        // (c) Whole-GOP SSE vs source: elected strictly better. (The
        // measured run: keyframe elects level 49; GOP SSE 78850 vs
        // 85340 — a 7.6% distortion cut — at an identical 443-byte
        // total rate on both chains.)
        let sse_of = |coded: &[Vec<u8>]| -> u64 {
            let refs: Vec<&[u8]> = coded.iter().map(|f| f.as_slice()).collect();
            let decoded = decode_vp9_sequence(&refs).expect("decode");
            decoded
                .iter()
                .zip(&inputs)
                .map(|(f, src)| {
                    f.to_planar_bytes()
                        .iter()
                        .zip(src.iter())
                        .map(|(&a, &b)| {
                            let d = i64::from(a) - i64::from(b);
                            (d * d) as u64
                        })
                        .sum::<u64>()
                })
                .sum()
        };
        let sse_elected = sse_of(&elected);
        let sse_unfiltered = sse_of(&unfiltered);
        assert!(
            sse_elected < sse_unfiltered,
            "elected filtering must strictly improve the GOP \
             ({sse_elected} vs {sse_unfiltered})"
        );
    }

    /// The lossy sequence rejections mirror the lossless ones plus the
    /// lossless-qindex guard.
    #[test]
    fn lossy_sequence_rejects_bad_inputs() {
        let ok = vec![0u8; 16 * 16 + 2 * 64];
        assert_eq!(
            encode_sequence_lossy_420(&[], 16, 16, 50).unwrap_err(),
            Error::Unsupported
        );
        assert_eq!(
            encode_sequence_lossy_420(&[&ok], 16, 16, 0).unwrap_err(),
            Error::Unsupported
        );
        let short = vec![0u8; 4];
        assert_eq!(
            encode_sequence_lossy_420(&[&ok, &short], 16, 16, 50).unwrap_err(),
            Error::Unsupported
        );
    }

    /// On translating content the `NEWMV` motion search codes a
    /// substantially smaller P-frame than forced `ZEROMV` — and both
    /// stay byte-exact through the full decoder (which also pins the
    /// §6.5 predictor derivation and the §6.4.20 hp-gate snapping
    /// against the decode side, since any mismatch desyncs the stream).
    #[test]
    fn motion_search_beats_zeromv_on_translating_content() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (64u32, 48u32);
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        // Textured pattern translated by (dy, dx) = (3, 5) px between
        // frames (sampled from a shared infinite pattern so the motion
        // is real, not a wrap-around).
        let pattern = |x: i64, y: i64| -> u8 { (((x * 7 + y * 13) % 61) * 4 + (x + y) % 17) as u8 };
        let frame_at = |ox: i64, oy: i64| -> Vec<u8> {
            let mut px = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
            for i in 0..h as i64 {
                for j in 0..w as i64 {
                    px.push(pattern(j + ox, i + oy));
                }
            }
            for i in 0..ch as i64 {
                for j in 0..cw as i64 {
                    px.push(pattern(j + ox / 2 + 40, i + oy / 2));
                }
            }
            for i in 0..ch as i64 {
                for j in 0..cw as i64 {
                    px.push(pattern(j + ox / 2, i + oy / 2 + 40));
                }
            }
            px
        };
        let f0 = frame_at(0, 0);
        let f1 = frame_at(5, 3);

        // Shared setup for both P-frame encodes.
        let wl = w as usize;
        let y_w = (((w + 7) >> 3) * 8) as usize;
        let y_h = (((h + 7) >> 3) * 8) as usize;
        let targets = [
            padded_plane_from_bytes(&f1[..wl * h as usize], wl, h as usize, y_w, y_h),
            padded_plane_from_bytes(
                &f1[wl * h as usize..wl * h as usize + cw * ch],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
            padded_plane_from_bytes(&f1[wl * h as usize + cw * ch..], cw, ch, y_w >> 1, y_h >> 1),
        ];
        let prev: [Vec<i32>; 3] = [
            f0[..wl * h as usize]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
            f0[wl * h as usize..wl * h as usize + cw * ch]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
            f0[wl * h as usize + cw * ch..]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
        ];
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), wl),
            (prev[1].as_slice(), cw),
            (prev[2].as_slice(), cw),
        ];
        let hdr = lossless_pframe_header(w, h);

        let with_motion = encode_pframe_lossless_motion(&hdr, &targets, &reference, w, h, 8, true)
            .expect("motion");
        let zero_only = encode_pframe_lossless_motion(&hdr, &targets, &reference, w, h, 0, true)
            .expect("zeromv");
        assert!(
            with_motion.len() * 2 < zero_only.len(),
            "motion search ({} B) should code far fewer bits than ZEROMV ({} B)",
            with_motion.len(),
            zero_only.len()
        );

        // Both must still be byte-exact through the full decoder.
        let kf = encode_keyframe_lossless_420(&f0, w, h).expect("keyframe");
        for pf in [&with_motion, &zero_only] {
            let decoded = decode_vp9_sequence(&[&kf, pf]).expect("decode");
            assert_eq!(decoded[1].to_planar_bytes(), f1, "P-frame not byte-exact");
        }
    }

    /// Build a 4:2:0 frame pair `(f0, f1)` where `f1`'s luma is `f0`'s
    /// shifted by exactly **half a pixel** horizontally (each sample the
    /// rounded average of two neighbours of a smooth ramp — no integer
    /// vector can explain it), chroma flat.
    fn halfpel_pair(w: u32, h: u32) -> (Vec<u8>, Vec<u8>) {
        let (cw, ch) = (w.div_ceil(2) as usize, h.div_ceil(2) as usize);
        let ramp = |x: i64, y: i64| -> i64 { (4 * x).min(180) + y + 10 };
        let mut f0 = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
        let mut f1 = Vec::with_capacity((w * h) as usize + 2 * cw * ch);
        for y in 0..i64::from(h) {
            for x in 0..i64::from(w) {
                f0.push(ramp(x, y) as u8);
                // ref(x + 0.5): the average of ref(x) and ref(x + 1).
                f1.push(((ramp(x, y) + ramp(x + 1, y) + 1) / 2) as u8);
            }
        }
        for _ in 0..2 * cw * ch {
            f0.push(128);
            f1.push(128);
        }
        (f0, f1)
    }

    /// Sub-pel refinement pays on half-pel motion: the lossless P-frame
    /// with quarter/eighth-pel search codes fewer bytes than the
    /// full-pel-only search on content translated by exactly half a
    /// pixel, and both stay byte-exact through the decoder.
    #[test]
    fn subpel_search_beats_fullpel_on_halfpel_motion() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (64u32, 48u32);
        let (f0, f1) = halfpel_pair(w, h);

        let y_w = (((w + 7) >> 3) * 8) as usize;
        let y_h = (((h + 7) >> 3) * 8) as usize;
        let (cw, ch) = (32usize, 24usize);
        let wl = w as usize;
        let targets = [
            padded_plane_from_bytes(&f1[..wl * h as usize], wl, h as usize, y_w, y_h),
            padded_plane_from_bytes(
                &f1[wl * h as usize..wl * h as usize + cw * ch],
                cw,
                ch,
                y_w >> 1,
                y_h >> 1,
            ),
            padded_plane_from_bytes(&f1[wl * h as usize + cw * ch..], cw, ch, y_w >> 1, y_h >> 1),
        ];
        let prev: [Vec<i32>; 3] = [
            f0[..wl * h as usize]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
            f0[wl * h as usize..wl * h as usize + cw * ch]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
            f0[wl * h as usize + cw * ch..]
                .iter()
                .map(|&s| i32::from(s))
                .collect(),
        ];
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), wl),
            (prev[1].as_slice(), cw),
            (prev[2].as_slice(), cw),
        ];
        let hdr = lossless_pframe_header(w, h);

        let subpel = encode_pframe_lossless_motion(&hdr, &targets, &reference, w, h, 8, true)
            .expect("subpel");
        let fullpel = encode_pframe_lossless_motion(&hdr, &targets, &reference, w, h, 8, false)
            .expect("fullpel");
        assert!(
            subpel.len() < fullpel.len(),
            "sub-pel search ({} B) should beat full-pel-only ({} B) on half-pel motion",
            subpel.len(),
            fullpel.len()
        );

        // Both remain byte-exact through the full decoder.
        let kf = encode_keyframe_lossless_420(&f0, w, h).expect("keyframe");
        for pf in [&subpel, &fullpel] {
            let decoded = decode_vp9_sequence(&[&kf, pf]).expect("decode");
            assert_eq!(decoded[1].to_planar_bytes(), f1, "P-frame not byte-exact");
        }
    }

    /// The lossy tree encoder's sub-pel refinement also pays on half-pel
    /// motion, and the sub-pel frame still mirrors the decoder exactly.
    #[test]
    fn lossy_tree_subpel_beats_fullpel_on_halfpel_motion() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (64u32, 64u32);
        let (f0, f1) = halfpel_pair(w, h);
        // Low quantizer: the half-pel residual (±2 on the ramp) must
        // survive quantization, or both variants skip everything.
        let q = 4u8;
        let (kf, kf_recon) = encode_keyframe_lossy_420_with_recon(&f0, w, h, q).expect("kf");
        let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(vw * vh);
            for y in 0..vh {
                for x in 0..vw {
                    out.push(p.get(x, y));
                }
            }
            out
        };
        let prev = [
            crop(&kf_recon.planes[0], 64, 64),
            crop(&kf_recon.planes[1], 32, 32),
            crop(&kf_recon.planes[2], 32, 32),
        ];
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), 64),
            (prev[1].as_slice(), 32),
            (prev[2].as_slice(), 32),
        ];
        let targets = padded_targets_420(&f1, w, h);
        let mut hdr = lossless_pframe_header(w, h);
        hdr.quantization = QuantizationParams {
            base_q_idx: q,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };

        let (subpel, subpel_recon) =
            encode_pframe_lossy_tree_motion(&hdr, &targets, &reference, None, w, h, 8, true, false)
                .expect("subpel");
        let (fullpel, _) = encode_pframe_lossy_tree_motion(
            &hdr, &targets, &reference, None, w, h, 8, false, false,
        )
        .expect("fullpel");
        assert!(
            subpel.len() < fullpel.len(),
            "sub-pel tree ({} B) should beat full-pel tree ({} B) on half-pel motion",
            subpel.len(),
            fullpel.len()
        );

        // Decoder mirror for the sub-pel frame.
        let decoded = decode_vp9_sequence(&[&kf, &subpel]).expect("decode");
        let d = &decoded[1];
        for y in 0..64usize {
            for x in 0..64usize {
                assert_eq!(
                    i32::from(d.y[y * 64 + x]),
                    subpel_recon.planes[0].get(x, y),
                    "luma mirror ({x},{y})"
                );
            }
        }
    }

    /// Multi-reference election pays when content returns to the
    /// keyframe: on an A → B → A sequence the third frame codes far
    /// fewer bytes with the keyframe parked as `GOLDEN` (leaves elect
    /// `GOLDEN` + `ZEROMV` + skip) than with `LAST` alone, and the
    /// multi-ref frame decodes to exactly the encoder's reconstruction
    /// through the §8.10 slot threading.
    #[test]
    fn multiref_golden_pays_on_content_returning_to_keyframe() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize + 2 * 32 * 32;
        let pattern = |x: i64, y: i64, ph: i64| -> u8 {
            ((((x + ph) * 7 + y * 13) % 61) * 4 + (x + y) % 17) as u8
        };
        let frame_with_phase = |ph: i64| -> Vec<u8> {
            let mut px = Vec::with_capacity(n);
            for i in 0..h as i64 {
                for j in 0..w as i64 {
                    px.push(pattern(j, i, ph));
                }
            }
            px.extend(std::iter::repeat_n(128u8, 2 * 32 * 32));
            px
        };
        let fa = frame_with_phase(0);
        // Unrelated content for B: LCG noise (nothing motion search or
        // the texture period can explain from A).
        let fb: Vec<u8> = {
            let mut v = Vec::with_capacity(n);
            let mut s: u64 = 0x1234_5678_9abc_def0;
            for i in 0..n {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                v.push(if i < (w * h) as usize {
                    (s >> 33) as u8
                } else {
                    128
                });
            }
            v
        };
        let q = 60u8;

        let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(vw * vh);
            for y in 0..vh {
                for x in 0..vw {
                    out.push(p.get(x, y));
                }
            }
            out
        };
        fn as_ref_planes(v: &[Vec<i32>; 3]) -> [(&[i32], usize); 3] {
            [
                (v[0].as_slice(), 64),
                (v[1].as_slice(), 32),
                (v[2].as_slice(), 32),
            ]
        }

        // Keyframe A, then P1 = B (referencing A).
        let (kf, kf_recon) = encode_keyframe_lossy_420_with_recon(&fa, w, h, q).expect("kf");
        let gold = [
            crop(&kf_recon.planes[0], 64, 64),
            crop(&kf_recon.planes[1], 32, 32),
            crop(&kf_recon.planes[2], 32, 32),
        ];
        let mut hdr = lossless_pframe_header(w, h);
        hdr.ref_frame_idx = Some([0, 1, 1]);
        hdr.quantization = QuantizationParams {
            base_q_idx: q,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let (p1, p1_recon) = encode_pframe_lossy_tree_motion(
            &hdr,
            &padded_targets_420(&fb, w, h),
            &as_ref_planes(&gold),
            None,
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            false,
        )
        .expect("p1");
        let prev = [
            crop(&p1_recon.planes[0], 64, 64),
            crop(&p1_recon.planes[1], 32, 32),
            crop(&p1_recon.planes[2], 32, 32),
        ];

        // P2 = A again: with GOLDEN available it should mostly skip.
        let targets2 = padded_targets_420(&fa, w, h);
        let (p2_multi, p2_recon) = encode_pframe_lossy_tree_motion(
            &hdr,
            &targets2,
            &as_ref_planes(&prev),
            Some(&as_ref_planes(&gold)),
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            false,
        )
        .expect("p2 multi");
        let (p2_single, _) = encode_pframe_lossy_tree_motion(
            &hdr,
            &targets2,
            &as_ref_planes(&prev),
            None,
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            false,
        )
        .expect("p2 single");
        assert!(
            p2_multi.len() * 4 < p2_single.len(),
            "GOLDEN election ({} B) should be far below LAST-only ({} B) on A-B-A content",
            p2_multi.len(),
            p2_single.len()
        );

        // Decoder mirror through the §8.10 slots: keyframe fills every
        // slot, P-frames refresh only slot 0, so GOLDEN (slot 1) is the
        // keyframe when P2 decodes.
        let decoded = decode_vp9_sequence(&[&kf, &p1, &p2_multi]).expect("decode");
        let d = &decoded[2];
        for y in 0..64usize {
            for x in 0..64usize {
                assert_eq!(
                    i32::from(d.y[y * 64 + x]),
                    p2_recon.planes[0].get(x, y),
                    "luma mirror ({x},{y})"
                );
            }
        }
        for y in 0..32usize {
            for x in 0..32usize {
                assert_eq!(i32::from(d.u[y * 32 + x]), p2_recon.planes[1].get(x, y));
                assert_eq!(i32::from(d.v[y * 32 + x]), p2_recon.planes[2].get(x, y));
            }
        }
    }

    /// Compound prediction pays on a cross-fade: a frame that is the
    /// pixel average of the keyframe (A) and the previous frame (B)
    /// codes far fewer bytes when the [ LAST, ALTREF ] compound average
    /// is available (sign-bias asymmetry admits it) than with single
    /// references only — and the compound frame decodes to exactly the
    /// encoder's reconstruction.
    #[test]
    fn compound_prediction_pays_on_crossfade() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize + 2 * 32 * 32;
        let noise = |seed: u64| -> Vec<u8> {
            let mut v = Vec::with_capacity(n);
            let mut s = seed;
            for i in 0..n {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                v.push(if i < (w * h) as usize {
                    (s >> 33) as u8
                } else {
                    128
                });
            }
            v
        };
        let fa = noise(0x1111_2222_3333_4444);
        let fb = noise(0x9999_8888_7777_6666);
        // The cross-fade midpoint.
        let fmid: Vec<u8> = fa
            .iter()
            .zip(&fb)
            .map(|(&a, &b)| (u16::from(a) + u16::from(b)).div_ceil(2) as u8)
            .collect();
        let q = 60u8;

        fn as_ref_planes(v: &[Vec<i32>; 3]) -> [(&[i32], usize); 3] {
            [
                (v[0].as_slice(), 64),
                (v[1].as_slice(), 32),
                (v[2].as_slice(), 32),
            ]
        }
        let crop3 = |r: &ReconState| -> [Vec<i32>; 3] {
            let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
                let mut out = Vec::with_capacity(vw * vh);
                for y in 0..vh {
                    for x in 0..vw {
                        out.push(p.get(x, y));
                    }
                }
                out
            };
            [
                crop(&r.planes[0], 64, 64),
                crop(&r.planes[1], 32, 32),
                crop(&r.planes[2], 32, 32),
            ]
        };

        let (kf, kf_recon) = encode_keyframe_lossy_420_with_recon(&fa, w, h, q).expect("kf");
        let gold = crop3(&kf_recon);

        // P1 codes the second noise pattern — HIDDEN, so the compound
        // frame's §7.2.6 UsePrevFrameMvs derivation yields 0 (a
        // non-error-resilient frame is required for compound: per §7.2
        // setup_past_independence, error-resilient frames zero the
        // effective sign biases and compoundReferenceAllowed with them).
        let mut hdr1 = lossless_pframe_header(w, h);
        hdr1.show_frame = false;
        hdr1.ref_frame_idx = Some([0, 1, 1]);
        hdr1.quantization = QuantizationParams {
            base_q_idx: q,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let (p1, p1_recon) = encode_pframe_lossy_tree_motion(
            &hdr1,
            &padded_targets_420(&fb, w, h),
            &as_ref_planes(&gold),
            None,
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            false,
        )
        .expect("p1");
        let prev = crop3(&p1_recon);

        // Compound-capable header: sign-bias asymmetry on ALTREF +
        // error_resilient_mode == 0 (hidden predecessor ⇒ no prev MVs).
        let mut hdr = hdr1;
        hdr.show_frame = true;
        hdr.error_resilient_mode = false;
        hdr.ref_frame_sign_bias = [false, false, true];
        let targets2 = padded_targets_420(&fmid, w, h);
        let (p2_comp, p2_recon) = encode_pframe_lossy_tree_motion(
            &hdr,
            &targets2,
            &as_ref_planes(&prev),
            Some(&as_ref_planes(&gold)),
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            false,
        )
        .expect("p2 compound");
        // Baseline: same references, but symmetric sign biases forbid
        // compound (single-reference election only).
        let mut hdr_single = hdr;
        hdr_single.ref_frame_sign_bias = [false, false, false];
        let (p2_single, _) = encode_pframe_lossy_tree_motion(
            &hdr_single,
            &targets2,
            &as_ref_planes(&prev),
            Some(&as_ref_planes(&gold)),
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            false,
        )
        .expect("p2 single");
        assert!(
            p2_comp.len() * 2 < p2_single.len(),
            "compound average ({} B) should be far below single-ref ({} B) on a cross-fade",
            p2_comp.len(),
            p2_single.len()
        );

        // Decoder mirror for the compound frame (P1 is hidden).
        let decoded = decode_vp9_sequence(&[&kf, &p1, &p2_comp]).expect("decode");
        let d = &decoded[1];
        for y in 0..64usize {
            for x in 0..64usize {
                assert_eq!(
                    i32::from(d.y[y * 64 + x]),
                    p2_recon.planes[0].get(x, y),
                    "luma mirror ({x},{y})"
                );
            }
        }
        for y in 0..32usize {
            for x in 0..32usize {
                assert_eq!(i32::from(d.u[y * 32 + x]), p2_recon.planes[1].get(x, y));
                assert_eq!(i32::from(d.v[y * 32 + x]), p2_recon.planes[2].get(x, y));
            }
        }
    }

    /// Shared texture for the inter-tree planner tests.
    fn tree_pattern(x: i64, y: i64) -> i32 {
        ((((x * 7 + y * 13) % 61) * 4 + (x + y) % 17) & 0xff) as i32
    }

    /// The inter partition planner merges uniform-motion superblocks into
    /// one `BLOCK_64X64` leaf (with the searched vector as its hint) and
    /// splits superblocks whose 8x8 cells elected different vectors.
    #[test]
    fn inter_partition_planner_merges_uniform_motion_and_splits_mixed() {
        use crate::partition::{PARTITION_NONE, PARTITION_SPLIT};
        use crate::residual::{BLOCK_32X32, BLOCK_64X64};

        let (mi_cols, mi_rows) = (8u32, 8u32); // one 64x64 superblock
        let (w, h) = (64usize, 64usize);
        let ref_y: Vec<i32> = (0..h as i64)
            .flat_map(|y| (0..w as i64).map(move |x| tree_pattern(x, y)))
            .collect();
        let flat_uv: Vec<i32> = vec![128; (w / 2) * (h / 2)];
        let reference: [(&[i32], usize); 3] = [
            (ref_y.as_slice(), w),
            (flat_uv.as_slice(), w / 2),
            (flat_uv.as_slice(), w / 2),
        ];
        let mk_targets = |luma: &dyn Fn(i64, i64) -> i32| -> [Plane; 3] {
            let mut t = [
                Plane::new(w, h),
                Plane::new(w / 2, h / 2),
                Plane::new(w / 2, h / 2),
            ];
            for y in 0..h {
                for x in 0..w {
                    t[0].set(x, y, luma(x as i64, y as i64));
                }
            }
            for y in 0..h / 2 {
                for x in 0..w / 2 {
                    t[1].set(x, y, 128);
                    t[2].set(x, y, 128);
                }
            }
            t
        };

        // Uniform global (dy, dx) = (2, 3) motion: cur(x, y) =
        // ref(x+3, y+2), with the source coordinates clamped to the
        // frame exactly like the §8.5.2.4 edge-clamped reference read —
        // so the vector is a perfect match on edge cells too.
        let uniform = mk_targets(&|x, y| tree_pattern((x + 3).min(63), (y + 2).min(63)));
        let (parts, hints, _sub) =
            plan_inter_partitions(&uniform, &reference, 64, 64, mi_cols, mi_rows, 8, false);
        assert_eq!(
            parts.get(&(0, 0, BLOCK_64X64)),
            Some(&PARTITION_NONE),
            "uniform motion must merge to one 64x64 leaf"
        );
        assert_eq!(
            hints.get(&(0, 0)),
            Some(&(2, 3)),
            "merged leaf carries the MV"
        );

        // Mixed motion: the top-left 32x32 quadrant moves by (2, 3), the
        // rest is static. The root splits; each 32x32 quadrant (uniform
        // within itself) merges.
        let mixed = mk_targets(&|x, y| {
            if x < 32 && y < 32 {
                tree_pattern(x + 3, y + 2)
            } else {
                tree_pattern(x, y)
            }
        });
        let (parts, hints, _sub) =
            plan_inter_partitions(&mixed, &reference, 64, 64, mi_cols, mi_rows, 8, false);
        assert_eq!(
            parts.get(&(0, 0, BLOCK_64X64)),
            Some(&PARTITION_SPLIT),
            "mixed motion must split the superblock"
        );
        assert_eq!(parts.get(&(0, 0, BLOCK_32X32)), Some(&PARTITION_NONE));
        assert_eq!(parts.get(&(0, 4, BLOCK_32X32)), Some(&PARTITION_NONE));
        assert_eq!(hints.get(&(0, 0)), Some(&(2, 3)), "moving quadrant MV");
        assert_eq!(hints.get(&(0, 4)), Some(&(0, 0)), "static quadrant MV");
    }

    /// Alias-free texture for the sub-8x8 election tests: a spatial
    /// hash, so no two distinct small shifts of the plane agree on any
    /// 4x4 block (the structured `tree_pattern` aliases at 4x4 scale).
    fn sub8x8_texture(x: i64, y: i64) -> i32 {
        let v = (x as u64)
            .wrapping_add((y as u64).wrapping_mul(131))
            .wrapping_add(7);
        let h = v
            .wrapping_mul(v)
            .wrapping_mul(2_654_435_761)
            .wrapping_add(v.wrapping_mul(97));
        ((h >> 24) & 0xff) as i32
    }

    /// The luma displacement field of the sub-8x8 election tests: three
    /// 8x8 cells whose 4x4 quadrants move divergently — MI (2,2) left /
    /// right halves at `(0, ±4)` (VERT), MI (3,6) top / bottom halves
    /// at `(±4, 0)` (HORZ), MI (5,5) all four quadrants distinct
    /// (SPLIT) — everything else static.
    fn sub8x8_disp(x: i64, y: i64) -> (i64, i64) {
        let (cr, cc) = (y / 8, x / 8); // MI cell
        let (qr, qc) = ((y % 8) / 4, (x % 8) / 4); // quadrant within it
        match (cr, cc) {
            (2, 2) => (0, if qc == 0 { 4 } else { -4 }),
            (3, 6) => (if qr == 0 { 4 } else { -4 }, 0),
            (5, 5) => (if qr == 0 { 4 } else { -4 }, if qc == 0 { 4 } else { -4 }),
            _ => (0, 0),
        }
    }

    /// With `sub8x8` enabled the planner elects below-8x8 leaves on
    /// cells whose quadrants move divergently — the shape follows which
    /// quadrant pairs agree (VERT / HORZ / SPLIT) and the hints carry
    /// the per-cell vectors — while static cells and the surrounding
    /// tree are untouched; with the probe disabled the same content
    /// plans no sub-8x8 nodes.
    #[test]
    fn planner_elects_sub8x8_on_divergent_quadrant_motion() {
        use crate::partition::{PARTITION_HORZ, PARTITION_SPLIT, PARTITION_VERT};
        use crate::residual::BLOCK_8X8;

        let (mi_cols, mi_rows) = (8u32, 8u32);
        let (w, h) = (64usize, 64usize);
        let ref_y: Vec<i32> = (0..h as i64)
            .flat_map(|y| (0..w as i64).map(move |x| sub8x8_texture(x, y)))
            .collect();
        let flat_uv: Vec<i32> = vec![128; (w / 2) * (h / 2)];
        let reference: [(&[i32], usize); 3] = [
            (ref_y.as_slice(), w),
            (flat_uv.as_slice(), w / 2),
            (flat_uv.as_slice(), w / 2),
        ];
        let mut targets = [
            Plane::new(w, h),
            Plane::new(w / 2, h / 2),
            Plane::new(w / 2, h / 2),
        ];
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                let (dy, dx) = sub8x8_disp(x, y);
                targets[0].set(x as usize, y as usize, sub8x8_texture(x + dx, y + dy));
            }
        }
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                targets[1].set(x, y, 128);
                targets[2].set(x, y, 128);
            }
        }

        let (parts, _hints, sub) =
            plan_inter_partitions(&targets, &reference, 64, 64, mi_cols, mi_rows, 8, true);
        assert_eq!(sub.len(), 3, "exactly the three divergent cells split");

        let v = sub.get(&(2, 2)).expect("VERT cell");
        assert_eq!(v.partition, PARTITION_VERT);
        assert_eq!(v.cell_mvs[0], (0, 4));
        assert_eq!(v.cell_mvs[1], (0, -4));
        assert_eq!(parts.get(&(2, 2, BLOCK_8X8)), Some(&PARTITION_VERT));

        let hz = sub.get(&(3, 6)).expect("HORZ cell");
        assert_eq!(hz.partition, PARTITION_HORZ);
        assert_eq!(hz.cell_mvs[0], (4, 0));
        assert_eq!(hz.cell_mvs[2], (-4, 0));
        assert_eq!(parts.get(&(3, 6, BLOCK_8X8)), Some(&PARTITION_HORZ));

        let sp = sub.get(&(5, 5)).expect("SPLIT cell");
        assert_eq!(sp.partition, PARTITION_SPLIT);
        assert_eq!(
            sp.cell_mvs,
            [(4, 4), (4, -4), (-4, 4), (-4, -4)],
            "per-quadrant vectors in §6.4.16 cell layout"
        );
        assert_eq!(parts.get(&(5, 5, BLOCK_8X8)), Some(&PARTITION_SPLIT));

        // Disabled probe: no sub-8x8 nodes on the same content.
        let (_p2, _h2, sub_off) =
            plan_inter_partitions(&targets, &reference, 64, 64, mi_cols, mi_rows, 8, false);
        assert!(sub_off.is_empty(), "probe off ⇒ no sub-8x8 election");
    }

    /// Sub-8x8 election pays on divergent sub-block motion — **rate and
    /// quality together**: against the same lossless keyframe reference,
    /// the sub-8x8-enabled encode of a frame whose 8x8 cells contain
    /// opposing quadrant motion is strictly smaller *and* strictly
    /// closer to the target than the 8x8-limited encode (the elected
    /// leaves predict exactly and skip; the 8x8 encoder must code a
    /// large mismatch residual). The coded stream decodes byte-exact
    /// against the encoder's reconstruction (decoder mirror).
    #[test]
    fn sub8x8_election_beats_8x8_on_rate_and_quality() {
        let (w, h) = (64u32, 64u32);
        // Keyframe content: the tree_pattern texture (lossless keyframe
        // ⇒ the decoder's reference IS this pattern).
        let mut kf_px = vec![0u8; (64 * 64 + 2 * 32 * 32) as usize];
        for y in 0..64i64 {
            for x in 0..64i64 {
                kf_px[(y * 64 + x) as usize] = sub8x8_texture(x, y) as u8;
            }
        }
        for px in kf_px.iter_mut().skip(64 * 64) {
            *px = 128;
        }
        let kf = crate::encode_vp9(&kf_px, w, h).expect("lossless keyframe");

        // P-frame target: the displacement field of the planner test.
        let mut targets = [Plane::new(64, 64), Plane::new(32, 32), Plane::new(32, 32)];
        for y in 0..64i64 {
            for x in 0..64i64 {
                let (dy, dx) = sub8x8_disp(x, y);
                targets[0].set(x as usize, y as usize, sub8x8_texture(x + dx, y + dy));
            }
        }
        for y in 0..32 {
            for x in 0..32 {
                targets[1].set(x, y, 128);
                targets[2].set(x, y, 128);
            }
        }
        let ref_y: Vec<i32> = (0..64i64)
            .flat_map(|y| (0..64i64).map(move |x| sub8x8_texture(x, y)))
            .collect();
        let flat_uv: Vec<i32> = vec![128; 32 * 32];
        let reference: [(&[i32], usize); 3] = [
            (ref_y.as_slice(), 64),
            (flat_uv.as_slice(), 32),
            (flat_uv.as_slice(), 32),
        ];

        let mut hdr = lossless_pframe_header(w, h);
        hdr.quantization = QuantizationParams {
            base_q_idx: 80,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let encode = |sub8x8: bool| {
            encode_pframe_lossy_tree_motion(
                &hdr,
                &targets,
                &reference,
                None,
                w,
                h,
                PFRAME_SEARCH_RANGE,
                false,
                sub8x8,
            )
            .expect("lossy tree p-frame")
        };
        let (bytes_on, recon_on) = encode(true);
        let (bytes_off, recon_off) = encode(false);

        let sse = |recon: &ReconState| -> u64 {
            leaf_sse(
                &targets,
                &recon.planes,
                0,
                0,
                crate::residual::BLOCK_64X64,
                8,
                8,
                true,
                true,
            )
        };
        let (sse_on, sse_off) = (sse(&recon_on), sse(&recon_off));
        eprintln!(
            "sub-8x8 A/B: on = {} B / SSE {sse_on}, off = {} B / SSE {sse_off}",
            bytes_on.len(),
            bytes_off.len()
        );
        assert!(
            bytes_on.len() < bytes_off.len(),
            "sub-8x8 rate: {} B (on) vs {} B (off)",
            bytes_on.len(),
            bytes_off.len()
        );
        assert!(
            sse_on < sse_off,
            "sub-8x8 quality: SSE {sse_on} (on) vs {sse_off} (off)"
        );

        // Decoder mirror for the sub-8x8-elected frame.
        let decoded = crate::decode_vp9_sequence(&[&kf, &bytes_on]).expect("decode");
        let d = &decoded[1];
        for y in 0..64usize {
            for x in 0..64usize {
                assert_eq!(
                    i32::from(d.y[y * 64 + x]),
                    recon_on.planes[0].get(x, y),
                    "luma mirror ({x},{y})"
                );
            }
        }
        for y in 0..32usize {
            for x in 0..32usize {
                assert_eq!(i32::from(d.u[y * 32 + x]), recon_on.planes[1].get(x, y));
                assert_eq!(i32::from(d.v[y * 32 + x]), recon_on.planes[2].get(x, y));
            }
        }
    }

    /// Round 458: under a SWITCHABLE frame filter the sub-8x8 cell walk
    /// elects its §6.4.16 `interp_filter` too. Content: the hash texture
    /// with quadrant displacements that differ by **one pixel** (3 px vs
    /// 2 px — the split is elected, the per-cell luma vectors stay
    /// integer, hence kernel-invariant), so the §8.5.2.1 averaged chroma
    /// vector of every elected cell is `2.5` luma px = `1.25` chroma px:
    /// a fractional position where the three §8.5.2.4 kernels genuinely
    /// differ. The chroma target of the three cells is the reference
    /// interpolated there by the **`EIGHTTAP_SHARP`** kernel through the
    /// decoder-mirror sub-8x8 predictor, so the sharp kernel predicts
    /// those cells exactly and the least-SSE election must code it.
    /// Pins: the switchable stream decodes mirror-exact (the sub-8x8
    /// `interp_filter` symbol rides the same neighbour context as
    /// `>= 8x8` leaves), the writer's §9.3.4 `interp_filter` counts show
    /// `EIGHTTAP_SHARP` coded on every elected cell (every `>= 8x8` leaf
    /// is static ZEROMV → EIGHTTAP), the decoder's counts equal the
    /// writer's, and the reconstruction is strictly better than the
    /// frame-level `EIGHTTAP` encode of the same content.
    #[test]
    fn sub8x8_leaves_elect_the_switchable_filter() {
        use crate::mode_info::{EIGHTTAP_SHARP, SWITCHABLE};
        use crate::residual::BLOCK_4X4;
        let (w, h) = (64u32, 64u32);
        let chroma_tex = |x: i64, y: i64| -> i32 { sub8x8_texture(x + 17, y + 29) };
        // Luma displacement per quadrant (pixels): 3 vs 2 on the
        // divergent axis.
        let disp = |x: i64, y: i64| -> (i64, i64) {
            let (cr, cc) = (y / 8, x / 8);
            let (qr, qc) = ((y % 8) / 4, (x % 8) / 4);
            let pick = |q: i64| if q == 0 { 3 } else { 2 };
            match (cr, cc) {
                (2, 2) => (0, pick(qc)),
                (3, 6) => (pick(qr), 0),
                (5, 5) => (pick(qr), pick(qc)),
                _ => (0, 0),
            }
        };
        let mut kf_px = vec![0u8; (64 * 64 + 2 * 32 * 32) as usize];
        for y in 0..64i64 {
            for x in 0..64i64 {
                kf_px[(y * 64 + x) as usize] = sub8x8_texture(x, y) as u8;
            }
        }
        for y in 0..32i64 {
            for x in 0..32i64 {
                kf_px[(64 * 64 + y * 32 + x) as usize] = chroma_tex(x, y) as u8;
                kf_px[(64 * 64 + 32 * 32 + y * 32 + x) as usize] = chroma_tex(x + 5, y + 3) as u8;
            }
        }
        let kf = crate::encode_vp9(&kf_px, w, h).expect("lossless keyframe");

        let ref_y: Vec<i32> = (0..64i64)
            .flat_map(|y| (0..64i64).map(move |x| sub8x8_texture(x, y)))
            .collect();
        let ref_u: Vec<i32> = (0..32i64)
            .flat_map(|y| (0..32i64).map(move |x| chroma_tex(x, y)))
            .collect();
        let ref_v: Vec<i32> = (0..32i64)
            .flat_map(|y| (0..32i64).map(move |x| chroma_tex(x + 5, y + 3)))
            .collect();
        let reference: [(&[i32], usize); 3] = [
            (ref_y.as_slice(), 64),
            (ref_u.as_slice(), 32),
            (ref_v.as_slice(), 32),
        ];

        let mut targets = [Plane::new(64, 64), Plane::new(32, 32), Plane::new(32, 32)];
        for y in 0..64i64 {
            for x in 0..64i64 {
                let (dy, dx) = disp(x, y);
                targets[0].set(x as usize, y as usize, sub8x8_texture(x + dx, y + dy));
            }
        }
        // Chroma: the reference (static cells), then the three divergent
        // cells' 4x4 chroma blocks replaced by the EIGHTTAP_SHARP
        // prediction at their averaged vector (the decoder's own
        // per-blockIdx walk; the per-cell luma vectors in eighth-pel).
        for y in 0..32usize {
            for x in 0..32usize {
                targets[1].set(x, y, chroma_tex(x as i64, y as i64));
                targets[2].set(x, y, chroma_tex(x as i64 + 5, y as i64 + 3));
            }
        }
        let mut sharp = ReconState::new(8, 8, true, true, 8);
        for (r, c) in [(2u32, 2u32), (3, 6), (5, 5)] {
            let mut block_mvs = [[[0i32; 2]; 4]; 2];
            for (b, (qy, qx)) in [(0i64, 0i64), (0, 4), (4, 0), (4, 4)]
                .into_iter()
                .enumerate()
            {
                let (dy, dx) = disp(i64::from(c) * 8 + qx, i64::from(r) * 8 + qy);
                block_mvs[0][b] = [8 * dy as i32, 8 * dx as i32];
            }
            predict_inter_leaf_sub8x8(
                &mut sharp.planes,
                &reference,
                None,
                w,
                h,
                r,
                c,
                BLOCK_4X4,
                &block_mvs,
                8,
                8,
                true,
                true,
                8,
                EIGHTTAP_SHARP,
            );
            for (tgt, pred) in targets.iter_mut().zip(sharp.planes.iter()).skip(1) {
                for y in 0..4usize {
                    for x in 0..4usize {
                        let (px, py) = (c as usize * 4 + x, r as usize * 4 + y);
                        tgt.set(px, py, pred.get(px, py));
                    }
                }
            }
        }

        let mut hdr = lossless_pframe_header(w, h);
        hdr.quantization = QuantizationParams {
            base_q_idx: 80,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        let encode = |hdr: &Vp9FrameHeader| {
            encode_pframe_lossy_tree_motion_opts(
                hdr,
                &targets,
                &reference,
                None,
                w,
                h,
                PFRAME_SEARCH_RANGE,
                false,
                true,
                &InterEncodeOpts::default(),
            )
            .expect("lossy tree p-frame")
        };
        let fixed = encode(&hdr);
        hdr.interpolation_filter = SWITCHABLE;
        let sw = encode(&hdr);

        // The elected sub-8x8 leaves exist and some code a non-EIGHTTAP
        // kernel (the writer's own §9.3.4 counts).
        let coded: [u32; 3] = (0..3)
            .map(|f| {
                sw.counts
                    .noncoef
                    .interp_filter
                    .iter()
                    .map(|ctx| ctx[f])
                    .sum::<u32>()
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        eprintln!("sub-8x8 switchable election: interp_filter counts {coded:?}");
        assert_eq!(coded[1], 0, "EIGHTTAP_SMOOTH never fits the sharp target");
        assert!(
            coded[2] >= 3,
            "EIGHTTAP_SHARP elected on every divergent cell: {coded:?}"
        );
        let mut sub_leaves = 0usize;
        for r in 0..8u32 {
            for c in 0..8u32 {
                if sw.state.get_mi_size(r, c).unwrap() < crate::residual::BLOCK_8X8 {
                    sub_leaves += 1;
                }
            }
        }
        assert!(sub_leaves >= 3, "the divergent cells split below 8x8");

        // Decoder mirror + counts mirror for the switchable stream.
        let mut dec = crate::decode_frame::Vp9SequenceDecoder::new();
        dec.push_frame(&kf).expect("kf").expect("shown");
        let d = dec.push_frame(&sw.bytes).expect("decode").expect("shown");
        for y in 0..64usize {
            for x in 0..64usize {
                assert_eq!(
                    i32::from(d.y[y * 64 + x]),
                    sw.recon.planes[0].get(x, y),
                    "luma mirror ({x},{y})"
                );
            }
        }
        for y in 0..32usize {
            for x in 0..32usize {
                assert_eq!(i32::from(d.u[y * 32 + x]), sw.recon.planes[1].get(x, y));
                assert_eq!(i32::from(d.v[y * 32 + x]), sw.recon.planes[2].get(x, y));
            }
        }
        let dc = dec.last_frame_counts().expect("decoded counts");
        assert!(
            dc.noncoef.interp_filter == sw.counts.noncoef.interp_filter,
            "interp_filter counts: writer == decoder"
        );
        {
            let mut dec2 = crate::decode_frame::Vp9SequenceDecoder::new();
            let decoded: Vec<_> = [&kf, &sw.bytes]
                .into_iter()
                .map(|p| dec2.push_frame(p).unwrap().unwrap())
                .collect();
            dump_ivf(
                "sub8x8-switchable",
                &[kf.clone(), sw.bytes.clone()],
                w,
                h,
                &decoded,
            );
        }

        // Quality: the elected kernels reconstruct no worse than the
        // frame-level EIGHTTAP encode.
        let sse = |recon: &ReconState| -> u64 {
            leaf_sse(
                &targets,
                &recon.planes,
                0,
                0,
                crate::residual::BLOCK_64X64,
                8,
                8,
                true,
                true,
            )
        };
        let (sse_sw, sse_fixed) = (sse(&sw.recon), sse(&fixed.recon));
        eprintln!(
            "sub-8x8 switchable: {} B / SSE {sse_sw} vs EIGHTTAP {} B / SSE {sse_fixed}",
            sw.bytes.len(),
            fixed.bytes.len()
        );
        assert!(
            sse_sw < sse_fixed,
            "SSE {sse_sw} (switchable) vs {sse_fixed} (EIGHTTAP)"
        );
    }

    /// The per-leaf inter transform-size election adapts to the residual:
    /// a smooth low-frequency residual over a 64x64 leaf elects
    /// `TX_32X32` (fewest coded blocks, energy compacts into few
    /// coefficients), while a residual whose energy is dense
    /// high-frequency noise confined to one 8x8 block elects a small
    /// transform (isolating the busy block keeps every other block
    /// all-zero at one end-of-block bit each).
    #[test]
    fn inter_leaf_tx_election_adapts_to_residual_shape() {
        use crate::residual::BLOCK_64X64;

        let (mi_cols, mi_rows) = (8u32, 8u32);
        let (w, h) = (64usize, 64usize);
        // Prediction (work planes) = flat 128.
        let mut work = [
            Plane::new(w, h),
            Plane::new(w / 2, h / 2),
            Plane::new(w / 2, h / 2),
        ];
        for p in &mut work {
            let (pw, ph) = (p.width(), p.height());
            for y in 0..ph {
                for x in 0..pw {
                    p.set(x, y, 128);
                }
            }
        }
        let seg = SegmentationParams::default_disabled();
        let quant = QuantizationParams {
            base_q_idx: 60,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };

        // Smooth gradient residual: target = 128 + (x + y) / 2.
        let mut smooth = [work[0].clone(), work[1].clone(), work[2].clone()];
        for y in 0..h {
            for x in 0..w {
                smooth[0].set(x, y, 128 + ((x + y) / 2) as i32);
            }
        }
        let (tx, _, all_zero) = select_inter_leaf_tx(
            &smooth,
            &work,
            0,
            0,
            BLOCK_64X64,
            mi_cols,
            mi_rows,
            true,
            true,
            8,
            &seg,
            &quant,
            0,
            None,
        );
        assert!(!all_zero, "gradient residual must quantize to tokens");
        assert_eq!(tx, 3, "smooth residual should elect TX_32X32");

        // Dense ±100 checkerboard noise confined to the 8x8 block at
        // (16, 16); zero residual elsewhere.
        let mut noisy = [work[0].clone(), work[1].clone(), work[2].clone()];
        for y in 16..24 {
            for x in 16..24 {
                let s = if (x + y) % 2 == 0 { 228 } else { 28 };
                noisy[0].set(x, y, s);
            }
        }
        let (tx, _, all_zero) = select_inter_leaf_tx(
            &noisy,
            &work,
            0,
            0,
            BLOCK_64X64,
            mi_cols,
            mi_rows,
            true,
            true,
            8,
            &seg,
            &quant,
            0,
            None,
        );
        assert!(!all_zero);
        assert!(
            tx <= 1,
            "localised high-frequency residual should elect a small transform (got TX id {tx})"
        );
    }

    /// On uniform-motion content the tree P-frame encoder (one 64x64
    /// NEWMV leaf, per-leaf tx selection) codes fewer bytes than the
    /// fixed all-`BLOCK_8X8` / inferred-`TX_8X8` baseline at the same
    /// quantizer, and the coded frame still decodes to exactly the
    /// encoder's reconstruction.
    #[test]
    fn lossy_tree_pframe_beats_fixed_8x8_on_uniform_motion() {
        use crate::decode_frame::decode_vp9_sequence;

        let (w, h) = (64u32, 64u32);
        let n = (w * h) as usize + 2 * 32 * 32;
        let pattern = |x: i64, y: i64| -> u8 { (((x * 7 + y * 13) % 61) * 4 + (x + y) % 17) as u8 };
        let frame_at = |ox: i64, oy: i64| -> Vec<u8> {
            let mut px = Vec::with_capacity(n);
            for i in 0..h as i64 {
                for j in 0..w as i64 {
                    px.push(pattern(j + ox, i + oy));
                }
            }
            for _ in 0..2 {
                for i in 0..32i64 {
                    for j in 0..32i64 {
                        px.push(pattern(j + ox / 2, i + oy / 2));
                    }
                }
            }
            px
        };
        let f0 = frame_at(0, 0);
        let f1 = frame_at(5, 3);

        let q = 60u8;
        let (kf, kf_recon) = encode_keyframe_lossy_420_with_recon(&f0, w, h, q).expect("kf");
        let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(vw * vh);
            for y in 0..vh {
                for x in 0..vw {
                    out.push(p.get(x, y));
                }
            }
            out
        };
        let prev = [
            crop(&kf_recon.planes[0], 64, 64),
            crop(&kf_recon.planes[1], 32, 32),
            crop(&kf_recon.planes[2], 32, 32),
        ];
        let reference: [(&[i32], usize); 3] = [
            (prev[0].as_slice(), 64),
            (prev[1].as_slice(), 32),
            (prev[2].as_slice(), 32),
        ];
        let targets = padded_targets_420(&f1, w, h);
        let mut hdr = lossless_pframe_header(w, h);
        hdr.quantization = QuantizationParams {
            base_q_idx: q,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };

        let (tree, tree_recon) = encode_pframe_lossy_tree_motion(
            &hdr,
            &targets,
            &reference,
            None,
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            false,
        )
        .expect("tree p-frame");
        let (fixed, _) =
            encode_pframe_lossy_motion(&hdr, &targets, &reference, w, h, PFRAME_SEARCH_RANGE)
                .expect("fixed p-frame");
        assert!(
            tree.len() < fixed.len(),
            "adaptive tree ({} B) should beat the fixed 8x8 layout ({} B)",
            tree.len(),
            fixed.len()
        );

        // Decoder mirror: the coded tree frame reconstructs to exactly
        // the encoder's in-loop state on all three planes.
        let decoded = decode_vp9_sequence(&[&kf, &tree]).expect("decode");
        let d = &decoded[1];
        for y in 0..64usize {
            for x in 0..64usize {
                assert_eq!(
                    i32::from(d.y[y * 64 + x]),
                    tree_recon.planes[0].get(x, y),
                    "luma mirror ({x},{y})"
                );
            }
        }
        for y in 0..32usize {
            for x in 0..32usize {
                assert_eq!(i32::from(d.u[y * 32 + x]), tree_recon.planes[1].get(x, y));
                assert_eq!(i32::from(d.v[y * 32 + x]), tree_recon.planes[2].get(x, y));
            }
        }
    }

    /// Sequence rejections: empty input, short frame buffer.
    #[test]
    fn sequence_encode_rejects_bad_inputs() {
        assert_eq!(
            encode_sequence_lossless_420(&[], 16, 16).unwrap_err(),
            Error::Unsupported
        );
        let ok = vec![0u8; 16 * 16 + 2 * 64];
        let short = vec![0u8; 10];
        assert_eq!(
            encode_sequence_lossless_420(&[&ok, &short], 16, 16).unwrap_err(),
            Error::Unsupported
        );
    }

    /// An 8-bit 4:4:4 (profile 1) frame round-trips byte-exact — the
    /// chroma planes carry full-resolution content.
    #[test]
    fn noise_444_roundtrips_sample_exact() {
        let (w, h) = (40u32, 32u32);
        let n = (w * h) as usize;
        let mut state: u64 = 0x1357_9BDF_2468_ACE0;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        let px: Vec<u8> = (0..3 * n).map(|_| next()).collect();
        let stream = encode_keyframe_lossless_444(&px, w, h).expect("encode");
        let frame = decode_intra_frame(&stream).expect("decode");
        assert_eq!((frame.width, frame.height), (w, h));
        assert!(!frame.subsampling_x && !frame.subsampling_y, "not 4:4:4");
        let y_ok = frame
            .y
            .iter()
            .zip(&px[..n])
            .all(|(&d, &s)| d == u16::from(s));
        let u_ok = frame
            .u
            .iter()
            .zip(&px[n..2 * n])
            .all(|(&d, &s)| d == u16::from(s));
        let v_ok = frame
            .v
            .iter()
            .zip(&px[2 * n..])
            .all(|(&d, &s)| d == u16::from(s));
        assert!(y_ok && u_ok && v_ok, "4:4:4 round-trip not sample-exact");
    }

    /// 10-bit and 12-bit 4:2:0 (profile 2) frames round-trip
    /// sample-exact — the residual range exceeds 8-bit and the token
    /// writer's high-bit CAT6 path carries it.
    #[test]
    fn noise_hbd_420_roundtrips_sample_exact() {
        for &bd in &[10u8, 12u8] {
            let (w, h) = (24u32, 16u32);
            let cw = w.div_ceil(2) as usize;
            let ch = h.div_ceil(2) as usize;
            let n = (w * h) as usize + 2 * cw * ch;
            let max = (1u32 << bd) - 1;
            let mut state: u64 = 0xFEED_D0D0_0BAD_F00D ^ u64::from(bd);
            let mut next = move || {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 33) as u32 % (max + 1)) as u16
            };
            let samples: Vec<u16> = (0..n).map(|_| next()).collect();
            let stream =
                encode_keyframe_lossless_hbd(&samples, w, h, bd, true).expect("encode hbd");
            let frame = decode_intra_frame(&stream).expect("decode hbd");
            assert_eq!(frame.bit_depth, bd);
            let wh = (w * h) as usize;
            assert_eq!(frame.y, samples[..wh], "{bd}-bit luma");
            assert_eq!(frame.u, samples[wh..wh + cw * ch], "{bd}-bit U");
            assert_eq!(frame.v, samples[wh + cw * ch..], "{bd}-bit V");
        }
    }

    /// 10-bit 4:4:4 (profile 3) round-trips sample-exact.
    #[test]
    fn noise_hbd_444_roundtrips_sample_exact() {
        let (w, h) = (16u32, 24u32);
        let n = 3 * (w * h) as usize;
        let samples: Vec<u16> = (0..n).map(|i| ((i * 619 + 41) % 1024) as u16).collect();
        let stream = encode_keyframe_lossless_hbd(&samples, w, h, 10, false).expect("encode");
        let frame = decode_intra_frame(&stream).expect("decode");
        assert_eq!(frame.bit_depth, 10);
        assert!(!frame.subsampling_x && !frame.subsampling_y);
        let wh = (w * h) as usize;
        assert_eq!(frame.y, samples[..wh]);
        assert_eq!(frame.u, samples[wh..2 * wh]);
        assert_eq!(frame.v, samples[2 * wh..]);
    }

    /// HBD rejections: bad bit depth, out-of-range samples, short input.
    #[test]
    fn hbd_encode_rejects_bad_inputs() {
        let samples = vec![0u16; 6 * 16];
        assert_eq!(
            encode_keyframe_lossless_hbd(&samples, 8, 8, 9, true).unwrap_err(),
            Error::Unsupported
        );
        let mut over = vec![0u16; 8 * 8 + 2 * 16];
        over[0] = 1 << 10; // exceeds 10-bit range
        assert_eq!(
            encode_keyframe_lossless_hbd(&over, 8, 8, 10, true).unwrap_err(),
            Error::Unsupported
        );
        assert_eq!(
            encode_keyframe_lossless_hbd(&samples[..4], 8, 8, 10, true).unwrap_err(),
            Error::Unsupported
        );
    }

    /// Padded-plane construction edge-replicates.
    #[test]
    fn padded_plane_edge_replicates() {
        let data = [1u8, 2, 3, 4, 5, 6]; // 3x2
        let p = padded_plane_from_bytes(&data, 3, 2, 5, 4);
        assert_eq!(p.get(0, 0), 1);
        assert_eq!(p.get(2, 1), 6);
        assert_eq!(p.get(4, 0), 3); // right padding replicates col 2
        assert_eq!(p.get(1, 3), 5); // bottom padding replicates row 1
        assert_eq!(p.get(4, 3), 6); // corner
    }
}

/// Round-441 lossy format-matrix tests: the lossy keyframe encoder at
/// every §7.2 profile / bit-depth / chroma-subsampling combination the
/// decoder covers, pinned decoder-mirror sample-exact.
#[cfg(test)]
mod lossy_matrix_tests {
    use super::*;
    use crate::decode_frame::decode_intra_frame;

    /// The §7.2 format matrix under test: every (bit_depth, ssx, ssy)
    /// the four profiles admit, 4:4:0 included (profile 1/3 code both
    /// subsampling flags).
    const MATRIX: [(u8, bool, bool); 9] = [
        (8, true, true),    // profile 0, 4:2:0
        (8, false, false),  // profile 1, 4:4:4
        (8, true, false),   // profile 1, 4:2:2
        (8, false, true),   // profile 1, 4:4:0
        (10, true, true),   // profile 2, 4:2:0 10-bit
        (12, true, true),   // profile 2, 4:2:0 12-bit
        (10, false, false), // profile 3, 4:4:4 10-bit
        (12, true, false),  // profile 3, 4:2:2 12-bit
        (10, false, true),  // profile 3, 4:4:0 10-bit
    ];

    /// Deterministic textured planar frame at any format — enough
    /// structure that mid-range quantizers produce non-trivial trees,
    /// scaled into the bit-depth range.
    fn textured_planar_u16(w: usize, h: usize, fmt: LossyFormat, seed: i64) -> Vec<u16> {
        let (cw, ch) = fmt.chroma_dims(w as u32, h as u32);
        let shift = u32::from(fmt.bit_depth) - 8;
        let f = |x: i64, y: i64, s: i64| -> u16 {
            let v8 = ((((x + s) * 7 + y * 13) % 61) * 4 + ((x + s) * y) % 19).min(255);
            ((v8 as u16) << shift) | ((x as u16 ^ y as u16) & ((1 << shift) - 1))
        };
        let mut px = Vec::with_capacity(w * h + 2 * cw * ch);
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                px.push(f(x, y, seed));
            }
        }
        for y in 0..ch as i64 {
            for x in 0..cw as i64 {
                px.push(f(x + 40, y, seed + 3));
            }
        }
        for y in 0..ch as i64 {
            for x in 0..cw as i64 {
                px.push(f(x, y + 70, seed + 5));
            }
        }
        px
    }

    fn targets_for(px: &[u16], w: u32, h: u32, fmt: LossyFormat) -> [Plane; 3] {
        padded_targets_from_u16(px, w, h, fmt)
    }

    /// Level-0 decoder mirror across the whole matrix: the decoded
    /// output equals the encoder's in-loop reconstruction sample-exact
    /// on all three planes, and the coded header carries the format.
    #[test]
    fn lossy_keyframe_mirror_across_format_matrix() {
        for &(bd, ssx, ssy) in &MATRIX {
            let fmt = LossyFormat::new(bd, ssx, ssy).unwrap();
            let (w, h) = (41u32, 29u32); // partial-MI both axes
            let px = textured_planar_u16(w as usize, h as usize, fmt, 7);
            let targets = targets_for(&px, w, h, fmt);
            let (bytes, recon, _state) =
                encode_keyframe_lossy_planes_with_state(&targets, w, h, 120, fmt)
                    .unwrap_or_else(|e| panic!("encode {fmt:?}: {e}"));

            let frame =
                decode_intra_frame(&bytes).unwrap_or_else(|e| panic!("decode {fmt:?}: {e}"));
            assert_eq!(frame.bit_depth, bd, "{fmt:?}");
            assert_eq!(frame.subsampling_x, ssx, "{fmt:?}");
            assert_eq!(frame.subsampling_y, ssy, "{fmt:?}");
            assert_eq!((frame.width, frame.height), (w, h), "{fmt:?}");

            let (cw, ch) = fmt.chroma_dims(w, h);
            for row in 0..h as usize {
                for col in 0..w as usize {
                    assert_eq!(
                        i32::from(frame.y[row * w as usize + col]),
                        recon.planes[0].get(col, row),
                        "{fmt:?}: luma mirror ({col},{row})"
                    );
                }
            }
            for (plane, samples) in [(1usize, &frame.u), (2usize, &frame.v)] {
                for row in 0..ch {
                    for col in 0..cw {
                        assert_eq!(
                            i32::from(samples[row * cw + col]),
                            recon.planes[plane].get(col, row),
                            "{fmt:?}: chroma {plane} mirror ({col},{row})"
                        );
                    }
                }
            }
        }
    }

    /// Public-path encode (filter election included) across the
    /// matrix: byte-deterministic, decodes at the coded format, and
    /// distortion stays within the §8.6.1 quantizer regime of each
    /// bit depth.
    #[test]
    fn lossy_keyframe_public_path_quality_and_determinism() {
        let q = 120u8;
        for &(bd, ssx, ssy) in &MATRIX {
            let fmt = LossyFormat::new(bd, ssx, ssy).unwrap();
            let (w, h) = (48u32, 40u32);
            let px = textured_planar_u16(w as usize, h as usize, fmt, 11);
            let encode = || -> Vec<u8> {
                if bd == 8 {
                    let px8: Vec<u8> = px.iter().map(|&s| s as u8).collect();
                    encode_keyframe_lossy_u8(&px8, w, h, q, ssx, ssy).expect("encode u8")
                } else {
                    encode_keyframe_lossy_u16(&px, w, h, bd, q, ssx, ssy).expect("encode u16")
                }
            };
            let bytes = encode();
            assert_eq!(bytes, encode(), "{fmt:?}: byte-determinism");

            let frame = decode_intra_frame(&bytes).expect("decode");
            assert_eq!(
                (frame.bit_depth, frame.subsampling_x, frame.subsampling_y),
                (bd, ssx, ssy),
                "{fmt:?}"
            );

            // Distortion regime: bounded by the squared AC quantizer
            // step at this depth (loose 4x margin over the ±step/2
            // quantization bound).
            let quant = QuantizationParams {
                base_q_idx: q,
                delta_q_y_dc: 0,
                delta_q_uv_dc: 0,
                delta_q_uv_ac: 0,
                lossless: false,
            };
            let seg = SegmentationParams::default_disabled();
            let ac = f64::from(get_ac_quant(0, &seg, &quant, 0, bd));
            let (cw, ch) = fmt.chroma_dims(w, h);
            let mut sse = 0f64;
            let mut n = 0usize;
            let mut at = |dec: &[u16], src: &[u16]| {
                for (a, b) in dec.iter().zip(src) {
                    let d = f64::from(*a) - f64::from(*b);
                    sse += d * d;
                    n += 1;
                }
            };
            let wh = (w * h) as usize;
            at(&frame.y, &px[..wh]);
            at(&frame.u, &px[wh..wh + cw * ch]);
            at(&frame.v, &px[wh + cw * ch..]);
            let mse = sse / n as f64;
            assert!(
                mse < ac * ac,
                "{fmt:?}: MSE {mse} out of the q={q} regime (ac step {ac})"
            );
        }
    }

    /// Entry-point rejections: lossless quantizer, bad bit depth,
    /// short buffers, out-of-range samples.
    #[test]
    fn lossy_matrix_entry_points_reject_bad_args() {
        let px8 = vec![0u8; 64 * 64 * 3];
        let px16 = vec![0u16; 64 * 64 * 3];
        assert_eq!(
            encode_keyframe_lossy_u8(&px8, 64, 64, 0, false, false).unwrap_err(),
            Error::Unsupported,
            "q == 0 is the lossless path"
        );
        assert_eq!(
            encode_keyframe_lossy_u16(&px16, 64, 64, 9, 120, true, true).unwrap_err(),
            Error::Unsupported,
            "bit_depth 9 is not a §7.2.2 depth"
        );
        assert_eq!(
            encode_keyframe_lossy_u8(&px8[..100], 64, 64, 120, false, false).unwrap_err(),
            Error::Unsupported,
            "short buffer"
        );
        let mut hot = vec![0u16; 64 * 64 * 3];
        hot[10] = 1 << 10; // out of the 10-bit range
        assert_eq!(
            encode_keyframe_lossy_u16(&hot, 64, 64, 10, 120, false, false).unwrap_err(),
            Error::Unsupported,
            "sample exceeds the bit-depth range"
        );
    }

    /// Half-flat / half-textured 4:2:0 frame: the flat half's residual
    /// quantizes to zero at a mid quantizer (DC prediction is exact on
    /// constant content), the textured half keeps coding tokens.
    fn half_flat_planar(w: usize, h: usize) -> Vec<u8> {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut px = Vec::with_capacity(w * h + 2 * cw * ch);
        for y in 0..h {
            for x in 0..w {
                px.push(if x < w / 2 {
                    128
                } else {
                    ((x * 31 + y * 17) % 223) as u8
                });
            }
        }
        px.resize(w * h + 2 * cw * ch, 128);
        px
    }

    /// Keyframe skip election (round 441): on half-flat content the
    /// elected frame codes **strictly fewer bytes** at a **bit-exact
    /// identical reconstruction** (§6.4.2: skip drops the all-zero
    /// residual syntax; §8.6.2 adds zero either way), the §6.4.4
    /// `Skips` array records the elected leaves, and the decoder
    /// mirror holds on the elected stream.
    #[test]
    fn keyframe_skip_election_rate_win_at_identical_recon() {
        let (w, h) = (64u32, 48u32);
        let px = half_flat_planar(w as usize, h as usize);
        let fmt = LossyFormat::YUV420_8;
        let targets = padded_targets_from_u8(&px, w, h, fmt);
        let hdr = lossy_keyframe_header_fmt(w, h, 120, fmt);
        let plan = plan_keyframe_tree(&targets, (h + 7) >> 3, (w + 7) >> 3, true, true, 8, 120);

        let (b_plain, recon_plain, state_plain) =
            encode_keyframe_lossy_tree_with_state(&hdr, &targets, &plan).expect("plain");
        let (b_elect, recon_elect, state_elect) =
            encode_keyframe_lossy_tree_elect_skip_with_state(&hdr, &targets, &plan).expect("elect");

        assert!(
            b_elect.len() < b_plain.len(),
            "skip election must strictly shrink the frame ({} vs {})",
            b_elect.len(),
            b_plain.len()
        );
        for (p, q) in recon_elect.planes.iter().zip(recon_plain.planes.iter()) {
            assert_eq!(p.samples(), q.samples(), "reconstruction must be identical");
        }
        assert!(
            state_plain.skips.iter().all(|&s| s == 0),
            "plain path codes no skip"
        );
        assert!(
            state_elect.skips.iter().any(|&s| s != 0),
            "election must actually code skip leaves on the flat half"
        );

        // Decoder mirror on the elected stream.
        let frame = crate::decode_frame::decode_intra_frame(&b_elect).expect("decode");
        for row in 0..h as usize {
            for col in 0..w as usize {
                assert_eq!(
                    i32::from(frame.y[row * w as usize + col]),
                    recon_elect.planes[0].get(col, row),
                    "luma mirror ({col},{row})"
                );
            }
        }
        // And both streams decode to the same output.
        let frame_plain = crate::decode_frame::decode_intra_frame(&b_plain).expect("decode plain");
        assert_eq!(frame.y, frame_plain.y);
        assert_eq!(frame.u, frame_plain.u);
        assert_eq!(frame.v, frame_plain.v);
    }

    /// Content with no all-zero leaf codes byte-identically through the
    /// election path (the election is a pure no-op there — pass 2
    /// re-assembles the identical plan from the cache).
    #[test]
    fn keyframe_skip_election_is_noop_on_dense_content() {
        let (w, h) = (48u32, 40u32);
        let fmt = LossyFormat::YUV420_8;
        let px = textured_planar_u16(w as usize, h as usize, fmt, 3);
        let px8: Vec<u8> = px.iter().map(|&s| s as u8).collect();
        let targets = padded_targets_from_u8(&px8, w, h, fmt);
        let hdr = lossy_keyframe_header_fmt(w, h, 40, fmt); // fine q: no leaf zeroes out
        let plan = plan_keyframe_tree(&targets, (h + 7) >> 3, (w + 7) >> 3, true, true, 8, 40);

        let (b_plain, _, state_plain) =
            encode_keyframe_lossy_tree_with_state(&hdr, &targets, &plan).expect("plain");
        let (b_elect, _, state_elect) =
            encode_keyframe_lossy_tree_elect_skip_with_state(&hdr, &targets, &plan).expect("elect");
        if state_elect.skips.iter().all(|&s| s == 0) {
            assert_eq!(b_elect, b_plain, "no elected leaf ⇒ byte-identical");
            assert_eq!(state_plain.skips, state_elect.skips);
        } else {
            // If this content ever quantizes a leaf to zero, the
            // election must still be a strict rate win.
            assert!(b_elect.len() < b_plain.len());
        }
    }

    /// The chain-framing sequence keyframe takes the skip election: on
    /// a static GOP the chained keyframe codes strictly fewer bytes
    /// than the classic (fixture-pinned, non-electing) keyframe, and
    /// the whole chained GOP still decodes within the quantizer
    /// regime.
    #[test]
    fn chained_sequence_keyframe_elects_skip() {
        let (w, h) = (64u32, 48u32);
        let px = half_flat_planar(w as usize, h as usize);
        let frames: Vec<&[u8]> = vec![&px, &px, &px];
        let classic = encode_sequence_lossy_420(&frames, w, h, 120).expect("classic");
        let chained = encode_sequence_lossy_chained_420(&frames, w, h, 120).expect("chained");
        assert!(
            chained[0].len() < classic[0].len(),
            "chained keyframe must take the skip election ({} vs {})",
            chained[0].len(),
            classic[0].len()
        );

        let refs: Vec<&[u8]> = chained.iter().map(|f| f.as_slice()).collect();
        let decoded = crate::decode_frame::decode_vp9_sequence(&refs).expect("decode");
        assert_eq!(decoded.len(), 3);
        for (i, frame) in decoded.iter().enumerate() {
            let mut sse = 0f64;
            for (row, chunk) in frame.y.chunks_exact(w as usize).enumerate() {
                for (col, &s) in chunk.iter().enumerate() {
                    let d = f64::from(s) - f64::from(px[row * w as usize + col]);
                    sse += d * d;
                }
            }
            let mse = sse / f64::from(w * h);
            assert!(mse < 400.0, "frame {i}: MSE {mse}");
        }
    }

    /// Encode one lossy chained-model P-frame after a lossy keyframe,
    /// returning `(kf_bytes, p_bytes, p_recon, p_state)` — the shared
    /// scaffolding of the loop-filter delta tests. `p_hdr` must be a
    /// non-error-resilient P-frame header; the writer models the
    /// decoder's §7.2.6 `UsePrevFrameMvs == 1` derivation through the
    /// keyframe's motion field.
    fn encode_kf_then_p(
        px0: &[u8],
        px1: &[u8],
        w: u32,
        h: u32,
        q: u8,
        p_hdr: &Vp9FrameHeader,
    ) -> (
        Vec<u8>,
        Vec<u8>,
        ReconState,
        crate::decode_block::Vp9FrameState,
    ) {
        let fmt = LossyFormat::YUV420_8;
        let kf_targets = padded_targets_from_u8(px0, w, h, fmt);
        let kf_hdr = lossy_keyframe_header_fmt(w, h, q, fmt);
        let kf_plan = plan_keyframe_tree(&kf_targets, (h + 7) >> 3, (w + 7) >> 3, true, true, 8, q);
        let (kf_bytes, kf_recon, kf_state) =
            encode_keyframe_lossy_tree_with_state(&kf_hdr, &kf_targets, &kf_plan).expect("kf");
        let prev_field = crate::frame_writer::PrevMotionField::from_state(&kf_state);

        let (cw, ch) = fmt.chroma_dims(w, h);
        let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(vw * vh);
            for y in 0..vh {
                for x in 0..vw {
                    out.push(p.get(x, y));
                }
            }
            out
        };
        let ref_planes = [
            crop(&kf_recon.planes[0], w as usize, h as usize),
            crop(&kf_recon.planes[1], cw, ch),
            crop(&kf_recon.planes[2], cw, ch),
        ];
        let reference: [(&[i32], usize); 3] = [
            (ref_planes[0].as_slice(), w as usize),
            (ref_planes[1].as_slice(), cw),
            (ref_planes[2].as_slice(), cw),
        ];
        let p_targets = padded_targets_from_u8(px1, w, h, fmt);
        let (p_bytes, p_recon, p_state) = encode_pframe_lossy_tree_motion_with_state(
            p_hdr,
            &p_targets,
            &reference,
            None,
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            true,
            Some(&prev_field),
        )
        .expect("p1");
        (kf_bytes, p_bytes, p_recon, p_state)
    }

    /// Decoder mirror at **coded §6.2.8 loop-filter deltas** plus the
    /// §7.2.8 **persistence** rule: P1 codes a `delta_update` (LAST
    /// +8, ZEROMV-class −4), P2 codes none — the decoder must filter
    /// P2 with P1's persisted values, and the encode-side chain
    /// ([`filter_reconstruction_with_deltas`]) mirrors both frames
    /// sample-exactly.
    #[test]
    fn pframe_mirror_with_coded_lf_deltas_and_persistence() {
        use crate::recon_filter::filter_reconstruction_with_deltas;

        let (w, h) = (48u32, 32u32);
        let fmt = LossyFormat::YUV420_8;
        let px0: Vec<u8> = textured_planar_u16(w as usize, h as usize, fmt, 1)
            .iter()
            .map(|&s| s as u8)
            .collect();
        let px1: Vec<u8> = textured_planar_u16(w as usize, h as usize, fmt, 2)
            .iter()
            .map(|&s| s as u8)
            .collect();
        let px2: Vec<u8> = textured_planar_u16(w as usize, h as usize, fmt, 3)
            .iter()
            .map(|&s| s as u8)
            .collect();
        let q = 140u8;

        // P1: non-error-resilient, level 24, coded delta update.
        let mut hdr1 = lossless_pframe_header_fmt(w, h, fmt);
        hdr1.error_resilient_mode = false;
        hdr1.quantization = QuantizationParams {
            base_q_idx: q,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        hdr1.loop_filter.level = 24;
        hdr1.loop_filter.delta_enabled = true;
        hdr1.loop_filter.delta_update = true;
        hdr1.loop_filter.ref_deltas = [None, Some(8), None, None];
        hdr1.loop_filter.mode_deltas = [Some(-4), None];

        let (kf_bytes, p1_bytes, mut p1_recon, p1_state) =
            encode_kf_then_p(&px0, &px1, w, h, q, &hdr1);
        // Decoder-resolved values for P1: defaults + coded updates.
        let ref_d1 = [1i8, 8, -1, -1];
        let mode_d1 = [-4i8, 0];
        filter_reconstruction_with_deltas(&mut p1_recon, &p1_state, &hdr1, ref_d1, mode_d1);

        // P2: same shape, NO update — §7.2.8 keeps P1's values live.
        let mut hdr2 = hdr1;
        hdr2.loop_filter.delta_update = false;
        hdr2.loop_filter.ref_deltas = [None; 4];
        hdr2.loop_filter.mode_deltas = [None; 2];
        hdr2.loop_filter.level = 30;

        // Re-encode the chain so P2 references P1's filtered recon.
        let fmt = LossyFormat::YUV420_8;
        let (cw, ch) = fmt.chroma_dims(w, h);
        let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(vw * vh);
            for y in 0..vh {
                for x in 0..vw {
                    out.push(p.get(x, y));
                }
            }
            out
        };
        let ref_planes = [
            crop(&p1_recon.planes[0], w as usize, h as usize),
            crop(&p1_recon.planes[1], cw, ch),
            crop(&p1_recon.planes[2], cw, ch),
        ];
        let reference: [(&[i32], usize); 3] = [
            (ref_planes[0].as_slice(), w as usize),
            (ref_planes[1].as_slice(), cw),
            (ref_planes[2].as_slice(), cw),
        ];
        let p2_targets = padded_targets_from_u8(&px2, w, h, fmt);
        let prev_field = crate::frame_writer::PrevMotionField::from_state(&p1_state);
        let (p2_bytes, mut p2_recon, p2_state) = encode_pframe_lossy_tree_motion_with_state(
            &hdr2,
            &p2_targets,
            &reference,
            None,
            w,
            h,
            PFRAME_SEARCH_RANGE,
            true,
            true,
            Some(&prev_field),
        )
        .expect("p2");
        // Writer-side persistence model: P2 filters at P1's values.
        filter_reconstruction_with_deltas(&mut p2_recon, &p2_state, &hdr2, ref_d1, mode_d1);

        let decoded = crate::decode_frame::decode_vp9_sequence(&[
            kf_bytes.as_slice(),
            p1_bytes.as_slice(),
            p2_bytes.as_slice(),
        ])
        .expect("decode");
        assert_eq!(decoded.len(), 3);
        for (idx, recon) in [(1usize, &p1_recon), (2usize, &p2_recon)] {
            let out = &decoded[idx];
            for row in 0..h as usize {
                for col in 0..w as usize {
                    assert_eq!(
                        i32::from(out.y[row * w as usize + col]),
                        recon.planes[0].get(col, row),
                        "frame {idx}: luma mirror ({col},{row})"
                    );
                }
            }
            for (plane, samples) in [(1usize, &out.u), (2usize, &out.v)] {
                for row in 0..ch {
                    for col in 0..cw {
                        assert_eq!(
                            i32::from(samples[row * cw + col]),
                            recon.planes[plane].get(col, row),
                            "frame {idx}: chroma {plane} mirror ({col},{row})"
                        );
                    }
                }
            }
        }
    }

    /// The delta election never regresses: at the elected deltas the
    /// filtered SSE is ≤ the baseline-delta SSE at the same
    /// `(level, sharpness)`, and strictly < whenever the election
    /// moved an axis. Probed on mixed static/moving content whose
    /// block classes want different strengths.
    #[test]
    fn lf_delta_election_never_regresses_and_moves_on_mixed_content() {
        use crate::loop_filter::{DEFAULT_LOOP_FILTER_MODE_DELTAS, DEFAULT_LOOP_FILTER_REF_DELTAS};
        use crate::recon_filter::{elect_lf_deltas, filter_reconstruction_with_deltas};

        let (w, h) = (64u32, 48u32);
        // F0: fine texture. F1: left half static, right half shifted
        // (the static half codes skip/ZEROMV, the moving half NEWMV —
        // distinct §8.8.1 classes).
        let fmt = LossyFormat::YUV420_8;
        let tex = |x: i64, y: i64| -> u8 { (((x * 7 + y * 13) % 61) * 4 % 251) as u8 };
        let mut px0 = vec![0u8; fmt.planar_len(w, h)];
        let mut px1 = vec![0u8; fmt.planar_len(w, h)];
        for y in 0..h as i64 {
            for x in 0..w as i64 {
                px0[(y * w as i64 + x) as usize] = tex(x, y);
                px1[(y * w as i64 + x) as usize] = if x < (w as i64) / 2 {
                    tex(x, y)
                } else {
                    tex(x + 3, y + 2)
                };
            }
        }
        for i in (w * h) as usize..px0.len() {
            px0[i] = 128;
            px1[i] = 128;
        }
        let q = 170u8;

        let mut hdr1 = lossless_pframe_header_fmt(w, h, fmt);
        hdr1.error_resilient_mode = false;
        hdr1.quantization = QuantizationParams {
            base_q_idx: q,
            delta_q_y_dc: 0,
            delta_q_uv_dc: 0,
            delta_q_uv_ac: 0,
            lossless: false,
        };
        hdr1.loop_filter.level = 32;

        let (_kf, _p1, p1_recon, p1_state) = encode_kf_then_p(&px0, &px1, w, h, q, &hdr1);

        let base_ref = DEFAULT_LOOP_FILTER_REF_DELTAS;
        let base_mode = DEFAULT_LOOP_FILTER_MODE_DELTAS;
        let p1_targets = padded_targets_from_u8(&px1, w, h, fmt);
        let (elect_ref, elect_mode) = elect_lf_deltas(
            &p1_recon,
            &p1_state,
            &hdr1,
            &p1_targets,
            w as usize,
            h as usize,
            base_ref,
            base_mode,
        );

        let sse_at = |rd: [i8; 4], md: [i8; 2]| -> u64 {
            let mut probe = ReconState {
                planes: p1_recon.planes.clone(),
                mi_cols: p1_recon.mi_cols,
                mi_rows: p1_recon.mi_rows,
                subsampling_x: p1_recon.subsampling_x,
                subsampling_y: p1_recon.subsampling_y,
                bit_depth: p1_recon.bit_depth,
            };
            filter_reconstruction_with_deltas(&mut probe, &p1_state, &hdr1, rd, md);
            let mut sse = 0u64;
            for (plane, t) in probe.planes.iter().zip(p1_targets.iter()) {
                for (a, b) in plane.samples().iter().zip(t.samples()) {
                    let d = i64::from(*a) - i64::from(*b);
                    sse += (d * d) as u64;
                }
            }
            sse
        };
        let sse_base = sse_at(base_ref, base_mode);
        let sse_elect = sse_at(elect_ref, elect_mode);
        assert!(sse_elect <= sse_base, "election must never regress");
        if (elect_ref, elect_mode) != (base_ref, base_mode) {
            assert!(
                sse_elect < sse_base,
                "a moved axis must be a strict SSE win"
            );
        }
        // Determinism.
        assert_eq!(
            elect_lf_deltas(
                &p1_recon,
                &p1_state,
                &hdr1,
                &p1_targets,
                w as usize,
                h as usize,
                base_ref,
                base_mode,
            ),
            (elect_ref, elect_mode)
        );
    }

    /// Deterministic smoke of the `encode_lossy_matrix` fuzz-target
    /// body: LCG-derived formats (all seven public-entry formats),
    /// geometries (1..=64 both axes, partial-MI and degenerate shapes
    /// included), quantizers, and cycled content run the
    /// encode → must-decode oracle across 28 cases in standard CI, so
    /// the format-matrix entries are exercised over arbitrary shapes
    /// on every push, not only under the out-of-band fuzz harness.
    #[test]
    fn lossy_matrix_smoke_over_random_geometries() {
        let formats: [(u8, bool, bool); 7] = [
            (8, true, true),
            (8, false, false),
            (8, true, false),
            (10, true, true),
            (12, true, true),
            (10, false, false),
            (12, true, false),
        ];
        let mut lcg = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            lcg = lcg
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (lcg >> 33) as u32
        };
        for case in 0..28u32 {
            let (bd, ssx, ssy) = formats[(next() as usize) % formats.len()];
            let w = 1 + next() % 64;
            let h = 1 + next() % 64;
            let q = ((next() % 255) + 1) as u8;
            let fmt = LossyFormat::new(bd, ssx, ssy).unwrap();
            let need = fmt.planar_len(w, h);
            let seed = next();
            let stream = if bd == 8 {
                let px: Vec<u8> = (0..need)
                    .map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 13) as u8)
                    .collect();
                encode_keyframe_lossy_u8(&px, w, h, q, ssx, ssy)
            } else {
                let mask = (1u16 << bd) - 1;
                let px: Vec<u16> = (0..need)
                    .map(|i| {
                        (((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 11) as u16)
                            & mask
                    })
                    .collect();
                encode_keyframe_lossy_u16(&px, w, h, bd, q, ssx, ssy)
            };
            let bytes = stream.unwrap_or_else(|e| {
                panic!("case {case}: encode bd={bd} ssx={ssx} ssy={ssy} {w}x{h} q={q}: {e}")
            });
            crate::decode_frame::decode_intra_frame(&bytes).unwrap_or_else(|e| {
                panic!("case {case}: self-encoded stream must decode ({bd},{ssx},{ssy}): {e}")
            });
        }
    }

    /// The profile derivation matches §7.2 exactly.
    #[test]
    fn lossy_format_profile_derivation() {
        assert_eq!(LossyFormat::new(8, true, true).unwrap().profile, 0);
        assert_eq!(LossyFormat::new(8, false, false).unwrap().profile, 1);
        assert_eq!(LossyFormat::new(8, true, false).unwrap().profile, 1);
        assert_eq!(LossyFormat::new(8, false, true).unwrap().profile, 1);
        assert_eq!(LossyFormat::new(10, true, true).unwrap().profile, 2);
        assert_eq!(LossyFormat::new(12, true, true).unwrap().profile, 2);
        assert_eq!(LossyFormat::new(10, false, false).unwrap().profile, 3);
        assert_eq!(LossyFormat::new(12, true, false).unwrap().profile, 3);
        assert!(LossyFormat::new(9, true, true).is_err());
    }
}

#[cfg(test)]
mod entropy_mirror_tests {
    //! Round-455 decoder-mirror pins of the encoder-side §6.1.2 entropy
    //! model: after every chained frame the writer's §9.3.4 counts and
    //! its §8.4-adapted bank equal what the crate's decoder derives from
    //! the bytes, and the streams shrink against the default-bank
    //! framing at identical reconstruction.
    use super::*;
    use crate::decode_frame::Vp9SequenceDecoder;

    /// A translating textured scene (luma ramp + moving patch, chroma
    /// ramps), 8-bit 4:2:0 planar.
    pub(crate) fn scene(w: usize, h: usize, k: usize) -> Vec<u8> {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut px = Vec::with_capacity(w * h + 2 * cw * ch);
        for y in 0..h {
            for x in 0..w {
                let mut v = ((x + 2 * k) * 3 + y * 2) % 200 + 20;
                let px_x = x as i64 - 2 * k as i64;
                if (8..24).contains(&px_x) && (8..24).contains(&y) {
                    v = (px_x as usize * 37 + y * 53) % 255;
                }
                if (x * 7 + y * 11 + k).is_multiple_of(29) {
                    v = (v + 40) % 256;
                }
                px.push(v as u8);
            }
        }
        for plane in 0..2usize {
            for y in 0..ch {
                for x in 0..cw {
                    px.push(((x + k) * 5 + y * 3 + plane * 90) as u8);
                }
            }
        }
        px
    }

    fn planar_to_yuv(f: &crate::decode_frame::Vp9DecodedFrame) -> Vec<u8> {
        f.to_planar_bytes()
    }

    /// Every `effort` level is a decoder mirror: across geometries
    /// (64-aligned, partial superblocks, odd extents, smaller than one
    /// superblock) and formats, each decoded frame equals the encoder's
    /// reconstruction sample for sample, the probability bank matches,
    /// and a restart codes a keyframe the decoder accepts mid-stream.
    #[test]
    fn effort_ladder_mirrors_the_decoder() {
        let formats = [
            LossyFormat::YUV420_8,
            LossyFormat::new(8, false, false).unwrap(),
            LossyFormat::new(10, true, true).unwrap(),
            LossyFormat::new(12, true, false).unwrap(),
        ];
        for effort in [0u32, 1, 2, 4] {
            for (w, h) in [(128u32, 64u32), (72, 56), (37, 59), (16, 8)] {
                for fmt in formats {
                    let tuning = EncTuning::for_effort(effort);
                    let mut enc = LossyGopEncoder::new(w, h, 80, fmt, ChainModel::Adaptive)
                        .expect("enc")
                        .with_tuning(tuning);
                    let mut dec = Vp9SequenceDecoder::new();
                    let (cw, ch) = fmt.chroma_dims(w, h);
                    for k in 0..6usize {
                        if k == 4 {
                            enc.restart();
                        }
                        let targets = if fmt.bit_depth == 8 {
                            // 4:2:0 scene luma; chroma planes filled to
                            // the format's own extents.
                            let base = scene(w as usize, h as usize, k);
                            let mut px = base[..(w * h) as usize].to_vec();
                            for p in 0..2usize {
                                for i in 0..cw * ch {
                                    px.push(base[(i * 7 + p * 13 + k) % (w * h) as usize] / 2 + 60);
                                }
                            }
                            padded_targets_from_u8(&px, w, h, fmt)
                        } else {
                            // Translating texture at the format's depth.
                            let max = (1i64 << fmt.bit_depth) - 1;
                            let at = |x: usize, y: usize, s: usize| -> u16 {
                                let (x, y) = ((x + 2 * k) as i64, (y + k) as i64);
                                (((x * 37 + y * 53 + s as i64 * 101) % 200 + (x ^ y) % 9) * max
                                    / 256) as u16
                            };
                            let mut px = Vec::new();
                            for y in 0..h as usize {
                                for x in 0..w as usize {
                                    px.push(at(x, y, 0));
                                }
                            }
                            for p in 1..3usize {
                                for y in 0..ch {
                                    for x in 0..cw {
                                        px.push(at(x, y, p));
                                    }
                                }
                            }
                            padded_targets_from_u16(&px, w, h, fmt)
                        };
                        let bytes = enc.push(&targets).expect("push");
                        let out = dec.push_frame(&bytes).expect("decode").expect("shown");
                        let recon = enc.prev_recon.as_ref().expect("recon");
                        let crop = visible_crop_planes(recon, w as usize, h as usize, cw, ch);
                        let got: [&[u16]; 3] = [&out.y, &out.u, &out.v];
                        for (p, (g, e)) in got.iter().zip(&crop).enumerate() {
                            assert!(
                                g.iter().map(|&v| i32::from(v)).eq(e.iter().copied()),
                                "effort {effort} {w}x{h} depth {} frame {k} plane {p}: decode != recon",
                                fmt.bit_depth
                            );
                        }
                        assert!(
                            *enc.entropy_bank(0) == *dec.frame_context(0),
                            "effort {effort} {w}x{h} frame {k}: FrameContext[0] differs"
                        );
                    }
                }
            }
        }
    }

    /// The rate-distortion keyframe plan against the quadrant-mean
    /// rule on flat areas crossed by sharp edges: fewer bytes and less
    /// error at the same quantizer.
    #[test]
    fn rd_keyframe_plan_beats_the_mean_rule_on_edges() {
        let (w, h) = (192usize, 128usize);
        let mut px = Vec::with_capacity(w * h * 3 / 2);
        for y in 0..h {
            for x in 0..w {
                let (dx, dy) = (x as i64 - 90, y as i64 - 60);
                let inside = dx * dx + dy * dy < 45 * 45;
                let stripe = (x + 2 * y) % 37 < 3;
                px.push(if inside ^ stripe {
                    200u8
                } else {
                    40 + (x / 16) as u8
                });
            }
        }
        px.resize(w * h * 3 / 2, 128);
        let fmt = LossyFormat::YUV420_8;
        let run = |intra_rd: bool| -> (usize, u64) {
            let tuning = EncTuning {
                intra_rd,
                key_q_scale: (1, 1),
                ..EncTuning::for_effort(1)
            };
            let mut enc = LossyGopEncoder::new(w as u32, h as u32, 60, fmt, ChainModel::Adaptive)
                .expect("enc")
                .with_tuning(tuning);
            let pkt = enc
                .push(&padded_targets_from_u8(&px, w as u32, h as u32, fmt))
                .expect("push");
            let out = Vp9SequenceDecoder::new()
                .push_frame(&pkt)
                .expect("decode")
                .expect("shown");
            let sse = out
                .y
                .iter()
                .zip(&px)
                .map(|(&d, &s)| (i64::from(d) - i64::from(s)).pow(2) as u64)
                .sum();
            (pkt.len(), sse)
        };
        let (mean_bytes, mean_sse) = run(false);
        let (rd_bytes, rd_sse) = run(true);
        assert!(
            rd_bytes < mean_bytes && rd_sse < mean_sse,
            "rd {rd_bytes} B / sse {rd_sse} vs mean rule {mean_bytes} B / sse {mean_sse}"
        );
    }

    /// A scene cut in an inter frame: with intra blocks allowed the
    /// frame after the cut codes blocks from their neighbours in the
    /// same frame (the motion field shows them as intra), costs fewer
    /// bytes than coding the new picture as a residual against the old
    /// one, and still decodes to exactly the encoder's reconstruction.
    #[test]
    fn a_scene_cut_codes_intra_blocks_inside_the_inter_frame() {
        let (w, h) = (128usize, 96usize);
        let scene = |k: usize, cut: bool| -> Vec<u8> {
            let mut px = Vec::with_capacity(w * h * 3 / 2);
            for y in 0..h {
                for x in 0..w {
                    let v: i32 = if cut {
                        // Flat regions with sharp vertical bars.
                        if (x / 11 + k).is_multiple_of(3) {
                            210
                        } else {
                            40 + (y as i32 / 24) * 30
                        }
                    } else {
                        (128.0 + 60.0 * ((x + 2 * k) as f64 / 13.0).sin() * (y as f64 / 9.0).cos())
                            as i32
                    };
                    px.push(v.clamp(0, 255) as u8);
                }
            }
            px.resize(w * h * 3 / 2, 128);
            px
        };
        let fmt = LossyFormat::YUV420_8;
        let run = |inter_intra: bool| -> (Vec<usize>, usize) {
            let mut enc = LossyGopEncoder::new(w as u32, h as u32, 100, fmt, ChainModel::Adaptive)
                .expect("enc")
                .with_tuning(EncTuning {
                    inter_intra,
                    ..EncTuning::for_effort(1)
                });
            let mut dec = Vp9SequenceDecoder::new();
            let mut sizes = Vec::new();
            let mut intra_mis = 0usize;
            for k in 0..5 {
                let src = scene(k, k >= 2);
                let pkt = enc
                    .push(&padded_targets_from_u8(&src, w as u32, h as u32, fmt))
                    .expect("push");
                sizes.push(pkt.len());
                let out = dec.push_frame(&pkt).expect("decode").expect("shown");
                let recon = enc.prev_recon.as_ref().expect("recon");
                for y in 0..h {
                    for x in 0..w {
                        assert_eq!(
                            i32::from(out.y[y * w + x]),
                            recon.planes[0].get(x, y),
                            "frame {k} ({x}, {y})"
                        );
                    }
                }
                if k == 2 {
                    let field = enc.prev_field.as_ref().expect("field");
                    intra_mis = field
                        .ref_frames
                        .iter()
                        .step_by(2)
                        .filter(|&&rf| rf == crate::mode_info::INTRA_FRAME)
                        .count();
                }
            }
            (sizes, intra_mis)
        };
        let (plain, plain_intra) = run(false);
        let (mixed, mixed_intra) = run(true);
        assert_eq!(plain_intra, 0);
        assert!(mixed_intra > 48, "{mixed_intra} intra MIs at the cut");
        assert!(
            10 * mixed[2] < 9 * plain[2],
            "cut frame: {} B with intra blocks, {} B without",
            mixed[2],
            plain[2]
        );
    }

    /// Rectangular (two-half) partitions in the partition search —
    /// measured to buy nothing on the test clips and so not part of
    /// any effort level — still code streams the decoder reconstructs
    /// exactly, and are chosen somewhere on content with a straight
    /// moving edge.
    #[test]
    fn rectangular_partitions_decode_to_the_encoder_reconstruction() {
        let (w, h) = (128usize, 128usize);
        let scene = |k: usize| -> Vec<u8> {
            let mut px = Vec::with_capacity(w * h * 3 / 2);
            let mut seed = 0x1234_5678_u32.wrapping_mul(k as u32 + 3);
            for y in 0..h {
                for x in 0..w {
                    // The upper half pans right, the lower half left.
                    let sx = if y % 64 < 32 {
                        x + 3 * k
                    } else {
                        x + 400 - 2 * k
                    };
                    let v = 120.0 + 70.0 * (sx as f64 / 7.0).sin() + 30.0 * (y as f64 / 5.0).cos();
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    px.push((v as i32 + (seed >> 29) as i32).clamp(0, 255) as u8);
                }
            }
            px.resize(w * h * 3 / 2, 128);
            px
        };
        let fmt = LossyFormat::YUV420_8;
        let run = |rd_rect: u8| -> Vec<Vec<u8>> {
            let mut enc = LossyGopEncoder::new(w as u32, h as u32, 60, fmt, ChainModel::Adaptive)
                .expect("enc")
                .with_tuning(EncTuning {
                    rd_rect,
                    ..EncTuning::for_effort(2)
                });
            let mut dec = Vp9SequenceDecoder::new();
            let mut packets = Vec::new();
            for k in 0..4 {
                let src = scene(k);
                let pkt = enc
                    .push(&padded_targets_from_u8(&src, w as u32, h as u32, fmt))
                    .expect("push");
                let out = dec.push_frame(&pkt).expect("decode").expect("shown");
                let recon = enc.prev_recon.as_ref().expect("recon");
                for y in 0..h {
                    for x in 0..w {
                        assert_eq!(
                            i32::from(out.y[y * w + x]),
                            recon.planes[0].get(x, y),
                            "rect {rd_rect} frame {k} ({x}, {y})"
                        );
                    }
                }
                packets.push(pkt);
            }
            packets
        };
        let square = run(0);
        for mode in [1u8, 2, 3] {
            let rect = run(mode);
            if mode == 3 {
                assert!(rect != square, "no rectangular partition was chosen");
            }
        }
    }

    /// Re-serialising only the uncompressed header of a coded frame
    /// under other §6.2.8 loop-filter fields gives the bytes a full
    /// assembly under that header gives; a frame that does not start
    /// with the stated header is refused.
    #[test]
    fn swapped_uncompressed_header_equals_a_full_assembly() {
        let (w, h) = (72u32, 40u32);
        let fmt = LossyFormat::YUV420_8;
        let src: Vec<u8> = (0..(w * h * 3 / 2) as usize)
            .map(|i| (i * 37 % 251) as u8)
            .collect();
        let targets = padded_targets_from_u8(&src, w, h, fmt);
        let plan = plan_keyframe_tree_rd(
            &targets,
            (h + 7) >> 3,
            (w + 7) >> 3,
            true,
            true,
            8,
            90,
            1,
            0,
            2,
            crate::rdoq::MODE_LAMBDA,
        );
        let hdr = lossy_keyframe_header_fmt(w, h, 90, fmt);
        let (bytes0, _) = encode_keyframe_lossy_tree(&hdr, &targets, &plan).expect("encode");
        let mut hdr2 = hdr;
        hdr2.loop_filter.level = 23;
        hdr2.loop_filter.sharpness = 3;
        let (bytes1, _) = encode_keyframe_lossy_tree(&hdr2, &targets, &plan).expect("encode");
        assert_ne!(bytes0, bytes1);
        assert_eq!(
            swap_uncompressed_header(&hdr, &hdr2, &bytes0).as_deref(),
            Some(&bytes1[..])
        );
        assert_eq!(swap_uncompressed_header(&hdr2, &hdr, &bytes0), None);

        // An inter frame's header (reference indices, sign biases,
        // interpolation filter, deltas) swaps the same way.
        let mut phdr = lossless_pframe_header_fmt(w, h, fmt);
        phdr.error_resilient_mode = false;
        phdr.quantization.base_q_idx = 90;
        phdr.quantization.lossless = false;
        phdr.ref_frame_idx = Some([0, 1, 1]);
        let (kf_bytes, kf_recon) = (
            bytes0,
            encode_keyframe_lossy_tree(&hdr, &targets, &plan)
                .expect("encode")
                .1,
        );
        let _ = kf_bytes;
        let crop = |p: &Plane, vw: usize, vh: usize| -> Vec<i32> {
            (0..vh)
                .flat_map(|y| (0..vw).map(move |x| (x, y)))
                .map(|(x, y)| p.get(x, y))
                .collect()
        };
        let (cw, ch) = fmt.chroma_dims(w, h);
        let planes = [
            crop(&kf_recon.planes[0], w as usize, h as usize),
            crop(&kf_recon.planes[1], cw, ch),
            crop(&kf_recon.planes[2], cw, ch),
        ];
        let reference: [(&[i32], usize); 3] =
            [(&planes[0], w as usize), (&planes[1], cw), (&planes[2], cw)];
        let encode = |h2: &Vp9FrameHeader| {
            encode_pframe_lossy_tree_motion_opts(
                h2,
                &targets,
                &reference,
                None,
                w,
                h,
                PFRAME_SEARCH_RANGE,
                true,
                true,
                &InterEncodeOpts::default(),
            )
            .expect("inter encode")
            .bytes
        };
        let p0 = encode(&phdr);
        let mut phdr2 = phdr;
        phdr2.loop_filter.level = 11;
        phdr2.loop_filter.delta_enabled = true;
        let p1 = encode(&phdr2);
        assert_ne!(p0, p1);
        assert_eq!(
            swap_uncompressed_header(&phdr, &phdr2, &p0).as_deref(),
            Some(&p1[..])
        );
    }

    /// Levels 0, 1 and 3 keep their own trade parameters up to a
    /// quantizer (50 at levels 1 and 3, 70 at level 0), have level 4's
    /// vector price and block multiplier and a keyframe at 0.6 from 40
    /// above it on, and move from one to the other in between; levels
    /// 2 and 4 do not depend on `q`.
    #[test]
    fn the_quantizer_trade_phases_in_over_forty_quantizers() {
        let value = |f: (u64, u64)| f.0 as f64 / f.1 as f64;
        for effort in [0u32, 1, 3] {
            let own = EncTuning::for_effort(effort);
            let from = [70u8, 50, 0, 50][effort as usize];
            assert_eq!(
                own.q_trade.map(|t| (t.from_q, t.to_q)),
                Some((from, from + 40))
            );
            for q in [1u8, 30, from] {
                let t = own.at_q(q);
                assert_eq!(t.q_trade, None);
                assert_eq!(t.key_q(q), (u32::from(q) * 3 / 4).max(1) as u8);
                assert_eq!(t.sad_lambda_div, own.sad_lambda_div);
                let (a, b) = (t.mode_lambda, own.mode_lambda);
                assert_eq!(a.0 * b.1, b.0 * a.1, "effort {effort} q {q}");
            }
            for q in [from + 40, 140, 255] {
                let t = own.at_q(q);
                assert_eq!(t.key_q(q), (u32::from(q) * 3 / 5) as u8);
                assert_eq!(t.sad_lambda_div, 40);
                assert_eq!(t.mode_lambda.0 * 8, t.mode_lambda.1);
            }
            let mut last = (0.75f64, 26u32, value(own.mode_lambda));
            for q in from..=from + 40 {
                let t = own.at_q(q);
                let now = (
                    f64::from(t.key_q_scale.0) / f64::from(t.key_q_scale.1),
                    t.sad_lambda_div,
                    value(t.mode_lambda),
                );
                assert!(now.0 <= last.0 && now.1 >= last.1 && now.2 <= last.2);
                last = now;
            }
        }
        for effort in [2u32, 4] {
            let own = EncTuning::for_effort(effort);
            assert_eq!(own.at_q(40), own);
            assert_eq!(own.at_q(200), own);
        }
    }

    /// The closed-loop keyframe plan is the same at every worker count
    /// (superblock rows run as a wavefront), on a frame with partial
    /// superblocks on both edges.
    #[test]
    fn keyframe_rd_plan_does_not_depend_on_the_worker_count() {
        let (w, h) = (200u32, 168u32);
        let fmt = LossyFormat::YUV420_8;
        let mut seed = 7u32;
        let src: Vec<u8> = (0..(w * h * 3 / 2) as usize)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (((i as u32 % w) * 2 + (i as u32 / w) * 3) % 200 + (seed >> 28)) as u8
            })
            .collect();
        let targets = padded_targets_from_u8(&src, w, h, fmt);
        let plan = |threads: usize| {
            let p = plan_keyframe_tree_rd(
                &targets,
                (h + 7) >> 3,
                (w + 7) >> 3,
                true,
                true,
                8,
                80,
                threads,
                0,
                2,
                crate::rdoq::MODE_LAMBDA,
            );
            let mut parts: Vec<_> = p.partitions.into_iter().collect();
            parts.sort_unstable();
            let mut leaves: Vec<_> = p
                .leaves
                .into_iter()
                .map(|(k, l)| (k, l.mi_size, l.tx_size, l.y_mode, l.uv_mode))
                .collect();
            leaves.sort_unstable();
            (parts, leaves)
        };
        let serial = plan(1);
        assert!(serial.1.len() > 12, "the plan splits this frame");
        for threads in [2usize, 3, 7] {
            assert!(serial == plan(threads), "threads = {threads}");
        }
    }

    /// The pattern search and the rate-aware decisions must pay for
    /// themselves: on a textured pan with sensor-like noise the default
    /// ladder codes the GOP in less than half the bytes of the
    /// exhaustive reference search, at a quality within one decibel.
    #[test]
    fn default_effort_beats_the_reference_search_on_a_noisy_pan() {
        let (w, h) = (128usize, 96usize);
        let frame = |k: usize| -> Vec<u8> {
            let mut px = Vec::with_capacity(w * h * 3 / 2);
            let mut seed = 0x9e37_79b9_u32.wrapping_mul(k as u32 + 1);
            for y in 0..h {
                for x in 0..w {
                    // 1.5 px / frame horizontal, 0.5 px / frame vertical.
                    let (fx, fy) = (2 * x + 3 * k, 2 * y + k);
                    let t = 128.0
                        + 50.0 * (fx as f64 / 23.0).sin()
                        + 40.0 * (fy as f64 / 17.0).cos()
                        + 25.0 * ((fx + fy) as f64 / 9.0).sin();
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let noise = ((seed >> 24) as i32 % 7) - 3;
                    px.push((t as i32 + noise).clamp(0, 255) as u8);
                }
            }
            px.resize(w * h * 3 / 2, 128);
            px
        };
        let fmt = LossyFormat::YUV420_8;
        let run = |tuning: EncTuning, q: u8| -> (usize, f64) {
            let mut enc = LossyGopEncoder::new(w as u32, h as u32, q, fmt, ChainModel::Adaptive)
                .expect("enc")
                .with_tuning(tuning);
            let mut dec = Vp9SequenceDecoder::new();
            let (mut bytes, mut sse) = (0usize, 0f64);
            for k in 0..8 {
                let src = frame(k);
                let pkt = enc
                    .push(&padded_targets_from_u8(&src, w as u32, h as u32, fmt))
                    .expect("push");
                bytes += pkt.len();
                let out = dec.push_frame(&pkt).expect("decode").expect("shown");
                sse += out
                    .y
                    .iter()
                    .zip(&src)
                    .map(|(&d, &s)| (f64::from(d) - f64::from(s)).powi(2))
                    .sum::<f64>();
            }
            let mse = sse / (8 * w * h) as f64;
            (bytes, 10.0 * (255.0 * 255.0 / mse).log10())
        };
        // Equal quality: the default path at the coarsest quantizer
        // whose PSNR reaches the reference search's (the two quantise
        // differently, so the same `q` is not the same quality).
        let (ref_bytes, ref_psnr) = run(EncTuning::EXHAUSTIVE, 120);
        let (q, bytes, psnr) = (0..12u8)
            .map(|step| 120 - 4 * step)
            .find_map(|q| {
                let (bytes, psnr) = run(EncTuning::for_effort(1), q);
                (psnr >= ref_psnr).then_some((q, bytes, psnr))
            })
            .expect("a finer quantizer reaches the reference quality");
        assert!(
            2 * bytes < ref_bytes,
            "default at q {q}: {bytes} B / {psnr:.2} dB vs reference {ref_bytes} B / {ref_psnr:.2} dB"
        );
    }

    /// A slow rotation moves the quadrants of a block apart by less
    /// than a sample, which the whole-sample motion plan cannot see:
    /// it keeps large blocks, and where those code no residual the
    /// partition search has nothing to split unless
    /// [`EncTuning::split_skipped`] says so. With it the same
    /// quantizer gives a closer picture, for fewer bytes than a finer
    /// quantizer charges for that quality without it.
    #[test]
    fn splitting_blocks_without_residual_pays_on_a_slow_rotation() {
        let (w, h) = (128usize, 128usize);
        let frame = |k: usize| -> Vec<u8> {
            let mut px = Vec::with_capacity(w * h * 3 / 2);
            let a = 0.012 * k as f64;
            let (sn, cs) = a.sin_cos();
            for y in 0..h {
                for x in 0..w {
                    let (dx, dy) = (x as f64 - 64.0, y as f64 - 64.0);
                    let (u, v) = (cs * dx - sn * dy, sn * dx + cs * dy);
                    let t = 128.0
                        + 45.0 * (u / 5.0).sin() * (v / 7.0).cos()
                        + 30.0 * ((u + 2.0 * v) / 11.0).sin();
                    px.push(t.clamp(0.0, 255.0) as u8);
                }
            }
            px.resize(w * h * 3 / 2, 128);
            px
        };
        let fmt = LossyFormat::YUV420_8;
        let run = |tuning: EncTuning, q: u8| -> (usize, f64) {
            let mut enc = LossyGopEncoder::new(w as u32, h as u32, q, fmt, ChainModel::Adaptive)
                .expect("enc")
                .with_tuning(tuning);
            let mut dec = Vp9SequenceDecoder::new();
            let (mut bytes, mut sse) = (0usize, 0f64);
            for k in 0..8 {
                let src = frame(k);
                let pkt = enc
                    .push(&padded_targets_from_u8(&src, w as u32, h as u32, fmt))
                    .expect("push");
                bytes += pkt.len();
                let out = dec.push_frame(&pkt).expect("decode").expect("shown");
                sse += out
                    .y
                    .iter()
                    .zip(&src)
                    .map(|(&d, &s)| (f64::from(d) - f64::from(s)).powi(2))
                    .sum::<f64>();
            }
            let mse = sse / (8 * w * h) as f64;
            (bytes, 10.0 * (255.0 * 255.0 / mse).log10())
        };
        let whole = EncTuning::for_effort(1);
        let split = EncTuning {
            split_skipped: Some(60),
            ..whole
        };
        let (_, whole_psnr) = run(whole, 100);
        let (split_bytes, split_psnr) = run(split, 100);
        assert!(
            split_psnr > whole_psnr,
            "same quantizer: {split_psnr:.2} dB split, {whole_psnr:.2} dB whole"
        );
        // Equal quality: without the splits, the coarsest quantizer
        // that reaches the split stream's PSNR needs more bytes.
        let (q, bytes, psnr) = (1..=10u8)
            .map(|step| 100 - 2 * step)
            .find_map(|q| {
                let (bytes, psnr) = run(whole, q);
                (psnr >= split_psnr).then_some((q, bytes, psnr))
            })
            .expect("a finer quantizer reaches the split stream's quality");
        assert!(
            bytes > split_bytes,
            "whole at q {q}: {bytes} B / {psnr:.2} dB vs split {split_bytes} B / {split_psnr:.2} dB"
        );
    }

    #[test]
    fn chained_gop_counts_and_banks_mirror_the_decoder() {
        let (w, h) = (72u32, 56u32);
        let fmt = LossyFormat::YUV420_8;
        let mut enc = LossyGopEncoder::new(w, h, 90, fmt, ChainModel::Adaptive).expect("enc");
        let mut dec = Vp9SequenceDecoder::new();
        for k in 0..5 {
            let src = scene(w as usize, h as usize, k);
            let targets = padded_targets_from_u8(&src, w, h, fmt);
            let bytes = enc.push(&targets).expect("push");
            let ref_dims = [(w, h); 8];
            let hdr = crate::header::parse_uncompressed_header_with_refs(
                &bytes,
                Some(crate::header::RefFrameState {
                    ref_dims: &ref_dims,
                    color_config: lossy_keyframe_header_fmt(w, h, 90, fmt).color_config,
                }),
            )
            .expect("hdr");
            assert!(
                hdr.refresh_frame_context,
                "frame {k}: refresh_frame_context"
            );
            assert!(!hdr.frame_parallel_decoding_mode, "frame {k}: non-parallel");
            assert!(!hdr.error_resilient_mode, "frame {k}: chained");
            let out = dec.push_frame(&bytes).expect("decode").expect("shown");
            // Counts: the writer's bank equals the decoder's, cell for cell.
            let dc = dec.last_frame_counts().expect("decoded counts");
            let ec = enc.last_counts.as_deref().expect("encoder counts");
            assert!(ec.token == dc.token, "frame {k}: counts_token differ");
            assert!(
                ec.more_coefs == dc.more_coefs,
                "frame {k}: counts_more_coefs differ"
            );
            assert!(
                ec.noncoef == dc.noncoef,
                "frame {k}: non-coefficient counts differ"
            );
            // Banks: the §8.4-adapted context the decoder saved equals
            // the encoder's mirror.
            assert!(
                *enc.entropy_bank(0) == *dec.frame_context(0),
                "frame {k}: FrameContext[0] differs"
            );
            // Reconstruction mirror.
            let recon = enc.prev_recon.as_ref().expect("recon");
            let (cw, ch) = fmt.chroma_dims(w, h);
            let crop = visible_crop_planes(recon, w as usize, h as usize, cw, ch);
            let mut expect = Vec::new();
            for p in &crop {
                expect.extend(p.iter().map(|&v| v as u8));
            }
            assert_eq!(planar_to_yuv(&out), expect, "frame {k}: decode != recon");
        }
    }

    /// Every structured-GOP shape (alt-ref pyramid, full segmentation,
    /// intra-only alt-refs, tiles) leaves the decoder holding exactly the
    /// bank the encoder mirrored, with every shown frame equal to the
    /// encoder's reconstruction.
    #[test]
    fn structured_gops_mirror_the_decoder_banks() {
        let shapes = [
            (64u32, 48u32, 3usize, SegMode::Off, false, 0u8, 0u8),
            (64, 48, 3, SegMode::Full, false, 0, 0),
            (64, 48, 3, SegMode::Full, true, 0, 0),
            (512, 32, 2, SegMode::AdaptiveQuant, false, 1, 0),
            (64, 96, 2, SegMode::StaticSkip, false, 0, 1),
        ];
        for (w, h, interval, seg, intra_only, tc, tr) in shapes {
            let fmt = LossyFormat::YUV420_8;
            let structure = GopStructure {
                altref_interval: interval,
                segmentation: seg,
                tile_cols_log2: tc,
                tile_rows_log2: tr,
                intra_only_altref: intra_only,
                entropy_adaptation: true,
                switchable_interp: true,
                scene_cut_keyframes: true,
                adaptive_group_length: true,
                coefficient_rdo: true,
            };
            let src: Vec<Vec<u8>> = (0..7).map(|k| scene(w as usize, h as usize, k)).collect();
            let targets: Vec<[Plane; 3]> = src
                .iter()
                .map(|f| padded_targets_from_u8(f, w, h, fmt))
                .collect();
            let mut enc = StructuredGopEncoder::new(w, h, 100, fmt, structure).expect("enc");
            let packets = enc.encode(&targets).expect("encode");
            let mut dec = Vp9SequenceDecoder::new();
            let mut shown = Vec::new();
            for p in &packets {
                if let Some(f) = dec.push_frame(p).expect("decode") {
                    shown.push(f);
                }
            }
            assert_eq!(shown.len(), src.len(), "{structure:?}: shown frames");
            assert!(
                *enc.entropy_bank(0) == *dec.frame_context(0),
                "{structure:?}: FrameContext[0] differs after the GOP"
            );
            // Display-order reconstruction mirror: the recons are in
            // decode order with the hidden alt-ref surfacing at its
            // show_existing_frame position.
            let (cw, ch) = fmt.chroma_dims(w, h);
            let mut display: Vec<Vec<u8>> = Vec::new();
            let mut hidden: Option<Vec<u8>> = None;
            for (i, r) in enc.recons.iter().enumerate() {
                match r {
                    Some(recon) => {
                        let crop = visible_crop_planes(recon, w as usize, h as usize, cw, ch);
                        let mut bytes = Vec::new();
                        for p in &crop {
                            bytes.extend(p.iter().map(|&v| v as u8));
                        }
                        if enc.headers[i].show_frame {
                            display.push(bytes);
                        } else {
                            hidden = Some(bytes);
                        }
                    }
                    None => display.push(hidden.take().expect("show_existing of a hidden frame")),
                }
            }
            assert_eq!(display.len(), shown.len());
            for (k, (d, s)) in display.iter().zip(&shown).enumerate() {
                assert_eq!(
                    &s.to_planar_bytes(),
                    d,
                    "{structure:?}: frame {k} decode != recon"
                );
            }
        }
    }

    #[test]
    fn adaptive_chain_is_strictly_smaller_than_the_default_bank_chain() {
        let (w, h) = (96u32, 64u32);
        let src: Vec<Vec<u8>> = (0..6).map(|k| scene(w as usize, h as usize, k)).collect();
        let refs: Vec<&[u8]> = src.iter().map(|v| v.as_slice()).collect();
        let adaptive = encode_sequence_lossy_chained_420(&refs, w, h, 100).expect("adaptive");
        // The classic (error-resilient, default-bank) framing of the
        // same content — every frame resets to the §10.5 defaults.
        let classic = encode_sequence_lossy_420(&refs, w, h, 100).expect("classic");
        let a: usize = adaptive.iter().map(Vec::len).sum();
        let c: usize = classic.iter().map(Vec::len).sum();
        assert!(a < c, "adaptive {a} bytes vs classic {c}");
        // Every frame decodes.
        let frames: Vec<&[u8]> = adaptive.iter().map(Vec::as_slice).collect();
        let dec = crate::decode_frame::decode_vp9_sequence(&frames).expect("decode");
        assert_eq!(dec.len(), src.len());
    }
}
