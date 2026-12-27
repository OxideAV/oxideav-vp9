//! Per-syntax-category bit accounting of a decoded stream (cargo feature
//! `bit-accounting`, off by default; nothing of this module is compiled
//! without it).
//!
//! Every §9.2.2 `read_bool( p )` of the tile data is charged
//! `-log2( P( decoded bit ) )` bits to the syntax category the block
//! reader announced last, and the block readers record the decisions
//! they decode (block sizes, transform sizes, skip, references, modes,
//! interpolation filters). The decoder pushes one [`FrameAccount`] per
//! decoded frame; [`take`] hands the list to the caller. The sums are
//! what an ideal arithmetic coder spends, which is within a fraction of
//! a percent of the tile bytes.
//!
//! `examples/stream_stats.rs` prints the table for an IVF file — this
//! crate's own output or any other encoder's.

use std::cell::Cell;
use std::sync::Mutex;

/// Syntax categories, in table order.
pub const CATEGORIES: [&str; 12] = [
    "partition",
    "skip",
    "tx_size",
    "intra_mode",
    "is_inter",
    "ref_frame",
    "inter_mode",
    "interp_filter",
    "mv",
    "coef",
    "segment_id",
    "other",
];

pub(crate) const PARTITION: usize = 0;
pub(crate) const SKIP: usize = 1;
pub(crate) const TX_SIZE: usize = 2;
pub(crate) const INTRA_MODE: usize = 3;
pub(crate) const IS_INTER: usize = 4;
pub(crate) const REF_FRAME: usize = 5;
pub(crate) const INTER_MODE: usize = 6;
pub(crate) const INTERP_FILTER: usize = 7;
pub(crate) const MV: usize = 8;
pub(crate) const COEF: usize = 9;
pub(crate) const SEGMENT_ID: usize = 10;
pub(crate) const OTHER: usize = 11;

/// What one decoded frame spent and decided.
#[derive(Debug, Clone, Default)]
pub struct FrameAccount {
    /// `frame_type == KEY_FRAME`.
    pub key: bool,
    /// `intra_only`.
    pub intra_only: bool,
    /// `show_frame`.
    pub shown: bool,
    /// `base_q_idx`.
    pub base_q_idx: u32,
    /// `loop_filter_level`.
    pub filter_level: u32,
    /// `refresh_frame_flags`.
    pub refresh: u8,
    /// `ref_frame_idx`.
    pub ref_idx: [u8; 3],
    /// `ref_frame_sign_bias` of LAST / GOLDEN / ALTREF.
    pub sign_bias: [bool; 3],
    /// Frame-level `interpolation_filter` (4 = switchable).
    pub interp_filter: u8,
    /// `segmentation_enabled`.
    pub segmentation: bool,
    /// `error_resilient_mode`.
    pub error_resilient: bool,
    /// Bytes of the whole frame, its uncompressed header and its
    /// compressed header.
    pub bytes: [usize; 3],
    /// Bits per category ([`CATEGORIES`]).
    pub bits: [f64; 12],
    /// Blocks per `BLOCK_*` size.
    pub block_sizes: [u32; 13],
    /// Area (8x8 units) of inter blocks per reference: LAST, GOLDEN,
    /// ALTREF, compound.
    pub ref_area: [u32; 4],
    /// Area of intra blocks.
    pub intra_area: u32,
    /// Area of skipped blocks.
    pub skip_area: u32,
    /// Area per transform size (4x4 … 32x32) of non-skipped blocks.
    pub tx_area: [u32; 4],
    /// Inter blocks (8x8 and up) per mode: NEARESTMV, NEARMV, ZEROMV,
    /// NEWMV.
    pub inter_modes: [u32; 4],
    /// Inter blocks per interpolation filter (as coded: 0 = regular
    /// eight-tap, 1 = smooth, 2 = sharp, 3 = bilinear).
    pub filters: [u32; 4],
    /// Total area of all blocks.
    pub area: u32,
}

thread_local! {
    static CATEGORY: Cell<usize> = const { Cell::new(OTHER) };
}

static CURRENT: Mutex<Option<FrameAccount>> = Mutex::new(None);
static DONE: Mutex<Vec<FrameAccount>> = Mutex::new(Vec::new());

/// The frames accounted since the last call, in decode order.
pub fn take() -> Vec<FrameAccount> {
    finish();
    std::mem::take(&mut DONE.lock().unwrap())
}

fn finish() {
    if let Some(f) = CURRENT.lock().unwrap().take() {
        DONE.lock().unwrap().push(f);
    }
}

pub(crate) fn begin_frame(hdr: &crate::header::Vp9FrameHeader, frame_len: usize) {
    finish();
    let f = FrameAccount {
        key: matches!(hdr.frame_type, crate::header::FrameType::KeyFrame),
        intra_only: hdr.intra_only,
        shown: hdr.show_frame,
        base_q_idx: u32::from(hdr.quantization.base_q_idx),
        filter_level: u32::from(hdr.loop_filter.level),
        refresh: hdr.refresh_frame_flags,
        ref_idx: hdr.ref_frame_idx.unwrap_or([0; 3]),
        sign_bias: hdr.ref_frame_sign_bias,
        interp_filter: hdr.interpolation_filter,
        segmentation: hdr.segmentation.enabled,
        error_resilient: hdr.error_resilient_mode,
        bytes: [
            frame_len,
            hdr.uncompressed_header_size_bytes,
            hdr.header_size_in_bytes as usize,
        ],
        ..FrameAccount::default()
    };
    *CURRENT.lock().unwrap() = Some(f);
}

#[inline]
pub(crate) fn category(c: usize) {
    CATEGORY.with(|k| k.set(c));
}

#[inline]
pub(crate) fn charge(p: u32, bit: u32) {
    let q = if bit == 0 { p } else { 256 - p };
    let bits = 8.0 - f64::from(q).log2();
    let c = CATEGORY.with(|k| k.get());
    if let Some(f) = CURRENT.lock().unwrap().as_mut() {
        f.bits[c] += bits;
    }
}

/// One decoded block: `mi_size`, 8x8-unit area inside the frame, skip,
/// transform size, `ref_frame[ 0..2 ]` (0 = intra, -1/0 second = none),
/// `y_mode` (inter modes only) and the block's interpolation filter.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block(
    mi_size: u8,
    area: u32,
    skip: bool,
    tx_size: u8,
    ref_frame: [i32; 2],
    inter_mode: Option<u8>,
    filter: u8,
) {
    if let Some(f) = CURRENT.lock().unwrap().as_mut() {
        f.block_sizes[usize::from(mi_size).min(12)] += 1;
        f.area += area;
        if skip {
            f.skip_area += area;
        } else {
            f.tx_area[usize::from(tx_size).min(3)] += area;
        }
        if ref_frame[0] <= 0 {
            f.intra_area += area;
        } else {
            if ref_frame[1] > 0 {
                f.ref_area[3] += area;
            } else {
                f.ref_area[(ref_frame[0] as usize - 1).min(2)] += area;
            }
            if let Some(m) = inter_mode {
                f.inter_modes[usize::from(m).min(3)] += 1;
            }
            f.filters[usize::from(filter).min(3)] += 1;
        }
    }
}
