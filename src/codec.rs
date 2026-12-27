//! oxideav-core registry integration.
//!
//! The framework-facing [`Vp9Decoder`] / [`Vp9Encoder`] pair (the
//! [`oxideav_core::registry::Decoder`] / [`Encoder`] trait objects the
//! registry hands out), the direct [`make_decoder`] / [`make_encoder`]
//! factories, and the [`register`] entry that installs the codec into a
//! [`RuntimeContext`].
//!
//! Both sides ride the crate's sequence engines:
//!
//! * the decoder streams packets through [`Vp9SequenceDecoder`] — the
//!   incremental form of [`crate::decode_vp9_sequence`], threading the
//!   §8.10 reference buffers, the §6.5 previous-frame motion field, the
//!   §6.1.2 / §7.2 `FrameContext[ 4 ]` entropy banks, and the §7.2.8 /
//!   §7.2.10 persistent header state across packets — with the §B.2
//!   Annex B superframe split applied per packet ([`split_superframe`]),
//!   so hidden alt-ref frames and `show_existing_frame` re-displays
//!   work exactly as in the batch API;
//! * the encoder streams frames through the **§7.2.6 chain-framed
//!   default GOP path** (the same engine behind
//!   [`crate::encode_vp9_lossy_sequence`] /
//!   [`crate::encode_vp9_lossless_sequence`]): the first frame codes a
//!   keyframe, every later frame a shown non-error-resilient P-frame
//!   with prev-frame-MV modeling, multi-reference + compound election,
//!   and the per-frame §8.8 filter (+ §6.2.8 delta) elections.

use std::collections::VecDeque;

use oxideav_core::registry::{CodecInfo, Decoder, Encoder};
use oxideav_core::{
    CodecCapabilities, CodecId, CodecOptionsStruct, CodecParameters, CodecTag, ColorPrimaries,
    ColorRange, ColorSignal, Error as CoreError, ExecutionContext, Frame, MatrixCoefficients,
    OptionField, OptionKind, OptionValue, Packet, PixelFormat, Result as CoreResult,
    RuntimeContext, TimeBase, TransferCharacteristics, VideoFrame, VideoPlane, parse_options,
};

use crate::header::{ColorSpace, FrameType, parse_uncompressed_header};

use crate::decode_frame::Vp9SequenceDecoder;
use crate::frame_buf::FrameBuf;
use crate::pixel_encoder::{
    ChainModel, EncTuning, LosslessGopEncoder420, LossyFormat, LossyGopEncoder,
    padded_targets_from_u8, padded_targets_from_u16,
};
use crate::superframe::split_superframe;

/// Registry codec id this crate answers to.
const VP9_CODEC_ID: &str = "vp9";

/// Map this crate's [`crate::Error`] onto the framework error space:
/// [`crate::Error::Unsupported`] (valid but out of scope) keeps its
/// meaning, everything else is malformed input.
fn map_err(e: crate::Error) -> CoreError {
    match e {
        crate::Error::Unsupported | crate::Error::NotImplemented => {
            CoreError::unsupported(e.to_string())
        }
        crate::Error::UnexpectedEof | crate::Error::InvalidBitstream => {
            CoreError::invalid(e.to_string())
        }
    }
}

/// The §7.2.2 format triple `(BitDepth, subsampling_x, subsampling_y)`
/// for a framework pixel format, if VP9 can carry it.
fn format_triple(fmt: PixelFormat) -> Option<(u8, bool, bool)> {
    Some(match fmt {
        PixelFormat::Yuv420P => (8, true, true),
        PixelFormat::Yuv422P => (8, true, false),
        PixelFormat::Yuv444P => (8, false, false),
        PixelFormat::Yuv420P10Le => (10, true, true),
        PixelFormat::Yuv422P10Le => (10, true, false),
        PixelFormat::Yuv444P10Le => (10, false, false),
        PixelFormat::Yuv420P12Le => (12, true, true),
        PixelFormat::Yuv422P12Le => (12, true, false),
        PixelFormat::Yuv444P12Le => (12, false, false),
        PixelFormat::Yuv440P => (8, false, true),
        PixelFormat::Yuv440P10Le => (10, false, true),
        PixelFormat::Yuv440P12Le => (12, false, true),
        _ => return None,
    })
}

/// The framework pixel format for a §7.2.2 triple. Every one of the
/// twelve `(BitDepth, subsampling_x, subsampling_y)` combinations the
/// §6.2.2 `color_config( )` syntax can signal has a label — the 4:4:0
/// geometry (`ssx = 0, ssy = 1`) maps onto the framework's `Yuv440P`
/// family (full-width, half-height chroma). `None` only for a
/// bit-depth outside the §7.2.2 set, which the header parser already
/// rejects.
pub fn pixel_format_for_triple(bit_depth: u8, ssx: bool, ssy: bool) -> Option<PixelFormat> {
    Some(match (bit_depth, ssx, ssy) {
        (8, true, true) => PixelFormat::Yuv420P,
        (8, true, false) => PixelFormat::Yuv422P,
        (8, false, false) => PixelFormat::Yuv444P,
        (10, true, true) => PixelFormat::Yuv420P10Le,
        (10, true, false) => PixelFormat::Yuv422P10Le,
        (10, false, false) => PixelFormat::Yuv444P10Le,
        (12, true, true) => PixelFormat::Yuv420P12Le,
        (12, true, false) => PixelFormat::Yuv422P12Le,
        (12, false, false) => PixelFormat::Yuv444P12Le,
        (8, false, true) => PixelFormat::Yuv440P,
        (10, false, true) => PixelFormat::Yuv440P10Le,
        (12, false, true) => PixelFormat::Yuv440P12Le,
        _ => return None,
    })
}

/// The framework pixel format a decoded frame is emitted with: the
/// [`pixel_format_for_triple`] label, except that a §7.2.2 `CS_RGB`
/// frame (always 4:4:4, §6.2.2) carries its three planes as G, B, R —
/// the framework's planar `Gbrp*` family at the same depth and storage.
fn emitted_pixel_format(
    bit_depth: u8,
    ssx: bool,
    ssy: bool,
    color_space: ColorSpace,
) -> Option<PixelFormat> {
    if color_space == ColorSpace::Rgb && !ssx && !ssy {
        return match bit_depth {
            8 => Some(PixelFormat::Gbrp8),
            10 => Some(PixelFormat::Gbrp10Le),
            12 => Some(PixelFormat::Gbrp12Le),
            _ => None,
        };
    }
    pixel_format_for_triple(bit_depth, ssx, ssy)
}

/// The colour signal a §7.2.2 `color_config( )` states: the range bit
/// (`color_range`; forced full for `CS_RGB`) and the matrix the
/// `color_space` names, as an H.273 matrix-coefficients code point.
/// VP9 signals neither primaries nor transfer characteristics, so those
/// stay unspecified; `CS_UNKNOWN` / `CS_RESERVED` leave the matrix
/// unspecified too.
fn color_signal_for(color_space: ColorSpace, full: bool) -> ColorSignal {
    let matrix = match color_space {
        ColorSpace::Bt601 => MatrixCoefficients::BT470_SYSTEM_BG,
        ColorSpace::Bt709 => MatrixCoefficients::BT709,
        ColorSpace::Smpte170 => MatrixCoefficients::BT601_525,
        ColorSpace::Smpte240 => MatrixCoefficients::SMPTE_ST240,
        ColorSpace::Bt2020 => MatrixCoefficients::BT2020_NCL,
        ColorSpace::Rgb => MatrixCoefficients::IDENTITY,
        ColorSpace::Unknown | ColorSpace::Reserved => MatrixCoefficients::UNSPECIFIED,
    };
    ColorSignal::new(
        ColorRange::from_full_range_flag(full),
        ColorPrimaries::UNSPECIFIED,
        TransferCharacteristics::UNSPECIFIED,
        matrix,
    )
}

/// The stream-level description of a shown frame — what
/// [`Decoder::output_params`] reports: the §7.2.5 `FrameWidth` /
/// `FrameHeight` the planes are emitted at, the framework pixel format
/// and the §7.2.2 colour signal. (VP9 codes no frame rate.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OutputShape {
    width: u32,
    height: u32,
    format: PixelFormat,
    color: ColorSignal,
}

impl OutputShape {
    fn new(
        width: u32,
        height: u32,
        bit_depth: u8,
        ssx: bool,
        ssy: bool,
        color_space: ColorSpace,
        full: bool,
    ) -> Option<Self> {
        Some(Self {
            width,
            height,
            format: emitted_pixel_format(bit_depth, ssx, ssy, color_space)?,
            color: color_signal_for(color_space, full),
        })
    }

    fn of_buf(f: &FrameBuf) -> Option<Self> {
        Self::new(
            f.frame_width,
            f.frame_height,
            f.bit_depth,
            f.subsampling_x,
            f.subsampling_y,
            f.color_space,
            f.color_range_full,
        )
    }

    /// The shape a §6.2 keyframe header announces (a keyframe's header
    /// is self-contained: frame size and colour config are both coded).
    fn of_keyframe(payload: &[u8]) -> Option<Self> {
        let hdr = parse_uncompressed_header(payload).ok()?;
        if hdr.show_existing_frame || hdr.frame_type != FrameType::KeyFrame {
            return None;
        }
        let cc = hdr.color_config;
        Self::new(
            hdr.frame_width,
            hdr.frame_height,
            cc.bit_depth,
            cc.subsampling_x,
            cc.subsampling_y,
            cc.color_space,
            cc.color_range_full,
        )
    }

    fn to_params(self, id: &CodecId) -> CodecParameters {
        let mut p = CodecParameters::video(id.clone());
        p.width = Some(self.width);
        p.height = Some(self.height);
        p.pixel_format = Some(self.format);
        p.color_signal = self.color;
        p
    }
}

/// Chroma plane extent per §8.10: `ceil` division on each subsampled
/// axis.
fn chroma_dims(width: u32, height: u32, ssx: bool, ssy: bool) -> (usize, usize) {
    let cw = if ssx { width.div_ceil(2) } else { width } as usize;
    let ch = if ssy { height.div_ceil(2) } else { height } as usize;
    (cw, ch)
}

/// Convert one decoded frame into a framework [`Frame`], carrying the
/// packet's presentation timestamp through, and report the frame's
/// framework pixel format. The plane geometry is the framework's own
/// `PixelFormat::plane_dimensions` rule for that label (§8.10 `ceil`
/// on each subsampled axis — for 4:4:0, full-width, half-height
/// chroma); samples pack one byte each at 8-bit, §8.10 little-endian
/// pairs at 10/12.
fn buf_to_frame(f: &FrameBuf, pts: Option<i64>) -> CoreResult<(OutputShape, Frame)> {
    let Some(shape) = OutputShape::of_buf(f) else {
        return Err(CoreError::unsupported(format!(
            "vp9: no framework pixel-format label for bit depth {} (§7.2.2 allows 8/10/12)",
            f.bit_depth
        )));
    };
    let fmt = shape.format;
    if !f.wait_complete() {
        return Err(CoreError::invalid("vp9: frame decode failed"));
    }
    let (cw, ch) = chroma_dims(
        f.frame_width,
        f.frame_height,
        f.subsampling_x,
        f.subsampling_y,
    );
    debug_assert_eq!(
        fmt.plane_dimensions(1, f.frame_width, f.frame_height),
        Some((cw as u32, ch as u32)),
        "framework chroma geometry must agree with §8.10"
    );
    let (w, h) = (f.frame_width as usize, f.frame_height as usize);
    let pack = |p: usize, pw: usize, ph: usize| -> VideoPlane {
        // Fixed-length row loops over a pre-sized buffer (no per-sample
        // capacity check), so the narrowing / byte-pair store vectorises.
        if f.bit_depth == 8 {
            let mut data = vec![0u8; pw * ph];
            if pw > 0 {
                for (y, out) in data.chunks_exact_mut(pw).enumerate() {
                    for (d, &s) in out.iter_mut().zip(&f.row(p, y)[..pw]) {
                        *d = s as u8;
                    }
                }
            }
            VideoPlane { stride: pw, data }
        } else {
            let mut data = vec![0u8; pw * ph * 2];
            if pw > 0 {
                for (y, out) in data.chunks_exact_mut(pw * 2).enumerate() {
                    let (pairs, _) = out.as_chunks_mut::<2>();
                    for (d, &s) in pairs.iter_mut().zip(&f.row(p, y)[..pw]) {
                        *d = s.to_le_bytes();
                    }
                }
            }
            VideoPlane {
                stride: pw * 2,
                data,
            }
        }
    };
    Ok((
        shape,
        Frame::Video(VideoFrame {
            pts,
            planes: vec![pack(0, w, h), pack(1, cw, ch), pack(2, cw, ch)],
        }),
    ))
}

// ───────────────────────── decoder ─────────────────────────

/// Framework [`Decoder`] over the incremental [`Vp9SequenceDecoder`].
///
/// Each packet is one temporal unit: it is Annex-B-split
/// ([`split_superframe`]) and every enclosed coded frame is pushed in
/// decode order, so a packet carrying a hidden alt-ref plus a
/// `show_existing_frame` behaves exactly like the corpus streams do
/// under [`crate::decode_vp9_sequence`]. Shown frames queue for
/// [`Self::receive_frame`] with the packet's `pts` attached.
///
/// VP9 may change its output shape on any frame — a keyframe at a new
/// size / profile / bit depth / subsampling, an intra-only frame, or an
/// inter frame coded at its own §7.2.5 size over §8.5.2.3 scaled
/// references (`frame_size_with_refs( )`), and a §8.9
/// `show_existing_frame` re-display of a differently-shaped slot.
/// [`Self::receive_frame`] then returns ONE [`Frame::StreamParams`]
/// event immediately before the first SHOWN frame of the new shape
/// (hidden frames never move it; the decision is taken in output
/// order, so it lands identically at every thread budget), with
/// [`Decoder::output_params`] and [`Decoder::output_params_generation`]
/// already moved and the event's payload equal to that answer. The
/// first shape of a stream raises no event.
#[derive(Debug)]
pub struct Vp9Decoder {
    id: CodecId,
    seq: Vp9SequenceDecoder,
    /// Shown frames ready for [`Decoder::receive_frame`], each with the
    /// output description it carries.
    pending: VecDeque<(Frame, OutputShape)>,
    flushed: bool,
    /// The description of the frame `receive_frame` returned last
    /// (`None` before the first one). Kept across [`Decoder::reset`]:
    /// the change signal compares the first frame after a seek against
    /// it.
    current: Option<OutputShape>,
    /// Before the first returned frame: what the first keyframe header
    /// submitted announces (cleared by [`Decoder::reset`]).
    announced: Option<OutputShape>,
    /// [`Decoder::output_params_generation`]: bumped (wrapping) when a
    /// returned frame's description differs from the answer
    /// [`Decoder::output_params`] gave before it — each bump hands out
    /// exactly one [`Frame::StreamParams`] event, just ahead of that
    /// frame.
    generation: u64,
    /// The caller-granted threading budget (framework contract: serial
    /// until `set_execution_context` says otherwise); forwarded to the
    /// sequence decoder's §6.4 tile-column fan-out and preserved across
    /// [`Decoder::reset`].
    exec: ExecutionContext,
}

/// Frames the framework decoder keeps decoding concurrently under a
/// budget of `threads`: none serially (every frame completes within its
/// packet), else one and a half per thread, at least 4 and at most 8.
/// A frame's entropy decode and reconstruction are two jobs per tile
/// column, each waiting on the frames before it only for the rows it
/// reads, so a stream of single-tile frames keeps a thread busy only
/// with that many frames open; the cap bounds the decoded frames held
/// (and the output delay) at any budget.
fn frames_in_flight(threads: usize) -> usize {
    if threads > 1 {
        (threads + threads / 2).clamp(4, 8)
    } else {
        0
    }
}

/// The tag of a packet without a presentation timestamp.
const NO_PTS: i64 = i64::MIN;

impl Vp9Decoder {
    /// Move the sequence decoder's completed shown frames into the
    /// output queue.
    fn collect_ready(&mut self) -> CoreResult<()> {
        while let Some((buf, tag)) = self.seq.pop_ready() {
            let pts = (tag != NO_PTS).then_some(tag);
            let (shape, frame) = buf_to_frame(&buf, pts)?;
            self.pending.push_back((frame, shape));
        }
        Ok(())
    }

    /// Fresh decoder state (the stream must start with a keyframe).
    pub fn new() -> Self {
        Self {
            id: CodecId::new(VP9_CODEC_ID),
            seq: Vp9SequenceDecoder::new(),
            pending: VecDeque::new(),
            flushed: false,
            current: None,
            announced: None,
            generation: 0,
            exec: ExecutionContext::serial(),
        }
    }

    /// The framework pixel format the decoded stream is labelled with —
    /// the §7.2.2 `(BitDepth, subsampling_x, subsampling_y)` triple of
    /// the frame most recently returned by [`Decoder::receive_frame`]
    /// (before the first one: of the first keyframe submitted) mapped
    /// onto the framework's planar YUV families (4:2:0 / 4:2:2 / 4:4:4
    /// / 4:4:0 at 8, 10 and 12 bits), or the planar `Gbrp*` family for
    /// a `CS_RGB` stream. `None` until a keyframe has been submitted.
    /// The same answer as [`Decoder::output_pixel_format`].
    pub fn pixel_format(&self) -> Option<PixelFormat> {
        self.shape().map(|s| s.format)
    }

    /// The output description [`Decoder::output_params`] reports.
    fn shape(&self) -> Option<OutputShape> {
        self.current.or(self.announced)
    }
}

impl Default for Vp9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for Vp9Decoder {
    fn codec_id(&self) -> &CodecId {
        &self.id
    }

    fn set_execution_context(&mut self, ctx: &ExecutionContext) {
        // The single threading authority: multi-tile-column frames
        // fan their §6.4 tile columns out over
        // `ctx.effective_workers( tileCols )` workers (the §9.2.4
        // multi-coder path), byte-identical to the serial walk.
        self.exec = ctx.clone();
        self.seq.set_execution_context(ctx);
    }

    fn send_packet(&mut self, packet: &Packet) -> CoreResult<()> {
        // §B.2 / §B.4: split the packet into its coded frames (a chunk
        // with no valid superframe index is a single coded frame — the
        // split is total, per the §B.4 fallback). Under a multi-thread
        // budget several frames ([`frames_in_flight`]) decode concurrently (each
        // frame's rows wait on the rows of the frames it reads), so a
        // shown frame may surface a couple of packets later; serially
        // every frame completes within its own packet.
        let in_flight = frames_in_flight(self.exec.threads);
        let tag = packet.pts.unwrap_or(NO_PTS);
        let frames = split_superframe(&packet.data);
        for payload in frames {
            // Answer output_params before the first frame: the first
            // keyframe's header states the size and colour config.
            if self.current.is_none() && self.announced.is_none() {
                self.announced = OutputShape::of_keyframe(payload);
            }
            // Frames a failing submit completed on the way (the ones
            // ahead of the failing frame, and the ones replayed behind
            // it) are output all the same.
            let submitted = self.seq.submit(payload, tag, in_flight);
            self.collect_ready()?;
            submitted.map_err(map_err)?;
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> CoreResult<Frame> {
        loop {
            if let Some((f, shape)) = self.pending.pop_front() {
                // The change signal moves with the first frame of a new
                // shape (a key / intra-only frame at a new size or
                // format, a reference-scaled inter frame, a §8.9
                // re-display of a differently-sized slot) — in output
                // order, so identically at every thread budget. Hidden
                // (`show_frame == 0`) frames never reach the queue, so
                // the change is announced at the first SHOWN frame of
                // the new shape, never at the coded frame that
                // introduced it. The comparison is against what
                // `output_params` answers right now (the last returned
                // frame, or before the first one the keyframe-header
                // announcement), so the first shape raises no event.
                if self.shape().is_some_and(|c| c != shape) {
                    // Move the answer and the counter first, then hand
                    // out ONE `StreamParams` event carrying exactly
                    // that answer; the frame itself goes back to the
                    // head of the queue and is returned by the next
                    // call (its shape now equals `current`, so it
                    // raises no second event).
                    self.generation = self.generation.wrapping_add(1);
                    self.current = Some(shape);
                    self.pending.push_front((f, shape));
                    return Ok(Frame::StreamParams(Box::new(shape.to_params(&self.id))));
                }
                self.current = Some(shape);
                return Ok(f);
            }
            if !self.flushed {
                return Err(CoreError::NeedMore);
            }
            match self.seq.finish_one() {
                Some(r) => {
                    // As in `send_packet`: collect before reporting.
                    self.collect_ready()?;
                    r.map_err(map_err)?;
                }
                None => return Err(CoreError::Eof),
            }
        }
    }

    fn flush(&mut self) -> CoreResult<()> {
        // Every frame submitted so far drains through receive_frame.
        self.flushed = true;
        Ok(())
    }

    fn reset(&mut self) -> CoreResult<()> {
        // A container seek lands on a keyframe; §7.2
        // setup_past_independence( ) makes a keyframe self-contained,
        // so fresh cross-frame state (empty §8.10 buffers, default
        // probability banks) is exactly the decoder state a conforming
        // stream expects there. The granted threading budget is stream
        // configuration, not stream state — it survives the reset.
        self.seq = Vp9SequenceDecoder::new();
        self.seq.set_execution_context(&self.exec);
        self.pending.clear();
        self.flushed = false;
        // `current` stays: the first frame after the seek is compared
        // against the last one returned before it.
        self.announced = None;
        Ok(())
    }

    fn output_params(&self) -> Option<CodecParameters> {
        self.shape().map(|s| s.to_params(&self.id))
    }

    fn output_params_generation(&self) -> u64 {
        self.generation
    }

    fn output_pixel_format(&self) -> Option<PixelFormat> {
        self.output_params().and_then(|p| p.pixel_format)
    }
}

// ───────────────────────── encoder ─────────────────────────

/// Typed options for [`Vp9Encoder`] (`CodecParameters::options`).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Vp9EncoderOptions {
    /// §7.2.9 `base_q_idx` of the inter frames (`1..=255`, smaller =
    /// higher quality); keyframes are coded at three quarters of it
    /// (every later frame predicts from them). Ignored when `lossless`
    /// is set.
    pub q: u32,
    /// Lossless encode (§7.2.9 `Lossless == 1`: `base_q_idx == 0` with
    /// zero deltas — the §8.7.2 WHT path). Requires 8-bit 4:2:0 input.
    pub lossless: bool,
    /// Keyframe interval in frames: frame `n` is coded as a keyframe
    /// whenever `n % gop == 0`, so every keyframe packet is a random
    /// access point (§7.2 `setup_past_independence( )` — reference
    /// buffers, probability banks and loop-filter deltas all restart).
    /// `0` (the default) codes one keyframe at the start of the stream
    /// and inter frames from then on: the encoder cannot know the frame
    /// rate a caller's "one second" would be, and an interval is a
    /// container / seeking policy, so periodic keyframes are opt-in.
    pub gop: u32,
    /// The time base of the input `pts` values as `"num/den"` seconds
    /// per tick (for example `"1/90000"`), when it is not the frame
    /// period. Empty (the default): one tick is one frame —
    /// `den/num` of `CodecParameters::frame_rate`.
    pub time_base: String,
    /// Search effort of the lossy encoder, `0..=4` (default `1`);
    /// higher is slower and smaller. Every level runs the
    /// predictor-centred motion search over ±64 pixels, a motion-based
    /// partition plan, rate-distortion transform-size / skip decisions
    /// and a closed-loop rate-distortion keyframe plan:
    ///
    /// * `0` — the motion-based plan as it is, no below-8x8 motion
    ///   splits, one interpolation kernel (`EIGHTTAP`), the two largest
    ///   transform sizes per block, the loop-filter level to within
    ///   four;
    /// * `1` — a rate-distortion partition search over the plan, intra
    ///   blocks inside inter frames, below-8x8 splits, a per-block
    ///   interpolation kernel election, transform sizes tried downward
    ///   while they improve, the exact loop-filter level;
    /// * `2` — block decisions priced at the exact token cost, every
    ///   transform size, merged blocks tried, more intra modes costed;
    /// * `3` — the three best motion candidates of every block coded
    ///   and compared, and the six loop-filter deltas;
    /// * `4` — level 3 with a finer keyframe (0.55 of `q` instead of
    ///   0.75), cheaper motion-vector bits, a smaller multiplier in
    ///   the block decisions, and blocks that code no residual also
    ///   tried split.
    pub effort: u32,
    /// Code with the exhaustive reference search of the batch entry
    /// points instead of the `effort` ladder: every vector of a ±8
    /// pixel window per block, every loop-filter level, keyframes at
    /// `q`. Byte-identical to [`crate::encode_vp9_lossy_sequence`] and
    /// its format variants; several times slower than any `effort`
    /// and, its block decisions not being rate-aware, larger on most
    /// content.
    pub reference_search: bool,
    /// Worker threads of the lossy encoder (`0` / `1`, the default:
    /// serial). The coded bytes are the same at every count. Threads
    /// work on tile columns (see `tile_columns`), on the superblocks
    /// of a keyframe's partition plan, and on the loop-filter level
    /// search. [`Encoder::set_execution_context`] sets the same budget.
    pub threads: u32,
    /// §6.2.13 `tile_cols_log2` — the frame is coded as `1 <<
    /// tile_columns` independently decodable columns. `-1` (the
    /// default) chooses by width: one column below 768 pixels, two at
    /// 1280, four at 1920, eight at 3840. The choice never depends on
    /// `threads`.
    pub tile_columns: i32,
}

impl Vp9EncoderOptions {
    /// Set `gop` (frames between keyframes; `0` = first frame only).
    #[must_use]
    pub fn with_gop(mut self, v: u32) -> Self {
        self.gop = v;
        self
    }

    /// Set `threads` (`0` / `1` = serial).
    #[must_use]
    pub fn with_threads(mut self, v: u32) -> Self {
        self.threads = v;
        self
    }

    /// Set `tile_columns` (`tile_cols_log2`; `-1` = by width).
    #[must_use]
    pub fn with_tile_columns(mut self, v: i32) -> Self {
        self.tile_columns = v;
        self
    }

    /// Set `reference_search`.
    #[must_use]
    pub fn with_reference_search(mut self, v: bool) -> Self {
        self.reference_search = v;
        self
    }

    /// Set `effort` (`0..=4`).
    #[must_use]
    pub fn with_effort(mut self, v: u32) -> Self {
        self.effort = v;
        self
    }

    /// Set `time_base` (`"num/den"` seconds per `pts` tick; empty =
    /// one tick per frame).
    #[must_use]
    pub fn with_time_base(mut self, v: impl Into<String>) -> Self {
        self.time_base = v.into();
        self
    }

    /// Set `q`.
    #[must_use]
    pub fn with_q(mut self, v: u32) -> Self {
        self.q = v;
        self
    }

    /// Set `lossless`.
    #[must_use]
    pub fn with_lossless(mut self, v: bool) -> Self {
        self.lossless = v;
        self
    }
}

impl Default for Vp9EncoderOptions {
    fn default() -> Self {
        Self {
            q: 110,
            lossless: false,
            gop: 0,
            time_base: String::new(),
            effort: 1,
            reference_search: false,
            threads: 1,
            tile_columns: -1,
        }
    }
}

impl CodecOptionsStruct for Vp9EncoderOptions {
    const SCHEMA: &'static [OptionField] = &[
        OptionField {
            name: "q",
            kind: OptionKind::U32,
            default: OptionValue::U32(110),
            help: "quantizer index (base_q_idx) of the inter frames, 1..=255; smaller = higher quality (keyframes use 3/4 of it)",
        },
        OptionField {
            name: "lossless",
            kind: OptionKind::Bool,
            default: OptionValue::Bool(false),
            help: "lossless encode (WHT residual path); requires yuv420p input",
        },
        OptionField {
            name: "gop",
            kind: OptionKind::U32,
            default: OptionValue::U32(0),
            help: "keyframe interval in frames (a keyframe every `gop` frames); 0 = first frame only",
        },
        OptionField {
            name: "time_base",
            kind: OptionKind::String,
            default: OptionValue::String(String::new()),
            help: "time base of the input pts as num/den seconds per tick; empty = one tick per frame (1 / frame_rate)",
        },
        OptionField {
            name: "effort",
            kind: OptionKind::U32,
            default: OptionValue::U32(1),
            help: "search effort 0..=4: higher is slower and smaller",
        },
        OptionField {
            name: "reference_search",
            kind: OptionKind::Bool,
            default: OptionValue::Bool(false),
            help: "exhaustive reference search (the batch entry points' bytes); slower and larger than any effort",
        },
        OptionField {
            name: "threads",
            kind: OptionKind::U32,
            default: OptionValue::U32(1),
            help: "worker threads (0 or 1 = serial); the output is byte-identical at every count",
        },
        OptionField {
            name: "tile_columns",
            kind: OptionKind::I32,
            default: OptionValue::I32(-1),
            help: "log2 of the number of tile columns; -1 = by width (2 at 1280, 4 at 1920)",
        },
    ];

    fn apply(&mut self, key: &str, value: &OptionValue) -> CoreResult<()> {
        match key {
            "q" => self.q = value.as_u32()?,
            "lossless" => self.lossless = value.as_bool()?,
            "gop" => self.gop = value.as_u32()?,
            "time_base" => self.time_base = value.as_str()?.to_owned(),
            "effort" => self.effort = value.as_u32()?,
            "reference_search" => self.reference_search = value.as_bool()?,
            "threads" => self.threads = value.as_u32()?,
            "tile_columns" => self.tile_columns = value.as_i32()?,
            _ => unreachable!("guarded by SCHEMA"),
        }
        Ok(())
    }
}

/// The two chain-framed GOP engines behind [`Vp9Encoder`].
enum GopBackend {
    /// 8-bit 4:2:0 lossless chain ([`LosslessGopEncoder420`]).
    Lossless(LosslessGopEncoder420),
    /// Lossy chain at any §7.2 matrix format ([`LossyGopEncoder`]).
    Lossy(Box<LossyGopEncoder>),
}

/// Framework [`Encoder`] riding the §7.2.6 **chain-framed default GOP
/// path**: frame 0 codes a keyframe, every later frame a shown
/// non-error-resilient P-frame (prev-frame-MV modeling, LAST/GOLDEN +
/// `[ LAST, ALTREF ]` compound election, per-frame §8.8 filter and
/// §6.2.8 delta elections — the exact engine behind
/// [`crate::encode_vp9_lossy_sequence`] /
/// [`crate::encode_vp9_lossless_sequence`], one frame per
/// [`Self::send_frame`]).
///
/// **Keyframes.** Frame 0 is a keyframe; with the `gop` option every
/// `gop`-th frame is one too, and [`Self::force_keyframe`] requests one
/// for the next frame. Each keyframe restarts the reference chain, the
/// probability banks and the loop-filter deltas (§7.2
/// `setup_past_independence( )`), so every packet flagged `keyframe`
/// is a random access point.
///
/// **Timing.** One packet per frame, in display order: `pts` and `dts`
/// are the frame's `pts`, on the time base those values are in — the
/// frame period `frame_rate.den / frame_rate.num` (frame-count `pts`),
/// or the `time_base` option when the caller's `pts` use another unit —
/// and `duration` is one frame. With neither a frame rate nor a
/// `time_base` the unit is unknown: the time base stays 1/1000 and no
/// duration is claimed.
pub struct Vp9Encoder {
    id: CodecId,
    output: CodecParameters,
    backend: GopBackend,
    width: u32,
    height: u32,
    bit_depth: u8,
    ssx: bool,
    ssy: bool,
    pending: VecDeque<Packet>,
    frames_sent: u64,
    flushed: bool,
    /// Keyframe interval (`0` = first frame only).
    gop: u32,
    /// Frames coded since the last keyframe (the keyframe counts 1).
    since_key: u64,
    /// A caller's [`Self::force_keyframe`] request for the next frame.
    key_requested: bool,
    /// The time base packet timestamps are expressed in.
    time_base: TimeBase,
    /// One frame period in `time_base` ticks, when the frame rate is
    /// known (and the period is a whole number of ticks).
    frame_ticks: Option<i64>,
}

/// Parse a `"num/den"` time base (both positive).
fn parse_time_base(s: &str) -> Option<TimeBase> {
    let (n, d) = s.split_once('/')?;
    let (n, d) = (n.trim().parse::<i64>().ok()?, d.trim().parse::<i64>().ok()?);
    (n > 0 && d > 0).then(|| TimeBase::new(n, d))
}

/// The options this encoder parses out of a `CodecParameters::options`
/// bag: a pipeline forwards container track records to encoders under
/// dotted, container-namespaced keys (`mkv.*`, `mp4.*`, `avi.*`, ...),
/// which are not this codec's to judge and are left alone; a key in the
/// codec's own `vp9.` namespace is the bare option of the same name;
/// bare keys are this codec's own and stay strictly checked.
fn own_options(all: &oxideav_core::CodecOptions) -> oxideav_core::CodecOptions {
    let mut own = oxideav_core::CodecOptions::new();
    for (k, v) in all.iter() {
        match k.split_once('.') {
            None => own.insert(k, v),
            Some(("vp9", rest)) => own.insert(rest, v),
            Some(_) => {}
        }
    }
    own
}

impl std::fmt::Debug for Vp9Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The backend holds megabyte-scale chain state; summarise.
        f.debug_struct("Vp9Encoder")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("bit_depth", &self.bit_depth)
            .field("lossless", &matches!(self.backend, GopBackend::Lossless(_)))
            .field("frames_sent", &self.frames_sent)
            .finish_non_exhaustive()
    }
}

impl Vp9Encoder {
    /// Build an encoder from stream parameters: `width` / `height` are
    /// required, `pixel_format` defaults to `Yuv420P`; `options`
    /// carries [`Vp9EncoderOptions`].
    pub fn new(params: &CodecParameters) -> CoreResult<Self> {
        let width = params
            .width
            .ok_or_else(|| CoreError::invalid("vp9 encoder: width is required"))?;
        let height = params
            .height
            .ok_or_else(|| CoreError::invalid("vp9 encoder: height is required"))?;
        // No declared layout: 8-bit 4:2:0 (profile 0), the format every
        // VP9 decoder supports.
        let fmt = params.pixel_format.unwrap_or(PixelFormat::Yuv420P);
        let opts: Vp9EncoderOptions = parse_options(&own_options(&params.options))?;
        if opts.effort > 4 {
            return Err(CoreError::invalid("vp9 encoder: effort must be in 0..=4"));
        }

        // Packet timing: input pts count frames unless the caller names
        // their unit, so the packet time base is the frame period —
        // the reciprocal of the declared frame rate. With neither a
        // frame rate nor a `time_base` the unit is unknown: packets
        // carry the pts unchanged on the historical 1/1000 base and no
        // duration.
        let rate = params.frame_rate.filter(|r| r.num > 0 && r.den > 0);
        let (time_base, frame_ticks) = if opts.time_base.is_empty() {
            match rate {
                Some(r) => (TimeBase::new(r.den, r.num), Some(1)),
                None => (TimeBase::MILLIS, None),
            }
        } else {
            let tb = parse_time_base(&opts.time_base).ok_or_else(|| {
                CoreError::invalid("vp9 encoder: time_base must be num/den with positive integers")
            })?;
            // One frame = den/num seconds = den * tb.den / (num * tb.num) ticks.
            let ticks = rate.and_then(|r| {
                let n = i128::from(r.den) * i128::from(tb.den());
                let d = i128::from(r.num) * i128::from(tb.num());
                let q = (n + d / 2) / d;
                i64::try_from(q).ok().filter(|&q| q > 0)
            });
            (tb, ticks)
        };

        let Some((bit_depth, ssx, ssy)) = format_triple(fmt) else {
            return Err(CoreError::unsupported(format!(
                "vp9 encoder: pixel format {fmt:?} has no §7.2.2 encoder mapping"
            )));
        };

        let backend = if opts.lossless {
            if fmt != PixelFormat::Yuv420P {
                return Err(CoreError::unsupported(
                    "vp9 encoder: the lossless GOP path is 8-bit 4:2:0 (yuv420p) only",
                ));
            }
            GopBackend::Lossless(LosslessGopEncoder420::new(width, height).map_err(map_err)?)
        } else {
            let q: u8 = u8::try_from(opts.q)
                .ok()
                .filter(|&q| q >= 1)
                .ok_or_else(|| CoreError::invalid("vp9 encoder: q must be in 1..=255"))?;
            let lossy_fmt = LossyFormat::new(bit_depth, ssx, ssy).map_err(map_err)?;
            GopBackend::Lossy(Box::new(
                LossyGopEncoder::new(width, height, q, lossy_fmt, ChainModel::Adaptive)
                    .map_err(map_err)?
                    .with_tuning(if opts.reference_search {
                        EncTuning::EXHAUSTIVE
                    } else {
                        let (min, max) = crate::pixel_encoder::tile_cols_log2_bounds(width);
                        let tile_cols_log2 = match opts.tile_columns {
                            -1 => None,
                            v if (i32::from(min)..=i32::from(max)).contains(&v) => Some(v as u8),
                            _ => {
                                return Err(CoreError::invalid(format!(
                                    "vp9 encoder: tile_columns must be -1 or in {min}..={max} at width {width}"
                                )));
                            }
                        };
                        EncTuning {
                            threads: (opts.threads as usize).max(1),
                            tile_cols_log2,
                            ..EncTuning::for_effort(opts.effort)
                        }
                    }),
            ))
        };

        let mut output = CodecParameters::video(CodecId::new(VP9_CODEC_ID));
        output.width = Some(width);
        output.height = Some(height);
        output.pixel_format = Some(fmt);
        output.frame_rate = params.frame_rate;

        Ok(Self {
            id: CodecId::new(VP9_CODEC_ID),
            output,
            backend,
            width,
            height,
            bit_depth,
            ssx,
            ssy,
            pending: VecDeque::new(),
            frames_sent: 0,
            flushed: false,
            gop: opts.gop,
            since_key: 0,
            key_requested: false,
            time_base,
            frame_ticks,
        })
    }

    /// Code the next frame sent as a keyframe (a random access point),
    /// whatever the `gop` interval says; the interval restarts there.
    pub fn force_keyframe(&mut self) {
        self.key_requested = true;
    }

    /// The time base of the packets this encoder emits: the `time_base`
    /// option when given, else the frame period (`1 / frame_rate`),
    /// else — with no frame rate declared — 1/1000.
    pub fn time_base(&self) -> TimeBase {
        self.time_base
    }

    /// De-stride the frame's three planes into one packed planar byte
    /// buffer (`Y` then `U` then `V`, visible extents — the layout
    /// every public encode entry consumes).
    fn packed_planar(&self, v: &VideoFrame) -> CoreResult<Vec<u8>> {
        let planes = v.image_planes();
        if planes.len() != 3 {
            return Err(CoreError::invalid(format!(
                "vp9 encoder: expected 3 image planes, got {}",
                planes.len()
            )));
        }
        let bps = if self.bit_depth == 8 { 1usize } else { 2usize };
        let (cw, ch) = chroma_dims(self.width, self.height, self.ssx, self.ssy);
        let dims = [
            (self.width as usize, self.height as usize),
            (cw, ch),
            (cw, ch),
        ];
        let mut out = Vec::with_capacity((dims[0].0 * dims[0].1 + 2 * cw * ch) * bps);
        for (plane, &(w, h)) in planes.iter().zip(&dims) {
            let row_bytes = w * bps;
            if plane.stride < row_bytes || plane.data.len() < (h - 1) * plane.stride + row_bytes {
                return Err(CoreError::invalid(
                    "vp9 encoder: plane buffer too short for the declared geometry",
                ));
            }
            for row in 0..h {
                let at = row * plane.stride;
                out.extend_from_slice(&plane.data[at..at + row_bytes]);
            }
        }
        Ok(out)
    }
}

impl Encoder for Vp9Encoder {
    fn codec_id(&self) -> &CodecId {
        &self.id
    }

    fn output_params(&self) -> &CodecParameters {
        &self.output
    }

    fn send_frame(&mut self, frame: &Frame) -> CoreResult<()> {
        if let Some(p) = frame.stream_params() {
            // The chain-framed GOP engines are sized at construction
            // (frame buffers, §6.2.5 frame size, §7.2.2 colour config)
            // and do not re-configure mid-stream. An event that
            // restates the configured input shape changes nothing; any
            // other shape is rejected.
            let fmt = self.output.pixel_format;
            let same = p.width.is_none_or(|w| w == self.width)
                && p.height.is_none_or(|h| h == self.height)
                && p.pixel_format.is_none_or(|f| Some(f) == fmt);
            return if same {
                Ok(())
            } else {
                Err(CoreError::unsupported(
                    "vp9 encoder: mid-stream input shape change (StreamParams) is not supported",
                ))
            };
        }
        let Frame::Video(v) = frame else {
            return Err(CoreError::invalid("vp9 encoder: expected a video frame"));
        };
        let planar = self.packed_planar(v)?;
        // §7.2: a keyframe restarts every piece of cross-frame state
        // (the engines drop their reference chain, the entropy banks
        // and the loop-filter delta baseline on `restart`), so each
        // one is a clean random access point.
        let keyframe = self.frames_sent == 0
            || self.key_requested
            || (self.gop > 0 && self.since_key >= u64::from(self.gop));
        if keyframe && self.frames_sent > 0 {
            match &mut self.backend {
                GopBackend::Lossless(enc) => enc.restart(),
                GopBackend::Lossy(enc) => enc.restart(),
            }
        }
        let bytes = match &mut self.backend {
            GopBackend::Lossless(enc) => enc.push(&planar).map_err(map_err)?,
            GopBackend::Lossy(enc) => {
                let fmt = LossyFormat::new(self.bit_depth, self.ssx, self.ssy).map_err(map_err)?;
                let targets = if self.bit_depth == 8 {
                    padded_targets_from_u8(&planar, self.width, self.height, fmt)
                } else {
                    // §8.10 output convention: little-endian pairs per
                    // sample — reassemble the native u16 planes.
                    let samples: Vec<u16> = planar
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect();
                    let max = (1u16 << self.bit_depth) - 1;
                    if samples.iter().any(|&s| s > max) {
                        return Err(CoreError::invalid(format!(
                            "vp9 encoder: sample exceeds the {}-bit range",
                            self.bit_depth
                        )));
                    }
                    padded_targets_from_u16(&samples, self.width, self.height, fmt)
                };
                enc.push(&targets).map_err(map_err)?
            }
        };
        self.key_requested = false;
        self.since_key = if keyframe { 1 } else { self.since_key + 1 };
        self.frames_sent += 1;
        // One packet per frame in display order (no hidden frames, no
        // reordering): dts == pts, and the packet lasts one frame.
        let mut packet = Packet::new(0, self.time_base, bytes).with_keyframe(keyframe);
        packet.pts = v.pts;
        packet.dts = v.pts;
        packet.duration = self.frame_ticks;
        self.pending.push_back(packet);
        Ok(())
    }

    fn receive_packet(&mut self) -> CoreResult<Packet> {
        match self.pending.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(CoreError::Eof),
            None => Err(CoreError::NeedMore),
        }
    }

    fn flush(&mut self) -> CoreResult<()> {
        // The chain codes one packet per frame with no lookahead, so
        // flushing only marks end-of-stream for the receive loop.
        self.flushed = true;
        Ok(())
    }

    fn set_execution_context(&mut self, ctx: &ExecutionContext) {
        // The caller's threading budget; the coded bytes are the same
        // at every budget (the lossless path is serial).
        if let GopBackend::Lossy(enc) = &mut self.backend {
            enc.set_threads(ctx.threads);
        }
    }
}

// ───────────────────────── factories + registration ─────────────────────────

/// Direct decoder factory (the registry's `DecoderFactory`): build a
/// fresh [`Vp9Decoder`] for the given stream parameters.
pub fn make_decoder(_params: &CodecParameters) -> CoreResult<Box<dyn Decoder>> {
    Ok(Box::new(Vp9Decoder::new()))
}

/// Direct encoder factory (the registry's `EncoderFactory`): build a
/// [`Vp9Encoder`] from `width` / `height` / `pixel_format` (default
/// `Yuv420P`) +
/// [`Vp9EncoderOptions`].
pub fn make_encoder(params: &CodecParameters) -> CoreResult<Box<dyn Encoder>> {
    Ok(Box::new(Vp9Encoder::new(params)?))
}

/// Install this codec into the runtime context: decode + encode
/// factories, the §7.2 format-matrix pixel formats, and the container
/// tag claims.
pub fn register(ctx: &mut RuntimeContext) {
    ctx.codecs.register(
        CodecInfo::new(CodecId::new(VP9_CODEC_ID))
            .capabilities(
                CodecCapabilities::video("oxideav-vp9")
                    .with_decode()
                    .with_encode()
                    .with_lossy(true)
                    .with_lossless(true)
                    .with_pixel_formats(vec![
                        PixelFormat::Yuv420P,
                        PixelFormat::Yuv422P,
                        PixelFormat::Yuv444P,
                        PixelFormat::Yuv420P10Le,
                        PixelFormat::Yuv422P10Le,
                        PixelFormat::Yuv444P10Le,
                        PixelFormat::Yuv420P12Le,
                        PixelFormat::Yuv422P12Le,
                        PixelFormat::Yuv444P12Le,
                        PixelFormat::Yuv440P,
                        PixelFormat::Yuv440P10Le,
                        PixelFormat::Yuv440P12Le,
                    ]),
            )
            .decoder(make_decoder)
            .encoder(make_encoder)
            .encoder_options::<Vp9EncoderOptions>()
            .tags([
                CodecTag::fourcc(b"VP90"),
                CodecTag::fourcc(b"VP09"),
                CodecTag::matroska("V_VP9"),
            ]),
    );
}
