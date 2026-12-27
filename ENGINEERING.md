# oxideav-vp9 engineering notes

[Back to usage and installation](README.md)

[Status](#status) · [Encoder](#encoder) · [Testing](#testing) · [Benchmarks](#benchmarks)

## Status

Intra **and inter (P-frame)** decode work end-to-end, and the encoder
is **pixel-accurate**: `encode_vp9` emits a lossless keyframe that
decodes byte-exact back to its input, `encode_vp9_lossless_sequence`
does the same for whole videos (motion-compensated P-frames with
sub-pel search), and `encode_vp9_lossy` / `encode_vp9_lossy_sequence`
provide quantized encoding over content-adaptive partition/transform
trees on **both keyframes and P-frames**. **Round 445 promotes the
§7.2.6 chain framing to the DEFAULT public GOP path**: both sequence
encoders emit shown non-error-resilient P-frames (prev-frame-MV
modeling, live `[ LAST, ALTREF ]` compound election, the r441 keyframe
skip + §6.2.8 loop-filter delta elections), with the classic
error-resilient framing kept as the explicit
`encode_vp9_lossless_sequence_error_resilient` /
`encode_vp9_lossy_sequence_error_resilient` opt-outs whose bytes are
**frozen** (the staged self-encoded fixtures pin them), and — also
round 445 — the crate registers real framework codec factories:
[`Vp9Encoder`] rides the chained default GOP path byte-identically to
the batch entries, [`Vp9Decoder`] streams packets through the new
incremental [`Vp9SequenceDecoder`] (per-packet Annex B split), and
`register( )` / [`make_decoder`] / [`make_encoder`] expose both halves
of the dual-API convention. The lossy planner covers
(`BLOCK_8X8`..`BLOCK_64X64`,
`TX_4X4`..`TX_32X32`, per-block inter transform-size selection,
quarter/eighth-pel motion search, multi-reference LAST/GOLDEN election,
`[ LAST, ALTREF ]` compound prediction, and — round 420 — the
**encode-side §8.8 loop filter** with per-frame elected
`loop_filter_level` / `loop_filter_sharpness`, the reference chain
threading the *filtered* reconstructions per the §8.10 post-filter
store) whose output equals the
encoder's in-loop reconstruction bit-for-bit, and
`encode_vp9_lossy_sequence_rc` adds per-frame byte-budget rate control
(see the "Encoder" section). **Round 452 adds the structured GOP
axes**: an alt-ref pyramid (hidden alt-refs + `show_existing_frame` +
a true three-slot `[ LAST, GOLDEN, ALTREF ]` election), §6.2.11
segmentation emission (all four `SEG_LVL_*` features with per-frame
fitted tree/pred probabilities and the §7.2.10 persistent feature
table), encode-side tile columns + tile rows (feeding the crate's own
§9.2.4 tile-parallel decoder), and pixel-accurate §8.5.2.3
scaled-reference encoding across mid-stream coded-size changes — all
under one `#[non_exhaustive]` [`Vp9GopConfig`] entry
([`encode_vp9_lossy_sequence_with`]). **Round 441 drives the lossy pipeline
across the full §7.2 format matrix** — `encode_vp9_lossy_444` /
`encode_vp9_lossy_422` / `encode_vp9_lossy_hbd` /
`encode_vp9_lossy_hbd_422` keyframes plus the matching
`encode_vp9_lossy_sequence_*` chain-framed GOPs (profiles 1/2/3,
10/12-bit native `u16`, 4:4:4 / 4:2:2), every stream black-box
validated byte-exact — and adds **keyframe skip election** (§6.4.2:
all-zero-residual leaves code `skip = 1`, a strict rate win at
bit-exact identical reconstruction) and **loop-filter delta election**
(the six §6.2.8 / §8.8.1 `ref_deltas` / `mode_deltas` axes elected on
chain-framed P-frames on strict SSE wins, with the §7.2.8 persistent
baseline threaded writer-side exactly as the decoder folds it). [`decode_vp9`]
and [`decode_intra_frame`] decode a complete VP9 keyframe to packed
planar samples, byte-exact against a 13-fixture staged corpus covering
4:2:0 and 4:4:4 chroma, 8/10/12-bit depth, RGB, multiple tile columns,
segmentation AQ, lossless, and both quantizer extremes.
[`decode_vp9_sequence`] decodes a multi-frame stream (keyframe followed
by P-frames), threading the §8.10 reference buffers, the §6.5 previous-frame
motion field, the §6.1.2 / §7.2 `FrameContext[ 4 ]` entropy probability
banks (`load_probs( )` / `save_probs( )` — **including the full §6.1.2
`refresh_probs( )` backward adaptation on non-frame-parallel streams**,
see below), and the §6.4.14 PrevSegmentIds
map across frames. **All 43 staged corpus fixtures reconstruct fully
byte-exact against their `expected.yuv` through `decode_vp9_sequence`**
(pinned by `full_corpus_sequences_byte_exact`), including the
profile-1/2/3 P-frames (§8.5.2 motion compensation at 4:4:4 chroma and
10/12-bit depth), 181 real compound blocks across the two
`auto-alt-ref` streams, the round-406 extensions —
`profile-1-yuv422-8bit-inter` (4:2:2 chroma inter),
`intra-blocks-in-inter` (a mid-GOP scene cut coding 62 intra blocks
inside P-frames), `qcif-inter-gop` (176x144: partial superblocks with
frame-edge inter leaves) — the five round-409 extensions:
`backward-adaptation` (the corpus's first
`frame_parallel_decoding_mode=0` stream: every frame's entropy decode
runs on §8.4-adapted probabilities), `scaled-reference` (mid-GOP coded
size changes 128→64→128→96→64: §8.5.2.3 reference scaling at the 2x
conformance extreme, a 1/2x upscale, the fractional 4/3 ratio, and a
scaled `NEWMV`), `lossless-inter` (§8.7.2 WHT on inter residuals),
`tiles-2col-inter` (two tile columns on P-frames), and
`hbd-backward-adaptation` (profile-2 10-bit + backward adaptation) —
and the **twelve round-412 extensions** driving whole-corpus decode
generality: `profile-1-yuv440-8bit-inter` (**4:4:0** — `ssx=0, ssy=1`,
the §8.5.2 y-only chroma MV rounding, previously untested),
`profile-2-yuv420-12bit-inter` + `profile-3-yuv422-12bit-inter`
(**12-bit inter**, closing the bit-depth × chroma-geometry matrix),
`cyclic-refresh-aq` (**`segmentation_temporal_update=1`** P-frames —
the §6.4.12 `seg_id_predicted` branch corpus-validated — plus
inter-frame `SEG_LVL_ALT_Q`), `tiles-4col-inter` (`tile_cols_log2=2`),
`color-bt709-full-range` + `rgb-8bit-inter` (color-space / full-range
signalling incl. `CS_RGB` inter), `partial-mi-58x36-yuv420` /
`partial-mi-58x36-yuv444` (non-multiple-of-8 luma both axes, odd
29-wide chroma; the 444 stream is the regression stream for the
round-412 §8.8.2 fix — the loop filter's step-13 `onScreen` predicate
extends to the MI grid, not the visible crop, so edges at the visible
boundary filter with real reconstructed overhang samples),
`odd-dims-59x37` (truly odd luma, self-encoded — encoder pipelines
round to even), `intra-only` (a hidden **intra-only frame** with
`reset_frame_context=3`, re-displayed via `show_existing_frame` and
referenced by a P-frame — self-encoded through the round-412 §6.2
intra-only header-writer branch), and `seg-features-skip-ref-altl`
(**`SEG_LVL_SKIP` + `SEG_LVL_REF_FRAME` + `SEG_LVL_ALT_L`** segments
with the corpus's first non-zero `loop_filter_sharpness` — self-encoded
through the round-412 segment-feature-aware inter block writer; its
level-0 copy frame pins that §8.10 reference stores are post-§8.8
samples) — and the **two round-415 extensions**: `sub8x8-inter-mvs`
(the corpus's first *planned* per-sub-block motion — six sub-8x8 nodes
at 4x4 / 8x4 / 4x8 with NEWMV / NEARESTMV / NEARMV / ZEROMV cells,
integer + quarter-pel vectors and live sub-8x8 WHT residual,
self-encoded through the round-415 sub-8x8 inter writer) and
`render-size-128x72` (`render_and_frame_size_different = 1` on every
frame across all three §6.2.3 `render_size( )` call sites,
self-encoded) — and the **three round-418 extensions**:
`temporal-seg-predicted` (the corpus's first *writer-side* §6.4.12
temporal seg-map stream — hand-planned `seg_id_predicted` / tree-escape
placement over a visible `SEG_LVL_REF_FRAME = GOLDEN` band shifting
across two `segmentation_temporal_update = 1` P-frames),
`lossy-sub8x8-elected` (the encoder's own lossy partition search
electing 4x8 / 8x4 / 4x4 leaves with per-cell `NEWMV` — search-elected,
where `sub8x8-inter-mvs` is hand-planned), and `lossy-compound-elected`
(the encoder's reference election choosing `[ LAST, ALTREF ]`
§8.5.2 compound averages on a cross-fade at a 26x rate win — on a
**non-error-resilient** frame with a hidden predecessor, per the
round-418 §7.2 `setup_past_independence` finding: error-resilient
frames zero their effective `ref_frame_sign_bias`, so compound is
uncodeable there).
The **round-420 extension** `lossy-filtered-gop` is now staged — the
corpus's first stream whose non-zero `loop_filter_level`s are *elected
by this crate's own encoder* (per-frame levels 19/27/19/24 through the
public lossy sequence API; the staged package is verified byte-exact
through a black-box reference decode against the crate's own output) —
and the **round-434 extension** `tiles-2col-4row-inter` closes the
corpus's last fixture-less axis: 512x256 with `tile_rows_log2 = 2`
**and** `tile_cols_log2 = 1` on both the keyframe and the P-frame
(`Sb64Cols = 8`, `Sb64Rows = 4`, so the §6.4.1 row-major tile walk runs
4x2 = 8 genuine tile payloads per frame — eight §9.2 coder brackets,
per-tile context resets interacting with the row traversal, and intra +
§8.5.2 inter prediction across tile-row boundaries), byte-exact with no
code change — the §6.4 tile-row walk was already correct.
The three **round-441 packages** are staged and byte-exact in the
sweep: `lossy-444-gop` (the first self-encoded non-4:2:0 lossy
stream), `lossy-hbd10-gop` (the first self-encoded high-bit-depth
lossy stream), and `lossy-lf-deltas-gop` (the first stream with a
`loop_filter_delta_update = 1` frame — a mid-GOP mode-delta update
plus a later frame filtering on the §7.2.8 *persisted* value, so the
byte-exact sweep pins the persistence fold).
Three **round-445 packages** are built, black-box verified byte-exact,
and wired (presence-gated) but not yet staged — the chained-default
stream classes: `lossless-chained-gop` (the corpus's first
chain-framed **lossless** stream — §7.2.6 `UsePrevFrameMvs == 1` over
§8.7.2 WHT residuals — and its first skip-elected lossless keyframe),
`lossy-hbd12-422-gop` (the first self-encoded stream at the §7.2
matrix's deepest corner: profile 3, 12-bit, 4:2:2), and `lossy-rc-gop`
(the corpus's first **rate-controlled** stream: per-frame bisected
`base_q_idx` on the chain framing with the budget-guarded §6.2.8
delta election).
Two **round-448 packages** are built, black-box verified byte-exact,
and wired (presence-gated) but not yet staged — the 4:4:0
public-entry stream classes: `lossy-440-gop` (the corpus's first
**self-encoded** 4:4:0 stream — the staged
`profile-1-yuv440-8bit-inter` covers the geometry as a black-box
encode; this one pins the writer side) and `lossy-hbd12-440-gop`
(profile 3, 12-bit, 4:4:0 — the only §7.2 format-matrix corner that
had no corpus fixture at all).
Highlights: `i-frame-then-p-frame-64x64`
(keyframe + single-reference LAST P-frame, high-precision MVs,
8-tap-smooth filter), `frame-parallel-mode` (keyframe + three
single-reference P-frames at 64x64, `error_resilient=1` so no entropy
threading), `profile-0-yuv420-8bit` (the common path: keyframe + three
P-frames at **128x128** — a 2x2 superblock grid — with `tx_mode_select`,
deep partitions to 4x4, sub-8x8 inter blocks, and
`refresh_frame_context=1` so the per-frame `load_probs( ) / save_probs( )`
entropy threading is exercised), the 24-frame `show-existing-frame`
`auto-alt-ref=2` stream (hidden ARFs + `show_existing_frame` re-displays),
`segments-aq-mode` (per-segment AQ: its P-frames carry
`segmentation_update_data=0`, pinning the §7.2.10 rule that the keyframe's
per-segment `SEG_LVL_ALT_Q` feature table persists across frames instead
of resetting to zero), and `superframe-2` (16 shown frames with hidden
`show_frame=0` alt-refs in Annex B superframes, `loop_filter_level=0` with
live deltas on every frame — pinning the §8.1 step-2 rule that the whole
§8.8 loop filter is gated on `loop_filter_level != 0`).

[`split_superframe`] implements the Annex B superframe split: it parses
the §B.2.1 superframe index and returns the enclosed coded-frame slices in
decode order, with the §B.4 single-frame fallback when no valid index is
present. This is VP9-intrinsic framing (Annex B of the bitstream spec) —
the split must precede the §6.2 per-frame header walk for any chunk that
might carry hidden alt-ref frames.

**Threading:** [`decode_vp9_sequence_with`],
`Vp9SequenceDecoder::set_execution_context` and the framework
`Vp9Decoder::set_execution_context` accept an
`oxideav_core::ExecutionContext` — the single threading authority
(serial stays the default). Frames run as batches of jobs on a
persistent worker pool owned by the decoder (sized by the budget, capped
at a frame's tile columns plus superblock rows; no per-frame thread
spawn). Per §6.4 tile column, an entropy-decode job (partition, mode
info, motion vectors, tokens) logs each superblock row's pixel work and
publishes the row's mode info, and a reconstruction job replays the log
— the same §8.5 / §8.6 operations in the same order — into private
working planes and publishes the row's pixels into its band. The §8.8
loop filter trails reconstruction by superblock rows: with several tile
columns three loop-filter jobs claim the rows in order, filtering each
as soon as every column has published it, two superblocks behind the
row above; a frame with one tile column filters each row inside its
reconstruction job, right after publishing it. Finished rows freeze into the shared frame in raster order (a
band above its last eight rows once its own filter row is done, the
tail once the row below has filtered across their edge), so the next
frames' inter prediction, §6.5 previous-frame motion vectors and
§6.4.14 previous segment ids start on them while the frame is still
decoding — **frame-level parallelism with row progress**: a frame
blocks only on the reference rows it actually reads, which is what
keeps a larger budget busy on streams without tile columns (the
framework decoder keeps `1.5 x threads` frames in flight, at least 4
and at most 8; frames drain on `flush`). Tile columns are independent by construction (§6.4.4
`AvailL = MiCol > MiColStart`, SB64-aligned tile boundaries bounding
every §8.5.1 edge read, §6.5 candidate scans clamped to the tile
window), every band and slot has exactly one writer, and the §9.3.4
counts feeding §6.1.2 `refresh_probs( )` are summed, so the output is
**byte-identical to the serial walk at every thread budget** — pinned
by unit, whole-corpus (1 / 2 / 4 / 8 / 18 / auto threads against every
staged `expected.yuv`) and registry parity sweeps. A decode error
restores the state the failing frame started from and replays the
frames after it, exactly as a serial decode would (pinned at 2 / 3 /
4 / 8 threads, and by the `decode_frame_threads_diff` differential
fuzz target).

Which parallelism a stream gets follows from its headers; nothing is
selected by the caller beyond the thread budget:

| mode | needs | what overlaps |
|---|---|---|
| tile columns | §6.2.13 `tile_cols_log2 > 0` | each column's entropy decode and reconstruction run as their own jobs, in any frame type |
| loop-filter rows | two or more tile columns | three §8.8 jobs filter superblock rows in a wavefront behind reconstruction; a frame with one tile column filters each row inside its reconstruction job instead (no extra parallelism inside such a frame) |
| frame overlap, reconstruction | any inter stream | frame N+1 reconstructs and filters while frame N is still decoding, waiting only for the reference rows, §6.5 previous-frame motion vectors and §6.4.14 previous segment ids it reads |
| frame overlap, entropy decode | frame N owes no §8.4 backward adaptation: `error_resilient_mode = 1`, or `frame_parallel_decoding_mode = 1`, or `refresh_frame_context = 0` | frame N+1's entropy decode starts while frame N's is still running |

A frame that does owe backward adaptation (`error_resilient_mode = 0`,
`frame_parallel_decoding_mode = 0`, `refresh_frame_context = 1`)
makes the next frame's probabilities depend on all of its symbol
counts (§6.1.2 `refresh_probs( )`), so the entropy decodes of such a
stream form a serial chain: the next frame's headers are processed
only once the counts exist (the submitting thread runs the frame's
queued entropy-decode jobs itself rather than idle behind earlier
frames' reconstruction). Tile columns still split each link of the
chain, and reconstruction and loop filtering still overlap across
frames. The wait is applied whenever the newest frame owes
adaptation, including the cases where the next frame resets or loads
a different context slot and could in principle start earlier.

Everything is dependency-free (`std::thread`, `Mutex` / `Condvar` /
atomics; no `unsafe`, no CPU-specific code paths — the kernels are
plain loops the compiler vectorises for the build target), and the
thread count is the caller's alone: `ExecutionContext::serial( )` (the
default), `with_threads( n )`, or `auto( )`.

**Decode speed** — frames per second on 120-frame streams from a
black-box encoder (`benches/decode_sweep.sh` regenerates them and
checks every output against a black-box decode), Apple M5 Max
(18 cores), through the framework decoder (`examples/decode_ivf.rs`).
Each cell is *before → after* round 489, the two builds run
alternately in one session, median of five; other builds were running
on the machine, so compare cells within a row rather than against
earlier tables. "Adapting" streams code
`frame_parallel_decoding_mode = 0` (the serial entropy chain
described above); the others code `1`.

| stream | 1 thread | 2 | 4 | 8 |
|---|---|---|---|---|
| 1080p 8-bit, 4 tile columns, 5 Mb/s | 115 → 140 | 223 → 273 | 386 → 462 | 672 → 792 |
| 1080p 8-bit, 1 tile column, 5 Mb/s | 138 → 164 | 265 → 324 | 454 → 541 | 657 → 829 |
| 1080p 8-bit, 4 tile columns, adapting | 122 → 146 | 123 → 284 | 346 → 475 | 629 → 764 |
| 1080p 8-bit, 1 tile column, adapting | 135 → 165 | 137 → 311 | 367 → 434 | 430 → 439 |
| 1080p 10-bit, 4 tile columns, 5 Mb/s | 117 → 133 | 219 → 247 | 427 → 480 | 595 → 618 |
| 1080p 8-bit, 1 tile column, 20 Mb/s | 59 → 64 | 113 → 123 | 179 → 192 | 258 → 267 |
| 2160p 8-bit, 1 tile column, 16 Mb/s | 37 → 46 | 73 → 89 | 132 → 158 | 201 → 241 |
| 2160p 8-bit, 8 tile columns, 16 Mb/s | 32 → 37 | 57 → 66 | 104 → 121 | 180 → 216 |
| 2160p 8-bit, 1 tile column, adapting | 41 → 49 | 41 → 92 | 110 → 135 | 134 → 137 |

On that machine 1080p60 is real-time on one thread (the 20 Mb/s
stream included), 2160p30 on one thread and 2160p60 on two. An
adapting stream with a single tile column stops scaling near four
threads (about 440 fps at 1080p, 137 fps at 2160p): its entropy
decode is one serial chain, and that is the rate of the chain. The
§8.8 loop filter costs 24 % of single-thread time on the first
1080p single-tile stream (29 % before; 5.84 G → 3.28 G instructions).
A strict `x86-64` baseline build (`-C target-cpu=x86-64`, SSE2 only)
was last measured in round 486, before these changes, under binary
translation on the same machine: 86 / 37 / 64 fps single-threaded on
the 1080p single-tile 5 Mb/s, 20 Mb/s and 10-bit streams and 28 on
the 2160p single-tile stream — no native x86-64 hardware was
measured.

The decode path composes:

* §6.2 / §6.3 uncompressed- and compressed-header walkers.
* §9.1 MSB-first `f(n)` / `s(n)` bit reader and the §9.2 Boolean
  (range) decoder.
* §6.4 tile + partition + per-block walk (`decode_tiles` /
  `decode_partition` / `decode_block`), including the §6.4.6 intra
  mode-info decode and §6.4.21 / §6.4.24 residual + token decode.
* §8.5.1 intra prediction, §8.6 dequantization (per-segment
  quantizers, lossless WHT path), and §8.7 inverse transforms.
* The complete §8.8 loop filter — from the §8.8.1 frame init through
  the §8.8.2 superblock driver, §8.8.3 / §8.8.4 strength derivation,
  and the §8.8.5 sample-filter primitives, down to the §8.8
  frame-level raster ([`frame_loop_filter`]).
* §8.10 output: [`Vp9DecodedFrame`] planar `u16` samples with
  `to_planar_bytes` packing (8-bit bytes; little-endian pairs for
  10/12-bit).

The inter-frame mode-info decode is assembled through the §6.4.11
`inter_frame_mode_info` driver, which runs the full per-block prelude in
one pass — §6.4.12 `inter_segment_id`, §6.4.8 `read_skip`, §6.4.13
`read_is_inter`, and §6.4.10 `read_tx_size( !skip || !is_inter )`,
resolving the §6.4.9 `seg_feature_active` predicates (`SEG_LVL_SKIP` /
`SEG_LVL_REF_FRAME`) against the just-decoded `segment_id` — then
dispatches the §6.4.5 arm. The inter arm is the §6.4.16
`inter_block_mode_info` driver, which ties the motion-vector primitives
into one per-block pass: §6.4.17 `read_ref_frames` resolves
`ref_frame[ 0 ]` / `ref_frame[ 1 ]` (single, compound, segment-override)
atop the §9.3.2 `comp_mode` / `comp_ref` / `single_ref_p1` /
`single_ref_p2` contexts; the §6.5 reference geometry (`find_mv_refs`,
`find_best_ref_mvs`, `append_sub8x8_mvs`, `clamp_mv_*`) supplies the
`NearestMv` / `NearMv` / `BestMv` predictors; the §9.3.1
`inter_mode_tree` / `interp_filter_tree` read the per-block `inter_mode`
(via `ModeContext[ ref_frame[ 0 ] ]`) and switchable `interp_filter`;
and §6.4.18 `assign_mv` plus §6.4.19 / §6.4.20 `read_mv` /
`read_mv_component` fill `BlockMvs[ refList ][ block ]` for both the
`MiSize >= BLOCK_8X8` single-mode and sub-8x8 `(idy, idx)` partition
walks. The intra arm is the §6.4.15 `intra_block_mode_info` reader.

The §8.5.2 inter prediction (motion-compensation) process is now
complete: the §8.5.2.4 block inter prediction leaf (two-pass 8-tap
sub-pixel convolution over the `subpel_filters[4][16][8]` kernels), the
three preceding steps that feed it (§8.5.2.1 `select_mv` with the
`round_mv_comp_q2` / `round_mv_comp_q4` chroma averaging, §8.5.2.2
`clamp_mv`, §8.5.2.3 `scale_mv`), and the §8.5.2 driver
(`predict_inter`) that chains them per plane / reference-list, samples
the reference planes, and writes the single or compound-averaged
(`Round2( p0 + p1, 1 )`) result into `CurrFrame`. The §8.10 reference
frame-buffer state (`RefBuffers` — the eight `FrameStore[ ]` slots, the
`refresh_frame_flags` update, and the §8.5.2.3 `ref_frame_idx[ ]` slot
resolution) and the §6.2 inter (non-intra-only) uncompressed-header
parse (`frame_size_with_refs`, `ref_frame_idx` / `ref_frame_sign_bias`,
`allow_high_precision_mv`, §6.2.7 `read_interpolation_filter`) are also
landed — the latter pinned byte-exact against the
`i-frame-then-p-frame-64x64` corpus P-frame. The `FrameStateMvSource` /
`build_ref_planes` adapters bridge the frame-wide §6.4.4 arrays +
`RefBuffers` to the §6.5 MV-reference scan and the §8.5.2 driver.

The §6.4.4 `decode_block` inter arm is now wired into the partition
walk: the §6.4.11 `inter_frame_mode_info` decode (segment id / skip /
is_inter / tx size prelude → §6.4.16 `inter_block_mode_info` or §6.4.15
`intra_block_mode_info`), the §6.4.21 `residual( )` inter arm that runs
§8.5.2 `predict_inter( )` per plane (single + compound) before the token
loop, and the §6.4.4 fan-out of the per-block `RefFrames` / `Mvs` /
`SubMvs` / `InterpFilters` into the frame-wide arrays. The multi-frame
sequence driver ([`decode_vp9_sequence`]) threads the §8.10 `RefBuffers`
update, the inherited color config, the §6.5 previous-frame motion field,
the §7.2.6 `UsePrevFrameMvs` derivation, and the §6.4.14 previous-segment
map between frames.

### Encoder

The encoder is **pixel-accurate**, built as a mirror of the decoder's
own reconstruction loop: per coded transform block (visited in exactly
the §6.4.21 `residual( )` decode order) it predicts with the decoder's
§8.5.1 intra / §8.5.2 inter process over encoder-held reconstruction
planes, forward-transforms the `target − prediction` residual, and
replays the decoder's §8.6.2 reconstruction so the next block's
prediction sees the decoder's exact state. Public entry points:

* [`encode_vp9`] — **lossless keyframe** (8-bit 4:2:0, profile 0):
  `decode_vp9( encode_vp9( pixels ) ) == pixels` bit-for-bit. The
  forward WHT is a *perfect* integer inverse of the §8.7.2 lossless
  path (the §8.7.1.10 butterfly at `shift == 0` is proven an exact
  involution), so any input round-trips exactly — validated across
  noise / gradients / 0-255 extremes and an 11-geometry sweep (1x1
  through 256x144). [`encode_vp9_lossless_444`] (profile 1) and
  [`encode_vp9_lossless_hbd`] (profiles 2/3, 10/12-bit native `u16`)
  extend the same guarantee to all four VP9 profiles.
* [`encode_vp9_lossless_sequence`] — **lossless video**: a keyframe
  plus P-frames coding the exact `frame − prediction` residual with
  per-block `ZEROMV` / `NEWMV` integer motion search (±8 px full
  search; the §6.5.12 `BestMv` is derived with the *shared*
  `find_mv_refs` / `find_best_ref_mvs` over the same `Vp9FrameState`
  the writer codes against, and the MV difference is snapped to the
  §6.4.20-codeable grid when the §6.5.13 `use_mv_hp` gate disables the
  eighth-pel bit). Every frame decodes byte-exact through
  [`decode_vp9_sequence`]; on translating content the motion search
  codes less than half the forced-`ZEROMV` bytes. **Since round 445
  this entry rides the §7.2.6 chain framing by default** (the round-434
  chained model): every P-frame is shown and non-error-resilient, the
  decoder's §7.2.6 derivation is 1, and the encoder threads each
  frame's §6.4.4 motion field into the next frame's §6.5.10 candidate
  scan — temporally persistent motion that the spatial neighbours
  mispredict codes `NEARESTMV` / `NEARMV` instead of `NEWMV`, a strict
  deterministic rate win pinned on a banded-motion probe — and the
  keyframe elects §6.4.2 skip (all-zero-WHT MIs — exact DC prediction —
  a strict rate win at a still byte-exact reconstruction).
  [`encode_vp9_lossless_sequence_error_resilient`] is the explicit
  opt-out: classic §6.2 `error_resilient_mode = 1` framing (the
  §7.2.6 `UsePrevFrameMvs == 0` model, per-frame entropy independence)
  with **frozen** pre-445 bytes, pinned by the staged self-encoded
  fixtures; [`encode_vp9_lossless_sequence_chained`] remains as a
  byte-identical alias of the default.
* [`encode_vp9_lossy`] / [`encode_vp9_lossy_sequence`] — **lossy**
  encoding at a caller-chosen `base_q_idx` (1..=255) with a
  **content-adaptive partition + transform-size planner**
  (`plan_keyframe_tree`): the keyframe's superblock tree splits where
  the four quadrant means deviate from the node mean by more than one
  §8.6.1 AC quantizer step (flat content codes one `BLOCK_64X64` /
  `TX_32X32` leaf per superblock; detail splits toward `BLOCK_8X8`),
  every leaf codes the largest §6.4.10-codeable transform under
  `TX_MODE_SELECT`, and per-leaf `y_mode` / `uv_mode` come from
  trial-prediction SAD over all ten §7.4.5 modes at the leaf's
  transform-block granularity (the §6.4.25 `TxType` — including the
  ADST8 / ADST16 rows — follows the coded mode). Sequence P-frames are
  motion-compensated against the previous frame's in-loop
  *reconstruction* over their own content-adaptive partition tree
  (`plan_inter_partitions` merges uniform-motion regions into leaves up
  to `BLOCK_64X64`) under `TX_MODE_SELECT`, with **per-block inter
  transform-size selection** (`select_inter_leaf_tx`: trial
  quantization at every §6.4.10-codeable size, minimum-token cost,
  ties to the larger transform), **sub-pel motion search**
  (`refine_leaf_mv_subpel`: half- / quarter- / eighth-pel descent
  scored with the decoder's own §8.5.2 8-tap interpolation, the
  eighth-pel step gated by §6.5.13 `use_mv_hp`), **multi-reference
  election** (the keyframe's reconstruction parked as a long-term
  `GOLDEN` in §8.10 slot 1, `ref_frame_idx = [0, 1, 1]`; each leaf
  codes the better of `LAST` / `GOLDEN`), **compound prediction**
  (the `[ LAST, ALTREF ]` §8.5.2 `Round2( p0 + p1, 1 )` average,
  admitted through the §6.3.12 sign-bias asymmetry and coded under
  `ReferenceModeSelect` — the cross-fade predictor), **per-leaf
  skip election with a skip-if-no-gain guard** (a leaf codes its
  residual only when that strictly reduces its SSE, so static content
  converges to all-skip instead of re-coding quantization noise every
  frame), and the **encode-side §8.8 loop filter with per-frame
  parameter election** (round 420): every frame — keyframe and
  standalone `encode_vp9_lossy` keyframes included — closes out
  through the identical §8.8 chain the decoder runs (the §8.8.1 init
  over the §7.2-resolved deltas, then the superblock raster, keyed by
  the writer's own §6.4.4 per-MI arrays), with `loop_filter_level`
  elected by a full 0..=63 SSE-vs-source sweep and
  `loop_filter_sharpness` by a second-stage 0..=7 sweep at the winning
  level — both §6.2.8 fields are fixed-width, so the election is
  rate-free — and each P-frame references the previous frame's
  *filtered* reconstruction, mirroring the §8.10 post-filter
  `FrameStore[ ]`. A/B pin: keyframe elects level 49 on graded
  content at `q = 140` and the decoded GOP's SSE drops 7.6% at an
  identical 443-byte total rate vs filtering forced off.
  The standalone lossy keyframe APIs (every format) also run the
  round-441 **keyframe skip election**: leaves whose entire quantized
  residual is zero code `skip = 1` — §6.4.2 drops the residual syntax
  while a non-skip all-zero block still pays the §6.4.24 EOB token
  per coded block, and the keyframe's §6.4.6 `read_tx_size( 1 )`
  keeps coding the planned transform — a strict rate win at bit-exact
  identical reconstruction (a flat 256x192 keyframe drops 59 → 36
  bytes, 704/768 MIs elected).
  [`encode_vp9_lossy_444`] / [`encode_vp9_lossy_422`] (8-bit profile
  1) and [`encode_vp9_lossy_hbd`] / [`encode_vp9_lossy_hbd_422`]
  (10/12-bit profiles 2/3, native `u16`) extend the same keyframe
  pipeline — planner, decoder-mirror, both elections — to the full
  §7.2 format matrix (round 441), pinned by a 9-format decoder-mirror
  sweep (4:4:0 included) and black-box byte-exact validation of all
  nine matrix keyframe streams.
  The decoder's output equals the encoder's reconstruction
  bit-for-bit at every partition / transform size (pinned
  sample-for-sample on all three planes across `TX_8X8` / `TX_16X16` /
  `TX_32X32` uniform trees, ADST-mode mixes, partial superblocks, and
  chain-level across a 4-frame sequence), so encoder and decoder never
  drift; only the bounded quantization error separates the result
  from the source. On mixed content the adaptive tree codes fewer
  bytes than the fixed all-4x4 layout at the same quantizer (pinned).
* Since round 445 [`encode_vp9_lossy_sequence`] itself rides the
  **non-error-resilient chain framing** (the round-434 chained model):
  shown P-frames decode with §7.2.6 `UsePrevFrameMvs == 1`, the
  encoder threads each frame's §6.4.4 motion field into every §6.5
  predictor derivation of the next frame's search and writer, and —
  because a non-error-resilient frame keeps its *coded* sign biases —
  the `[ LAST, ALTREF ]` compound election is **live inside the
  ordinary shown GOP**: a cross-fade midpoint frame elects compound
  leaves with no hidden-predecessor construction (the r418 restriction
  dissolves), pinned on the writer's own per-MI state.
  [`encode_vp9_lossy_sequence_error_resilient`] is the explicit
  opt-out (classic framing, **frozen** pre-445 bytes — the staged
  `lossy-filtered-gop` fixture pins them; no compound, no chained
  elections); [`encode_vp9_lossy_sequence_chained`] remains as a
  byte-identical alias of the default.
  Round 441 adds two chain-framing elections: the **keyframe skip
  election** (above) and the **§6.2.8 loop-filter delta election** —
  every P-frame runs bounded coordinate descent over the six §8.8.1
  delta axes (`loop_filter_ref_deltas[ 4 ]` per reference frame,
  `loop_filter_mode_deltas[ 2 ]` per mode class) after the
  `(level, sharpness)` election, so mixed content reaches per-class
  strengths the single frame level cannot express (a static-vs-moving
  probe elects LAST +16 / ZEROMV-class −16); a moved slot costs a
  coded §6.2.8 update (1 + 7 bits), so the election only moves on a
  strict SSE win, codes exactly the slots that moved off the §7.2.8
  persistent baseline, and threads that baseline across the chain
  exactly as the decoder's persistent fold does — pinned by a
  decoder-mirror at coded deltas *plus* an update-free successor
  frame, and black-box byte-exact validation of a delta-electing GOP.
  [`encode_vp9_lossy_sequence_444`] / [`encode_vp9_lossy_sequence_422`]
  / [`encode_vp9_lossy_sequence_hbd`] /
  [`encode_vp9_lossy_sequence_hbd_422`] (round 441) run this whole
  chain-framed pipeline at every §7.2 format, each GOP black-box
  validated byte-exact.
* [`encode_vp9_lossy_sequence_with`] — the **structured GOP encoder**
  (round 452), configured by [`Vp9GopConfig`]
  (`#[non_exhaustive]`; construct via `Vp9GopConfig::new( base_q_idx )`
  and set fields):
  * **alt-ref pyramid** (`altref_interval`, also exposed as
    [`encode_vp9_lossy_sequence_altref`]) — each group's last source
    frame is coded first as a **hidden** (`show_frame = 0`) P-frame
    into a free §8.10 slot; the group's earlier frames are shown
    P-frames over `ref_frame_idx = [ last, golden, alt ]` with
    `ref_frame_sign_bias = [ 0, 0, 1 ]` (a genuinely *future* alt-ref,
    so the §6.5 candidate sign flip is semantically right), every leaf
    electing among single `LAST` / `GOLDEN` / `ALTREF` and the
    `[ LAST, ALTREF ]` §6.3.18 compound pair over the true alt-ref
    planes; a one-byte §6.2 `show_existing_frame` packet displays the
    alt-ref at its display position, after which the alt-ref slot
    becomes `LAST` and the freed slot hosts the next group's alt-ref
    (the keyframe stays the long-term `GOLDEN`). §7.2.6 is modeled to
    the letter: the frame after a hidden alt-ref codes with the prev
    field absent, and a `show_existing_frame` packet invokes neither
    `compute_image_size( )` nor the §6.1.2 `PrevMvs` save.
  * **§6.2.11 segmentation emission** (`segmentation`:
    [`Vp9Segmentation`]) — `AdaptiveQuant` codes four activity-class
    segments (per-leaf luma mean-absolute-deviation buckets) carrying
    `SEG_LVL_ALT_Q` deltas `[-16, -6, +4, +12]` around `base_q_idx`
    plus a per-frame per-segment `SEG_LVL_ALT_L` election swept by
    full-§8.8-filter SSE; `StaticSkip` sends leaves whose co-located
    `LAST` prediction's quantized residual is all zero to a
    `SEG_LVL_SKIP` + `SEG_LVL_REF_FRAME = LAST_FRAME` segment (no
    skip / is_inter / ref_frame / inter_mode syntax, no residual —
    honoring the §6.4.16 `MiSize >= BLOCK_8X8` bound); `Full` is both.
    Every decoded frame codes `update_map = 1` with **per-frame
    fitted** `segmentation_tree_probs` (a probe encode counts the §9.3
    `segment_tree` decisions), `temporal_update = 1` whenever a
    §6.4.14 `PrevSegmentIds` predictor exists, and the §7.2.10
    persistent feature table (`update_data` only when the elected
    table moved). Per-segment *lossless* does not exist in VP9 —
    §6.2.9 derives `Lossless` from the frame's `base_q_idx` alone.
  * **tile columns + tile rows** (`tile_cols_log2` /
    `tile_rows_log2`, validated against the §6.2.14 min/max
    derivation) — the intra predictor derives §6.4.4 `AvailL = MiCol >
    MiColStart` at tile edges and every §6.5 candidate scan clamps its
    column window to the leaf's tile, so the encoder mints the
    multi-tile-column streams the crate's own §9.2.4 **tile-parallel
    decoder** consumes (pinned byte-identical through
    [`decode_vp9_sequence_with`] at a 4-thread budget).
  * **intra-only frames** (`intra_only_altref`) — each group's hidden
    frame coded as a §6.2 intra-only frame (`show_frame = 0`,
    `intra_only = 1`, `reset_frame_context = 3`): a mid-GOP refresh
    point without a keyframe in the display stream, the encoder
    mirroring the decoder's §7.2 `setup_past_independence( )` (delta
    baseline, feature table and `PrevSegmentIds` restart).
* [`encode_vp9_lossy_sequence_resized`] — **scaled-reference encode**
  (round 452): mid-stream §6.2.5 coded-size changes with the
  **§8.5.2.3 scaled sampler** on the write side (`xScale =
  (RefFrameWidth << 14) / FrameWidth`), each leaf electing ZEROMV vs. a
  log-diamond NEWMV descent where every candidate is scored by the
  decoder's own scaled prediction — pixel-accurate residual coding
  across 2x-downscale / fractional-upscale transitions (the r409
  `scaled-reference` fixture was all-skip ZEROMV; this entry codes real
  content), §5 ratio bounds enforced, §7.2.6 (b) modeled
  (`UsePrevFrameMvs = 0` across a resize).
* [`encode_vp9_lossy_sequence_rc`] — **rate control**: every frame is
  coded at the lowest `base_q_idx` whose size fits a caller-chosen
  per-frame byte budget, via an exact per-frame binary search over the
  quantizer range (≤ 8 byte-deterministic trial encodes per frame;
  best-effort `q == 255` when the budget is below the frame's syntax
  floor). Since round 445 the RC chain rides the §7.2.6 chain framing
  with the keyframe skip election inside the bisection (a strict rate
  win, so the fitted quantizer can only improve) and the §6.2.8
  loop-filter delta election **under the byte budget**: a moved slot
  costs coded §6.2.8 update bits, so an over-budget update falls back
  to the update-free frame — same length as the fitted trial, filtered
  on the §7.2.8 *persisted* baseline exactly as the decoder folds it,
  persistent state unmoved on both sides. Budget compliance, monotone
  quality-vs-budget, chain-framing headers, and end-to-end
  decodability are pinned.

### Framework encoder: options and measured results

[`Vp9Encoder`] (registry id `"vp9"`, or [`make_encoder`] directly) takes
`width` / `height` / `pixel_format` / `frame_rate` from
`CodecParameters` and these options (`CodecParameters::options`, or the
typed [`Vp9EncoderOptions`] builders):

| option | default | meaning |
|---|---|---|
| `q` | `110` | `base_q_idx` of the inter frames, `1..=255` (smaller = better); keyframes code at 3/4 of it, falling to 0.6 of it at coarser quantizers (see the ladder) |
| `lossless` | `false` | lossless stream (8-bit 4:2:0 input) |
| `gop` | `0` | keyframe every `gop` frames; `0` = only the first frame. `Vp9Encoder::force_keyframe( )` requests one for the next frame |
| `effort` | `1` | `0..=4`, see the ladder below |
| `threads` | `1` | worker threads; the bytes are identical at every count. `Encoder::set_execution_context` sets the same budget |
| `tile_columns` | `-1` | `tile_cols_log2`; `-1` = by width (1 column below 768 px, 2 at 1280, 4 at 1920, 8 at 3840) |
| `time_base` | empty | `"num/den"` seconds per `pts` tick when `pts` are not frame counts |
| `reference_search` | `false` | the exhaustive search of the batch entry points, byte-identical to [`encode_vp9_lossy_sequence`] and its format variants |

Keys in a foreign dotted namespace (`mkv.*`, `mp4.*`, `avi.*`, ... — the
container track records a pipeline forwards) are ignored; `vp9.<name>`
is the bare option; an unknown bare or `vp9.` key is an error.

**Packets.** One packet per frame, in display order, `dts == pts`.
The packet time base is the one the input `pts` are in: the frame
period `frame_rate.den / frame_rate.num` (so frame counts 0, 1, 2 at
24 fps are 1/24 s apart), or the `time_base` option; `duration` is one
frame. Without a frame rate or a `time_base` the unit is unknown — the
base stays 1/1000 and no duration is claimed. `flags.keyframe` is set
on exactly the keyframes; each restarts the reference chain, the
probability banks and the loop-filter deltas, so a decoder can start at
any of them.

**What the ladder does.** Every level: integer motion by a
predictor-centred pattern search over ±64 pixels (candidates from the
already-searched neighbours and the previous frame's field, ranked by
`SAD + lambda * bits`); a motion-based partition plan decided top-down
from 64x64 (one vector for the block against its four children plus
their syntax); ZEROMV / NEARESTMV / NEARMV / NEWMV priced in bits;
transform size and skip by squared error plus `lambda` times the
block's token bits **as the frame's probability bank prices them**
(`RdoqModel::block_rate` — the cost of the exact token sequence, within
1 % of the bytes the token writer produces); a quantiser with a wider
zero bin and a coefficient election at a larger multiplier than the
batch entries use; keyframes planned **closed-loop** — every candidate
block predicted from the true reconstruction, transformed with the
transform type its mode implies, quantised and reconstructed, modes
ranked by prediction error and the best ones costed as squared error
plus `lambda` times token and mode bits; the loop-filter level by a
bracketing search that starts from the previous frame's level.

| effort | adds / removes |
|---|---|
| `0` | the motion-based partition plan as it is, no below-8x8 motion splits, `EIGHTTAP` only, the two largest transform sizes per block (chosen on the bit estimate, which picks better than the exact rate between two sizes), one intra mode costed per keyframe block, loop-filter level to within four |
| `1` | **rate-distortion partition search** (every block of the motion-based plan is also tried split, down to 8x8 and the below-8x8 shape, unless it codes no residual; each candidate is planned, coded and reconstructed, and costed as squared error plus `lambda` times token and mode bits), **intra blocks inside inter frames** (a block that needs a residual is also tried predicted from its decoded neighbours, two transform sizes), below-8x8 splits, per-block interpolation-kernel election, transform sizes tried downward while they improve (on the bit estimate), two intra modes costed per keyframe block, exact loop-filter level |
| `2` | transform sizes chosen on the exact token rate, every transform size, four-quadrant blocks of the plan also tried merged, four intra modes costed |
| `3` | the three best motion candidates of a block (reference × mode) given the full evaluation instead of the best by prediction error, the six loop-filter deltas |
| `4` | level 3 at a different trade (see "Where the bits go" below): the keyframe at 0.55 of `q` instead of 0.75, a motion-vector bit priced at 1/40 of the luma AC quantizer in the motion search instead of 1/26, the block decisions at a multiplier of 1/8 instead of 3/16, and a block that codes no residual also tried split when its cost exceeds 60 bits' worth. The same `q` gives about 1 dB more and more bytes than at the levels below |

Levels 0, 1 and 3 take three of level 4's four decisions as the
quantizer gets coarser: up to `q = 50` (70 at level 0) they code with
their own values — keyframe at 0.75 of `q`, a vector bit at 1/26 of the
AC quantizer, block multiplier 3/16 — from 40 above that on with 0.6,
1/40 and 1/8, and in between the three move linearly. Level 2 keeps
its own values at every `q`. Why there and not everywhere is measured
in "Speed, and the trade below the top level" below.

No level is slower per frame than the same level of 0.0.16 on the
clips below (level 3 is what took longer than the old level 2; level 4
is new in the round after it), and none slower than itself one round
earlier.

**Threads.** Keyframes and inter frames are both planned as a
wavefront over superblock rows: a superblock reads the reconstruction
(intra prediction) and the per-MI state (motion-vector candidates) of
its left, above and above-left neighbours only, so each row runs one
superblock behind the row above, on as many workers as the budget
allows, whatever the tile layout. Every superblock sees exactly what
the serial raster order shows it, and the bytes are the same at every
count (pinned on frames several superblock rows tall at every effort).
Since the round after level 4 the wavefront hands out single
superblocks per (row, tile column) — a slow one holds back only what
is below and behind it — the motion-based plan is a wavefront of its
own, the loop-filter election filters superblock rows as a wavefront
and runs beside the bitstream assembly; the two assemblies of a frame
(against the loaded bank, then against the elected one) are what
still runs on one thread. The tables of this section are the earlier
state; the current ones are in "Speed, and the trade below the top
level".

**Measured** (one thread unless stated; Apple-silicon development
machine shared with other builds, so times vary by about ±10 % between
runs; method: `examples/encode_yuv` → IVF, PSNR of the stream decoded
by a black-box decoder against the source with `ffmpeg -lavfi psnr`
(average over Y/U/V); BD-rate over q = 60 / 100 / 140 / 180 by
piecewise-linear interpolation of log-rate over the common PSNR range;
"start" is this crate at 0.0.16; the black-box encoder is
`ffmpeg -c:v libvpx-vp9 -deadline good -cpu-used 1 -threads 1 -b:v 0
-crf 14/20/30/40/50/60 -g 9999`). Every stream of the tables decodes
to the same samples with this crate's decoder and the black-box one.
Clips: `mandelbrot` and `testsrc2` from `ffmpeg -f lavfi`, and two
textured clips with temporal noise (a sub-pixel pan and a slow rotation
with a brightness ramp); 448x256, 24 frames, and `mandelbrot` at
1280x720, 10 frames (two tile columns).

The clip of the original report (#28) — 448x256 `mandelbrot`, 24
frames, q = 110, default effort:

| | bytes | PSNR | ms / frame |
|---|---|---|---|
| 0.0.15 | 106 502 | 41.29 dB | 158 |
| 0.0.16 | 77 117 | 41.47 dB | 15.1 |
| now | 67 482 | 41.33 dB | ≈ 13 |
| black-box encoder at 41.33 dB (interpolated) | ≈ 54 300 | 41.33 dB | ≈ 16 |

BD-rate (negative = fewer bytes at equal PSNR) of each effort against
the same effort of 0.0.16 (effort 3 against the old effort 2), and
CPU time per frame as a fraction of that level's time in 0.0.16 — the
range over the four quantizers, each cell the least of five runs of
the two builds taken alternately:

| clip | effort 0 | effort 1 (default) | effort 2 | effort 3 (new) |
|---|---|---|---|---|
| mandelbrot | −3.7 %, time 0.60–0.66 | −9.8 %, 0.72–0.87 | −17.8 %, 0.48–0.67 | −19.7 % |
| testsrc2 | −2.2 %, 0.53–0.57 | −21.2 %, 0.66–0.76 | −23.9 %, 0.52–0.55 | −24.5 % |
| pan | −8.0 %, 0.61–0.65 | −8.9 %, 0.71–0.75 | −9.8 %, 0.43–0.84 | −10.5 % |
| rotation | −21.7 %, 0.57–0.63 | −24.4 %, 0.65–0.74 | −30.0 %, 0.49–0.71 | −31.9 % |
| mandelbrot 720p | −7.4 %, 0.65–0.71 | −11.7 %, 0.84–0.92 | −16.1 %, 0.53–0.61 | −18.7 % |
| mean | −8.6 % | −15.2 % | −19.5 % | −21.1 % |

CPU milliseconds per frame, 0.0.16 → now, at q = 60 / 180 (the slowest
and the fastest of the four): effort 0: 13–17 → 7–11 and 8–9 → 5–6
(448x256), 94 → 61 and 61 → 43 (720p); effort 1: 13–22 → 9–16 and
10–11 → 7–8, 123 → 103 and 85 → 74; effort 2: 31–38 → 16–28 and
21–27 → 9–14, 217 → 132 and 176 → 93. Effort 3 takes 28–71 ms at
448x256 and 200–310 at 720p.

The black-box encoder against each level (negative = it is smaller),
at 10–57 ms per frame (448x256) and 53–70 (720p):

| clip | vs effort 1 | vs effort 2 | vs effort 3 |
|---|---|---|---|
| mandelbrot | −21.5 % | −13.8 % | −11.6 % |
| testsrc2 | −29.2 % | −24.4 % | −23.5 % |
| pan | −11.3 % | −13.9 % | −12.1 % |
| rotation | −29.9 % | −21.6 % | −18.1 % |
| mandelbrot 720p | −18.9 % | −13.6 % | −10.7 % |
| mean | −22.2 % | −17.5 % | −15.2 % |

(It was −33 % against the default of 0.0.16.) Bytes at one quality
per clip:

| clip, PSNR | 0.0.16 | effort 1 | effort 2 | effort 3 | black-box |
|---|---|---|---|---|---|
| mandelbrot, 41.0 dB | 67 514 | 62 290 | 59 138 | 58 178 | 51 900 |
| testsrc2, 42.0 dB | 59 758 | 49 717 | 47 911 | 47 528 | 38 816 |
| pan, 40.0 dB | 13 640 | 12 240 | 12 596 | 12 561 | 11 723 |
| rotation, 37.5 dB | 24 202 | 16 405 | 15 916 | 15 350 | 12 522 |
| mandelbrot 720p, 44.0 dB | 105 890 | 93 870 | 88 683 | 86 389 | 79 978 |

A scene cut inside the GOP (12 frames of `mandelbrot` followed by 12
of `testsrc2`, no keyframe at the cut): intra blocks in the inter
frames take the frame after the cut from 13 389 bytes at 43.7 dB to
7 916 bytes at 44.7 dB at q = 100 (−44 % at q = 60, −48 % at q = 140)
and the clip's BD-rate to **−16.5 %** against the same encoder without
them, measured with the exact-rate decisions of effort 2 (on the four
clips above they are worth 0–2 %).

Wall milliseconds per frame at 1 / 2 / 4 / 8 threads, default effort,
q = 100, least of three runs (`mandelbrot`, 30 frames at 1280x720 and 8
at 1920x1080; the black-box encoder with `-row-mt 1 -tile-columns 2`
at `-crf 30`, its times including process start):

| | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 1280x720, before the wavefront (tile columns only) | 92 | 62 | 61 | 60 |
| 1280x720, now | 89 | 57 | 44 | 41 |
| 1280x720, black-box | 63 | 36 | 24 | 20 |
| 1920x1080, before | 195 | 121 | 93 | 88 |
| 1920x1080, now | 186 | 116 | 89 | 76 |
| 1920x1080, black-box | 101 | 58 | 37 | 30 |

At 448x256 (four superblock rows) effort 1 goes from 13.6 to 8.7 ms
per frame on three or more threads. About two cores' worth of the
budget is used at 720p: the serial stages are about a seventh of a
frame's single-thread time (a quarter of the wall time on four
threads), and a row with expensive superblocks holds back the rows
below it.

The decoder is not touched by any of this (1280x720 black-box stream,
60 frames, serial: 226–230 frames per second before and after).
`cargo bench --bench encode` times the framework encoder at each
effort (`framework/effort{0,1,2,3,4}_320x192_8f`) next to the batch
entries.

What bought what, mean BD-rate over the four 448x256 clips against the
default of 0.0.16, each step on top of the ones before it and with the
exact token rate in the transform-size decisions (the present effort
2 without its merges and extra modes): exact rate −2.4 %; the
closed-loop keyframe plan −7.2 % (−12 % on keyframes alone); the
rate-distortion partition search −14.4 %; the wider zero bin and the
larger coefficient multiplier −17.9 %; intra blocks −18.5 %. The exact
rate costs up to 40 % more time on noisy content at fine quantizers
(more and smaller transforms get chosen), which is why the default
keeps the bit estimate there (−15.2 % instead of −17.4 % on the five
clips) and effort 2 takes it; with only two transform sizes to choose
from (effort 0) the estimate also gives the smaller streams (−8.6 %
against −4.5 %). The speed steps (the forward DCT over all lines at
once is the largest, 15–20 % of the encode time) change no decision.
Measured and **not** adopted (no gain or a loss on these clips): a
finer keyframe quantizer than 3/4 of `q` (+0.6 % at 0.6, +4 % at
0.88), refreshing the long-term reference every 2 / 4 / 8 frames
(+14 % / +2.7 % / 0 %), a periodic low-quantizer frame that becomes the
long-term reference (−9 % on the rotation, +4 … +10 % on the two
synthetic clips), capping the transform size or the block size.

**Black-box decode check of this encoder.** 384 streams — eight pixel
formats (4:2:0 / 4:2:2 / 4:4:0 / 4:4:4 at 8 bits, 4:2:0 and 4:2:2 at
10, 4:2:0 and 4:4:4 at 12), 16x16 / 18x34 / 66x66 / 130x70 / 200x96 /
448x256 / 776x136, nine frames with two scene cuts, every effort,
q 40 … 200, `gop` 0 / 2 / 3 / 4, 1–4 threads — decode with the
black-box decoder to exactly this crate's own decode: 384 / 384.

**Live matrix (round 495).** Ours → a black-box decoder: 996 streams
— all twelve pixel formats, sizes 1x1 / 2x2 / 8x8 / 16x16 / 17x33 /
64x64 / 65x65 / 66x130 / 130x70 / 200x96 / 448x256 / 1344x72 /
2048x64, q 1 … 255, lossless, `gop` 1 … 5, every effort, the
reference search, tile layouts, 1–8 threads — every one decodes to
exactly this crate's own decode (and, lossless, to the source):
996 / 996. Foreign → ours: 448 streams written by the black-box
encoder (eleven pixel formats including 4:4:0, 10/12-bit and RGB;
lossless; good / realtime deadlines; alt-ref with lag; error-resilient;
frame-parallel; three AQ modes; screen content; up to 8x2 tiles with
row threading; keyframe intervals) decode — serially and on four
threads — to exactly the black-box decoder's output: 448 / 448.
Reference scaling inside one stream could not be produced with the
black-box tool on this machine; it stays covered by the staged
`scaled-reference` and `resized-encoded-gop` fixtures.

**Where the bits go** (the round after the ladder; `effort=4` came
out of it). `examples/stream_stats` (cargo feature `bit-accounting`)
decodes any stream with this crate's decoder, charges every boolean of
the tile data its ideal cost to a syntax category, and counts the
decoded decisions; run on this encoder's streams and on the black-box
encoder's, it gives the same table for both. 448x256 `mandelbrot`, 24
frames, this encoder's default at q = 100 (78 464 bytes, 42.55 dB)
against the black-box encoder at `-crf 30` (80 268 bytes, 44.14 dB),
share of the bytes:

| | partition | skip | tx size | intra modes | references | inter modes | filters | vectors | coefficients |
|---|---|---|---|---|---|---|---|---|---|
| this encoder, effort 1 | 0.9 % | 0.9 % | 0.3 % | 0.5 % | 0.9 % | 2.0 % | 1.3 % | 3.4 % | 89.4 % |
| black-box | 1.8 % | 1.0 % | 0.3 % | 0.8 % | 1.3 % | 3.2 % | 0.8 % | 5.5 % | 84.5 % |

Decisions of the inter frames (share of the picture area unless
stated):

| | skipped | 64x64 / 32x32 / 16x16 / 8x8 / below | rectangular | LAST / GOLDEN / ALTREF / compound | NEAREST / NEAR / ZERO / NEW (blocks) |
|---|---|---|---|---|---|
| this encoder, effort 1 | 83.6 % | 38.7 / 35.0 / 16.5 / 9.6 / 0.2 | 0 | 82.5 / 7.8 / 0 / 9.7 | 1974 / 1005 / 2022 / 1812 |
| black-box | 85.8 % | 49.4 / 23.9 / 11.5 / 9.6 / 3.9 | 1.7 % | 72.5 / 24.9 / 2.6 / 0 | 3535 / 543 / 119 / 2218 |

What the comparison shows, in the order of what it is worth:

1. **No structure this encoder lacks is in play.** In these runs the
   black-box encoder codes no hidden frames, no compound prediction
   and no segmentation; both code switchable interpolation filters,
   both adapt probabilities backward and forward. Its frames follow a
   fixed quantizer pattern (`-crf 30`: keyframe at `base_q_idx` 31,
   then 120 / 109 / 120 / 98 / 120 / 109 / 120 / 69 repeating, the
   long-term reference refreshed at every tenth frame) that does not
   depend on the content.
2. **At one and the same quantizer the black-box encoder's inter
   frames stay closer to the source for about the same bytes.** Both
   encoders forced to `base_q_idx` 112 on every frame (`-qmin 28 -qmax
   28` there, keyframe scale 1 here): `mandelbrot` inter frames
   42.2 dB in 64 287 bytes against 40.3 dB in 59 175; the rotation
   38.6 dB in 16 805 bytes against 36.0 dB in 5 038, falling from
   frame to frame (38.3 at the keyframe, 35.8 at frame 23) where the
   black-box encoder's hold level. It spends 40 % of the rotation's
   inter bytes on vectors, modes and partitions — a finer prediction
   than this encoder builds (2 384 blocks with a new vector against
   786, a third of the area in 64x64 blocks against two thirds) — and
   it codes residual on 9.6 % of the area in transforms of every size
   (32x32 2.7 %, 16x16 2.4 %, 8x8 3.3 %, 4x4 1.2 %) where this encoder
   at the quantizer of equal quality codes 6 % of the area, half of it
   in 4x4.
3. **The motion-based plan compares whole-sample vectors**, so it
   keeps a block whole whose quadrants move apart by less than a
   sample (a rotation, a zoom); a block that then codes no residual
   was never tried split. Trying it is worth −5.3 % (mean of the four
   448x256 clips, −11.5 % on the rotation) and is the costliest of the
   steps below.
4. **Keyframes are not the difference**: single frames of the three
   clip kinds code within +4.3 % / +14.8 % / +2.1 % of the black-box
   encoder (effort 1; +2.8 % / +11.8 % / −0.4 % at effort 3); the
   middle one is `testsrc2`, whose sharp graphics want the below-8x8
   intra blocks this encoder does not code (in the inter frames of
   that clip the black-box encoder codes 6.8 % of the area as intra
   blocks, this encoder 1.6 %).

Each step alone, on top of effort 1, BD-rate against effort 1 on the
four 448x256 clips (`mandelbrot` / `testsrc2` / pan / rotation) and CPU
time as a multiple of effort 1's:

| step | BD-rate | time |
|---|---|---|
| keyframe at 0.55 of `q` (0.75 now) | −0.4 / +1.8 / −4.0 / +16.0 % | 1.00–1.05 |
| keyframe at 0.40 of `q` | +0.6 / +3.5 / −7.7 / +43.2 % | 1.0 |
| a vector bit at 1/40 of the AC quantizer (1/26 now) | −2.9 / −3.4 / +1.4 / −3.8 % | 1.0 |
| block-decision multiplier 1/8 (3/16 now) | −6.9 / −2.7 / +1.5 / −1.7 % | 1.0–1.2 |
| blocks without residual also tried split | −6.2 / −5.6 / +2.2 / −11.5 % | 1.4–2.7 |
| the four together (keyframe 0.55, 1/40, 1/8, split above 60 bits) | −12.2 / −8.9 / −4.2 / −13.1 % | 1.09–2.30 |
| the black-box encoder's quantizer pattern alone | +10.3 / +11.8 / +0.3 / +2.1 % | 1.0 |
| that pattern, keyframe at 0.40, long-term reference every 8th frame | +7.2 / +13.0 / −11.1 / +22.4 % | 1.0 |

Every step that gains on some clips loses on another when taken
alone (a finer keyframe is wasted where the inter frames do not keep
its quality; cheaper vectors and a smaller multiplier are wasted where
the frames are copies of the keyframe); together they gain on all
four, because the inter frames then keep what the keyframe paid for —
and together they cost up to 2.3 times the CPU time of effort 1,
most of it on the two noisy clips, where nearly every block is worth
trying split. Gates on the split trial (the block's cost, how close
the motion plan's own whole-against-split comparison was, one level
only) remove the gain in proportion to the time. No level 0–3 has
that time to spare under the rule that a level never gets slower or
larger, so the four went into a new top level and levels 0–3 are byte
for byte and (0.98–1.03 of the CPU time, interleaved runs, five clips,
four quantizers) second for second what they were.

`effort=4` (level 3's search with the four) against level 3, and the
black-box encoder against each level (negative = smaller), CPU time
of level 4 as a multiple of level 3's over q = 60 / 100 / 140 / 180:

| clip | effort 4 vs effort 3 | time | black-box vs effort 1 | vs effort 3 | vs effort 4 |
|---|---|---|---|---|---|
| mandelbrot | −5.3 % | 1.00–1.21 | −21.5 % | −11.6 % | −6.3 % |
| testsrc2 | −6.4 % | 0.96–1.09 | −29.2 % | −23.5 % | −14.2 % |
| pan | −5.5 % | 1.32–2.09 | −11.3 % | −12.1 % | −8.5 % |
| rotation | −6.3 % | 1.46–1.77 | −29.9 % | −18.1 % | −4.4 % |
| mandelbrot 720p | −5.7 % | 1.02–1.25 | −18.9 % | −10.7 % | −4.1 % |
| mean | −5.8 % | | −22.2 % | −15.2 % | −7.5 % |

Level 4 takes 27–97 ms per frame at 448x256 and 206–365 at 720p, the
black-box encoder 10–57 and 53–70: two to five times its time for
7.5 % more bytes. Bytes at one quality (`mandelbrot` 41.0 dB /
`testsrc2` 42.0 / pan 40.0 / rotation 37.5 / 720p 44.0): 55 175 /
44 972 / 11 986 / 14 699 / 82 036.

Level 4 streams against the black-box decoder: 192 streams (eight
pixel formats, seven sizes from 16x16 to 776x136, nine frames with two
scene cuts, q 40 / 80 / 120 / 200, `gop` 0 / 2 / 3, 1–4 threads) decode
to exactly this crate's own decode, 192 / 192, and so do the 20
streams of the table above (five clips, four quantizers). The
thread-scaling table above is unchanged (levels 0–3 run the same
code: 88 / 56 / 44 / 40 ms at 1280x720 and 184 / 115 / 87 / 76 at
1920x1080 on 1 / 2 / 4 / 8 threads, re-measured).

**What remains** of the gap, by what the accounting and the steps
above attribute it to:

* The default level is where it was: the black-box encoder 22.2 %
  smaller. 13 points of that are the four steps of level 4 at the
  default's search (−12.2 / −8.9 / −4.2 / −13.1 % above), which need
  1.1–2.3 times the default's CPU time. Decision-neutral savings do
  not reach that: the default's profile on the rotation is the
  transform-size election 36 % (forward transforms 10 %, quantisation
  and coefficient election 15 %, residuals and buffers 12 %), motion-compensated
  prediction for the sub-sample search and the kernel election 25 %,
  the whole-sample search 11 %, the loop-filter election 10 %, and
  nothing in it is done twice. What would pay is a cheaper way to the
  same splits — a motion plan that compares sub-sample vectors of the
  quadrants (a half-sample grid per reference, built once per frame)
  instead of coding every candidate.
* At the top level 7.5 % remain: below-8x8 intra blocks (the
  `testsrc2` keyframe alone is +12 %, its stream −14.2 %), below-8x8
  inter blocks chosen by rate-distortion (3.9 % of the black-box
  encoder's inter area on `mandelbrot`, 0.2 % here), mode and
  reference syntax priced from the probability bank, and a per-frame
  quantizer pattern — which loses here today (table above) and gains
  only once the frames between the finer ones keep their quality.
* Speed: the motion-based plan, the bitstream assembly and the
  loop-filter election are still serial; 1280x720 on four threads is
  44 ms per frame against the black-box encoder's 24 (1.8 times; the
  target is 1.3), and one thread at 720p is 1.4 times its time.

**Speed, and the trade below the top level** (the round after level
4). Method and clips as above; every time is the least of three to
five runs of the two builds taken alternately; "before" is the crate
one round earlier (level 4's round).

What changed, none of it a decision (levels 2 and 4 code the bytes
they did; so do levels 1 and 3 up to `q = 50` and level 0 up to 70):

* The encode-side loop filter runs on 16-bit samples over per-row
  prepared decisions instead of the whole-frame driver over widened
  copies, superblock rows as a wavefront on the thread budget (each
  row receives the eight rows above it once the row above is one
  superblock past), for every probe of the level and delta elections
  and for the final pass. A threaded inter frame elects its filter
  beside the bitstream assembly, on the per-MI state the planning
  left, which is compared with the assembler's before it is used.
* The planning wavefront takes single superblocks per (row, tile
  column); the motion-based plan runs as a wavefront two superblocks
  behind the row above, its below-8x8 probe row by row.
* One thread: the integer search sums bytes on 8-bit content; block
  error sums and the predictor's plane-edge gather work on row slices;
  the kernel election leaves its winner in place instead of
  predicting it again, and a block whose residual does not pay is
  restored instead of predicted again; the distortion sums of a block
  take the coefficient energy once and correct it for the non-zero
  levels, in 64 bits where they provably fit; the quantiser skips the
  division for coefficients that round to zero; the end of block is
  found without walking the whole scan; two luma transform sizes that
  imply the same chroma size share the chroma trial; token tree paths
  are tabled.

CPU time per frame as a fraction of the same level before (range over
q = 60 / 100 / 140 / 180), and BD-rate against the same level before:

| clip | effort 0 | effort 1 (default) | effort 2 | effort 3 | effort 4 |
|---|---|---|---|---|---|
| mandelbrot | 0.82–0.89, −5.3 % | 0.83–0.88, −8.4 % | 0.81–0.88, same bytes | 0.73–0.81, −2.7 % | 0.71–0.79, same bytes |
| testsrc2 | 0.79–0.86, −14.4 % | 0.81–0.86, −6.4 % | 0.84–0.90 | 0.70–0.76, −3.5 % | 0.74–0.78 |
| pan | 0.79–0.93, −0.3 % | 0.71–0.91, −1.6 % | 0.76–0.83 | 0.61–0.92, −1.1 % | 0.64–0.80 |
| rotation | 0.82–0.92, −0.6 % | 0.80–0.92, −0.9 % | 0.77–0.89 | 0.66–0.91, −0.3 % | 0.69–0.87 |
| mandelbrot 720p | 0.84–0.90, −5.5 % | 0.79–0.85, −4.4 % | 0.85–0.87 | 0.71–0.77, −3.7 % | 0.70–0.76 |
| mean BD-rate | −5.2 % | −4.4 % | 0 | −2.2 % | 0 |

(Level 1 was also timed at q = 70 / 80 / 90 / 110 on the two noisy
clips and `mandelbrot`: 0.82–0.96.) The black-box encoder
against each level now (negative = it is smaller; before: −32.5 /
−22.2 / −17.5 / −15.2 / −7.5 %):

| clip | vs effort 0 | vs effort 1 | vs effort 2 | vs effort 3 | vs effort 4 |
|---|---|---|---|---|---|
| mandelbrot | −33.2 % | −13.8 % | −13.8 % | −8.5 % | −6.3 % |
| testsrc2 | −42.8 % | −23.8 % | −24.4 % | −18.3 % | −14.2 % |
| pan | −10.4 % | −11.3 % | −13.9 % | −13.1 % | −8.5 % |
| rotation | −35.4 % | −29.1 % | −21.6 % | −15.0 % | −4.4 % |
| mandelbrot 720p | −24.0 % | −13.8 % | −13.6 % | −6.3 % | −4.1 % |
| mean | −29.2 % | −18.4 % | −17.5 % | −12.2 % | −7.5 % |

Bytes at one quality (`mandelbrot` 41.0 dB / `testsrc2` 42.0 / pan
40.0 / rotation 37.5 / 720p 44.0), effort 1: 58 543 / 47 536 / 12 225 /
16 758 / 88 182 (before: 62 290 / 49 717 / 12 240 / 16 405 / 93 870 —
the rotation's curve is 2 % above the old one at that one quality and
below it over the range); effort 3: 56 162 / 45 955 / 11 951 / 14 856 /
82 887. The clip of the original report at the default, q = 110:
72 251 bytes at 42.43 dB (67 482 at 41.33 before; the black-box
encoder needs about 63 300 at 42.43 dB), at 0.80 of the time.

Why the trade is phased in over `q`, and why three of the four: taken
at every quantizer, the three (keyframe 0.6, 1/40, 1/8) give −8.8 /
−6.7 / −2.8 / −1.8 / −4.6 % at effort 1 — and on the noisy pan at
q = 60 the same `q` then codes 2.3 times the bytes at +1.4 dB in 1.21
times the level's former CPU time (1.08 on the rotation). A level may
not get slower, so the three start where they cost no time. Stronger
far ends lose on the rotation (keyframe 0.55: +1.9 %; multiplier 1/7:
+0.3 %; both with 1/48: +3.2 %). Level 0's phase-in starts at 70: at
50 its time on the pan at q = 100 was 0.94–0.99 of the former. Level 2
keeps its values: with the exact rate the three take it to 1.10 times
its former time on the pan at q = 100, and a later phase-in (80–120,
90–130, 100–140) loses on one noisy clip or the other (+0.3 % pan,
+0.0 % pan, +1.0 % rotation). The fourth decision — a block without
residual also tried split — is what the rotation needs (−11.5 % at
effort 1 on its own) and costs 1.4–2.7 times the time; it stays in
level 4.

Wall milliseconds per frame at 1 / 2 / 4 / 8 threads, default effort,
q = 100 (the default now codes more bytes at this `q` than before, see
above), least of four interleaved runs on a machine busy with other
builds (load 8 of 18 cores); the black-box encoder as in the table
further up (`-row-mt 1 -tile-columns 2 -crf 30`, process start
included in every figure):

| | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| 1280x720, before | 92.6 | 61.8 | 47.4 | 43.1 |
| 1280x720, now | 78.8 | 46.5 | 29.8 | 27.7 |
| 1280x720, black-box | 62.0 | 40.5 | 24.1 | 19.9 |
| 1920x1080, before | 236.5 | 169.4 | 127.1 | 106.6 |
| 1920x1080, now | 194.5 | 133.5 | 85.9 | 62.4 |
| 1920x1080, black-box | 132.1 | 74.8 | 47.1 | 32.6 |

1280x720 on four threads is 1.24 times the black-box encoder's time
(1.97 before), one thread 1.27 times. Per inter frame at 720p on four
threads (stage timers, quiet moments): planning wavefront about 20 ms
of 58 single-threaded, the two assemblies 5–6, the motion plan under 2,
the filter election hidden behind the assembly; the keyframe (122 ms
on four threads, 291 on one) is 4 ms of every frame of this 30-frame
clip and a third of the 8-frame 1080p clip's time, which is why that
row scales worse.

448x256, one thread, default effort against the black-box encoder at
the same PSNR (its time interpolated over PSNR between its `-crf`
points; milliseconds per frame, ours / its, at q = 60 / 100 / 140 /
180): `mandelbrot` 18.4 / 19.6, 16.5 / 18.1, 13.9 / 16.1, 9.0 / 11.4;
`testsrc2` 11.7 / 17.6, 11.2 / 17.8, 11.3 / 17.5, 9.8 / 12.9; pan
16.0 / 15.8, 12.0 / 13.0, 8.7 / 11.9, 7.5 / 10.7; rotation 21.2 / 31.1,
16.3 / 23.3, 12.3 / 13.9, 9.4 / 11.2.

Checked: the 100 streams of the tables (five clips, four quantizers,
five levels) and the two matrices of the sections above run again
(384 / 384 and, level 4, 192 / 192) decode to exactly this crate's own
decode with the black-box decoder; 4 clips x 5 levels x 1 / 2 / 3 / 4 /
8 threads code the same bytes; levels 2 and 4 on the five clips (four
quantizers), and levels 0–3 at q = 40 / 50 on the rotation, code the
bytes of the round before.

What remains:

* The default is 18.4 % behind the black-box encoder (22.2 before);
  the target was 10. What separates it from level 4's 7.5 % is the
  split trial of blocks without residual and level 3's wider search,
  neither of which fits in the default's time: the planning of a
  superblock would have to get about a third cheaper again, or the
  splits found without coding every candidate (a motion plan that
  compares sub-sample vectors of the quadrants was not built this
  round).
* Speed: the wavefront's critical path — the chain of expensive
  superblocks down and across the picture — bounds the planning at
  about 17 ms per 720p frame however many threads there are; the
  assemblies (tile columns could be assembled side by side) and the
  keyframe (planned row by row, two superblocks behind the row above)
  are the serial rest.
* Not started: below-8x8 intra blocks, mode and reference syntax
  priced from the probability bank.

**Rectangular partitions** are implemented in the partition search
(the leaf planner, the transform-size election and the error measures
take any block shape; `EncTuning::rd_rect` tries the two-half
partitions where two neighbouring quadrants agree, wherever a block
was split in four, or at every searched node) and decode exactly, but
they are **off at every effort**: on the four 448x256 clips they
change the rate by +0.2 % / 0.0 % / 0.0 % for the three gates, the
last at 20 % more time.

### Framework registry (round 445)

`register( )` installs a real decode+encode registration under the
`"vp9"` codec id (capabilities: lossy + lossless, the **full twelve**
§7.2.2 format-matrix pixel formats — 4:2:0 / 4:2:2 / 4:4:4 / 4:4:0 at
8, 10 and 12 bits, the 4:4:0 trio via the framework's `Yuv440P` /
`Yuv440P10Le` / `Yuv440P12Le` labels since core 0.1.35; wire-tag
claims `VP90` / `VP09` /
`V_VP9`; a typed encoder-options schema — see the section above), and
[`make_decoder`] / [`make_encoder`] expose the direct-factory half of
the dual-API convention:

* [`Vp9Encoder`] rides the **chained default GOP path** one frame per
  `send_frame` (the stateful push forms of the sequence engines):
  under `reference_search=true` its
  packet bytes are pinned **byte-identical** to the matching batch
  entry at 8-bit 4:2:0 / 4:4:4, 10/12-bit, 4:4:0 at every depth
  (`Yuv440P*` input → [`encode_vp9_lossy_sequence_440`] /
  [`encode_vp9_lossy_sequence_hbd_440`] bytes), and under
  `lossless=true` (8-bit 4:2:0), with keyframe packet flags and
  frame-period packet timing.
* [`Vp9Decoder`] streams packets through [`Vp9SequenceDecoder`] — the
  incremental, stateful form of [`decode_vp9_sequence`] (which is now
  a thin loop over it): the §8.10 reference buffers + `FrameStore[ ]`,
  the §6.5 previous-frame motion field, the §6.1.2 / §7.2
  `FrameContext[ 4 ]` banks with §8.4 backward adaptation, and the
  §7.2.8 / §7.2.10 persistent header state all thread across packets,
  with the §B.2 Annex B split applied per packet — a whole-corpus
  packet-by-packet sweep decodes equal to the batch API (superframes,
  hidden alt-refs, `show_existing_frame` and the three 4:4:0
  fixtures included). Every §7.2.2 `(BitDepth, ssx, ssy)` triple maps
  to a framework label through [`pixel_format_for_triple`] — 4:4:0
  streams come back as `Yuv440P` / `Yuv440P10Le` / `Yuv440P12Le`
  with full-width, half-height chroma planes (the label's own
  `plane_dimensions( )` rule, §8.10 `ceil` on the row axis) — and
  `Vp9Decoder::pixel_format( )` reports the label of the frame most
  recently returned (a `CS_RGB` stream is labelled with the planar
  `Gbrp8` / `Gbrp10Le` / `Gbrp12Le` family — its planes are G, B, R).
  `Decoder::output_params( )` describes the emitted frames — §7.2.5
  frame size (not the `render_size( )` hint), pixel format and the
  §7.2.2 colour signal (range + matrix) — from the first keyframe
  header on, before the first frame; `output_params_generation( )`
  moves exactly at the first returned frame of a new shape (keyframe
  or intra-only resize, reference-scaled inter frame, a §8.9
  re-display of a differently-sized slot, the first frame after a
  `reset( )`), identically at every thread budget. Each move hands
  out ONE `Frame::StreamParams` event from `receive_frame( )` just
  ahead of that frame — payload equal to `output_params( )`, the
  counter already moved, never for the first shape; hidden
  (`show_frame = 0`) frames never place it, so it precedes the first
  SHOWN frame of the new shape, after every queued frame of the old
  one, also while draining after `flush( )` and after a `reset( )`.
  The encoder accepts an event restating its configured input shape
  and rejects any other with `Unsupported` (no mid-stream
  re-configuration). Since round 448 [`Vp9Decoder`]
  honors the framework `set_execution_context` hook: multi-tile
  streams decode tile-parallel under the granted budget,
  frame-identical to the serial decode, with the budget preserved
  across `reset( )`.

The encode path composes the bitstream-writer
primitives — each derived as the exact inverse of the matching decode step
and validated by round-tripping back through the in-crate decoder (no
external encoder consulted):

* the §9.2 Boolean (range) **encoder** (`bool_encoder`) — `write_bool` /
  `write_literal` / `finish`, the arithmetic-coder inverse of the §9.2
  decoder, with `0xff`-run carry propagation and §9.2.3 superframe-marker
  avoidance;
* the §6.2 uncompressed-header **writer** (`header_writer`) — the key-frame
  branch + `show_existing_frame` sentinel across all four profiles, **the
  inter branch — shown or hidden** (`ref_frame_idx` /
  `ref_frame_sign_bias` / explicit `frame_size` / `allow_high_precision_mv`
  / §6.2.7 `interpolation_filter`; a hidden inter frame codes the explicit
  `intra_only = 0` flag), **and the intra-only branch** (`show_frame == 0`,
  `intra_only = 1`: `reset_frame_context`, mid-stream `frame_sync_code`,
  the `Profile > 0` `color_config( )`, `refresh_frame_flags`, explicit
  sizes — the keyframe assemblers accept intra-only headers since §6.4.5
  `mode_info( )` and the §9.3.2 probability selection key on
  `FrameIsIntra`, so both intra classes code the identical body);
* the §6.3 compressed-header **writer** (`compressed_writer`) — the
  default-probability path (no forward updates) for every `tx_mode`, **both
  the intra prefix and the §6.3.9-§6.3.16 inter tail** (`inter_mode` /
  `interp_filter` / `is_inter` / `frame_reference_mode` / reference-mode /
  `y_mode` / `partition` / `mv` probability sweeps);
* the §6.4.13 / §6.4.16 / §6.4.17 / §6.4.18-§6.4.20 **inter mode-info + MV
  writers** (`inter_mode_writer` / `mv_writer`) — the inverse of
  `read_is_inter` / `read_ref_frames` / the `inter_mode` + `interp_filter`
  tokens and `assign_mv` / `read_mv` / `read_mv_component`, with the
  §6.4.20 magnitude decomposition and §6.5.13 `use_mv_hp` gate;
* the §6.4.11 / §6.4.16 **inter block writer** (`inter_block_writer`) — the
  inverse of `decode_block_inter( )` for `MiSize >= BLOCK_8X8`, reusing the
  **shared decode** §6.5 `find_mv_refs` / `find_best_ref_mvs` over the same
  `Vp9FrameState` so the MV predictors and `ModeContext` are bit-identical;
* the §6.4.24 coefficient-**token writer** (`token_writer`) — `more_coefs`
  / `token` tree / `read_coef` magnitude (incl. the CAT6 high-bit prefix at
  10/12-bit) / sign, plus the block-level `write_tokens` driver that walks
  the §6.4.25 scan deriving the §9.3.2 per-coefficient context exactly as
  the decoder does;
* the §6.4.6 keyframe intra **mode-info writer** (`mode_writer`) — a
  generic §9.3.1 `tree_encode` plus `skip` / `segment_id` /
  `default_intra_mode` / `default_uv_mode` / `tx_size`;
* the §6.4.3 **partition-tree writer** (`partition_writer`) — any
  caller-chosen `NONE` / `HORZ` / `VERT` / `SPLIT` layout
  (`write_partition_tree`, mirroring `decode_partition( )`
  arm-for-arm incl. the frame-edge conditional second leaf and the
  uncodeable-edge-pick rejection) plus the fixed all-8x8 recursion,
  with the §9.3.2 neighbour-context bookkeeping shared with the
  decoder so a written partition stream decodes to the identical leaf
  set;
* the §6.4.21 **residual encode driver** (`residual_writer`) — the inverse
  of `BlockDecoder::residual( )`, walking the same per-plane / per-4x4 grid,
  per-block tx-size (§6.4.22) / `TxType` (§6.4.25) / scan selection, and
  the §6.4.21 `AboveNonzeroContext` / `LeftNonzeroContext` write-back;
* the §6.4.4 keyframe intra **block writer** (`block_writer`) — the inverse
  of `decode_block_intra( )`, deriving every §9.3.2 neighbour context from
  the shared `Vp9FrameState`, writing the §6.4.7/§6.4.6/§6.4.21 syntax, and
  fanning the per-MI values into the frame-wide arrays via
  `decode_block_apply`;
* the **forward transforms** (`fwd_transform`) — derived exclusively
  from the spec's §8.7 *inverse* listings: the exact lossless forward
  WHT (bit-exact round-trips pinned over 2000 random + extreme-range
  vectors), the forward DCT-II / ADST4 bases matched to the §8.7.1.3 /
  §8.7.1.6 integer inverses, and the forward **ADST8 / ADST16** bases
  obtained by measuring the §8.7.1.7 / §8.7.1.8 integer networks'
  response matrices (scaled impulses through the in-crate
  transcription) and Gauss-Jordan-inverting them — every §6.4.25
  `TxType` at every transform size round-trips the decoder's integer
  inverse within a small fixed-point tolerance. `quantize_block_tx`
  applies the §8.6.2 `dqDenom` (2 at `TX_32X32`; round-to-nearest,
  error ≤ `quant / 2`) and clamps tokens into the §6.4.26-codeable
  CAT6 range per bit depth;
* the top-level **frame assemblers** (`frame_writer`) — thread the
  uncompressed + compressed headers and the §6.4 partition / block walk
  into a complete frame, with `header_size_in_bytes` set to the
  compressed-header length. The tree assemblers accept **any §6.2.13
  tiling** (round 434): they mirror the §6.4 `decode_tiles( )`
  row-major walk — one §9.2 coder bracket per tile, f(32) `tile_size`
  prefixes on every tile but the last, above-context strips carrying
  across tiles with per-tile-row left resets, the §6.5 candidate scans
  clamped to each tile's `MiColStart` / `MiColEnd` window, and the
  §6.4.4 `AvailL = MiCol > MiColStart` intra clamp at column edges —
  pinned by reconstruction-identity across row splits at the staged
  fixture's 2col x 4row tiling (tile rows never change the §8
  reconstruction), a degenerate empty-tile-row geometry, an
  all-inter tiled P-frame equal to its single-tile assembly, and a
  pinned reconstruction *difference* across a column split (the
  writer must lose the left neighbour exactly where the decoder
  does). The **tree-plan keyframe assembler**
  (`assemble_keyframe_tree`) codes an arbitrary partition tree with
  per-leaf `tx_size` (coded through the §6.4.10 tree under
  `TX_MODE_SELECT`, or validated against the inferred size otherwise),
  incl. non-square `HORZ` / `VERT` leaves and frame-edge-overhanging
  blocks the §6.4.3 `hasRows` / `hasCols` rules admit. The **inter tree
  assembler** (`assemble_inter_frame_tree`) walks an arbitrary §6.4.3
  partition tree with a per-leaf **planner** callback that receives the
  shared `Vp9FrameState` in decode order and dictates each leaf's full
  §6.4.11/§6.4.16 mode info — `tx_size` (coded through the §6.4.10
  tree exactly when `read_tx_size( allowSelect = !skip )` codes it,
  `TX_MODE_SELECT` included; validated against the inferred size
  otherwise), the §6.4.17 `ref_frame` pair (any single reference, or
  compound when the plan's `reference_mode` and the §6.3.18 sign-bias
  derivation admit it), mode / MVs / switchable filter / skip. The
  legacy all-`BLOCK_8X8` `assemble_inter_frame_planned` delegates
  through it (pinned byte-identical); the all-skip `ZEROMV`
  specialisation reconstructs to a verbatim copy of its `LAST`
  reference (validated byte-exact through `decode_vp9_sequence`
  across 64x64, 128x64, 128x128-mixed-tree and 40x24 geometries).

The `pixel_encoder` layer drives those writers with real content (see
the entry points above): reconstruction-mirrored prediction at every
partition / transform size, exact or quantized residuals, the
superblock-tree partition planner, per-leaf intra mode selection,
integer motion search with per-block skip election, and per-frame
quantizer rate control. Everything is byte-deterministic, and every
encode test validates end-to-end through the in-crate decoder.

### §8.4 backward adaptation (round 409)

The full §6.1.2 `refresh_probs( )` process is wired: on streams with
`error_resilient_mode == 0 && frame_parallel_decoding_mode == 0`, every
decoded frame accumulates the complete §9.3.4 syntax-element count bank
(`FrameCounts`: `counts_token` / `counts_more_coefs` plus every
non-coefficient array down to the mv family) and folds it back into the
`FrameContext` bank — `load_probs( )` per its §7.1.2 definition (all
tables *except* `tx_probs` / `skip_prob`), §8.4.3 `adapt_coef_probs( )`
with the `LastFrameType`-driven updateFactor, `load_probs2( )` + §8.4.4
`adapt_noncoef_probs( )` on inter frames, `save_probs( )`. The
`more_coefs` counting implements the §9.3.4 special case **absent from
the v0.7 spec text**, reconstructed in
`docs/video/vp9/vp9-errata-and-clarifications.md` (#249 part 1): count
only where the element is decoded (the `checkEob` branch), never
implied after a `ZERO_TOKEN`. Two further §9.3 step-2 subtleties are
implemented and pinned: the corner-inferred `PARTITION_SPLIT` and the
absent `mv_hp` / `mv_class0_hp` bit are both *counted* even though no
bit is read (§9.3.1 integer-return arms). Corpus proof: the
`backward-adaptation` and `hbd-backward-adaptation` fixtures decode
byte-exact — with adaptation disabled they fail outright, so the pin
covers the whole counting + adaptation chain. The inter-frame
`uv_mode_probs` table joined the persisted bank (§8.4.4 adapts it; §6.3
carries no forward update for it).

### Encoder-side entropy model (round 455)

The writer now holds the same persistent entropy state the decoder
does. Every symbol writer (`partition`, `skip`, `tx_size`, `is_inter`,
`comp_mode` / `comp_ref` / `single_ref_p1/p2`, `inter_mode`,
`interp_filter`, the mv family, `token` / `more_coefs`) counts what it
codes into a §9.3.4 `FrameCounts` bank exactly as the decoder does —
the `more_coefs` errata rule, the corner-inferred `PARTITION_SPLIT`
and the absent `mv_hp` bit included — and after each frame the
encoder mirrors §6.1.2 `refresh_probs( )` with the *decoder's own*
§8.4.2–§8.4.4 code (`load_probs( )` semantics per §7.1.2: the
adaptation starts from the loaded bank, an intra frame's forward
`tx_probs` / `skip_prob` survive, `LastFrameType` selects the §8.4.3
`updateFactor`), plus the §6.2 `setup_past_independence( )` /
`reset_frame_context` resets (keyframes reset every bank, the
intra-only alt-refs code `reset_frame_context = 3`). On top of the
loaded bank the compressed header codes **forward updates elected by
measured bit cost**: per cell, the §6.3.3 `diff_update_prob` (or
§6.3.17 `update_mv_prob`) is taken only when the flag + §6.3.4
`decode_term_subexp` bits are outweighed by the frame's symbol-cost
change under the new probability (tree cells elected on the same
per-node counts §8.4.2 `merge_probs( )` folds; coefficient slabs
elected as a whole against their `update_probs` bit), costs from an
integer log2 table so the election is platform-deterministic, and the
updated assembly replaces the plain one only when the coded frame is
strictly shorter — the symbols never depend on the bank, so the
reconstruction is invariant. Pinned by per-frame decoder-mirror tests
(the writer's counts equal the decoder's cell for cell; the
`FrameContext[ 0 ]` the decoder saves equals the encoder's bank on the
chained and on every structured-GOP shape — pyramid, all four
segmentation modes, intra-only alt-refs, tile columns / rows), by the
forward-update header writers round-tripping random reachable banks
through the parser, and by the corpus measurement in
`tests/encode_entropy.rs`: **30 495 → 28 253 bytes (−7.4 %)** across
six GOP shapes at bit-identical reconstruction, every stream
black-box validated (external decode byte-identical to the crate's,
PSNR 29–44 dB vs source at q 60–180). `Vp9GopConfig::entropy_adaptation
= false` (and the round-441/445/448 staged-fixture builders, which pin
the pre-455 default-bank framing) reproduce the earlier bytes.

### Not yet supported

* ~~Scaled-reference inter prediction~~ — decode **corpus-validated
  since round 409** (the `scaled-reference` fixture covers the 2x
  conformance extreme, a 1/2x upscale, the fractional 4/3 ratio, and a
  scaled `NEWMV`; two closed-form §8.5.2.3 phase-0 identities are
  pinned in-crate), and — **round 452** — the ENCODE side too:
  [`encode_vp9_lossy_sequence_resized`] mints pixel-accurate
  mid-stream coded-size changes through the same §8.5.2.3 sampler
  (the r409 fixture had to be all-skip ZEROMV for lack of encoder
  tooling; that gap is closed by the crate's own encoder).
* ~~Tile **rows** (`tile_rows_log2 >= 1`)~~ — **corpus-validated as of
  round 434**: the staged `tiles-2col-4row-inter` fixture (docs ask
  #270) decodes byte-exact with no code change. The long-standing
  "custom encoder tooling needed" conclusion was wrong: the black-box
  encoder clamps tile rows to 0 whenever it runs more than one thread,
  and a single-threaded encode emits them (see the fixture's
  `notes.md`), so the gap was a threading interaction, not a missing
  feature. The three other round-412-verified wrapper gaps were closed
  by self-encoding: non-zero `loop_filter_sharpness` and the
  per-segment `SEG_LVL_SKIP` / `SEG_LVL_REF_FRAME` / `SEG_LVL_ALT_L`
  features (the wrapper only ever emits `SEG_LVL_ALT_Q`) are
  corpus-validated via the `seg-features-skip-ref-altl` fixture
  (round 412), and `render_and_frame_size_different = 1` (SAR
  signalling doesn't mint the bitstream field) is corpus-validated via
  the round-415 `render-size-128x72` fixture across all three §6.2.3
  `render_size( )` call sites — the encoder-tooling-gap ledger is now
  fully closed.
* ~~§9.2.4 multi-coder tile parallelism~~ — **landed in round 448**:
  multi-tile-column frames decode their tile columns concurrently
  under `oxideav_core::ExecutionContext` (the single threading
  authority; fan-out = `effective_workers( tileCols )`, serial until
  told otherwise) through [`decode_vp9_sequence_with`] /
  `Vp9SequenceDecoder::set_execution_context` / the framework
  decoder's `set_execution_context` hook. Output is **byte-identical**
  to the serial walk at every budget — pinned by sample + §9.3.4
  count-bank equality on tiled keyframes/P-frames, a whole-corpus
  4-thread parity sweep, and a registry parity sweep. Measured on
  1080p 4-tile-column streams (release): 3.10x at 4 threads / 1.78x
  at 2 on coefficient-heavy content; 1.31x at 4 threads on easy
  low-rate content. Since #21 (ropoctl) the §8.8 loop filter rides the
  same budget: superblock rows run as a wavefront on
  `effective_workers( superblock rows )` threads (each row two
  superblocks behind the row above; private row windows, no shared
  mutable state), byte-identical to the serial raster — so single-tile
  streams scale too (1080p: 41 -> 58 fps at 1 -> 8 threads; 4-tile
  P-only 34 -> 65 fps).
* Encoder depth beyond the planner-driven baseline. Keyframes **and
  P-frames** plan partitions `BLOCK_4X4`..`BLOCK_64X64` with
  transforms `TX_4X4`..`TX_32X32` (P-frames select per-block inter tx
  sizes, search motion to quarter/eighth-pel, elect LAST/GOLDEN and —
  on non-error-resilient frames — `[ LAST, ALTREF ]` compound
  references, and probe each 8x8 cell's 4x4 quadrants to elect
  below-8x8 leaves where divergent motion wins — round 418). The
  §6.4.12 temporal-predicted segment-id **writer** branch landed in
  round 418, closing the last §6.4.11 writer arm; **encode-side §8.8
  loop filtering with per-frame `level` / `sharpness` election landed
  in round 420** (the sequence encoders' reference chains thread
  filtered reconstructions); **previous-frame-MV modeling in the
  writer landed in round 434** — `InterFrameTreePlan::prev_frame_mvs`
  supplies the previous frame's §6.4.4 motion field and the writer
  scans it through the decoder's own shared §6.5.10 path, so
  non-error-resilient SHOWN P-frame chains (and therefore compound
  without a hidden/intra predecessor) are codeable, pinned by a
  NEARMV-only-reachable-through-the-prev-field differential, an
  error-resilient-twin sample-identity, and a compound-average check
  on a shown chain — with **chained variants of both sequence
  encoders** ([`encode_vp9_lossless_sequence_chained`] /
  [`encode_vp9_lossy_sequence_chained`]) shipping on that model.
  **Keyframe skip election landed in round 441** (standalone keyframes
  at every format + the chain-framed sequences; the classic sequence
  paths keep their staged-fixture-pinned bytes), as did the **§6.2.8
  loop-filter delta election** on chain-framed P-frames (per-segment
  `SEG_LVL_ALT_L` election stays out of scope while the lossy encoders
  code single-segment frames). **The chained framing became the
  default sequence path in round 445** — no fixture restaging was
  needed: the staged self-encoded packages pin the classic encoders'
  exact bytes through the explicit `_error_resilient` opt-out entries
  (whose output is frozen as the pre-445 default bytes), the r441
  elections + a new lossless keyframe skip election ride the default,
  and the framework registry Encoder rides the same path.
  **Lossy encoding covers the full §7.2 format matrix as of round
  441** — 8-bit 4:2:0/4:4:4/4:2:2 (profiles 0/1) and 10/12-bit
  4:2:0/4:4:4/4:2:2 (profiles 2/3) on both standalone keyframes and
  chain-framed sequences, every stream black-box validated — and
  **round 448 closes the last geometry**: dedicated public **4:4:0**
  entries ([`encode_vp9_lossy_440`] / [`encode_vp9_lossy_hbd_440`]
  keyframes, [`encode_vp9_lossy_sequence_440`] /
  [`encode_vp9_lossy_sequence_hbd_440`] chain-framed GOPs; `ssx = 0,
  ssy = 1`, profile 1 at 8-bit / profile 3 at 10/12-bit), black-box
  validated byte-exact at both depths on keyframes and GOPs.
  **Round 452 lands the structured GOP axes** (alt-ref pyramid with
  hidden frames + `show_existing_frame`, all-four-feature §6.2.11
  segmentation emission, encode-side tile columns/rows, hidden
  intra-only refresh frames, pixel-accurate scaled-reference encode —
  see the Encoder section), and its
  segmentation decoder-mirror caught a real decode bug: §6.4.14
  `PrevSegmentIds` was wrongly invalidated by a *hidden* predecessor
  (the `show_frame` gate belongs to §7.2.6 (c) `UsePrevFrameMvs`
  only; §8.1 step 3 has no such condition) — fixed and black-box
  validated. **Round 455 closes the three entropy-and-rate gaps below
  and lands the format wrappers.** Remaining encoder gaps, honestly:
  * ~~the sub-8x8 cell walk and the scaled-reference (resized) leaves
    still code `EIGHTTAP` under the switchable frame filter~~ —
    **closed in round 458**: both elect the §6.4.16 kernel by
    least-SSE (the scaled leaves on every leaf, ZEROMV included — a
    scaled phase is never the identity tap); resized mirror GOP
    8 492 → 8 371 bytes at SSE 475 937 → 449 230, black-box validated;
  * ~~no coefficient-level rate-distortion election~~ — **round 458
    lands [`Vp9GopConfig::coefficient_rdo`]** (the `rdoq` module):
    every trial quantisation re-elects its levels against the frame's
    own bank — token-tree costs through the §9.3.2 `pareto( )` tail,
    extra bits, sign and `more_coefs` flags against pixel-domain
    distortion measured through the crate's own inverse transform —
    trimming trailing `ONE`s and lowering levels by one where the bits
    outweigh the error; on the corpus every sequence lands above the
    plain scalar-quantiser RD curve (+0.19…+1.87 dB at equal bytes,
    mean +4.8 % fewer bytes at equal PSNR), black-box validated;
  * the forward-update election still scores coefficient cells on the
    `more_coefs` / `ZERO` / `ONE` / `TWO+` nodes only (the §8.4.3
    small-token split), a slab update accepted on the node estimate
    and kept only when the measured frame is shorter; the coefficient
    election's DC context is an assumed mid value (the block's
    above / left non-zero flags are not threaded into it) and
    neighbour-context effects of a lowered level on later positions
    are not modeled;
  * ~~two-pass rate control is the plain 4:2:0 chain (no structured-GOP
    / HBD two-pass)~~ — **round 458 lands
    [`encode_vp9_lossy_sequence_rc_two_pass_with`]** (+ `_444` /
    `_422` / `_440` / `_hbd` / `_hbd_422` / `_hbd_440`): every
    [`Vp9GopConfig`] axis at every §7.2 format under the two-pass
    allocation, the structured encoder refactored into a probe / commit
    split with a per-packet quantizer policy (fixed-quantizer bytes
    unchanged), hidden alt-refs drawing their first-pass share, VBV
    refills at display points with a structure-aware default buffer;
    99.8–99.9 % of the pool on every shape / format, all ten dumped
    streams black-box validated;
  * ~~no explicit scene-cut / keyframe placement decisions~~ — **round
    458 plans the second pass**: [`Vp9GopConfig::scene_cut_keyframes`]
    places a keyframe where the first-pass inter cost spikes and a
    probe keyframe encode confirms it is no cheaper to predict (the
    cut frame of the scene-cut GOP: +0.66 dB at equal bytes), and
    [`Vp9GopConfig::adaptive_group_length`] halves alt-ref groups on
    fast motion (+0.06…+1.04 dB across the shapes / formats; static
    and intra-only GOPs byte-identical);
  * ~~the two-pass first pass is one extra full encode~~ — **round
    486 adds [`encode_vp9_lossy_sequence_rc_two_pass_half_size_first_pass`]**
    on the plain 4:2:0 chain: the probe chain codes the frames at half
    size on both axes (2x2 means), the second pass is unchanged. On a
    352x288 eight-frame GOP the first pass drops from 1.59 s to 0.49 s
    (two-pass overhead over one-pass 26 % → 8 %); the stream stays at
    99.9 % of the pool and within 0.13–0.25 dB of the full-size plan
    on the test GOPs. The structured-GOP two-pass entries still run
    the full-size first pass, the probe quantizer is still fixed, and
    the allocation stays first-pass-size proportional (no explicit
    per-frame quality targeting);
  * ~~structured-GOP / resized entries public at 8-bit 4:2:0 only~~ —
    **round 455 lands the format-matrix wrappers**:
    [`encode_vp9_lossy_sequence_with_444`] / `encode_vp9_lossy_sequence_with_422`
    / `encode_vp9_lossy_sequence_with_440` /
    `encode_vp9_lossy_sequence_with_hbd` /
    `encode_vp9_lossy_sequence_with_hbd_422` /
    `encode_vp9_lossy_sequence_with_hbd_440` under a
    [`Vp9GopConfig`], and [`encode_vp9_lossy_sequence_resized_444`] /
    `encode_vp9_lossy_sequence_resized_422` /
    `encode_vp9_lossy_sequence_resized_440` /
    `encode_vp9_lossy_sequence_resized_hbd` /
    `encode_vp9_lossy_sequence_resized_hbd_422` /
    `encode_vp9_lossy_sequence_resized_hbd_440` (the
    resized chain lifted off its 4:2:0 8-bit pin onto the format-generic
    core); all fourteen wrapper streams black-box validated byte-exact
    at 39–42 dB.
  * ~~writer-side §8.4 backward adaptation~~ — **closed in round 455**
    (see "Encoder-side entropy model" below): every public lossy
    sequence entry codes `refresh_frame_context = 1` with
    `frame_parallel_decoding_mode = 0` against its predecessor's
    §8.4-adapted bank plus cost-elected §6.3 forward updates —
    −7.4 % bytes across the crate's encode corpus at bit-identical
    reconstruction;
  * ~~no two-pass rate control~~ — **round 455 adds
    [`encode_vp9_lossy_sequence_rc_two_pass`]**: a first pass codes the
    sequence at a fixed probe quantizer and records each frame's coded
    size (intra / inter cost) and motion activity (mean eighth-pel
    `|mv|` over inter blocks); the second pass allocates the sequence
    pool in proportion to those sizes and codes under a leaky-bucket
    VBV model (`vbv_bytes`, default twice the per-frame target: buffer
    starts full, drains per coded frame, refills by the target; frame
    budget = `min( allocation + unspent carry, buffer level )`), each
    frame then bisected exactly as the one-pass chain — which stays
    intact as [`encode_vp9_lossy_sequence_rc`]. Measured across four
    GOP shapes (static / translating / scene cut / tight budget):
    **99.9–100 % of the sequence target** (the one-pass chain lands
    98.5–99.6 %) at **+0.2…+6.8 dB PSNR** over one-pass (the pool moves
    to the keyframe and the scene-cut frame); the per-frame report
    (`Vp9TwoPassFrame`) exposes first-pass bytes, motion activity,
    budget, coded bytes and landed `base_q_idx`.
  * ~~frame-level `EIGHTTAP`~~ — **round 455 elects the §8.5.2.4
    kernel per leaf** under `interpolation_filter = SWITCHABLE`: every
    leaf with non-zero motion is predicted under `EIGHTTAP` /
    `EIGHTTAP_SMOOTH` / `EIGHTTAP_SHARP` and keeps the least
    full-leaf SSE, coded as §6.4.16 `interp_filter` under the adapted
    `interp_filter_probs` (`Vp9GopConfig::switchable_interp_filter`,
    on by default; the entropy model makes the per-block symbol nearly
    free). Corpus: +0.01…+0.33 dB PSNR on every sequence at
    28 253 → 28 102 bytes; every stream black-box validated with the
    three kernels live. Round 458 extends the election to the sub-8x8
    cell walk and the scaled-reference leaves.

## Testing

The crate carries 1320+ tests (lib unit tests plus integration suites
in `tests/`, including the keyframe **and inter** encoder writers, each
round-tripped back through the in-crate decoder; `encode_keyframe`
exercising the public `encode_vp9` → decode **byte-exact lossless**
round-trip across a geometry sweep; the lossless / lossy sequence
encoders reconstructed through `decode_vp9_sequence` with chain-level
decoder-mirror pins; the `registry_codec` suite pinning the framework
Encoder byte-identical to the batch entries and the framework Decoder
equal to the batch decode across the whole staged corpus; the
round-452 `encode_gop_structures` suite (alt-ref pyramid packet
structure + slot rotation, `Vp9GopConfig` contract, segmentation and
tile and resized-sequence contracts/rejections) with the deep
decoder-mirrors — every shown frame equal to the encoder's
reconstruction sample-for-sample, hidden alt-refs surfacing at their
`show_existing_frame` position — in the crate's unit tests; and the
motion-search / mode-selection rate assertions). Tests construct their inputs bit-by-bit; §9.2 golden buffers
are hand-derived by stepping the decoder, not borrowed from any
third-party VP9 implementation. Several precision-critical primitives
also carry *independent* oracles that share no code with the
implementation they check: the §8.7 inverse DCT / ADST4 against
from-spec closed-form transform bases (and the §8.7.1.10 WHT against its
orthogonal matrix + involution property), the §9.3.2 coefficient-context
neighbour derivation against a strict scan-order causality invariant, and
every §8.5.1 intra mode against flat-preservation + `Clip1`-bound
properties. A `cargo-fuzz` harness lives in `fuzz/` with panic-surface
targets over the header parsers, the Boolean-decoder walkers, the whole
`decode_frame` pipeline (single-frame, Annex B split, and the multi-frame
sequence driver), the `decode_tile_parallel_diff` and
`decode_frame_threads_diff` **differential** targets (serial against
threaded decodes of arbitrary input — the batch API at 4 threads, and
the framework decoder with frames in flight at 2..=9 threads — must
agree on every frame and on whether an error is reported), the
`encode_keyframe` encode → decode round-trip,
the `encode_lossy_keyframe` **oracle-carrying** round-trip (a stream the
lossy encoder emitted — elected §8.8 filter included — MUST decode), and
the `encode_chained_sequence` round-trip carrying the **full lossless
oracle** over the §7.2.6 chain model (every decoded frame must equal
its input byte-exact — a 24-case deterministic smoke of the same body
also runs in standard CI), and the `encode_lossy_matrix`
oracle-carrying round-trip over all seven public-entry §7.2 formats
(fuzz-derived format / geometry / quantizer / bit-depth-masked
content through the matching matrix keyframe entry; a 28-case
deterministic smoke also runs in standard CI);
the `encode_gop_structures` / `encode_adaptive_chain` /
`encode_two_pass_structured` oracle-carrying round-trips over the
structured-GOP, adaptive-chain and structured two-pass write paths
(round 458: scene-cut planning, adaptive groups and the coefficient
election live on every trial quantisation);
the `decode_robustness` integration suite pins the same
garbage-in-no-panic contract in standard CI, including a fuzz-found
OOM regression (headers claiming huge frame geometries are rejected
against the largest per-level `Max luma picture size` — 35 651 584
samples — before any frame-sized allocation).

## Benchmarks

`cargo run --release --features bit-accounting --example stream_stats
-- file.ivf [frames]` prints where a stream's bytes go (per syntax
category, per frame class) and what its encoder decided; the feature
is off by default and compiles to nothing without it.

`cargo bench --bench encode` (Criterion) times the default structured
GOP entry and the plain adaptive chain on a 96x64 six-frame moving
scene and a 256x160 lossy keyframe. Round 458's byte-identical
speedups (tabled forward-DCT cosines, early-exit integer search,
row-slice eight-tap horizontal pass, memoised sub-pel descent) took the
chain from 31.3 to 43.3 fps and the keyframe from 20.4 to 33.9 fps on
the development machine; the sub-pel refinement's §8.5.2 prediction
remains the dominant cost. The `framework` group times the framework
encoder at each effort on eight 320x192 frames (95 / 189 / 238 / 457 ms
for efforts 0 / 1 / 2 / 3 here). The batch entries are not slower for
the framework encoder's rate-distortion work: 73.3 → 70.1 ms (structured
GOP), 43.7 → 41.0 ms (chain), 15.6 → 15.4 ms (keyframe) across it.
