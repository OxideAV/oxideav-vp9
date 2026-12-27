# Changelog

All notable changes to `oxideav-vp9` are recorded here.

## [Unreleased]

## [0.0.18](https://github.com/OxideAV/oxideav-vp9/compare/v0.0.17...v0.0.18) - 2026-12-27

### Other

- Require oxideav-core 0.3

## [0.0.17](https://github.com/OxideAV/oxideav-vp9/compare/v0.0.16...v0.0.17) - 2026-12-27

### Other

- ENGINEERING and CHANGELOG for the speed round and the quantizer trade
- the quantizer trade per level — level 0 from q 70, level 2 keeps its own
- levels 0-3 take level 4's keyframe scale, vector price and block multiplier from q 90 on
- sparse block distortion and end-of-block scans in the coefficient election
- parallel motion plan; cheaper block sums, quantiser and search at unchanged decisions
- loop-filter election as a row wavefront beside the assembly; superblock-granular planning wavefront
- effort 4 — finer keyframe, cheaper vectors, smaller block multiplier, blocks without residual tried split
- bit-accounting feature: per-syntax-category bits and decisions of a decoded stream
- wavefront row threading of inter frames; rectangular partitions in the search (off)
- four effort levels, none slower or larger than its 0.0.16 level
- header swap without the parser; ENGINEERING and CHANGELOG for the rate-distortion round
- intra blocks inside inter frames; framework-encoder benchmark
- faster search kernels at unchanged decisions; tests for the rate-distortion planner
- closed-loop rate-distortion planning of keyframes and inter partitions

### Changed

- Framework encoder, speed (#28): every effort level takes less CPU
  time per frame than before on five test clips — 0.79–0.93 /
  0.71–0.92 / 0.76–0.90 / 0.61–0.92 / 0.64–0.87 of it at efforts 0–4
  — and threads go further: 1280x720 at the default effort on four
  threads 47 → 30 ms per frame (1.24 times `libvpx-vp9 -deadline good
  -cpu-used 1 -row-mt 1`, was 1.97), one thread 93 → 79 ms. The
  loop-filter election filters superblock rows as a wavefront and runs
  beside the bitstream assembly; the planning wavefront hands out
  single superblocks per row and tile column; the motion plan is
  threaded; the integer search, block error sums, the coefficient
  election and the quantiser do less work for the same results. The
  bytes do not depend on the thread count.
- Framework encoder, size (#28): efforts 0, 1 and 3 take a finer
  keyframe (0.6 of `q`), cheaper vector bits and a smaller
  block-decision multiplier as `q` gets coarser (from `q` 50 — 70 at
  effort 0 — phased in over 40 quantizers). BD-rate against the same
  effort before, five clips: −5.2 % / −4.4 % / −2.2 % (every clip
  smaller); the reference encoder is 18.4 % smaller than the default
  (22.2 % before). The coded bytes of efforts 0, 1 and 3 change above
  those quantizers, and the same `q` there gives more bytes at a
  higher PSNR; efforts 2 and 4 code the bytes they did.

- Lossy registry / framework encoder (the batch entry points and
  `reference_search=true` keep their bytes): smaller streams at equal
  PSNR in less time per frame at every effort level (#28). Measured on
  five clips (four at 448x256, one at 1280x720) against the same
  effort of 0.0.16: BD-rate **−8.6 % / −15.2 % / −19.5 %** at efforts
  0 / 1 (default) / 2, at 0.53–0.71 / 0.65–0.92 / 0.43–0.84 of the CPU
  time per frame (no clip and no quantizer slower, none larger). The
  black-box reference encoder (`libvpx-vp9 -deadline good -cpu-used
  1`) is 22.2 % smaller than the default on these clips (33 % before)
  and 17.5 % smaller than effort 2. The coded bytes of every effort
  level change; the streams decode to the same samples with this
  crate's decoder and a black-box one.
  - Keyframes are planned closed-loop by rate-distortion: every
    candidate block is predicted from the true reconstruction,
    transformed with the transform type its mode implies, quantised
    and reconstructed; superblock rows are planned as a wavefront under
    the thread budget, with identical bytes at every count.
  - Inter frames: a rate-distortion partition search over the
    motion-based plan (efforts 1 and up), and **intra blocks inside
    inter frames** (efforts 1 and up) — a scene cut inside a GOP
    costs 41–48 % fewer bytes on the frame after the cut.
  - The quantiser has a wider zero bin; from effort 2 up transform
    sizes are chosen on the tokens' exact cost under the frame's
    probability bank.
  - Speed at unchanged decisions: forward DCT evaluated over all lines
    of a pass at once, tabled token and magnitude costs, zero-bin
    residuals skip their transform, a four-plus-one sub-pel probe
    pattern, the loop-filter level search starts from the previous
    frame's level, and its result is written by re-serialising the
    uncompressed header alone.

  - `threads`: inter frames are planned as a wavefront over superblock
    rows (keyframes already were), whatever the tile layout, with
    identical bytes at every count: 1280x720 on four threads 61 → 44 ms
    per frame, 448x256 13.6 → 8.7 ms. Serial output and serial time are
    unchanged.

### Added

- Encoder `effort=4` (`Vp9EncoderOptions::with_effort(4)`): level 3's
  search with a finer keyframe (0.55 of `q`), cheaper motion-vector
  bits, a smaller multiplier in the block decisions and blocks without
  residual also tried split — **5.8 % smaller than effort 3** at equal
  PSNR on five clips (5.3–6.4 % on each), at 0.96–2.09 of its CPU
  time; the black-box reference encoder is 7.5 % smaller than this
  level (15.2 % than effort 3, 22.2 % than the default). `effort` now
  accepts `0..=4`. Levels 0–3 keep their bytes (80 of 80 streams
  identical) and their time (0.98–1.03, interleaved runs) (#28).
- Cargo feature `bit-accounting` (off by default) and
  `examples/stream_stats`: per frame class, the bytes of every syntax
  category (partition, skip, transform size, modes, references,
  vectors, coefficients, ...) and the decoded decisions (block and
  transform sizes, skipped area, reference use, modes, filters,
  per-frame quantizer) of any VP9 stream. ENGINEERING.md has this
  encoder's table next to the black-box encoder's, and what each
  difference is worth.
- Encoder `effort=3` (`Vp9EncoderOptions::with_effort(3)`): the three
  best motion candidates of every block coded and compared, and the
  six loop-filter deltas — 21.1 % smaller than the old effort 2 at
  equal PSNR, at up to twice its time.
- `cargo bench --bench encode`: the framework encoder at each effort
  level (`framework/effort{0,1,2,3,4}_320x192_8f`).

## [0.0.16](https://github.com/OxideAV/oxideav-vp9/compare/v0.0.15...v0.0.16) - 2026-12-13

### Other

- Check complete staged VP9 sequences and preserve embedded tests by default
- Repair rustdoc links and mark literal notation as code
- separate vp9 usage from engineering notes
- keyframe placement check through is_multiple_of (clippy)
- seeded random round-trip sweep over the effort ladder; fuzz target encode_effort_ladder
- distinct effort levels; README options, method and measured tables
- motion-search texture stays inside the sample range; smaller thread-invariance frame
- threads option with byte-identical output, tile columns by width
- keyframe partition / transform / mode plan by rate-distortion
- folded forward DCT, transform-size descent with early stop, slice-based sub-pel SAD
- effort ladder — pattern motion search, top-down partition plan, rate-aware mode / transform / skip decisions, bracketed loop-filter level
- packets timed on the frame period, gop keyframe interval, foreign option namespaces ignored
- threading modes by stream property, round-489 decode speed table; CHANGELOG: measured loop-filter cost
- the submitting thread runs a frame's queued entropy-decode jobs when adaptation is owed
- clippy 1.100: index-only loops rewritten as iterators
- inter prediction: edge-replicated footprint in the reusable working storage
- inter prediction: kernels compiled per block width
- loop filter: per-row edge plans, kernels per lane count / orientation / filter size, de-interleaved vertical-edge transposes
- thread-budget invariance on self-encoded streams (no staged corpus needed)
- two-pass rate control: optional half-size first pass
- inter prediction: a reference deeper than the frame takes the spec-literal form
- decode speed table, threading model as landed; benches/decode_sweep.sh
- threaded decoder: a failing in-flight frame no longer drops the next packet or strands finished frames
- single-tile frames filter rows in the reconstruction job; frames in flight follow the budget
- deferred BoolMaxBits test per block, full pareto table, direct logging
- inverse transform on exact 32-bit lanes, sparse reconstruction, grouped FIR sweeps
- inter prediction: tap-outer row sweeps, u16 intermediate, 16-bit lanes at 8 bits
- API hygiene: non_exhaustive Error/encoder options/decoded frame

### Added

- Registry / direct encoder: `gop` option (keyframe interval in frames;
  `0`, the default, keeps the single leading keyframe),
  `Vp9EncoderOptions::with_gop`, and `Vp9Encoder::force_keyframe( )`
  for a keyframe on the next frame. Every keyframe restarts the
  reference chain, the probability banks and the loop-filter delta
  baseline, and exactly those packets carry `flags.keyframe`; a fresh
  decoder started at any of them reproduces the full decode from that
  frame on (pinned for the lossy and lossless paths). Measured on a
  448x256 fractal zoom, 72 frames, q = 110: a 24-frame interval costs
  +2.6 % bytes against the single-keyframe stream.
- Encoder `effort` option (`0..=2`, default `1`) and
  `reference_search` (the batch entry points' exhaustive search, byte
  for byte), with `Vp9EncoderOptions::with_effort` /
  `with_reference_search`. The ladder's lossy inter path is new:
  - **motion search**: a predictor-centred pattern search over an
    edge-extended reference grid (±64 pixels, unclamped row slices,
    early SAD cut-off, candidates ranked by `SAD + lambda * bits`)
    replaces the scan of all 289 vectors of a ±8 window;
  - **partition plan**: decided top-down from 64x64 by comparing one
    vector for the whole block against its four children plus their
    syntax, so coherent motion codes one vector and noise no longer
    fragments the tree into 8x8 leaves;
  - **mode decision**: ZEROMV, both §6.5 predictors (NEARESTMV /
    NEARMV — no vector bits) and the searched NEWMV are priced in
    bits, the NEWMV by its difference from the predictor it is coded
    against;
  - **transform size and skip**: elected by distortion plus `lambda`
    times estimated token bits instead of a non-zero count;
  - **keyframes** at three quarters of `q`, their partition tree,
    transform sizes and modes planned by rate-distortion (each node
    as one leaf against its four children) instead of the
    quadrant-mean rule that left nearly every block at 64x64 with
    32x32 transforms: a 448x256 fractal keyframe drops from 16.0 kB at
    42.9 dB to 10.3 kB at 47.0 dB, a synthetic test pattern from
    17.4 kB at 42.7 dB to 7.4 kB at 49.9 dB;
  - **loop filter**: the level by a bracketing descent (eleven passes
    at most) instead of all 63 levels, eight sharpness values and
    sixty delta probes.
  Effort `0` drops below-8x8 splits and the interpolation-kernel
  election and tries two transform sizes (BD-rate −33 % against the
  previous output); `2` tries every transform size and elects the
  loop-filter deltas (−38.4 %, 1.8x the time of `1`).
- Encoder `threads` option (default serial) and
  `Encoder::set_execution_context`: the coded bytes are identical at
  every thread count. Threads work on tile columns (an inter frame's
  leaves are planned and reconstructed per tile column, each column
  independent of the others by §6.4.4 / §6.5), on the superblocks of a
  keyframe's partition plan, and on the loop-filter level probes.
  Measured on 10 frames of 1280x720 with a keyframe every 4:
  0.240 → 0.137 s/frame at 4 threads; 1920x1080: 0.538 → 0.299.
- Encoder `tile_columns` option (`tile_cols_log2`; default `-1` = by
  width: one column below 768 pixels, two at 1280, four at 1920, eight
  at 3840 — every column at least six superblocks wide). Two columns
  cost +0.2 % bytes on a 1920x1080 pan.
- Encoder `time_base` option (`"num/den"` seconds per `pts` tick) and
  `Vp9Encoder::time_base( )`.
- Fuzz target `encode_effort_ladder` (framework encoder across
  geometries, chroma layouts, efforts, quantizers and keyframe
  intervals: must decode, thread-invariant bytes, every keyframe a
  random access point) and the same oracle as a seeded 16-case
  integration test.
- `examples/encode_yuv.rs`: raw planar video → IVF through the
  framework encoder, with options and a per-frame wall time.
- `Default` on `Vp9DecodedFrame`; `with_<field>` setters on `Vp9EncoderOptions` and `Vp9DecodedFrame`.

### Changed

- The framework encoder's default lossy stream changed (see the
  `effort` ladder under Added): on 448x256 clips at q 60..180 it is
  **about 10x faster** (0.158 → 0.016 s/frame and 106 502 → 77 117
  bytes at 41.3 → 41.5 dB on a 24-frame fractal zoom at q = 110, one
  thread) and **BD-rate −38 %** on average against the
  previous output (fractal zoom −38 %, synthetic test pattern −13 %,
  two textured pans with noise −55 % / −46 %; PSNR against the
  source measured with a black-box decoder). `reference_search=true`
  restores the previous bytes.
- A frame's loop-filter header re-assembly rewrites the decisions of
  the first encode instead of searching the frame a second time
  (byte-identical; 1.75x on the reference search).

- API hygiene: `Error`, `Vp9EncoderOptions` and `Vp9DecodedFrame` are now `#[non_exhaustive]`. The §6/§7 syntax and loop-filter internals were already `#[doc(hidden)]`.

### Fixed

- Encoder packet timing: packets were stamped with a 1/1000 time base
  while carrying the input `pts` unchanged, and had no duration — frame
  counts 0, 1, 2 at 24 fps read as one millisecond apart. Packets are
  now on the time base the `pts` are in — the frame period
  (`frame_rate.den / frame_rate.num`) or the `time_base` option — with
  `dts == pts` and a one-frame `duration`. Without a frame rate or a
  `time_base` the unit is unknown: the base stays 1/1000 and no
  duration is claimed.
- Encoder option bag: keys in a foreign dotted namespace (`mkv.*`,
  `mp4.*`, `avi.*`, ... — container track records a pipeline forwards)
  no longer fail construction; `vp9.<name>` is the bare option
  `<name>`; unknown bare / `vp9.` keys are still rejected.
- Framework `Vp9Decoder` under a multi-thread budget, a frame failing
  while later frames are in flight: the packet being submitted when the
  failure surfaced was dropped instead of decoded (a keyframe right
  behind a damaged frame was lost, and every frame of its group with
  it), and frames completed on the way stayed queued inside the
  decoder when no later packet succeeded. The submitted frame is now
  decoded on the state the failing frame left — exactly what a serial
  decode does — and completed frames are collected before the error is
  returned. Found by the new `decode_frame_threads_diff` fuzz target
  (serial vs 2..=9-thread `Vp9Decoder` over packet lists: identical
  shown frames, `pts`, stream-params placement, and error presence);
  pinned by a truncated-frame + keyframe-group test at 2 / 3 / 4 / 8
  threads.

- §8.5.2.4 inter prediction from a reference slot holding deeper
  samples than the current frame (an 8-bit intra-only frame followed
  by an inter frame that still references a 10/12-bit slot): the block
  now runs the spec-literal two-pass form, so `Clip1` applies in both
  passes — the whole-sample shortcut used to copy the deeper samples
  through unclipped.

### Added

- `encode_vp9_lossy_sequence_rc_two_pass_half_size_first_pass`: the
  two-pass chain with its first pass run over the frames at half size
  on both axes (rounded 2x2 means) — a quarter of the samples to plan,
  search and code; the second pass (allocation, VBV model, per-frame
  bisection at full size) is unchanged. First pass 1.59 s → 0.49 s on
  a 352x288 eight-frame GOP; 99.9 % of the pool, within 0.13–0.25 dB
  of the full-size plan on the test GOPs. Sequences under 32 luma
  samples on an axis take the full-size first pass.
- `benches/decode_sweep.sh` also generates `_adapt` streams
  (`frame_parallel_decoding_mode = 0`) next to the non-adapting ones,
  and states the flag explicitly for both, since it decides how far
  consecutive frames' entropy decodes can overlap.
- `benches/decode_sweep.sh`: regenerates the 1080p / 2160p decode
  benchmark streams with a black-box encoder, checks the output of
  every thread budget against a black-box decode, and prints the fps
  table (the README's "Decode speed" table).

### Performance

- Threading, streams with backward adaptation
  (`error_resilient_mode = 0`, `frame_parallel_decoding_mode = 0`,
  `refresh_frame_context = 1`): the next frame cannot start before the
  §8.4 adaptation has the current frame's symbol counts, and the
  entropy-decode jobs that produce them used to wait in the pool's
  queue behind the reconstruction of earlier frames. The submitting
  thread now runs the frame's still-queued entropy-decode jobs itself
  (`WorkerPool::run_queued`; such a job blocks only on mode-info rows
  published by earlier frames' entropy-decode jobs, which the helpers
  reach on their own, so the FIFO deadlock argument is untouched).
  1080p 8-bit single-tile adapting stream at a 2-thread budget:
  110 → 210 fps (interleaved medians of five, loaded machine); other
  budgets and non-adapting streams unchanged. Output byte-identical
  at every budget.
- §8.5.2.4 inter prediction, blocks whose taps reach past the plane
  edge: the edge-replicated footprint is gathered into the caller's
  reusable working storage (as `u16`) instead of a freshly zeroed
  20 KiB stack array per block. Output unchanged.
- §8.5.2.4 inter prediction: blocks 4 / 8 / 16 / 32 / 64 samples wide
  (every width the partition produces) run through a kernel compiled
  for that width — each row is a fixed-size array, so the column
  loops have constant bounds and a row costs one bounds check per
  slice instead of one per tap and column group; the vertical-only
  case looks each reference row up once instead of eight times.
  Other widths keep the general form. Output unchanged (pinned
  against the per-sample form at every width, phase, filter and bit
  depth). Instructions retired, single thread, 120 frames: 1080p
  8-bit 16.86 G → 13.93 G, 1080p 10-bit 21.27 G → 18.88 G.
- §8.8 loop filter (the decoder's row jobs), output unchanged:
  - the §8.8.2 steps 1-14 / §8.8.3 / §8.8.4 decisions are resolved
    once per superblock row into a byte per `(edge, mode-info unit)`
    — the luma plane with one visit per mode-info cell (a cell owns
    exactly its boundary edge and its middle edge), both chroma planes
    from one shared plan — instead of once per edge position and
    plane; an edge with nothing to filter is skipped on one 64-bit
    compare, and runs of equal decisions are filtered as one span of
    any length;
  - the lane kernel is instantiated per lane count (16, and 8 for
    short tails and 4:2:0 chroma units), orientation and `filterSize`:
    the 4-wide instance evaluates no flatness test, and a 16-wide edge
    loads `p7..p4` / `q4..q7` only when some position passes the
    8-wide flatness test; only the taps of the widest filter that
    actually ran are stored;
  - vertical edges (taps along a row) transpose through a stride-4
    de-interleave / interleave of four taps per row with one bounds
    check per row, instead of one scalar load and store per sample.
  Instructions retired, single thread, whole decode (120 frames):
  1080p 8-bit 5 Mb/s 19.42 G → 16.86 G (-13 %), 2160p 8-bit 16 Mb/s
  65.1 G → 55.6 G. The loop filter's own cost (a decode with the
  filter against the same decode with the filter work skipped) on
  the 1080p stream: 5.84 G → 3.28 G instructions (-44 %), 1.06 G →
  0.71 G cycles (-33 %); 2160p: 21.7 G → 12.2 G instructions, 3.67 G
  → 2.49 G cycles. As a part of single-thread decode time (cycles)
  that is 29 % → 24 % at 1080p — the rest of the decode got faster
  in the same round, so the share did not halve.
- Decode speed, 120-frame streams, same machine before → after
  (fps): 1080p 8-bit single-tile 85 → 149 on one thread and 263 → 765
  on eight; 1080p 10-bit 4-tile 76 → 127 / 415 → 711; 2160p 8-bit
  single-tile 25 → 43 / 80 → 231; 2160p 8-bit 8-tile 21 → 36 /
  136 → 206. A strict SSE2-only x86-64 build under binary translation:
  44 → 86 fps single-threaded on the first stream. Output
  byte-identical at every thread budget.
- §8.5.2.4 inter prediction: each row of the horizontal / vertical pass
  is eight multiply-accumulate sweeps (tap loop outermost) instead of a
  per-sample eight-tap sum, the intermediate rows are `u16`, and 8-bit
  streams accumulate on wrapping 16-bit lanes (a bias lifts every
  reachable sum into `0..=65535`, pinned per kernel) in fixed-width
  column groups whose accumulators stay in registers; deeper streams
  use widening 16 x 16 -> 32 multiplies. Output unchanged.
- §8.7 inverse transform: non-lossless blocks run both passes on
  32-bit lanes (every row, then every column, of the block at once per
  butterfly). The lanes are exact while every stored value fits 16
  bits; a range flag folded over every stored value proves it per
  block, and a block that trips it is evaluated by the 64-bit form
  from its untouched input — so the result is the 64-bit one for any
  input. Rows below the last non-zero row are left out of the row pass.
- §8.6.2 reconstruction reads the logged `(position, token)` pairs
  directly (no dense `Tokens[ ]` / `Dequant[ ]` round trip, no
  per-entry division), with the DC-only block as a constant add.
- §6.4.24 tokens: a block's symbols are read with the `BoolMaxBits`
  test deferred to the end of the block (a tile that runs out fails
  with the same error; pinned against the checked reads), the deep
  token-tree nodes read a precomputed `pareto( )` table, and the
  decoded tokens go straight into the reconstruction log; the
  `ZERO_TOKEN` / `ONE_TOKEN` leaves are read in line.
- §8.5.1 intra prediction keeps its edge and prediction arrays on the
  stack (three heap allocations per transform block before).
- Output frames are packed with fixed-length row loops (10/12-bit
  streams: no per-sample growth check).
- Threading, single-tile-column frames: the reconstruction job filters
  each superblock row right after publishing it instead of handing it
  to separate loop-filter jobs (which parked pool threads behind one
  reconstruction job); the framework decoder keeps `1.5 x threads`
  frames in flight (4..=8, was a fixed 4), so a stream without tile
  columns keeps a larger budget busy through frame-level parallelism.
  Output is byte-identical at every budget.

## [0.0.15](https://github.com/OxideAV/oxideav-vp9/compare/v0.0.14...v0.0.15) - 2026-11-06

### Other

- Frame::StreamParams ahead of the first shown frame of a new shape
- resized chain: a same-size frame scans its predecessor's motion field
- :output_params + output_params_generation: emitted size, format and colour signal
- the compressed-header kind feeds launch_single_frame
- working planes store u16 samples; logged inter ops out of line
- loop-filter decisions: per-cell block-edge masks, per-edge on-screen hoisting
- the threading model (entropy-decode / reconstruction split, top-then-tail band freezing)
- inter prediction: vertical-only filter straight from the reference rows, row-slice vertical pass
- loop-filter kernel: separate horizontal / vertical instantiations with fixed tap ranges
- loop filter kernel: batch up to 16 positions per call
- tile columns split into entropy-decode and reconstruction jobs (logged pixel work, replayed in order)
- rustfmt the frame-buffer pieces test
- bands freeze top-then-tail: later frames start a superblock row sooner
- token contexts from per-(size, type) neighbour tables; README: the threading model
- inter prediction: edge-emulated unscaled footprints, no scale division for equal-size references
- decoded frames store u16 samples (bands, references, output source)
- loop filter: per-row resolved cells, per-level strength table, i16 lane kernel up to 10-bit
- loop filter as three row-claiming jobs per frame, four frames in flight, direct inter prediction stores
- frame threading: frames freeze finished rows, later frames read them as they land
- persistent worker pool + superblock-row pipeline: tile columns publish rows, the loop filter follows
- windowed boolean decoder, lazy token probabilities, no per-block token buffer refills
- decoder hot paths: lane-parallel loop filter, direct inter prediction, flattened inverse transform

### Added

- `Vp9Decoder::receive_frame` emits `Frame::StreamParams` (oxideav-core
  0.1.43) exactly where `output_params_generation` moves: one event,
  payload equal to `output_params()`, immediately before the first
  SHOWN frame of a new shape — a keyframe at a new size / profile /
  bit depth / subsampling, an intra-only frame, a reference-scaled
  inter frame (`frame_size_with_refs` / explicit §7.2.5 size), a §8.9
  `show_existing_frame` re-display of a differently-shaped slot.
  Hidden frames never place it; the decision is taken in output order,
  so the call sequence is identical at 1 / 2 / 3 / 4 / 8 threads. None
  for constant streams or the first shape; the same rule holds while
  draining after `flush()` and after `reset()`. The comparison is
  against the current `output_params()` answer (before the first frame:
  the keyframe-header announcement), so events and generation bumps
  correspond 1:1. Pinned by a hidden-keyframe + re-display stream
  built from the black-box fixtures, the concatenated black-box
  segments, the reference-scaled chain, and the staged corpus streams
  with hidden alt-refs / superframes / intra-only frames / re-displays
  / scaled references concatenated, plus an event-only consumer
  (`OutputParamsWatch::observe_frame`) that tracks the stream without
  polling the decoder.
- `Vp9Encoder::send_frame` handles `Frame::StreamParams`: an event
  restating the configured input shape is a no-op, any other shape is
  `Unsupported` (the GOP engines do not re-configure mid-stream).

- `Vp9Decoder` implements `Decoder::output_params` /
  `output_params_generation` (oxideav-core 0.1.42) and forwards
  `output_pixel_format` to it: emitted width / height (§7.2.5
  `FrameWidth` / `FrameHeight`), pixel format and the §7.2.2 colour
  signal (`color_range` + `color_space` as an H.273 matrix: BT.601 →
  5, BT.709 → 1, SMPTE 170 → 6, SMPTE 240 → 7, BT.2020 → 9, RGB → 0),
  answered from the first keyframe header before the first frame. The
  generation bumps exactly when `receive_frame` returns the first frame
  of a new shape — identical at 1 and 8 threads. Black-box fixtures
  (`tests/fixtures/output_params/`, `generate.sh`) pin the answers
  against ffprobe across 8/10/12-bit, 4:2:0/4:2:2/4:4:0/4:4:4, RGB,
  odd sizes and signalled colour spaces.

### Fixed

- `encode_vp9_lossy_sequence_resized*`: a frame that keeps its
  predecessor's size inside a resized chain now scans the
  predecessor's motion field. The decoder derives §7.2.6
  `UsePrevFrameMvs = 1` there (shown, same-sized, non-error-resilient
  predecessor), and the writer modelled it as 0, so e.g. 64x48 → 32x24
  → 32x24 produced a frame that failed the §9.2.3 padding check (and
  decoded to garbage in a black-box decoder: 9.3 dB, now 37.3 dB).
  Streams whose every frame changes size are byte-identical.

### Changed

- A `CS_RGB` stream is labelled `Gbrp8` / `Gbrp10Le` / `Gbrp12Le`
  (planes G, B, R) instead of the `Yuv444P*` family;
  `Vp9Decoder::pixel_format( )` now describes the frame most recently
  returned (before the first: the first keyframe submitted).

### Performance

- Decoder hot paths (byte-identical output): the §8.8 loop filter runs a
  lane-parallel in-place kernel over each run of edge positions sharing
  one mode-info decision; unscaled in-frame §8.5.2.3 inter prediction
  filters row slices with the phase fixed per block (thread-local
  scratch, no per-block allocation); the §8.7 inverse transform is a
  flattened, size-specialised stage sequence with zero-row and DC-only
  shortcuts (pinned bit-exact against the spec-literal recursion); an
  all-zero residual skips reconstruction. 1080p single-thread decode:
  7.9 s → 2.5 s on the 300-frame reference clip.
- §9.2 boolean decoder: a 64-bit window renormalises in one shift per
  `read_bool` (pinned bit- and error-exact against the per-bit
  spec-literal coder); §6.4.24 tokens derive Pareto node probabilities
  only for the tree nodes reached, the decoder keeps its `Tokens[ ]`
  buffer zero between blocks instead of refilling it, and skips the
  `TokenCache[ ]` reset (every context neighbour precedes its position
  in the scan — pinned by a unit test).
- Threading: a persistent worker pool lives as long as the
  `Vp9SequenceDecoder` (no per-frame thread spawn), sized by the
  `ExecutionContext` budget capped at the frame's useful parallelism
  (tile columns + superblock rows). Each frame runs as one batch: a job
  per tile column decodes into reusable private planes and publishes
  every finished superblock row into that row's band; a job per
  superblock row runs the §8.8 loop filter as soon as all columns have
  published it, two superblocks behind the row above — filtering
  overlaps decoding instead of waiting on a frame-wide join. Decoded
  frames are banded, immutable and shared by the §8.10 reference slots
  (no per-slot copies); a frame no slot holds any more lends its storage
  to the next. 1080p reference clip: 8 threads 3.56 s → 0.77 s, auto
  4.26 s → 0.78 s; output identical at every budget.
- Frame threading: consecutive frames decode concurrently. Each frame
  freezes its finished superblock rows (pixels after the loop filter,
  mode info once every tile column has published it) into the shared
  frame, in raster order; a later frame's inter prediction, §6.5
  previous-frame motion vectors and §6.4.14 previous segment ids read
  frozen rows and block only on rows not finished yet. Backward
  probability adaptation (non-frame-parallel streams) still runs
  between frames, once the previous frame's counts exist. The framework
  `Vp9Decoder` keeps several frames in flight under a multi-thread
  budget (output drains on `flush`, per the decoder contract); a decode
  error restores the state the failing frame started from and replays
  the frames after it, exactly as a serial decode would have left them.
  `push_frame` / `decode_vp9_sequence*` stay frame-synchronous. The
  loop filter runs as three jobs per frame that claim superblock rows in
  order (a parked job holds a thread, so a job per row starved the
  next frames' tile columns); the framework decoder keeps up to four
  frames in flight. Single-reference blocks inside the working plane are
  predicted straight into it (compound blocks average onto it), reading
  a reference band as one flat window. 1080p reference clip, auto
  threads: 0.78 s → 0.38 s.
- Loop filter: the decoder resolves each superblock row's mode info
  once (block / transform sizes, `skip && inter`, the §8.8.4 level) and
  reads strengths from a per-level table; the lane kernel runs on `i16`
  lanes up to 10-bit (every intermediate fits) and `i32` lanes at 12-bit.
- Decoded frames (the bands the loop filter works on, the reference
  frames inter prediction reads, the output source) store `u16`
  samples instead of `i32` — every §7.2.2 bit depth fits — halving the
  memory traffic of the band copies, the loop filter and the reference
  reads. 1080p single thread 2.47 s → 2.15 s.
- Inter prediction: an unscaled block whose 8-tap footprint crosses the
  reference edge gathers the footprint with the §8.5.2.4 coordinate
  clamps applied and filters it like an interior block (only scaled
  references take the general per-tap path); an equal-size reference
  skips the §8.5.2.3 scale division; the prediction scratch lives with
  the tile column instead of in thread-local storage.
- A band freezes in two parts: everything above its last eight rows
  when its own loop-filter row finishes, the tail once the row below has
  filtered across their shared edge — a later frame reads most of a
  band one superblock row sooner. Inter prediction reads a footprint
  spanning band tops / tails as up to four contiguous pieces. The §9.3.2
  token contexts come from per-(size, type) neighbour tables.
- Each tile column now runs as two jobs: its entropy decode
  (partition, mode info, motion vectors, tokens) logs every superblock
  row's pixel work — intra / inter predictions and reconstructions with
  their coefficients, in order — and publishes the row's mode info; its
  reconstruction replays the log into the column's planes and publishes
  the pixels. The same §8.5 / §8.6 operations run in the same order, so
  the bytes are unchanged, but decode runs ahead of reconstruction and a
  frame's entropy decode only waits on the previous frame's mode info.
  1080p reference clip, auto threads: 0.31 s → 0.26 s.
- Loop-filter kernel: up to 16 positions per call, horizontal and
  vertical edges as separate instantiations with fixed tap ranges (the
  vertical edges' transposing gather / scatter got ~40% cheaper).
- Inter prediction: a vertical-only sub-pixel filter reads the reference
  rows directly (no intermediate copy), and the vertical pass indexes
  eight row slices — 4x4 to 64x64 blocks with a vertical phase run 15–60%
  faster in isolation.
- Loop-filter decisions: each mode-info cell carries its §8.8.2 block-edge
  masks, and an edge's fixed coordinate settles its off-screen / frame-
  border cases once per edge instead of per position.
- The working planes (`Plane`) store `u16` samples (every writer clips
  to `0..1 << BitDepth`), halving the reconstruction's write traffic and
  making the band publish a plain copy; logged inter operations live out
  of line in the row log instead of one heap box each.
- `examples/decode_ivf.rs`: time an IVF stream through `Vp9Decoder` at a
  given thread budget (optionally dumping the planar output).
- `tests/corpus_threads.rs`: every staged fixture decodes identically at
  1 / 2 / 4 / 8 / 18 / auto threads and matches its `expected.yuv`.

## [0.0.14](https://github.com/OxideAV/oxideav-vp9/compare/v0.0.13...v0.0.14) - 2026-10-24

### Fixed

- fixup for #21: README — the loop filter rides the ExecutionContext budget (wavefront over superblock rows)
- fixup for #23: CHANGELOG entry
- fixup for #21: CHANGELOG entry
- fixup for #21: rustfmt (edition-2024 import order) + the wavefront equivalence test also covers 4:4:0
- fixup for #20: CHANGELOG entry
- fixup for #19: CHANGELOG entry
- fixup for #22: CHANGELOG entry + the re-export comment says why the §8.6.1 lookups are a stable (documented) surface
- fixup for #17: CHANGELOG entry
- fixup for #16: CHANGELOG entry

### Other

- show_existing_frame from the reference slot, crops by row slice
- superblock rows in a wavefront on the thread budget
- name the cached cell-decision type (clippy type_complexity)
- one edge decision per mode-info cell
- interior stencils index the plane directly
- public §8.6.1 quantizer lookups
- whole-sample positions copy instead of filtering
- drop a same-type cast in the window-sum test (clippy unnecessary_cast)
- slide the clamped window sum instead of re-summing it per output
- edition 2024, MSRV 1.95
- default the pixel format to yuv420p
- encode_two_pass_structured fuzz target - eleventh harness: oracle-carrying round-trip over the structured two-pass entries (every Vp9GopConfig axis incl. scene-cut keyframe placement, adaptive group length and the coefficient election, at 4:2:0 / 4:4:4 / 4:2:2 / 4:4:0 / 10-bit 4:2:0) across fuzz-derived geometry / budget / VBV / content with an optional mid-sequence scene cut: one report entry per packet, the first a keyframe, every display frame coded exactly once, every decoded packet within its budget (or at the q == 255 floor), show_existing_frame packets at most two bytes, the stream decoding to exactly the source frame count at the declared format; 1345 runs / 300 s clean locally, encode_gop_structures 2603 runs / 150 s and encode_adaptive_chain 818 runs / 150 s clean on the round-458 defaults; two tracked seeds; fuzz workflow roster refreshed; README test count + fuzz roster
- refine_leaf_mv_subpel - drop the unneeded mut on the memoising closure (clippy unused_mut, -D warnings)
- encoder profiling + byte-identical speedups - Criterion bench benches/encode.rs (structured GOP + plain chain at 96x64 x 6 frames, lossy keyframe at 256x160) and a sampling profile of the chain encoder (predict_inter under the sub-pel refinement 22 %, the integer full search, the forward DCT's per-coefficient cos( ) call, the writer); four speedups, each output-preserving: (1) the forward DCT's cosines come from a per-size table holding the exact doubles the inline expression produced (summation order unchanged); (2) the integer full search's SAD row loop bails out once the partial sum reaches the running best - a winner must be strictly below it, so no elected vector changes; (3) the §8.5.2.4 eight-tap horizontal pass reads its taps straight from the clipped reference row's slice whenever the window lies inside [0, lastX] (every interior column; the edge fallback keeps the per-tap Clip3), tap products accumulated in the same order - pinned by an equivalence test against the generic form across every kernel, scaled / unscaled steps and blocks straddling every plane edge; (4) the sub-pel descent memoises each candidate vector's SAD; MEASURED (release): structured GOP 220.5 -> 155.6 ms (27.2 -> 38.6 fps, -29 %), chain 191.7 -> 138.5 ms (31.3 -> 43.3 fps, -28 %), keyframe 256x160 49.1 -> 29.5 ms (20.4 -> 33.9 fps, -40 %); every corpus byte count and every staged-fixture identity pin unchanged; criterion joins dev-dependencies
- coefficient election over the §6.4.24 token tree - rdoq module + Vp9GopConfig::coefficient_rdo (default on; every adaptive-framing entry - chain, rc, two-pass, structured, resized, registry): each trial quantisation re-elects its levels rate-distortion-wise against the frame's OWN loaded §6.1.2 bank - per-cell token-tree costs (internal nodes above TWO through the §9.3.2 pareto( ) tail exactly as build_token_probs derives them), extra magnitude bits under CAT_PROBS, sign, and the more_coefs flags, with the §9.3.2 context replayed over the block's own already-elected tokens - against pixel-domain distortion measured through the crate's own §8.7 inverse transform (per transform size and coefficient position a unit-coefficient gain is taken from inverse_transform_2d once); two deterministic greedy passes: tail trimming (a trailing ONE and the zero run before it go when their bits outweigh the distortion they save) and level reduction in scan order (ONE -> ZERO also suppresses the next position's more_coefs flag per the §6.4.24 check_eob latch); lambda = qstep_px² / 16 per bit (measured against 1/8 and 1/32); integer-only arithmetic, the decoder untouched (elected levels are ordinary tokens through the existing writer and reconstruction mirror); MEASURED on the six-shape corpus against a five-quantizer plain scalar-quantiser RD curve: every sequence lands above the curve, +0.19..+1.87 dB at equal bytes, mean +4.8 % fewer bytes at equal PSNR; the two-pass chain at equal target: static 38.14 -> 38.81 dB, moving 41.70 -> 42.06, scene cut 36.09 -> 36.69; pinned by the RD-curve test, unit tests (measured gains, bank-following costs, a marginal trailing ONE trimmed while exact levels stay), and the corpus dump byte-exact through the black-box reference decoder; the entropy-model identity pin holds the election off (it reads the bank); fixed-quantiser fixture builders (ChainModel::Chained, entropy_adaptation = false) are byte-unchanged; content-dependent rate-control premises (static GOP motion exactly zero, keyframe strictly costliest) relaxed to bounded assertions
- scene-cut keyframe placement + adaptive alt-ref group length from first-pass statistics - the structured two-pass entries plan their second pass: Vp9GopConfig::scene_cut_keyframes (default on) places a keyframe on every display frame whose first-pass inter cost spikes (above twice the median inter cost, or at least two thirds of the first keyframe's intra cost) AND is confirmed by a probe keyframe encode at the first-pass quantizer to be at least three quarters of its intra cost - inter prediction bought nothing worth its syntax, so the keyframe is as cheap and resets the prediction chain (every slot refreshed, roles restarted, a new alt-ref segment); Vp9GopConfig::adaptive_group_length (default on) halves an alt-ref group whose frames' mean first-pass motion activity exceeds 48 eighth-pel until it fits or is a lone P-frame (a distant alt-ref predicts fast motion poorly; not applied under intra_only_altref, whose period is a refresh choice; hidden intra-only alt-refs are never cut candidates - their first-pass size is an intra cost); the structured encoder now codes an explicit GopPlan packet sequence (encode_packets over PlannedPacket { Key | HiddenAltref | Shown | ShowExisting }, encode_with = the structure's default plan, byte-identical - the staged round-452 fixtures still pin), mid-stream keyframes through the same commit path as the first; the second-pass allocation weights the planned packets with their first-pass cost (a placed keyframe: its probe intra cost); Vp9TwoPassFrame gains keyframe + frame; MEASURED at equal bytes vs planning off: seg-full scene-cut GOP 34.37 -> 35.03 dB (keyframe placed on the cut frame), pyramid 37.23 -> 37.52, tile-rows 36.77 -> 37.81, 4:4:4 32.60 -> 33.01, 4:2:2 34.18 -> 34.24, 4:4:0 34.53 -> 35.10, 10-bit 4:2:0 42.09 -> 42.35, 12-bit 4:2:2 41.55 -> 42.00, intra-only and static GOPs byte-identical (planning is a no-op there); pinned by the A/B in the shapes test, a static-GOP no-op test, and the env-gated dump with all ten streams byte-exact through the black-box reference decoder
- two-pass rate control over the structured GOP + the format matrix - encode_vp9_lossy_sequence_rc_two_pass_with(frames, w, h, cfg, target_bytes_per_frame, vbv_bytes) and _444/_422/_440/_hbd/_hbd_422/_hbd_440: every Vp9GopConfig axis (alt-ref pyramid, segmentation, tiles, intra-only alt-refs, entropy model, switchable filter) at every §7.2 format under the two-pass allocation; the StructuredGopEncoder is refactored into a probe / commit split (prepare_keyframe / prepare_pframe / prepare_intra_only_arf code + finish a frame at a quantizer against the read-only encoder state and return a PendingFrame carrying every persistent side effect - slot refresh, §7.2.6 field, §6.4.14 map, §7.2.8 baseline, §7.2.10 table, §6.1.2 bank products - that commit applies; EntropyModel gains the mutation-free begin_frame_view / bank_after_begin twins) and a per-packet quantizer policy (encode_with: FrameQ::Fixed or FrameQ::Budget bisected through bisect_q exactly as the chain), the fixed-quantizer path byte-identical (the five staged round-452 fixtures still pin their bytes); pass one records per-packet size + motion activity (StructuredGopEncoder::stats - the packet sequence depends only on frame count and structure, so first-pass statistics index the second pass one for one), pass two allocates the pool less the show_existing_frame packets proportionally to first-pass size (hidden alt-refs draw their share) under the VBV model with refills at DISPLAY points (a shown frame or the show_existing_frame packet presenting the alt-ref) and a structure-aware default buffer of max(2, altref_interval + 1) x target (a pyramid group's hidden alt-ref must fit ahead of the group's display points - the chain's two-frame default starves the frame after it to q = 255); cfg.base_q_idx is the first-pass probe quantizer; Vp9TwoPassFrame gains show_existing (one report entry per packet in decode order); MEASURED 99.8-99.9 % of the pool on every shape / format (pyramid, full segmentation on a scene cut, intra-only alt-refs, tile rows, 4:4:4 / 4:2:2 / 4:4:0, 10-bit 4:2:0 / 12-bit 4:2:2 / 10-bit 4:4:0) with every decoded packet within its budget; pinned by shape + format + contract tests and an env-gated dump (OXIDEAV_VP9_RC_DUMP_DIR) under which all ten streams decode byte-exact through the black-box reference decoder
- switchable interpolation filter election on sub-8x8 leaves and scaled-reference leaves - the two paths that kept EIGHTTAP under a SWITCHABLE frame filter now elect their §6.4.16 interp_filter: the sub-8x8 cell walk scores the whole per-blockIdx §8.5.2 prediction under the three §8.5.2.4 kernels (every cell shares the leaf's one coded kernel; the §8.5.2.1 averaged chroma vector is where the kernels differ on integer per-cell motion) and keeps the least SSE, and the §8.5.2.3 scaled leaves elect on every leaf including ZEROMV (a scaled phase is non-zero whenever xScale != 1 << 14, so zero motion is not kernel-invariant there); the resized chain codes interpolation_filter = SWITCHABLE on every P-frame (Vp9GopConfig::switchable_interp_filter now applies to encode_vp9_lossy_sequence_resized_with; the default resized entries elect, the round-452 fixture builder opts out and its bytes are unchanged); MEASURED on the resized mirror GOP: 8492 -> 8371 bytes at SSE 475937 -> 449230 (interp_filter counts [96, 125, 16] - SMOOTH wins most downscaled leaves), corpus 28102 -> 28090 bytes at equal-or-better PSNR on every sequence; pinned by a sub-8x8 election test (EIGHTTAP_SHARP coded on every divergent cell against a sharp-interpolated chroma target, writer counts == decoder counts, mirror-exact, strictly better SSE than the EIGHTTAP encode) and the resized mirror test (SWITCHABLE headers, live non-EIGHTTAP counts, SSE no worse than the fixed-kernel chain); both dumped streams decode byte-exact through the black-box reference decoder
- README - round 455 remaining-gaps list rewritten honestly (sub-8x8 / scaled leaves keep EIGHTTAP, node-estimate coefficient election, plain-chain two-pass) + test-count accuracy
- encode_adaptive_chain fuzz target - tenth harness: oracle-carrying round-trip over the round-455 adaptive lossy chain (encoder-side §8.4 backward adaptation, cost-elected §6.3 forward updates, per-leaf switchable interpolation filter) and the two-pass rate-controlled chain (first-pass statistics, VBV allocation) across fuzz-derived geometry / quantizer / budget / content: the emitted packets must decode to exactly the source frame count at the coded size, every two-pass frame within its reported budget (or at the q == 255 floor) - a desynchronised entropy mirror corrupts the next frame's §9.2 bool decode and surfaces as a decode error by construction; 2905 runs / 420 s clean locally, encode_gop_structures 6535 runs / 300 s clean on the new defaults; fuzz workflow roster comment refreshed
- format-matrix wrappers for the structured-GOP and resized entries - encode_vp9_lossy_sequence_with_444/_422/_440/_hbd/_hbd_422/_hbd_440 (a Vp9GopConfig over the structured GOP encoder at every §7.2 format: alt-ref pyramid, segmentation, tiles, intra-only alt-refs, entropy model, switchable filter - a native-u16 front end joins the 8-bit one) and encode_vp9_lossy_sequence_resized_444/_422/_440/_hbd/_hbd_422/_hbd_440 (the resized chain lifted off its 4:2:0 8-bit pin onto a format-generic core over pre-padded targets, with u8 / u16 front ends; samples above the declared depth reject); pinned by a 14-stream sweep decoding at the declared profile / bit depth / subsampling / per-frame dims at 39-42 dB, determinism + rejection tests, and an env-gated dump under which ALL FOURTEEN streams decode byte-exact through the black-box reference decoder (auto-scaling off for the resized ones); closes the README's first remaining-gap bullet
- encode_rate_control test - factor the GOP-shape tuple into a type alias (clippy type_complexity on the new integration suite)
- two-pass rate control - encode_vp9_lossy_sequence_rc_two_pass(frames, w, h, target_bytes_per_frame, vbv_bytes): pass one codes the sequence at the fixed probe quantizer 110 through the adaptive chain recording each frame's coded size (intra / inter cost) and motion activity (mean eighth-pel |mv| over inter MIs from the §6.4.4 field); pass two allocates target x frames in proportion to the first-pass sizes and codes under a leaky-bucket VBV model (buffer starts full, drains per coded frame, refills by the target; budget_i = min(allocation_i + unspent carry, level)), each frame bisected to its budget on the one-pass chain body now generalized over a per-frame budget policy (encode_sequence_lossy_rc_420_budgeted - the one-pass entry passes a constant and stays byte-identical, the staged r445 rc pin green); returns the packets + a per-frame Vp9TwoPassFrame report (first-pass bytes, motion activity, budget, coded bytes, landed q); MEASURED across static / translating / scene-cut / tight-budget GOPs: 99.9-100% of the sequence target (one-pass lands 98.5-99.6%) at +0.2..+6.8 dB PSNR over the one-pass chain (the pool moves to the keyframe and the scene-cut frame); pinned by rate-accuracy + VBV bookkeeping, first-pass statistic (scene cut > 2x its neighbour, zero motion on static GOPs), determinism + contract tests
- per-leaf switchable interpolation filter election - adaptive P-frames code §6.2.7 interpolation_filter = SWITCHABLE and every >= BLOCK_8X8 leaf with non-zero motion is predicted under the three §8.5.2.4 kernels (EIGHTTAP / EIGHTTAP_SMOOTH / EIGHTTAP_SHARP), keeping the least full-leaf SSE and coding it as §6.4.16 interp_filter under the §8.4-adapted interp_filter_probs (zero motion codes EIGHTTAP - phase 0 is the identity tap); the encoder's leaf predictors take the kernel index (every earlier caller passes EIGHTTAP); Vp9GopConfig::switchable_interp_filter (default on, the r452 fixture builders opt out) and the corpus test split the axis from the entropy model: MEASURED +0.01..+0.33 dB PSNR on every corpus sequence at 28253 -> 28102 bytes on top of the entropy win, all six streams black-box byte-exact through the reference decoder with the three kernels live; sub-8x8 cells and scaled-reference leaves keep EIGHTTAP; decoder-mirror suites (chained + every structured shape) now run with the switchable framing
- encoder-side entropy model - writer-side §8.4 backward adaptation + cost-elected §6.3 forward updates - every symbol writer counts its §9.3.4 events exactly as the decoder does (more_coefs errata rule, corner-inferred PARTITION_SPLIT, absent mv_hp counted), entropy_model::EntropyModel mirrors the decoder's FrameContext[4] banks (§6.2 setup_past_independence / reset_frame_context resets, §6.1.2 refresh_probs through the decoder's own §8.4.2-§8.4.4 code with §7.1.2 load_probs semantics + LastFrameType), and elect_forward_updates picks per-cell diff_update_prob / update_mv_prob transitions by integer-log2 bit cost (tree cells on the §8.4.2 node counts, coefficient slabs against their update_probs bit; the updated assembly kept only when strictly shorter, symbols never depend on the bank so the reconstruction is invariant); compressed-header writers code base->coding transitions (term_subexp encoder + reachable-delta search); every public lossy sequence entry (chain, 4:4:4/4:2:2/4:4:0/HBD, rc, structured, resized) now codes refresh_frame_context = 1 / frame_parallel_decoding_mode = 0 (ChainModel::Adaptive), new Vp9GopConfig::entropy_adaptation (default on) + encode_vp9_lossy_sequence_resized_with, the staged r441/445/448 fixture builders pin the pre-455 ChainModel::Chained framing; MEASURED 30495 -> 28253 bytes (-7.4%) across the six-shape encode corpus at bit-identical reconstruction, all six streams black-box byte-exact through the reference decoder (PSNR 29-44 dB vs source); pinned by per-frame decoder-mirror tests (writer counts == decoder counts cell for cell, encoder bank == decoder FrameContext[0] on the chain and on every structured shape - pyramid, all four segmentation modes, intra-only alt-refs, tile cols/rows), random-reachable-bank forward-update header round-trips, and the corpus measurement test

### Changed

- edition 2024, MSRV 1.95
- decode_frame: the §8.9 output crop copies row slices instead of reading every visible sample through `Plane::get`; the §8.10 reference update refills each refreshed slot's own buffer in place (steady-state streams reuse their allocations); `show_existing_frame` rebuilds the displayable frame from the reference slot itself — per §8.10 step 1 every decoded frame, hidden alt-refs included, writes its visible planes + dimensions + subsampling + bit depth into the slots `refresh_frame_flags` names — so the parallel `frame_store` copy of every refreshed slot is gone; output unchanged (the alt-ref / show_existing_frame fixtures and the maintainer's 9-hidden-alt-ref 1080p stream stay MD5-identical to ffmpeg's decode at 1 and 8 threads); measured on the maintainer's loaded machine as equal-or-better (8 threads 61-75 -> 69-75 fps, 1 thread within noise) (#23, ropoctl)
- wide_filter (§8.8.5.3): the clamped window sum slides by one position per output instead of being re-summed (O(1) per `F[i]`; integer arithmetic, output identical, pinned against the literal spec sums on 2000 random 12-bit stencils at both sizes) — 1080p single-thread decode 17.6 -> 21.9 fps on the maintainer's 4-tile-column 120-frame libvpx fixture, MD5-identical to ffmpeg's decode (#16, ropoctl)
- block_inter_pred (§8.5.2.4): a whole-sample (phase 0) column copies its centre sample and a whole-sample row copies its intermediate row instead of running the `{0,0,0,128,0,0,0,0}` kernel (`Clip1(Round2(128·v, 7)) == v`); without scaling a whole-sample vertical position also skips the seven intermediate rows the vertical pass never reads — 1080p single-thread decode 21.9 -> 22.6 fps (P-only) / 22.2 -> 27.1 fps (alt-ref) on top of #16, MD5-identical to ffmpeg's decode (#17, ropoctl)
- superblock_loop_filter (§8.8.2 step 17): a §8.8.5.1 stencil whose sixteen positions all lie inside the plane (every stencil away from the picture edge) is gathered and scattered by index from one base and step; edge stencils keep the clamped read / dropped write — output identical; 1080p single-thread decode 22.6 -> 26.3 fps (P-only) / 27.1 -> 28.7 fps (alt-ref) on top of #17, MD5-identical to ffmpeg's decode (#19, ropoctl)
- superblock_loop_filter (§8.8.2 steps 2-16): the per-edge decision (loopRow / loopCol, the per-MI reads, isBlockEdge / isTxEdge / is32Edge / onScreen / applyFilter, §8.8.3 filterSize, §8.8.4 strength) depends on the sample position only through its mode-info cell `(x >> 3, y >> 3)` — every x / y use in those steps is a `>> 3` or a constant along the edge — so it is made once per cell and reused for the cell's samples; output identical; 1080p single-thread decode 26.3 -> 31.9 fps (P-only) / 28.7 -> 32.3 fps (alt-ref) on top of #19, MD5-identical to ffmpeg's decode (#20, ropoctl)

### Added

- §8.8 loop filter on the thread budget: `frame_loop_filter_rows` runs the superblock rows as a wavefront on up to `ExecutionContext::effective_workers( superblock rows )` threads (each row filters a private window of its own rows plus the eight rows above; the halo for superblock `col` is imported from a per-superblock slot the row above publishes once it has finished `col + 1` — the last call of that row that writes those samples, since the left edge of `col + 1` reaches seven columns into `col`; the halo rows each row filtered last are written into the row above after the join; no shared mutable state, no `unsafe`; one worker or one superblock row = the plain §8.8 raster); `superblock_loop_filter`'s stencil helpers work on a crate-internal `PlaneWindow` (the public `SuperblockFilterPlane` entry point is unchanged); `sample_filtering` / `filter_mask` are `#[inline]`; pinned by `row_parallel_matches_serial_raster` (mixed 64x64 / 16x16 / 8x8 blocks with 32x32 / 8x8 / 4x4 transforms so all three filter widths fire, skipped inter blocks, two segment levels, heights ending mid-superblock, 4:2:0 / 4:2:2 / 4:4:0 / 4:4:4, 1 / 2 / 3 / 8 workers; a seven-row halo fails it); MEASURED on the maintainer's 1080p 120-frame libvpx fixtures, MD5-identical to ffmpeg's decode at 1 / 4 / 8 threads: 4-tile-column P-only 33.7 -> 61.9 -> 65.3 fps (1 / 4 / 8 threads; the serial loop filter had capped 8 threads at 36 fps), alt-ref 40.7 -> 59.8 -> 64.1 fps, single-tile-column alt-ref 41.1 -> 56.5 -> 57.8 fps (#21, ropoctl)
- the §8.6.1 quantizer lookups are public: `dc_q`, `ac_q`, `get_qindex`, `get_dc_quant`, `get_ac_quant` (a hardware front end supplies each segment's luma / chroma DC / AC quantizers to the driver and derives them from the crate's tables + segment logic instead of carrying its own copy); no behaviour change; `tests/dequant_public.rs` checks the table ends, the `Clip3(0, 255, b)` clamp and a segment's ALT_Q delta with the per-plane header deltas (#22, ropoctl)
- encode_two_pass_structured fuzz target (round 458) - eleventh harness: oracle-carrying round-trip over the structured two-pass entries (every Vp9GopConfig axis incl. scene-cut keyframe placement, adaptive group length and the coefficient election, at 4:2:0 / 4:4:4 / 4:2:2 / 4:4:0 / 10-bit 4:2:0) across fuzz-derived geometry / budget / VBV / content with an optional mid-sequence scene cut: one report entry per packet, the first a keyframe, every display frame coded exactly once, every decoded packet within its budget (or at the q == 255 floor), show_existing_frame packets at most two bytes, the stream decoding to exactly the source frame count at the declared format; 1345 runs / 300 s clean locally, encode_gop_structures 2603 runs / 150 s and encode_adaptive_chain 818 runs / 150 s clean on the round-458 defaults (coefficient election + sub-8x8 / scaled-leaf filter election live); two tracked seeds; fuzz workflow roster refreshed
- encoder profiling + byte-identical speedups (round 458) - Criterion bench `benches/encode.rs` (structured GOP + plain chain at 96x64 x 6 frames, lossy keyframe at 256x160; `cargo bench --bench encode`) and a sampling profile of the chain encoder (predict_inter under the sub-pel refinement 22 %, the integer full search, the forward DCT's per-coefficient cos( ) call, the writer); four speedups, each provably output-preserving: (1) the forward DCT's cosines come from a per-size table holding the exact doubles the inline expression produced (the summation order unchanged); (2) the integer full search's SAD row loop bails out once the partial sum reaches the running best - a winner must be strictly below it, so no elected vector changes; (3) the §8.5.2.4 eight-tap horizontal pass reads its taps straight from the clipped reference row's slice whenever the window lies inside [0, lastX] (every interior column; the edge fallback keeps the per-tap Clip3), the tap products accumulated in the same order - pinned by an equivalence test against the generic form across every kernel, scaled / unscaled steps and blocks straddling every plane edge; (4) the sub-pel descent memoises each candidate vector's SAD (the descent revisits up to six of the previous neighbourhood per move and every coarser position per finer step); MEASURED (release, this machine): structured GOP 220.5 -> 155.6 ms (27.2 -> 38.6 fps, -29 %), chain 191.7 -> 138.5 ms (31.3 -> 43.3 fps, -28 %), keyframe 256x160 49.1 -> 29.5 ms (20.4 -> 33.9 fps, -40 %); every corpus byte count and every staged-fixture identity pin unchanged
- coefficient election over the §6.4.24 token tree (round 458) - `rdoq` module + `Vp9GopConfig::coefficient_rdo` (default on; every adaptive-framing entry - chain, rc, two-pass, structured, resized, registry): each trial quantisation re-elects its levels rate-distortion-wise against the frame's OWN loaded §6.1.2 bank - the per-cell token-tree costs (internal nodes above TWO through the §9.3.2 pareto( ) tail exactly as build_token_probs derives them), extra magnitude bits under CAT_PROBS, sign, and the more_coefs flags, with the §9.3.2 context replayed over the block's own already-elected tokens - against pixel-domain distortion measured through the crate's own §8.7 inverse transform (per transform size and coefficient position a unit-coefficient gain is taken from inverse_transform_2d once, so the trade-off is paid in reconstruction-error units); two deterministic greedy passes: tail trimming (a trailing ONE and the zero run before it go when their bits outweigh the distortion they save, the closing flag moving up) and level reduction in scan order (a level one lower, ONE -> ZERO also suppressing the next position's more_coefs flag per the §6.4.24 check_eob latch); lambda = qstep_px² / 16 per bit (measured against 1/8 and 1/32 on the corpus); integer-only arithmetic, the decoder untouched (elected levels are ordinary tokens through the existing writer and reconstruction mirror); MEASURED on the six-shape corpus against a five-quantizer plain scalar-quantiser RD curve: every sequence lands above the curve, +0.19..+1.87 dB at equal bytes, mean +4.8 % fewer bytes at equal PSNR; the two-pass chain at equal target: static 38.14 -> 38.81 dB, moving 41.70 -> 42.06, scene cut 36.09 -> 36.69; pinned by the RD-curve test (on-or-above on every corpus sequence), unit tests (measured gains, bank-following costs, a marginal trailing ONE trimmed while exact levels stay), and the corpus dump byte-exact through the black-box reference decoder; the entropy-model identity pin holds the election off (it reads the bank, so the reconstruction legitimately moves with it); fixed-quantiser fixture builders (ChainModel::Chained, entropy_adaptation = false) are byte-unchanged
- scene-cut keyframe placement + adaptive alt-ref group length from first-pass statistics (round 458) - the structured two-pass entries plan their second pass: `Vp9GopConfig::scene_cut_keyframes` (default on) places a keyframe on every display frame whose first-pass inter cost spikes (above twice the median inter cost, or at least two thirds of the first keyframe's intra cost) AND is confirmed by a probe keyframe encode at the first-pass quantizer to be at least three quarters of its intra cost - inter prediction bought nothing worth its syntax, so the keyframe is as cheap and resets the prediction chain (every slot refreshed, roles restarted, a new alt-ref segment); `Vp9GopConfig::adaptive_group_length` (default on) halves an alt-ref group whose frames' mean first-pass motion activity exceeds 48 eighth-pel until it fits or is a lone P-frame (a distant alt-ref predicts fast motion poorly; not applied under intra_only_altref, whose period is a refresh choice; hidden intra-only alt-refs are never cut candidates - their first-pass size is an intra cost); the structured encoder now codes an explicit GopPlan packet sequence (`encode_packets` over PlannedPacket { Key | HiddenAltref | Shown | ShowExisting }, `encode_with` = the structure's default plan, byte-identical), mid-stream keyframes through the same commit path as the first; the second-pass allocation weights the planned packets with their first-pass cost (a placed keyframe: its probe intra cost); Vp9TwoPassFrame gains keyframe + frame (the display frame each packet codes); MEASURED at equal bytes vs planning off: seg-full scene-cut GOP 34.37 -> 35.03 dB (keyframe placed on the cut frame), pyramid 37.23 -> 37.52, tile-rows 36.77 -> 37.81, 4:4:4 32.60 -> 33.01, 4:2:2 34.18 -> 34.24, 4:4:0 34.53 -> 35.10, 10-bit 4:2:0 42.09 -> 42.35, 12-bit 4:2:2 41.55 -> 42.00, intra-only and static GOPs byte-identical (planning is a no-op there); pinned by the A/B in the shapes test, a static-GOP no-op test, and the env-gated dump with every stream byte-exact through the black-box reference decoder
- two-pass rate control over the structured GOP + the format matrix (round 458) - `encode_vp9_lossy_sequence_rc_two_pass_with(frames, w, h, cfg, target_bytes_per_frame, vbv_bytes)` and `_444/_422/_440/_hbd/_hbd_422/_hbd_440`: every Vp9GopConfig axis (alt-ref pyramid, segmentation, tiles, intra-only alt-refs, entropy model, switchable filter) at every §7.2 format under the two-pass allocation; the StructuredGopEncoder is refactored into a probe / commit split (prepare_keyframe / prepare_pframe / prepare_intra_only_arf code + finish a frame at a quantizer against the read-only encoder state and return a PendingFrame carrying every persistent side effect - slot refresh, §7.2.6 field, §6.4.14 map, §7.2.8 baseline, §7.2.10 table, §6.1.2 bank products - that commit applies; EntropyModel gains the mutation-free begin_frame_view / bank_after_begin twins) and a per-packet quantizer policy (`encode_with`: FrameQ::Fixed or FrameQ::Budget bisected through bisect_q exactly as the chain), the fixed-quantizer path byte-identical (the five staged round-452 fixtures still pin their bytes); pass one records per-packet size + motion activity (`StructuredGopEncoder::stats`, the packet sequence depends only on frame count and structure so first-pass statistics index the second pass one for one), pass two allocates the pool less the show_existing_frame packets proportionally to first-pass size (hidden alt-refs draw their share) under the VBV model with refills at DISPLAY points (a shown frame or the show_existing_frame packet presenting the alt-ref) and a structure-aware default buffer of max(2, altref_interval + 1) x target (a pyramid group's hidden alt-ref must fit ahead of the group's display points - the chain's two-frame default starves the frame after it to q = 255); cfg.base_q_idx is the first-pass probe quantizer; Vp9TwoPassFrame gains show_existing (one report entry per packet in decode order); MEASURED 99.8-99.9 % of the pool on every shape / format (pyramid, full segmentation on a scene cut, intra-only alt-refs, tile rows, 4:4:4 / 4:2:2 / 4:4:0, 10-bit 4:2:0 / 12-bit 4:2:2 / 10-bit 4:4:0) with every decoded packet within its budget; pinned by shape + format + contract tests and an env-gated dump under which all ten streams decode byte-exact through the black-box reference decoder
- switchable interpolation filter election on sub-8x8 leaves and scaled-reference leaves (round 458) - the two paths that kept EIGHTTAP under a SWITCHABLE frame filter now elect their §6.4.16 interp_filter: the sub-8x8 cell walk scores the whole per-blockIdx §8.5.2 prediction (every cell shares the leaf's one coded kernel; the §8.5.2.1 averaged chroma vector is where the kernels differ on integer per-cell motion) under the three §8.5.2.4 kernels and keeps the least SSE, and the §8.5.2.3 scaled leaves elect on every leaf including ZEROMV (a scaled phase is non-zero whenever xScale != 1 << 14, so zero motion is not kernel-invariant there); the resized chain codes interpolation_filter = SWITCHABLE on every P-frame (`Vp9GopConfig::switchable_interp_filter` now applies to `encode_vp9_lossy_sequence_resized_with`; the default resized entries elect, the round-452 fixture builder opts out and its bytes are unchanged); MEASURED on the resized mirror GOP: 8492 -> 8371 bytes at SSE 475937 -> 449230 (interp_filter counts [96, 125, 16] - SMOOTH wins most downscaled leaves), corpus 28102 -> 28090 bytes at equal-or-better PSNR on every sequence; pinned by a sub-8x8 election test (EIGHTTAP_SHARP coded on every divergent cell against a sharp-interpolated chroma target, writer counts == decoder counts, mirror-exact, strictly better SSE than the EIGHTTAP encode) and the resized mirror test (SWITCHABLE headers, live non-EIGHTTAP counts, SSE no worse than the fixed-kernel chain); both dumped streams decode byte-exact through the black-box reference decoder
- encode_adaptive_chain fuzz target (round 455) - tenth harness: oracle-carrying round-trip over the adaptive lossy chain (encoder-side §8.4 backward adaptation, cost-elected §6.3 forward updates, per-leaf switchable interpolation filter) and the two-pass rate-controlled chain (first-pass statistics, VBV allocation) across fuzz-derived geometry / quantizer / budget / content: the emitted packets must decode to exactly the source frame count at the coded size, every two-pass frame within its reported budget (or at the q == 255 floor); a desynchronised entropy mirror corrupts the next frame's §9.2 bool decode and surfaces as a decode error by construction; 2905 runs / 420 s clean locally, encode_gop_structures 6535 runs / 300 s clean on the new defaults; fuzz workflow roster refreshed
- format-matrix wrappers for the structured-GOP and resized entries (round 455) - `encode_vp9_lossy_sequence_with_444/_422/_440/_hbd/_hbd_422/_hbd_440` (a Vp9GopConfig over the structured GOP encoder at every §7.2 format: alt-ref pyramid, segmentation, tiles, intra-only alt-refs, entropy model, switchable filter) and `encode_vp9_lossy_sequence_resized_444/_422/_440/_hbd/_hbd_422/_hbd_440` (the resized chain generalized over LossyFormat with native-u16 front ends; out-of-range samples for the declared depth reject); pinned by a 14-stream sweep decoding at the declared profile / bit depth / subsampling / per-frame dims at 39-42 dB, determinism + rejection tests, and an env-gated dump under which all fourteen streams decode byte-exact through the black-box reference decoder
- two-pass rate control (round 455) - `encode_vp9_lossy_sequence_rc_two_pass(frames, w, h, target_bytes_per_frame, vbv_bytes)`: pass one codes the sequence at the fixed probe quantizer 110 through the adaptive chain recording each frame's coded size (intra / inter cost) and motion activity (mean eighth-pel |mv| over inter MIs from the §6.4.4 field); pass two allocates target x frames in proportion to the first-pass sizes and codes under a leaky-bucket VBV model (buffer starts full, drains per coded frame, refills by the target; budget_i = min(allocation_i + unspent carry, level)), each frame bisected to its budget on the one-pass chain body now generalized over a per-frame budget policy (`encode_sequence_lossy_rc_420_budgeted`; the one-pass entry passes a constant and stays byte-identical); returns the packets + per-frame `Vp9TwoPassFrame` report (first-pass bytes, motion activity, budget, coded bytes, landed q); MEASURED across static / translating / scene-cut / tight-budget GOPs: 99.9-100 % of the sequence target (one-pass 98.5-99.6 %) at +0.2..+6.8 dB PSNR over one-pass; pinned by rate-accuracy + VBV bookkeeping + first-pass statistic + contract tests
- per-leaf switchable interpolation filter election (round 455) - adaptive P-frames code §6.2.7 interpolation_filter = SWITCHABLE and every >= BLOCK_8X8 leaf with non-zero motion is predicted under the three §8.5.2.4 kernels (EIGHTTAP / EIGHTTAP_SMOOTH / EIGHTTAP_SHARP), keeping the least full-leaf SSE and coding it as §6.4.16 interp_filter under the §8.4-adapted interp_filter_probs (zero motion codes EIGHTTAP: phase 0 is the identity tap); `Vp9GopConfig::switchable_interp_filter` (default on) and the corpus test measure the axis separately from the entropy model: +0.01..+0.33 dB PSNR on every corpus sequence at 28253 -> 28102 bytes, all six streams black-box byte-exact through the reference decoder with the three kernels live; sub-8x8 cells and scaled-reference leaves keep EIGHTTAP
- encoder-side entropy model (round 455) - writer-side §8.4 backward adaptation + cost-elected §6.3 forward updates: every symbol writer counts its §9.3.4 events exactly as the decoder does (more_coefs errata rule, corner-inferred PARTITION_SPLIT, absent mv_hp counted), `entropy_model::EntropyModel` mirrors the decoder's FrameContext[4] banks (§6.2 setup_past_independence / reset_frame_context resets, §6.1.2 refresh_probs via the decoder's own §8.4.2-§8.4.4 code with §7.1.2 load_probs semantics and LastFrameType), and `elect_forward_updates` picks per-cell diff_update_prob / update_mv_prob transitions by integer-log2 bit cost (tree cells on §8.4.2 node counts, coefficient slabs against their update_probs bit), the updated assembly kept only when strictly shorter; the compressed-header writers code base→coding transitions (term_subexp encoder, reachable-delta search); every public lossy sequence entry (chain, 4:4:4/4:2:2/4:4:0/HBD, rc, structured, resized) now codes refresh_frame_context = 1 / frame_parallel_decoding_mode = 0 (`ChainModel::Adaptive`); new `Vp9GopConfig::entropy_adaptation` (default on) and `encode_vp9_lossy_sequence_resized_with`; the staged round-441/445/448 fixture builders pin the pre-455 `ChainModel::Chained` framing; measured 30495 -> 28253 bytes (-7.4 %) across the six-shape encode corpus at bit-identical reconstruction, black-box validated; pinned by per-frame decoder-mirror tests (writer counts == decoder counts, encoder bank == decoder FrameContext[0] on chained + every structured shape), forward-update header round-trips, and the corpus measurement test

## [0.0.13](https://github.com/OxideAV/oxideav-vp9/compare/v0.0.12...v0.0.13) - 2026-08-30

### Other

- README + CHANGELOG - 4:4:0 registry labels are live (core 0.1.35), the pending-label prose replaced by the twelve-format registry truth
- 4:4:0 framework labels - core 0.1.35 consumer wave
- encode_gop_structures fuzz harness - resized arm derives its half-size twin as ceil(w / 2), not floor - CI crash 73f3c7e7 (bytes fc fc fc 3a 0a f6 fc 26 -> 33x20 on the resized arm) took floor(33 / 2) = 16 as the twin, a 2x-PLUS downscale the $5 scaling bounds forbid, so the encoder's Unsupported was the CORRECT rejection of an invalid harness input, not an encoder defect; the derivation now stays inside the contract (expect only fires on a real defect) and a regression test pins both halves - the floor twin rejects, the ceil twin encodes/decodes at its declared sizes in both directions
- README test-count accuracy (1283 tests after round 452)
- intra-only frame emission - Vp9GopConfig::intra_only_altref codes each alt-ref group's hidden frame as a $6.2 intra-only frame (frame_type = NON_KEY, show_frame = 0, intra_only = 1, reset_frame_context = 3, single-slot refresh) - a mid-GOP refresh point without a keyframe in the display stream, surfacing through its show_existing_frame packet; the keyframe planner + tree encoder accept the $6.2 FrameIsIntra predicate (key frame or hidden intra-only - mode_info( ) dispatches on FrameIsIntra so both code the identical intra body), and the encoder mirrors the decoder's $7.2 setup_past_independence( ): $7.2.8 delta baseline + $7.2.10 feature table restart (update_data = 1), PrevSegmentIds replaced by the frame's own update_map = 1 walk ($8.1 step 3), next decoded frame with the prev field absent ($7.2.6 (c)/(e)); pinned by a decoder-mirror with the full segmentation emission stacked on, header pins re-parsed from the packet bytes, the config-entry contract, and the stream locally byte-exact through the black-box reference decoder; fifth fixture package intra-only-emitted-gop joins the staging generator (all five locally byte-exact); README remaining-gaps list updated
- four round-452 fixture packages built + wired (staging pending) - altref-pyramid-gop (the corpus's first encoder-minted hidden alt-ref + show_existing_frame stream, three-slot [LAST, GOLDEN, ALTREF] election), seg-emitted-full-gop (all four SEG_LVL_* features emitted with fitted tree/pred probs, temporal map updates, persistent feature table - the existing seg-features fixtures are black-box encodes, this pins the writer side), tiles-2col-encoded-gop (the first SELF-ENCODED multi-tile-column stream - the $9.2.4 tile-parallel decoder's consumer-side twin), resized-encoded-gop (the first PIXEL-ACCURATE self-encoded $8.5.2.3 stream - the r409 scaled-reference fixture is all-skip ZEROMV); each generated deterministically through the PUBLIC entries (stage_round_452_fixtures_when_requested under OXIDEAV_VP9_STAGE_DIR, input.ivf + the crate's own decode as expected.yuv) and locally verified byte-exact against the black-box reference decoder (timestamp passthrough; auto-scale disabled for the resized stream); in-crate wiring complete - builder byte-determinism pins, staging generator, docs-gated staged-bytes + expected.yuv identity tests
- scaled-reference ENCODE + structured-GOP fuzz target + README encoder rewrite - encode_vp9_lossy_sequence_resized mints $8.5.2.3 mid-stream coded-size changes pixel-accurately: predict_inter_leaf2 generalized over distinct reference dimensions (xScale = (RefFrameWidth << 14) / FrameWidth; equal sizes reduce to the unscaled path bit-for-bit), the partition tree planned against a whole-frame ZEROMV scaled virtual reference, each leaf electing ZEROMV vs a log-diamond NEWMV descent with every candidate scored by the decoder's own $8.5.2.3 prediction (parity-snapped vs $6.5.12 BestMv, $6.4.16-mapped to NEARESTMV/NEARMV), then the ordinary per-leaf tx + skip elections; $7.2.6 (b) modeled (UsePrevFrameMvs = 0 across a resize) and the $5 ratio bounds enforced (2x down / 16x up per axis) - closes the r409 tooling-gap asymmetry (that fixture was all-skip ZEROMV; the crate's own encoder now codes real content across a resize); pinned by a 4-frame 2x-down / 4/3-up / back-to-full GOP decoding at its declared sizes in the quantizer's PSNR regime, byte-determinism, contract + rejections, and the dumped stream locally byte-exact through the black-box reference decoder (timestamp passthrough + auto-scale disabled). NINTH fuzz target encode_gop_structures: fuzz-derived Vp9GopConfig axes (pyramid interval, all four segmentation modes, tile rows) + a resized arm, oracle = decode to exactly the source frame count of shown frames at the declared sizes; workflow roster refreshed. README encoder section rewritten for r452 (structured GOP + resized entries, honest remaining-gaps list: no writer-side $8.4 backward adaptation, one-pass RC only, no intra-only emission, frame-level EIGHTTAP)
- tile columns + tile rows on the write side - the encoder mints the streams the $9.2.4 tile-parallel decoder consumes - Vp9GopConfig gains tile_cols_log2 / tile_rows_log2 (validated against the $6.2.14 min/max derivation at write time) and the structured-GOP pipeline is tile-correct encoder-side: intra prediction derives $6.4.4 AvailL = MiCol > MiColStart (the reconstruction-plane predictor severs the left neighbour at a tile's left edge exactly as the decoder's per-tile walk does; AvailU stays frame-level, the above strips carry across tile rows), and every $6.5 candidate scan in the P-frame planner - leaf evaluation, compound second-list re-snap, NEARESTMV/NEARMV mapping, sub-8x8 cell walk - clamps its column window to the leaf's tile extents via the $6.4 get_tile_offset( ) bracket (identity on single-tile frames, so every existing entry is byte-unchanged); pinned by decoder-mirrors on a 2-tile-column 512-px GOP (pyramid framing) and a 2-tile-row GOP stacked with the full segmentation emission, a $9.2.4 tile-parallel parity sweep (the self-encoded multi-column stream decodes byte-identically through decode_vp9_sequence_with at a 4-thread budget), config-entry contract + rejection tests, and both streams locally byte-exact through the black-box reference decoder
- $6.2.11 segmentation feature emission - all four SEG_LVL_* features config-driven, plus a $6.4.14 PrevSegmentIds decoder fix - new Vp9GopConfig (#[non_exhaustive]) + encode_vp9_lossy_sequence_with generalize the structured GOP encoder over altref_interval and a Vp9Segmentation mode: AdaptiveQuant (four activity classes by per-leaf luma MAD carrying SEG_LVL_ALT_Q deltas [-16,-6,+4,+12] with per-segment-qindex-aware quantization at every trial/replay site, plus a per-frame per-segment SEG_LVL_ALT_L election swept by full-$8.8-filter SSE), StaticSkip (leaves whose co-located LAST prediction's quantized residual is all zero code on the SEG_LVL_SKIP + SEG_LVL_REF_FRAME=LAST segment - $6.4.8/$6.4.13/$6.4.16/$6.4.17 read no skip/is_inter/ref_frame/inter_mode syntax and $6.4.21 no residual; the $6.4.16 MiSize >= BLOCK_8X8 bound honored), Full (both); every decoded frame codes update_map=1 with per-frame FITTED segmentation_tree_probs (probe encode collects $9.3 segment_tree node counts) + temporal_update=1 whenever a $6.4.14 predictor exists (fitted pred_prob), and the $7.2.10 persistent feature table (update_data only when the elected table moved). Per-segment lossless documented as nonexistent in VP9 ($6.2.9 derives Lossless from base_q_idx alone). DECODER FIX: PrevSegmentIds was invalidated by a hidden predecessor - the show_frame gate belongs to $7.2.6 (c) UsePrevFrameMvs ONLY, $8.1 step 3 refreshes the map after every decoded update_map=1 frame; found by this round's decoder-mirror (first stream combining a hidden alt-ref with a temporal map update), fix threads prev_shown for the $7.2.6 gate alone. Pinned by decoder-mirrors over all three modes on the pyramid GOP, header + coded-map pins, config-entry public contract, and three black-box dump cases (seg-full/seg-aq/seg-skip) locally byte-exact through the black-box reference decoder; also clears the clippy-1.98 toolchain drift (needless_late_init in bool_coder, manual_slice_fill in mode_info)
- alt-ref pyramid GOP encoder - hidden alt-refs + show_existing_frame + three-slot [LAST, GOLDEN, ALTREF] election - encode_vp9_lossy_sequence_altref codes groups of altref_interval display frames as a hidden (show_frame = 0) P-frame of the group's last source frame into a free $8.10 slot, the group's earlier frames as shown P-frames over ref_frame_idx = [last, golden, alt] with ref_frame_sign_bias = [0, 0, 1] (a genuinely future alt-ref), and a one-byte $6.2 show_existing_frame packet displaying the alt-ref at its display position (the alt-ref slot becomes LAST, the freed slot hosts the next group's alt-ref, the keyframe stays the long-term GOLDEN); the inter tree encoder gains a distinct third reference (encode_pframe_lossy_tree_motion_with_state_alt): every leaf sweeps single LAST / GOLDEN / ALTREF (ZEROMV + searched sub-pel NEWMV each) and the [LAST, ALTREF] $6.3.18 compound pair over the true alt-ref planes, the two-slot entries passing None stay byte-identical; $7.2.6 modeled per compute_image_size( ) - the frame after a hidden alt-ref codes with the prev field absent, a show_existing_frame packet invokes neither compute_image_size( ) nor the $6.1.2 PrevMvs save; pinned by a decoder-mirror over every shown frame (the alt-ref surfacing at its show_existing_frame position), packet-structure + slot-rotation pins, a cross-fade A/B (midpoint frame under half the two-slot chain's bytes), the interval-1 degenerate chain, rejections, and a gop-altref-pyramid black-box dump case - all 24 dumped streams locally byte-exact through the black-box reference decoder
- decode_tile_parallel_diff fuzz target - a total differential oracle over the tile-parallel path - the eighth harness decodes every input twice (serial walk vs 4-thread tile-column fan-out) and requires the identical outcome: byte-for-byte equal shown frames on Ok, the equal error value on Err (tiles are independent, so the failing-tile set is schedule-invariant and the parallel path surfaces the lowest raster-order tile error - the one serial hits first), any Ok/Err split a bug by construction; single-column inputs pin the effective_workers clamp, tile_cols_log2 > 0 headers drive the real fan-out / worker chunking / column-range merges; fuzz workflow roster comment refreshed
- tile-parallel decode - the $9.2.4 multi-coder path, ExecutionContext-governed - multi-tile-column frames decode their tile columns concurrently with oxideav_core::ExecutionContext as the single threading authority (fan-out = effective_workers(tileCols), serial until told otherwise): new decode_vp9_sequence_with + Vp9SequenceDecoder::set_execution_context public surfaces and the framework Vp9Decoder honoring the registry set_execution_context hook (budget preserved across reset); the parallel unit is the tile COLUMN (rows of it in order) - $6.4.4 AvailL = MiCol > MiColStart severs left neighbours, SB64-aligned boundaries bound every $8.5.1 edge read, $6.5 candidate scans clamp to the tile window - each worker decodes its columns into private full-extent state and disjoint MI column ranges merge back deterministically (Plane::copy_cols_from + Vp9FrameState::merge_cols_from + FrameCounts::merge_from, the latter two exhaustively destructured); both paths run tiles through one extracted decode_one_tile body so serial and parallel cannot drift; byte-identical output pinned by sample + $9.3.4-count-bank equality on tiled keyframes / uneven columns / NEWMV-straddling P-frames at 2/3/8-thread budgets, a whole-corpus 4-thread parity sweep, and a registry parity + reset-persistence sweep; measured (release, 1080p 4-column black-box-encoded streams): 3.10x at 4 threads / 1.78x at 2 on coefficient-heavy content, 1.31x on easy content (the $8.8 filter stays serial); env-gated OXIDEAV_VP9_TILE_BENCH_IVF timing probe committed (asserts byte-identity, never gates CI)
- 4:4:0 public entries + two fixture packages (staging pending) - the last $7.2.2 geometry gets its dedicated public surface: encode_vp9_lossy_440 / encode_vp9_lossy_hbd_440 keyframes and encode_vp9_lossy_sequence_440 / encode_vp9_lossy_sequence_hbd_440 chain-framed GOPs (ssx=0/ssy=1 - profile 1 at 8-bit, profile 3 at 10/12-bit, $8.5.2.1 row-only chroma MV rounding), thin wrappers over the subsampling-generic lossy pipeline the 9-format decoder-mirror sweep pins; public-contract tests + four black-box dump cases (all 23 dumped streams locally byte-exact through the black-box reference decoder); two fixture packages built + wired presence-gated: lossy-440-gop (corpus-first SELF-ENCODED 4:4:0, writer-side pin for the geometry) and lossy-hbd12-440-gop (profile 3 / 12-bit / 4:4:0 - the only $7.2 matrix corner with no corpus fixture at all), deterministic staging generator + shape pins + docs-gated staged-bytes identity + header-flags geometry pin; registry surface unchanged (no framework 4:4:0 pixel-format label - explicit Unsupported kept at the frame-conversion boundary)
- black-box dump harness extended to the r445 default paths - dump_matrix_streams_for_black_box_validation gains gop-420-8bit-default (the promoted default lossy sequence), gop-lossless-chained (the default lossless entry: chain framing + skip-elected keyframe), and gop-420-8bit-rc (the rate-controlled chain); local sweep: all 19 dumped streams (10 keyframe matrix formats + 9 GOP classes) decode byte-exact through the black-box reference decoder against the crate's own decode
- README refresh for round 445 - chained-as-default promotion (default sequence entries on $7.2.6 chain framing with r441 elections + new lossless keyframe skip election; _error_resilient opt-outs with frozen pre-445 bytes; _chained aliases), framework registry section (Vp9Encoder byte-identical to the batch entries, Vp9Decoder over the incremental Vp9SequenceDecoder with per-packet Annex B split, whole-corpus registry sweep), r441 packages now staged, three r445 packages built/verified/wired awaiting staging, RC chain framing + budget-guarded delta election, 1250+ tests
- three round-445 fixture packages built + wired (staging pending) - new black-box byte-exact stream classes on the chained defaults: lossless-chained-gop (corpus-first chain-framed LOSSLESS stream, $7.2.6 UsePrevFrameMvs=1 over $8.7.2 WHT residuals, first skip-elected lossless keyframe, via the now-default encode_vp9_lossless_sequence), lossy-hbd12-422-gop (first self-encoded stream at the $7.2 matrix's deepest corner: profile 3 / 12-bit / 4:2:2 CAT6 tokens through the chained pipeline), lossy-rc-gop (corpus-first rate-controlled stream: bisected per-frame q on chain framing + budget-guarded $6.2.8 delta election); deterministic staging generator (also emits the crate decode in expected.yuv packing for the black-box compare), each package locally verified byte-exact between the black-box reference decode and decode_vp9_sequence; shape pins + docs-gated staged-bytes identity + presence-gated corpus-sweep entries
- r441 elections threaded onto every chained public entry - the RC chain (encode_vp9_lossy_sequence_rc) rides $7.2.6 chain framing (prev-frame-MV model seeded from the keyframe's $6.4.4 field, keyframe skip election inside the quantizer bisection, $6.2.8 delta election under the byte budget via finish_frame_with_filter_deltas_budget: overflow falls back to the update-free frame filtering on the $7.2.8 persisted baseline, persistent state unmoved on both sides, budget guarantee preserved); the chain-framed default lossless keyframe elects skip (encode_keyframe_lossless_elect_skip, two-pass token-cache mirror of the lossy election: all-zero-WHT MIs = exact DC prediction code skip=1, strict rate win at byte-exact lossless reconstruction); classic _error_resilient entries keep their staged-fixture-pinned non-electing writers; pinned by chain-framing header sweeps, dual-budget delta sweeps, flat-strict-win + noise-byte-identical keyframe pins, and end-to-end lossless round-trips
- framework registry integration - Vp9Decoder/Vp9Encoder + make_decoder/make_encoder, the registry Encoder riding the $7.2.6 chained default - register() installs a decode+encode registration (lossy+lossless, nine $7.2 matrix pixel formats, VP90/VP09/V_VP9 tag claims, q/lossless encoder options schema); Encoder packet bytes pinned byte-identical to the public batch entries at 4:2:0/4:4:4/HBD/lossless; Decoder is the new incremental Vp9SequenceDecoder (decode_vp9_sequence is now a thin loop over it, 43-fixture corpus-pinned) with per-packet Annex B split so superframes/hidden alt-refs/show_existing_frame work at the registry surface; chained sequence engines gain stateful push forms (LossyGopEncoder/LosslessGopEncoder420, batch entries thin loops, staged-fixture identity pins unchanged); whole-corpus registry sweep + stride/reset/pts/keyframe-flag/rejection tests; fuzz lockfile re-pinned to published core 0.1.34
- chained-as-default - the $7.2.6 chain framing becomes the public GOP path - encode_vp9_lossless_sequence / encode_vp9_lossy_sequence now emit shown non-error-resilient P-frames (decode-side UsePrevFrameMvs derivation = 1, prev-frame motion field threaded into every $6.5 predictor derivation, [LAST, ALTREF] compound election live in the ordinary shown GOP, r441 keyframe-skip + $6.2.8 delta elections on the lossy default with the $7.2.8 persistent baseline); the classic framing becomes the explicit opt-out (_error_resilient entries, bytes FROZEN as the exact pre-445 output - the staged odd-dims-59x37 / lossy-filtered-gop fixtures pin them and their builders now name the opt-out); _chained entries stay as byte-identical aliases; byte-stability contract documented on every entry; pinned by chain-framing header sweeps, alias identity, opt-out ER sweeps, dual-framing lossless byte-exactness, and the unchanged staged-fixture identity tests
- README refresh for round 441 - lossy format matrix complete (keyframes + chain-framed sequences at profiles 1/2/3, 10/12-bit, 4:4:4/4:2:2, all black-box byte-exact), keyframe skip election + $6.2.8 loop-filter delta election with $7.2.8 persistence threading, three fixture packages built/verified/wired awaiting staging, encode_lossy_matrix fuzz target, 1230+ tests
- encode_lossy_matrix fuzz target + in-CI deterministic smoke - third oracle-carrying harness: fuzz-derived (format over all seven public-entry $7.2 formats, w/h 1..=64, base_q_idx, cycled bit-depth-masked content) through the matching matrix keyframe entry with the stream-the-encoder-emitted-MUST-decode oracle (full $8.1 chain incl. elected $8.8 filter + skip-elected leaves); 28-case LCG-deterministic smoke of the same body runs in standard CI; fuzz workflow header comment refreshed from the stale two-target roster to the actual seven
- three round-441 fixture packages built + wired (staging pending) - lossy-444-gop (first self-encoded non-4:2:0 lossy stream, profile-1 chain framing), lossy-hbd10-gop (first self-encoded HBD lossy stream, profile 2 10-bit), lossy-lf-deltas-gop (first stream with a loop_filter_delta_update=1 frame: mode-delta update mid-GOP, a later frame filters on the $7.2.8 persisted value update-free, so the byte-exact sweep pins the persistence fold); deterministic builders + staging generator (OXIDEAV_VP9_STAGE_DIR), behavior pins, docs-gated staged-bytes identity, presence-gated corpus-sweep entries, and the update-then-persist header-shape regeneration guard; each package locally verified byte-exact between the black-box reference decode and this crate's own decode
- loop-filter delta election on the chain framing - elect_lf_deltas runs bounded coordinate descent (6 axes x <=11 candidates, full $8.8 replays) over the $6.2.8/$8.8.1 ref_deltas[4] + mode_deltas[2] after the (level, sharpness) election, accepting only strict SSE wins since a moved slot costs 1+7 bits; the writer codes exactly the slots that moved off the $7.2.8 persistent baseline and threads that baseline across the chain (LfDeltaState - keyframe/ER resets per $7.2, coded updates persist), with elect_filter_params_at/filter_reconstruction_with_deltas taking the resolved arrays; measured: mixed static/moving probe elects LAST +16 / ZEROMV-class -16 (SSE 350803->349178), public chained GOP codes mode_deltas[0]=+8 mid-GOP with the successor frame filtering on the persisted value update-free; pinned by a decoder-mirror at hand-coded deltas PLUS a no-update successor through decode_vp9_sequence (a $7.2.8 model mismatch desyncs), election never-regress/strict-win/determinism properties, and black-box byte-exact validation of the delta-electing GOP incl. persistence; classic paths byte-stable
- keyframe skip election - all-zero-residual leaves code skip=1 ($6.4.2 drops the residual syntax; a non-skip all-zero block still pays the $6.4.24 EOB token per coded block), a strict rate win at bit-exact identical reconstruction since $8.6.2 adds the zero residual either way and the keyframe's $6.4.6 read_tx_size(1) keeps coding the planned transform (unlike the inter !skip gate) - two-pass: the decoder-mirror encode caches every block's tokens + folds per-leaf all-zero flags, elected leaves flip in a second plan and the frame re-assembles draining the cache; wired into the standalone lossy keyframe APIs (all formats) + chain-framing sequences, classic paths byte-stable (staged-fixture pins green); measured 59->36 B (-39%) on a flat 256x192 frame, 704/768 MIs elected; pinned by identical-recon/strict-shrink/mirror/dense-noop/chained-vs-classic tests + black-box byte-exact skip-elected stream
- factor the sequence-matrix test's encoder-callback type into a type alias (clippy type_complexity on the new integration suite)
- lossy sequence encoding across the full $7.2 format matrix - encode_vp9_lossy_sequence_444/_422/_hbd/_hbd_422 on the $7.2.6 chain framing: the two 4:2:0 GOP bodies collapse into one format-generic encode_sequence_lossy_planes core (chained flag selects the framing, lossless_pframe_header_fmt threads the $6.2 format through every chroma/quantizer/$8.5.2 derivation), prev-MV modeling + compound election + per-frame $8.8 filter election live at every format; classic + chained 4:2:0 paths are byte-identical wrappers (staged lossy-filtered-gop identity green); pinned by a 5-format translating-GOP sweep through decode_vp9_sequence with drift-catching distortion bounds + determinism, and black-box validation: all five GOP streams byte-exact through the reference decoder
- lossy keyframe encoding across the full $7.2 format matrix - encode_vp9_lossy_444/_422 (8-bit profile 1) + encode_vp9_lossy_hbd/_hbd_422 (10/12-bit profiles 2/3): LossyFormat derives the $7.2 profile from the depth/subsampling pair and the $6.2.2 color_config plumbing + plane unpacking is the only new surface (planner, decoder-mirror tree encoder, $8.8 election were already format-generic); pinned by a 9-format decoder-mirror sweep incl. 4:4:0 and partial-MI geometries, per-depth distortion-regime bounds, rejection sweeps, and black-box validation (all nine matrix streams byte-exact through the reference decoder via the env-gated dump harness); 4:2:0 paths are byte-identical wrappers, staged-fixture identity tests green
- README refresh for round 434 - tile-rows fixture consumed (43/43 corpus, ledger closed), multi-tile tree assemblers, $7.2.6 UsePrevFrameMvs writer model + chained lossless/lossy sequence encoders (compound live in shown GOPs), chained-sequence fuzz target, 1210+ unit tests
- encode_vp9_lossy_sequence_chained - the lossy GOP on the $7.2.6 chain model with compound LIVE in ordinary shown GOPs: encode_pframe_lossy_tree_motion_with_state gains prev_frame_mvs, feeding the previous frame's $6.4.4 motion field into every $6.5 predictor derivation of the search (leaf candidate evaluation, compound second-list re-snap, NEARESTMV/NEARMV mode mapping, sub-8x8 cell walk) plus the block writer; a non-error-resilient frame keeps its CODED sign biases, so the asymmetric-ALTREF bias that was dead under $7.2 setup_past_independence on the error-resilient chain now genuinely admits [LAST, ALTREF] - the r418 hidden-predecessor restriction dissolves, pinned by a cross-fade-midpoint GOP electing compound leaves on the writer's own per-MI state with every frame shown, decoding midpoint-accurate; classic lossy/rc paths pass no prev field and stay byte-identical, staged-fixture identity tests green
- encode_chained_sequence fuzz target + in-CI deterministic smoke - second oracle-carrying harness: fuzz-derived (w,h 1..=48, 2..=4 frames, cycled shifted content) through encode_vp9_lossless_sequence_chained -> decode_vp9_sequence with the FULL lossless byte-exact oracle (stronger than must-decode: a prev-field model mismatch desyncs the $6.5 predictors and surfaces as byte divergence); 24-case LCG-deterministic smoke of the same body runs in standard CI across arbitrary partial-MI geometries; fuzz harness builds clean against the new API
- encode_vp9_lossless_sequence_chained - lossless video on non-error-resilient chain framing, the first production consumer of the $7.2.6 UsePrevFrameMvs writer model: shown non-ER P-frames thread each frame's $6.4.4 write-back into BOTH the next frame's motion-search predictor derivation and its block writer (encode_pframe_lossless_motion_prev; PrevMotionField::after_intra_frame pinned equal to the keyframe assembler's actual state); persistent motion the spatial neighbours mispredict codes NEARESTMV/NEARMV via the $6.5.10 prev candidate instead of NEWMV diffs - 1829 B vs 1845 B P-frame total on a 64x128 banded-motion probe (velocities +2/-2/+4/-4 per 8px band), deterministic and strict, both chains byte-exact; classic paths byte-identical (wrappers over the new _prev/_with_state internals), every staged-fixture identity test still green
- $7.2.6 UsePrevFrameMvs writer model - previous-frame-MV modeling closes the r418 milestone: InterFrameTreePlan::prev_frame_mvs carries the previous frame's $6.4.4 RefFrames/Mvs write-back (the _with_state assemblers' own product) into the $6.5.10 candidate scan via the shared FrameStateMvSource, making non-error-resilient SHOWN P-frame chains - and compound WITHOUT a hidden/intra predecessor - codeable; coherence validated at plan level (prev on ER header / prev+absent contradiction / mis-sized arrays rejected) and block level (use flag must match field presence); pinned by a NEARMV vector reachable ONLY through the prev-frame pass (same plan without the field is Unsupported), sample-identity vs an error-resilient NEWMV twin through the decoder's real $7.2.6 derivation, and a shown-chain compound frame whose every ZEROMV sample equals the independent Round2(LAST+ALTREF,1) average
- multi-tile frame writers - the tree assemblers accept any $6.2.13 tiling, mirroring the $6.4 decode_tiles() row-major walk (per-tile $9.2 coder brackets, f(32) tile_size prefixes on all but the last tile, above-context strips carrying across tiles with per-tile-row left resets incl. each tile's first row, $6.5 scans clamped to the tile's MiColStart/MiColEnd, AvailL = MiCol > MiColStart at column edges); pinned by reconstruction-identity across row splits at the staged fixture's 2col x 4row tiling, a degenerate empty-tile-row geometry, an all-inter tiled P-frame equal to its single-tile assembly with tiling-invariant per-MI write-back, a pinned reconstruction DIFFERENCE across a column split (intra AvailL vanishes exactly where the decoder's does), and the $6.4.1 tile-size walk consuming the frame exactly
- consume staged tiles-2col-4row-inter fixture - tile ROWS corpus-validated, 43/43 byte-exact with no code change (the $6.4 tile-row walk was already correct); presence-gated corpus-sweep wiring + round-434 flags pin (tile_rows_log2=2 AND tile_cols_log2=1 on both frames so a regenerated stream can't drop the row split); encoder-tooling-gap ledger closed (the black-box encoder clamps tile rows to 0 above one thread - threading interaction, not a missing feature); README ledger + stale tooling-gap notes refreshed
- README refresh for round 420 - encode-side $8.8 loop filter with per-frame level/sharpness election, filtered reference chains, A/B evidence (level 49, -7.6% GOP SSE at identical rate), lossy-filtered-gop corpus extension awaiting docs staging, oracle-carrying lossy-keyframe fuzz target, 1055+ unit tests
- encode_lossy_keyframe fuzz target - the first oracle-carrying harness: fuzz-derived (w, h, q, cycled content) through encode_vp9_lossy -> decode_vp9 with a stream-the-encoder-emitted-MUST-decode oracle (the self-encoded frame runs the full $8.1 chain incl. the elected $8.8 filter); 300-case deterministic smoke of the body passed locally across random partial-MI geometries
- loop_filter_sharpness election + the standalone lossy keyframe API elects - elect_filter_params runs a bounded two-stage search over both free $6.2.8 axes (64-level sweep at the header's sharpness, then the 0..=7 sharpness sweep at the winning level; the $8.8.4 Clip3(1, 9 - sharpness, lvl >> shift) limit trade moves only on a strict SSE win), both sequence encoders code the elected pair, and encode_keyframe_lossy_420 (public encode_vp9_lossy) closes out through the same election - a standalone keyframe's decoded output IS its filtered recon, so the election lifts display quality rate-free (72x56 partial-MI probe elects level 21, byte-exact through the black-box reference decoder); encode-side sharpness pinned decoder-mirror sample-exact at sharpness 0/3/7 + stage-2 never-regress pin
- filtered-GOP A/B pin + self-encoded lossy-filtered-gop fixture - the election's evidence test-pinned (keyframe elects level 49, GOP SSE 85340 -> 78850 at an identical 443 B total rate vs filtering forced off); build_lossy_filtered_gop_stream emits the corpus's first stream with encoder-elected non-zero loop_filter_levels (64x64 x4 via the public lossy sequence API, levels 19/27/19/24), byte-deterministic with staging generator + docs-gated staged-bytes identity + presence-gated corpus-sweep/flags-pin wiring; black-box reference decode verified byte-exact against the crate's own decode for the staged package plus a 76x52 partial-MI fixed-q GOP and a rate-controlled GOP
- encode-side $8.8 loop filter + per-frame filter-level election - assemblers gain _with_state variants returning the $6.4.4 Vp9FrameState per-MI arrays (the $8.8.2/$8.8.4 input, bit-identical to the decoder's); recon_filter replays $8.1 step 2 / $8.8 on the encoder's ReconState and elects loop_filter_level by full 0..=63 SSE-vs-source sweep (fixed-width $6.2.8 field - rate-free); the lossy sequence encoders (fixed-q + rc) close out every frame through the election and thread FILTERED reconstructions as references, mirroring the $8.10 post-filter store; decoder-mirror pinned sample-exact on all planes for intra + inter delta paths at multiple levels, election properties pinned, shared $7.2 delta-resolution helper deduplicated out of decode_frame
- README refresh for round 418 - 41/41 corpus, temporal-seg writer arm closed, sub-8x8 + compound election, $7.2 sign-bias finding
- $7.2 setup_past_independence sign-bias + PrevSegmentIds resets - error-resilient frames zero their effective ref_frame_sign_bias (compound uncodeable, no $6.5 sign flips) and clear the $6.4.14 predictor map; decoder applies both, writer derives all bias-dependent state from effective biases and rejects ER+compound / ER+temporal-seg; hidden inter frames + prev_frame_mvs_absent enable the valid non-ER compound shape; lossy-compound-elected rebuilt valid (black-box divergence found and closed), 41/41 corpus
- self-encoded lossy-sub8x8-elected stream + 40/40 corpus - the partition search's own sub-8x8 election corpus-pinned (VERT/HORZ/SPLIT leaves, per-cell NEWMV, exact prediction + skip); byte-exact vs black-box reference decode, flags pin, docs-gated staged-bytes identity
- sub-8x8 election in the lossy partition search - per-8x8-cell 4x4 quadrant probes elect VERT/HORZ/SPLIT below-8x8 leaves where divergent motion beats the single-vector SAD by a per-coded-vector margin; elected leaves code the $6.4.16 per-cell walk (snapped NEWMV/ZEROMV over LAST) with decoder-mirror sub-8x8 prediction + TX_4X4 skip/SSE-guard election; A/B pin: 56 B / SSE 0 vs 147 B / SSE 957 on opposing quadrant motion
- self-encoded temporal-seg-predicted stream + 39/39 corpus - hand-planned $6.4.12 seg_id_predicted/tree-escape placement over a visible SEG_LVL_REF_FRAME=GOLDEN band shifting across two temporal-update P-frames; byte-exact vs black-box reference decode, flags pin, docs-gated staged-bytes identity
- $6.4.12 temporal-predicted segment-id writer branch - seg_id_predicted against the $6.4.14 spatial-min predictor over PrevSegmentIds (flag=1 iff planned id == predictor, $6.4.7 tree escape otherwise) + trailing ctx-strip write-back via a shared SegPredContextState::write_back; tree assembler threads prev map + $7.4.1/$7.4.2 strip resets; round-trip pinned through the real $6.4.12 path-4 decode walk
- sub-8x8 chroma-geometry + HBD matrix closed - 4:2:2 and 4:4:0 sub-8x8 P-frames (two-cell chroma MV averaging, the third $8.5.2 averaging arm) and a 10-bit profile-2 sub-8x8 P-frame (HBD convolution clamps + WHT residual) all byte-exact end-to-end
- compound + 4:4:4 sub-8x8 verified end-to-end - lossless layout encoder gains an optional ALTREF second reference (compound [LAST,ALTREF] leaves incl. per-blockIdx sub-8x8 Round2 averaging, reference_mode=SELECT); byte-exact pins for compound sub-8x8 (two-list NEWMV + compound NEARESTMV seeds, ALTREF from a hidden intra-only slot), 4:4:4 sub-8x8 (per-cell chroma blockIdx vectors, no averaging), and switchable interp_filter on sub-8x8 blocks
- self-encoded render-size stream + 38/38 corpus - render_and_frame_size_different=1 on every frame across all three $6.2.3 render_size() arms (keyframe / intra-only / frame_size_with_refs); sub8x8-inter-mvs + render-size-128x72 join the whole-corpus byte-exact sweep with round-415 flags pin + docs-gated staged-bytes identity tests; README ledger: tile rows now the only fixture-less axis
- lossless layout P-frame encoder with sub-8x8 leaves - decoder-mirror per-blockIdx $8.5.2 prediction (averaged chroma vectors included) + $8.7.2 WHT residual over caller-chosen $6.4.3 layouts; self-encoded sub8x8-inter-mvs stream (six sub-8x8 nodes: 4x4/8x4/4x8, per-cell NEWMV/NEARESTMV/NEARMV/ZEROMV, integer + quarter-pel MVs) decodes byte-exact against its lossless targets
- sub-8x8 inter writer branches - $6.4.16 per-(idy,idx) walk through write_inter_block (per-cell inter_mode + $6.5.14 append_sub8x8_mvs predictor rewrite + $6.4.18 assign_mv, BlockMvs replication) and InterTreeLeaf::sub through the tree assembler; 4x4/4x8/8x4 leaves decode end-to-end incl. non-skip $6.4.21 residual at the 8x8 grid
- mark internal test-only public surface #[doc(hidden)]
- README - 36/36 corpus; sharpness + seg-feature axes closed by self-encoding; render-size remains the only fixture-less signalling axis
- self-encoded seg-features stream - SEG_LVL_SKIP/REF_FRAME/ALT_L + nonzero sharpness, byte-exact vs black-box reference decode (36/36 corpus); level-0 copy frame pins post-$8.8 reference stores
- segment-feature-aware inter block writer - SEG_LVL_SKIP / SEG_LVL_REF_FRAME no-bits arms + per-leaf segment_id through the inter tree assembler; round-trip pinned through the real $6.4.11 decode walk
- README refresh for round 412 - 35/35 corpus, 4:4:0 + 12-bit-inter matrix, temporal seg-map, intra-only writer branch, $8.8.2 onScreen fix; encoder-tooling-gap ledger (sharpness / render-size / seg ALT_L-SKIP-REF)
- whole-corpus sweep 35/35 byte-exact - round-412 corpus extension x9 (4:4:0, 12-bit inter x2, temporal seg-map prediction, 4 tile columns, BT.709 full-range, RGB inter, odd/partial geometry, intra-only) + per-fixture flags pin
- self-encoded odd-luma stream (59x37, chroma 30x19) - encoder pipelines round to even; lossless GOP with NEWMV motion decodes byte-exact at the odd geometry
- $6.2 intra-only + hidden-inter header-writer branches - keyframe assemblers accept intra-only headers (FrameIsIntra body identity); self-encoded intra-only stream (reset_frame_context=3, show-existing + inter over an intra-only slot) decodes byte-exact against source patterns
- $8.8.2 loop-filter views at the MI-aligned working extent - onScreen tests 8*MiCols/8*MiRows, not the visible crop; partial-MI 58x36 fixtures (420 odd-chroma + 444 regression stream) byte-exact
- README + module-doc refresh for round 409 (24/24 corpus, $8.4 adaptation section, scaled-ref + tile-rows status); drop stale dead_code allows in prob_adapt/mv
- corpus extension x3 - lossless-inter, tiles-2col-inter, hbd-backward-adaptation (24/24 byte-exact; flag-pinning test per class)
- $8.5.2.3 scaled-reference decode corpus-validated - self-encoded mid-GOP size-change stream, 21/21 byte-exact
- $6.1.2 refresh_probs backward adaptation wired - non-frame-parallel streams decode byte-exact (20/20 corpus)
- $9.3.4 non-coefficient counting - every counted element accumulated at its decode site
- uv_mode_probs joins the persisted FrameContext bank ($8.4.4 adapts it; $6.4.15 inter-frame intra blocks read the threaded copy)
- $9.3.4 coefficient counting - counts_token/counts_more_coefs collected per frame, more_coefs special case per errata #249 part 1
- clip $8.5.2 prediction stores at the working extent - frame-edge inter leaves on partial superblocks
- fuzz-found get_uv_tx_size out-of-range lookup on nonconformant chroma geometry
- corpus extension - 4:2:2 inter + intra-blocks-in-inter fixtures byte-exact
- whole-corpus sequence sweep - all 16 fixtures byte-exact through decode_vp9_sequence
- clear() over truncate(0) - CI clippy 1.97 manual_clear
- $8.1 step-2 loop-filter gate (level==0 disables $8.8 entirely) - full 16-fixture corpus byte-exact
- $7.2.10 segmentation-feature + $7.2.8 loop-filter-delta persistence across frames - segments-aq-mode 4/4 byte-exact
- NEARESTMV/NEARMV mode mapping - predictor-equal vectors drop the mv-diff syntax
- README + CHANGELOG - round 391 encoder depth (inter trees, tx selection, sub-pel, multi-ref, compound) + decoder OOM guard
- compound inter encode - [LAST, ALTREF] Round2 average election on the tree encoder
- multi-reference inter encode - per-leaf LAST/GOLDEN election with a long-term keyframe reference
- sub-pel motion search - decoder-mirror $8.5.2 refinement to quarter/eighth-pel
- content-adaptive inter partition tree + per-leaf inter tx selection + RD skip guard
- $6.4.3 inter tree assembler - arbitrary partitions + per-block inter tx selection
- bound decoder allocations by the VP9 level-table max luma picture size
- add CI / crates.io / docs.rs / MIT-license badges
- README + CHANGELOG — round 387 encoder depth (large transforms, tree planner, TX_8X8 P-frames, skip election, rate control)
- per-block skip election for P-frames — static blocks code no residual
- rate control — per-frame quantizer bisection to a byte budget
- lossy P-frames upgrade to inferred TX_8X8 (Allow8x8)
- >4x4 transform lossy encoder + content-adaptive superblock-tree planner
- tree-plan keyframe assembler — arbitrary partitions + per-leaf transform sizes
- general §6.4.3 partition-tree writer — caller-chosen NONE/HORZ/VERT/SPLIT layouts
- forward ADST8/ADST16 + TX_32X32 dqDenom quantization — full-size forward-transform coverage
- README — pixel-accurate encoder (lossless all-profile keyframes, motion-compensated lossless/lossy sequences)
- lossy video sequence encoder — motion-compensated quantized-DCT chain with a bit-exact decoder mirror
- NEWMV integer motion search for the lossless P-frame encoder
- forward ADST4 + intra mode selection for the lossy encoder
- lossy keyframe encoder — quantized DCT residual with a bit-exact decoder mirror
- lossless inter (P-frame) sequence encoder — byte-exact through decode_vp9_sequence
- lossless keyframe encoding across all four VP9 profiles
- lossless pixel-exact keyframe encoder — encode_vp9 round-trips byte-exact
- forward transforms — exact lossless WHT inverse + scaled forward DCT
- README — inter-encode writers + inter frame assembler
- §6.2/§6.3/§6.4 inter frame assembler + public encode_vp9_pframe_sequence
- §6.3 inter compressed-header writer (default-probability path)
- §6.2 inter uncompressed-header writer (non-intra-only branch)
- §6.4.11/§6.4.16 inter block writer (mode-info + MV + residual)
- §6.4.13/§6.4.16/§6.4.17 inter mode-info writers
- §6.4.18-§6.4.20 motion-vector writers (first inter-frame encode leaf)
- AC-residual end-to-end reconstruction pin through the frame assembler
- README + CHANGELOG — document the complete keyframe encoder path
- encoder public-surface integration suite + encode-path fuzz target
- per-block segment_id in the keyframe assembler + segmentation / 10-bit / determinism pins
- non-skip residual end-to-end reconstruction pins + flat-fill invariant
- top-level keyframe frame assembly — encode_vp9 produces a decodable keyframe
- §6.4.4 keyframe intra block writer — inverse of decode_block_intra, round-trip validated
- §6.4.21 residual encode driver — inverse of BlockDecoder::residual, round-trip validated
- §6.4.24 block-level write_tokens driver — inverse of tokens() decode, round-trip validated
- §6.4.3 partition-syntax writer — inverse of decode_partition, round-trip validated
- README — document the encoder-bootstrap bitstream-writer primitives
- §6.4.6 keyframe intra mode-info writer — inverse of the decoders, round-trip validated
- §6.4.24 coefficient-token writer — inverse of the token decode, round-trip validated
- §6.3 compressed-header writer (intra, default-prob path) — round-trip validated
- §6.2 uncompressed-header writer — inverse of the parser, round-trip validated
- §9.2 Boolean range encoder — inverse of the decoder, round-trip validated
- scrub hyphenated algorithm-name forms from test/CHANGELOG prose
- README — document the independent-oracle validation layer + decode-path fuzz/robustness
- pin §8.5.1 intra whole-mode invariants — flat-preservation + Clip1 bound
- pin §9.3.2 coefficient-context neighbour causality across every scan
- complete §8.7 transform cross-validation — inverse DCT closed form + WHT matrix/involution
- independent closed-form cross-validation of the §8.7 inverse DCT + ADST4
- full-pipeline panic-surface fuzz target + decode_robustness pins
- README — §8.4.4 adapt_noncoef_probs completes the §8.4 primitive set
- §8.4.4 adapt_noncoef_probs — non-coefficient probability adaption
- pin corpus divergence profiles as regression boundaries + correct frame-2 diagnosis
- pin segments-aq frames 0-1 byte-exact + sharpen divergence diagnosis
- README + CHANGELOG — round 357 frame-context entropy threading
- §6.4.14/§8.1 PrevSegmentIds only refreshes after an update_map frame
- §6.1.2/§7.2 frame-context entropy threading — load_probs/save_probs across frames
- pin show-existing-frame corpus keyframe byte-exact + document inter divergence
- §8.9 show_existing_frame sources per-slot FrameStore (incl. hidden ARF slots)
- README + CHANGELOG — round 349 §8.4 backward-adaptation primitives + more_coefs docs gap
- §8.4.3 adapt_coef_probs — coefficient backward-adaptation transform
- §8.4.1/§8.4.2 merge_prob + merge_probs backward-adaptation primitives
- validate scaled-reference + compound inter prediction vs spec re-derivation
- Annex B superframe split + four-frame inter sequence byte-exact
- end-to-end inter-frame (P-frame) decode — §6.4.4 decode_block inter arm + decode_vp9_sequence multi-frame driver
- neutralise filter-numbering test comment wording
- README + CHANGELOG — round 339 §8.5.2 MC driver + §8.10 ref buffers + §6.2 inter header + adapters
- inter-frame decode adapters — Vp9FrameState MvCandidateSource + RefBuffers RefPlanes builder
- §6.2 inter (non-intra-only) uncompressed-header parse — frame_size_with_refs + interp filter
- §8.10 reference frame-buffer state — FrameStore slots + update + refIdx resolution
- §8.5.2 inter prediction driver — chain select/clamp/scale/predict into CurrFrame
- §8.5.2.1/§8.5.2.2/§8.5.2.3 motion-vector selection, clamping, and scaling
- §8.5.2.4 block inter prediction — two-pass 8-tap sub-pixel convolution
- §6.4.11 inter_frame_mode_info( ) driver — per-block prelude + §6.4.5 dispatch
- §6.4.16 inter_block_mode_info driver — full per-block inter mode-info decode
- §6.4.17 read_ref_frames( ) driver — single + compound + segment ref-frame resolution
- §9.3.2 comp_mode probability-context derivation
- refresh to current status, drop per-round changelog cruft

### Changed

- **chained-as-default — the §7.2.6 chain framing IS the public GOP path** — [`encode_vp9_lossless_sequence`] and [`encode_vp9_lossy_sequence`] now emit shown **non-error-resilient** P-frames (the decode-side §7.2.6 `UsePrevFrameMvs` derivation is 1; the encoder threads each frame's §6.4.4 motion field into the next frame's §6.5 predictor derivations and block writer), completing the r434 "later milestone": temporally persistent motion codes `NEARESTMV` / `NEARMV` instead of §6.4.20 mv-diff bits, the `[ LAST, ALTREF ]` compound election is live inside the ordinary shown GOP (a non-error-resilient frame keeps its coded sign biases per §7.2 `setup_past_independence( )`), and the round-441 keyframe skip + §6.2.8 loop-filter delta elections run on the default lossy path with the §7.2.8 persistent baseline threaded writer-side. The classic framing becomes the **explicit opt-out** — new [`encode_vp9_lossless_sequence_error_resilient`] / [`encode_vp9_lossy_sequence_error_resilient`] entries code §6.2 `error_resilient_mode = 1` P-frames with the exact **frozen** pre-445 bytes (the staged self-encoded corpus fixtures `odd-dims-59x37` / `lossy-filtered-gop` pin them byte-for-byte; their builders now name the opt-out). The `_chained` entries remain as byte-identical aliases of the defaults. Byte-stability contract documented on every entry: the default entries' bytes changed in this round (framing + elections), the opt-outs are frozen, and every entry point stays byte-deterministic within a crate version — pinned by chain-framing header sweeps on both defaults, alias byte-identity, opt-out `error_resilient_mode = 1` sweeps, lossless byte-exactness on both framings, and the unchanged staged-fixture identity tests (round 445)

### Added

- **4:4:0 framework labels — the core 0.1.35 consumer wave** — the framework now carries the 4:4:0 planar family (`PixelFormat::Yuv440P` / `Yuv440P10Le` / `Yuv440P12Le`, `ssx = 0, ssy = 1`, full-width / half-height chroma), so the last §7.2.2 geometry gets its registry label: the registry Decoder decodes 4:4:0 streams (the staged `profile-1-yuv440-8bit-inter` and the self-encoded `lossy-440-gop` / `lossy-hbd12-440-gop` packages) instead of surfacing `Unsupported` at the frame-conversion boundary, with chroma planes at the label's own `plane_dimensions( )` extent (§8.10 `ceil` on the row axis); new public [`pixel_format_for_triple`]`( BitDepth, ssx, ssy )` is total over the twelve §7.2.2 triples and `Vp9Decoder::pixel_format( )` reports the label of the most recently decoded frame (cleared by `reset( )`); the registry Encoder accepts `Yuv440P*` input (profile 1 at 8-bit, profile 3 at 10/12-bit) over the already subsampling-generic lossy GOP path, byte-identical to [`encode_vp9_lossy_sequence_440`] / [`encode_vp9_lossy_sequence_hbd_440`]; `register( )` advertises the full 4 x 3 = 12 format matrix. Pinned by the corpus sweep (every fixture's decoder label + per-plane extents against the framework geometry, 4:4:0 no longer special-cased) and a new odd-height 8/10/12-bit 4:4:0 registry round-trip (packet bytes, header `ssx`/`ssy`, decoded labels, sample-exact planes) (round 452)

- **intra-only frame emission — `Vp9GopConfig::intra_only_altref`** — each alt-ref group's hidden frame can be coded as a §6.2 **intra-only** frame (`frame_type = NON_KEY`, `show_frame = 0`, `intra_only = 1`, `reset_frame_context = 3`, single-slot `refresh_frame_flags`): a mid-GOP refresh point that cuts the prediction chain without a keyframe in the display stream, surfacing later through its `show_existing_frame` packet. The keyframe planner + tree encoder now accept the §6.2 `FrameIsIntra` predicate (key frame, or hidden intra-only — `mode_info( )` dispatches on `FrameIsIntra`, so both code the identical §6.3/§6.4 intra body; the profile-0 default color config the §6.2 intra-only branch installs matches the 8-bit 4:2:0 entry), and the encoder mirrors the decoder's §7.2 `setup_past_independence( )` on it: the §7.2.8 delta baseline and §7.2.10 feature table restart (the frame codes `update_data = 1`), `PrevSegmentIds` is replaced by the frame's own `update_map = 1` walk (§8.1 step 3 — the next frame predicts its map from it), and the next decoded frame codes with the prev field absent (§7.2.6 (c) and (e)). Pinned by a decoder-mirror with the full segmentation emission stacked on, header pins (re-parsed from the packet bytes: the §6.2 intra-only branch), the config-entry contract, and the stream locally **byte-exact** through the black-box reference decoder; a fifth fixture package `intra-only-emitted-gop` joins the round's staging generator (round 452)

- **five round-452 fixture packages built + wired (staging pending)** — new self-encoded stream classes with no corpus precedent, each generated deterministically through the PUBLIC entries (`stage_round_452_fixtures_when_requested` under `OXIDEAV_VP9_STAGE_DIR`, emitting `input.ivf` + the crate's own decode as `expected.yuv`) and locally verified **byte-exact** against the black-box reference decoder (timestamp passthrough; auto-scale disabled for the resized stream): `altref-pyramid-gop` (the corpus's first ENCODER-MINTED hidden alt-ref + `show_existing_frame` stream — three-slot `[ LAST, GOLDEN, ALTREF ]` election, 3 356 B / 36 864 B), `seg-emitted-full-gop` (all four `SEG_LVL_*` features emitted with fitted tree/pred probabilities, temporal map updates and the persistent feature table — the corpus's `seg-features-*` fixtures are black-box encodes; this one pins the writer side, 1 802 B / 27 648 B), `tiles-2col-encoded-gop` (the first SELF-ENCODED multi-tile-column stream — the §9.2.4 tile-parallel decoder's consumer-side twin, 6 768 B / 73 728 B), `intra-only-emitted-gop` (the first encoder-minted hidden intra-only frames — mid-GOP refresh points shown through `show_existing_frame` — with the full segmentation emission), and `resized-encoded-gop` (the first PIXEL-ACCURATE self-encoded §8.5.2.3 stream — the r409 `scaled-reference` fixture is all-skip ZEROMV, 9 485 B / 50 688 B). In-crate wiring complete: builder byte-determinism pins, the staging generator, and docs-gated staged-bytes + `expected.yuv` identity tests that activate once the packages land in `docs/video/vp9/fixtures/` (round 452)

- **`encode_gop_structures` fuzz target — the ninth harness, over the round-452 write paths** — fuzz-derived [`Vp9GopConfig`] axes (alt-ref pyramid interval 1..=4, all four §6.2.11 segmentation modes, tile rows) over fuzz-derived translating content, plus a §8.5.2.3 resized-sequence arm alternating between a geometry and its half-size twin inside the §5 ratio bounds. The oracle is stream-the-encoder-emitted-MUST-decode, strengthened structurally: the decode must return **exactly the source frame count of shown frames** (hidden alt-refs and `show_existing_frame` packets netting out through the display order) at the declared per-frame sizes — any error or count/size mismatch is an encoder-side §7.2.6 / §6.2.11 / §6.4.14 modeling bug by construction. Fuzz workflow roster comment refreshed (round 452)

- **scaled-reference encode — the encoder mints §8.5.2.3 mid-stream coded-size changes, pixel-accurately** — new [`encode_vp9_lossy_sequence_resized`] (8-bit 4:2:0) codes a keyframe at `sizes[ 0 ]` and one shown P-frame per later frame at its own §6.2.5 explicit size, predicted from the previous frame's §8.10 store through the **§8.5.2.3 scaled sampler** whenever consecutive sizes differ (`xScale = (RefFrameWidth << 14) / FrameWidth`; the underlying `predict_inter_leaf2` is generalised over distinct reference dimensions, equal sizes reducing to the unscaled path bit-for-bit). The partition tree is planned against a *virtual reference* (the whole-frame ZEROMV scaled prediction at the current size); each leaf then elects ZEROMV vs. a log-diamond NEWMV descent (eighth-pel steps 64..1) with **every candidate scored by the decoder's own §8.5.2.3 prediction**, the winner parity-snapped against the §6.5.12 `BestMv` and §6.4.16-mapped to NEARESTMV / NEARMV, followed by the ordinary per-leaf transform-size + skip elections — so the decoder-mirror stays exact across the resize. §7.2.6 (b) modeling (`UsePrevFrameMvs = 0` across a size change) and the §5 scaling bounds (at most 2x downscale / 16x upscale per axis, rejected otherwise) are enforced. This closes the r409 tooling-gap asymmetry: the `scaled-reference` corpus fixture was all-skip ZEROMV self-encoded because no black-box encoder CLI mints such streams — the crate's own encoder now codes *pixel-accurate* residuals over scaled prediction. Pinned by a 4-frame 2x-down / 4/3-up / back-to-full GOP decoding at its declared sizes within the quantizer's PSNR regime, byte-determinism, contract + rejection tests, and the dumped stream locally **byte-exact** through the black-box reference decoder (round 452)

- **tile columns + tile rows on the write side — the encoder now mints the streams the §9.2.4 tile-parallel decoder consumes** — [`Vp9GopConfig`] gains `tile_cols_log2` / `tile_rows_log2` (validated against the §6.2.14 min/max derivation at write time; two columns need a frame ≥ 8 SB64s wide), and the whole structured-GOP pipeline is tile-correct on the encoder side: intra prediction derives §6.4.4 `AvailL = MiCol > MiColStart` (the reconstruction-plane predictor severs the left neighbour at a tile's left edge exactly as the decoder's per-tile walk does; `AvailU` stays frame-level — the above strips carry across tile rows), and every §6.5 candidate scan in the P-frame planner — the leaf evaluation, the compound second-list re-snap, the NEARESTMV / NEARMV mode mapping, and the sub-8x8 cell walk — clamps its column window to the leaf's tile extents via the §6.4 `get_tile_offset( )` bracket (identity on single-tile frames, so every existing entry is byte-unchanged). The tile assemblers (per-tile §9.2 coder brackets, 4-byte size prefixes, per-superblock-row left-context resets including the tile's first row) were already in place from the r448 decode work. Pinned by decoder-mirrors on a 2-tile-column 512-px GOP (alt-ref pyramid framing) and a 2-tile-row GOP stacked with the full segmentation emission, a §9.2.4 **tile-parallel parity** sweep (the self-encoded multi-column stream decodes byte-identically through `decode_vp9_sequence_with` at a 4-thread budget), config-entry contract + rejection tests (narrow frames cannot code 2 columns; `tile_rows_log2 > 2` uncodeable), and both streams locally **byte-exact** through the black-box reference decoder (round 452)

- **§6.2.11 segmentation feature emission — all four `SEG_LVL_*` features on the write side, config-driven** — new [`Vp9GopConfig`] (`#[non_exhaustive]`, `Vp9GopConfig::new( base_q_idx )`) + [`encode_vp9_lossy_sequence_with`] generalise the GOP encoder over `altref_interval` and a [`Vp9Segmentation`] mode: `AdaptiveQuant` (four activity-class segments by per-leaf luma mean-absolute-deviation buckets carrying `SEG_LVL_ALT_Q` deltas `[-16, -6, +4, +12]` around `base_q_idx` — the whole quantization/reconstruction pipeline is per-segment-qindex aware down to `get_dc_quant` / `get_ac_quant` at every trial and replay site — plus a per-frame per-segment `SEG_LVL_ALT_L` election swept by full-§8.8-filter SSE, a moved table paid only on a strict win), `StaticSkip` (leaves whose co-located `LAST` prediction's quantized residual is all zero code on the `SEG_LVL_SKIP` + `SEG_LVL_REF_FRAME = LAST_FRAME` segment — §6.4.8 / §6.4.13 / §6.4.16 / §6.4.17 then read no skip / is_inter / ref_frame / inter_mode syntax and §6.4.21 no residual; the §6.4.16 `MiSize >= BLOCK_8X8` conformance bound is honored by keeping sub-8x8 leaves off the segment), and `Full` (both). Every decoded frame codes `segmentation_update_map = 1` with **per-frame fitted `segmentation_tree_probs`** (a probe encode collects the §9.3 `segment_tree` node counts, the final encode carries the fit; a never-visited node codes the 1-bit `read_prob( )` escape), `segmentation_temporal_update = 1` whenever a §6.4.14 `PrevSegmentIds` predictor exists (fitted `segmentation_pred_prob`), and the **§7.2.10 persistent feature table**: `update_data = 1` only when the elected table moved off the decoder's persisted copy. Keyframes assign activity classes over the planner tree (`intra_segment_id( )` tree writes); P-frames elect per leaf inside the planner. NOTE: §6.2.9 derives `Lossless` from the frame's `base_q_idx` alone — per-segment lossless does not exist in VP9 (a `SEG_LVL_ALT_Q` segment reaching qindex 0 still runs §8.6.2 at `dc_q( 0 )` / `ac_q( 0 )`), documented on the entry. Pinned by decoder-mirrors over all three modes on the pyramid GOP (every shown frame equal to the encoder reconstruction), header pins (temporal_update off exactly on the keyframe, the coded feature table, ≥ 1 update-free frame), coded-map pins (the static half of a half-static scene lands on the skip segment, the keyframe spans ≥ 2 activity classes, tree probs fitted), the config-entry public contract (thin-wrapper byte-identity with the altref entry, PSNR floor, determinism, rejections), and three black-box dump cases (`seg-full` / `seg-aq` / `seg-skip`) — locally **byte-exact** through the black-box reference decoder (round 452)

### Fixed

- **§6.4.14 `PrevSegmentIds` wrongly invalidated by a hidden predecessor** — the decoder gated the whole previous-frame snapshot (motion field AND segment map) on `show_frame == 1` of the preceding decoded frame. That gate belongs to §7.2.6 `UsePrevFrameMvs` condition (c) ONLY: §8.1 step 3 refreshes `PrevSegmentIds` after **every** decoded `update_map = 1` frame, shown or hidden, and no §7.2.6 condition touches it — so a frame coding `segmentation_temporal_update = 1` right after a hidden alt-ref mis-predicted every `seg_id_predicted` block from a zero map (small per-sample drift through the wrong per-segment qindex / filter level). Found by the round-452 segmentation encoder's decoder-mirror (the first in-corpus stream combining a hidden alt-ref with a temporal map update on its successor); the fix threads `prev_shown` through the snapshot for the §7.2.6 gate alone, and the `seg-full` dump case pins the corrected behaviour **byte-exact** against the black-box reference decoder (round 452)

- **alt-ref pyramid GOP encoder — hidden alt-refs, `show_existing_frame`, and a three-slot `[ LAST, GOLDEN, ALTREF ]` election** — new [`encode_vp9_lossy_sequence_altref`] (8-bit 4:2:0) codes groups of `altref_interval` display frames as a **hidden** (`show_frame = 0`) P-frame of the group's last source frame into a free §8.10 slot, then the group's earlier frames as shown P-frames over `ref_frame_idx = [ last, golden, alt ]` with `ref_frame_sign_bias = [ 0, 0, 1 ]` (the alt-ref genuinely lies in the future, so the §6.5 candidate sign flip is the semantically right one), and closes the group with a one-byte §6.2 `show_existing_frame` packet displaying the alt-ref at its display position — the alt-ref slot then becomes `LAST` and the freed slot hosts the next group's alt-ref (the keyframe stays the long-term `GOLDEN`). The inter tree encoder gains a distinct third reference (`encode_pframe_lossy_tree_motion_with_state_alt`): every leaf now sweeps single `LAST` / `GOLDEN` / `ALTREF` (ZEROMV + searched, sub-pel-refined NEWMV each) and the `[ LAST, ALTREF ]` §6.3.18 compound pair over the *true* alt-ref planes; the two-slot entries pass `None` and stay byte-identical (the GOLDEN alias). §7.2.6 modeling follows `compute_image_size( )` to the letter: the frame decoded right after a hidden alt-ref codes with the prev field absent (`show_frame == 0` at the previous invocation), and a `show_existing_frame` packet invokes neither `compute_image_size( )` nor the §6.1.2 `PrevMvs` save, so the frame after it still models the last *decoded* frame's motion field; the §7.2.8 delta baseline persists across every packet. Pinned by a decoder-mirror (every shown frame — the alt-ref surfacing at its `show_existing_frame` position included — equal sample-for-sample to the encoder's reconstruction, packet structure `1 + (interval + 1)·groups`, slot rotation visible in the `frame_to_show_map_idx` bytes, byte-determinism), a cross-fade A/B (the midpoint frame codes under half the two-slot chain's bytes through the future-alt-ref compound), the interval-1 degenerate chain, a rejection sweep, and a `gop-altref-pyramid` black-box dump case — locally **byte-exact** through the black-box reference decoder (run with timestamp passthrough, since the hidden packets carry IVF timestamps) (round 452)

- **tile-parallel decode — the §9.2.4 multi-coder path lands, ExecutionContext-governed** — multi-tile-column frames now decode their tile columns concurrently (one live §9.2 boolean decoder per in-flight tile), with `oxideav_core::ExecutionContext` as the **single threading authority**: the fan-out is `exec.effective_workers( tileCols )`, serial until told otherwise, and never a host query. New surfaces: `decode_vp9_sequence_with( frames, &ExecutionContext )`, `Vp9SequenceDecoder::set_execution_context`, and the framework `Vp9Decoder` now honors the registry `set_execution_context` hook (budget preserved across `reset( )` — stream configuration, not stream state). The parallel unit is the tile **column** (every tile row of it, in row order): VP9 makes columns independent — §6.4.4 `AvailL = MiCol > MiColStart` severs left neighbours, tile boundaries are SB64-aligned so no block or §8.5.1 edge read crosses `MiColEnd` (the `aboveRow` reads are bounded by the block's own width; the above-right extension fires only for a `txSz == 0` block `notOnRight` of its parent — still inside the block), and the §6.5 candidate scans are clamped to the tile window — so each worker decodes its columns into private full-extent state and the disjoint MI column ranges merge back deterministically (`Plane::copy_cols_from`, `Vp9FrameState::merge_cols_from`, `FrameCounts::merge_from` — the latter two exhaustively destructured so a future field cannot silently drop out of the merge; count summation is order-independent, so the §6.1.2 `refresh_probs( )` input is exact). **Output is byte-identical to the serial walk at every budget**: pinned by serial-vs-parallel sample AND §9.3.4-count-bank equality on live-residual 2col x 4row keyframes, an uneven-column split, and NEWMV-straddling tiled P-frames at 2/3/8-thread budgets; a whole-corpus sweep (every staged fixture, 4-thread budget) byte-identical to serial; and a registry-surface parity + reset-persistence sweep over the four staged tile fixtures. Both decode paths run tiles through the one extracted §6.4.2 `decode_one_tile( )` body, so serial and parallel cannot drift. Measured (release, 1080p 4-tile-column black-box-encoded streams, 60 frames): **3.10x at 4 threads / 1.78x at 2 threads** on a coefficient-heavy stream (serial 7.86 s → 2.53 s), 1.31x at 4 threads on an easy low-rate stream (the §8.8 loop-filter + merge stay serial); env-gated `OXIDEAV_VP9_TILE_BENCH_IVF` timing probe committed alongside (asserts byte-identity, prints wall times, never gates CI) (round 448)

- **`decode_tile_parallel_diff` fuzz target — a total differential oracle over the tile-parallel path** — the eighth harness decodes every fuzz input twice (the serial walk vs the 4-thread tile-column fan-out) and requires the identical outcome: byte-for-byte equal shown frames on `Ok`, the equal error value on `Err` (tiles are independent, so the failing-tile set is schedule-invariant and the parallel path surfaces the lowest raster-order tile error — the one serial hits first), and any `Ok`/`Err` split is a bug by construction. Single-column inputs pin the `effective_workers` clamp; `tile_cols_log2 > 0` headers drive the real fan-out, worker chunking, and column-range merges. Fuzz workflow roster comment refreshed (round 448)

- **4:4:0 public encoder entries — the last §7.2.2 geometry gets its dedicated surface** — new `encode_vp9_lossy_440` / `encode_vp9_lossy_hbd_440` keyframe entries and `encode_vp9_lossy_sequence_440` / `encode_vp9_lossy_sequence_hbd_440` chain-framed sequence entries cover `subsampling_x = 0, subsampling_y = 1` (profile 1 at 8-bit, profile 3 at 10/12-bit; chroma planes `w × ceil(h/2)`; decode-side the §8.5.2.1 chroma MV derivation rounds only the row component) — thin public wrappers over the already-subsampling-generic lossy pipeline the 9-format decoder-mirror sweep has pinned since round 441. Public-contract tests (coded-format assertions, §8.10 chroma extents, distortion regime, byte-determinism, no-drift 4-frame GOPs at 8-bit and 12-bit, rejection sweep) plus four new black-box dump cases (`lossy-440-8bit` / `lossy-440-12bit` keyframes, `gop-440-8bit` / `gop-440-12bit` chained GOPs); local sweep: all **23 dumped streams decode byte-exact** through the black-box reference decoder against the crate's own decode. The framework registry surface is unchanged — the framework has no 4:4:0 pixel-format label, so the registry Decoder keeps its explicit `Unsupported` at the frame-conversion boundary and the direct crate APIs carry the geometry (round 448)

- **two round-448 fixture packages built + wired (staging pending)** — `lossy-440-gop` (the corpus's first **self-encoded** 4:4:0 stream, profile 1, via `encode_vp9_lossy_sequence_440`; the staged `profile-1-yuv440-8bit-inter` covers the geometry as a black-box encode, this one pins the writer side) and `lossy-hbd12-440-gop` (profile 3, 12-bit, 4:4:0 — the only §7.2 format-matrix corner with **no corpus fixture at all**, via `encode_vp9_lossy_sequence_hbd_440`). Each package is generated deterministically (`stage_round_448_fixtures_when_requested` under `OXIDEAV_VP9_STAGE_DIR`, emitting `input.ivf` plus the crate decode in the corpus `expected.yuv` packing) and locally verified **byte-exact** between the black-box reference decode and this crate's own `decode_vp9_sequence` output (24 576 / 49 152 bytes); in-crate wiring is complete — shape pins (profile / bit-depth / `ssx = 0, ssy = 1` geometry, chain-framing headers, byte-determinism), docs-gated staged-bytes identity, presence-gated whole-corpus sweep entries, and a header-flags pin so a regenerated stream cannot silently flip to a covered geometry (round 448)

- **black-box dump harness extended to the round-445 default paths** — `dump_matrix_streams_for_black_box_validation` (env-gated, `OXIDEAV_VP9_MATRIX_DUMP_DIR`) gains three GOP cases riding the promoted defaults: `gop-420-8bit-default` (the default lossy sequence entry), `gop-lossless-chained` (the default lossless entry — chain framing + skip-elected keyframe), and `gop-420-8bit-rc` (the rate-controlled chain). Local run: all **19 dumped streams — the 10 keyframe matrix formats and all 9 GOP classes — decode byte-exact** through the black-box reference decoder against the crate's own decode (round 445)

- **three round-445 fixture packages built + wired (staging pending)** — new black-box byte-exact stream classes on the round-445 **chained defaults**: `lossless-chained-gop` (the corpus's first chain-framed LOSSLESS stream — §7.2.6 `UsePrevFrameMvs == 1` over §8.7.2 WHT residuals — and its first skip-elected lossless keyframe, through the now-default `encode_vp9_lossless_sequence`), `lossy-hbd12-422-gop` (the first self-encoded stream at the §7.2 matrix's deepest corner: profile 3, 12-bit, 4:2:2 — CAT6 18-bit tokens through the whole chained lossy pipeline, via `encode_vp9_lossy_sequence_hbd_422`), and `lossy-rc-gop` (the corpus's first RATE-CONTROLLED stream: per-frame bisected `base_q_idx` on the chain framing with the budget-guarded §6.2.8 delta election, via `encode_vp9_lossy_sequence_rc`). Each package is generated deterministically (`stage_round_445_fixtures_when_requested` under `OXIDEAV_VP9_STAGE_DIR`, which also emits the crate's own decode in the corpus `expected.yuv` packing for the black-box compare) and locally verified **byte-exact** between the black-box reference decode and this crate's own `decode_vp9_sequence` output (18 432 / 49 152 / 18 432 bytes); in-crate wiring is complete — shape pins (chain-framing headers, skip-elected-keyframe strict-shrink, profile-3/12-bit/4:2:2 geometry, per-frame budget), docs-gated staged-bytes identity, and presence-gated whole-corpus sweep entries (round 445)

- **round-441 elections threaded onto every chained public entry** — (1) the **rate-controlled chain** (`encode_vp9_lossy_sequence_rc`) rides the §7.2.6 chain framing: shown non-error-resilient P-frames with prev-frame-MV modeling (the keyframe's §6.4.4 field — invariant under the filter re-encodes — seeds the model), the keyframe **skip election** inside the per-frame quantizer bisection (a strict rate win, so the fitted `base_q_idx` can only improve), and the §6.2.8 **delta election under the byte budget**: a moved slot codes 1 + 7 §6.2.8 update bits, so `finish_frame_with_filter_deltas_budget` falls back to the update-free frame whenever the update would overflow `target_bytes_per_frame` — the fallback still filters on the §7.2.8 *persisted* baseline exactly as the decoder's fold does, its length equals the fitted trial's (level / sharpness are fixed-width), and the persistent state stays unmoved on both sides; budget compliance, chain-framing headers, delta-content dual-budget sweeps, and determinism are pinned. (2) The **chain-framed default lossless keyframe elects skip** (`encode_keyframe_lossless_elect_skip`, two-pass token-cache mirror of the lossy election): an MI whose entire WHT residual is zero — exact §8.5.1 DC prediction, since the §8.7.2 WHT is invertible — codes `skip = 1`, a strict rate win at an identical (still byte-exact lossless) reconstruction; flat content shrinks strictly, noise is byte-identical (no elected MI), and the classic `_error_resilient` entries keep the non-electing writer (staged-fixture-pinned bytes). LF-delta election stays inapplicable at lossless (level 0 codes no filtering per §8.1 step 2) (round 445)

- **framework registry integration — `Vp9Decoder` / `Vp9Encoder` + `make_decoder` / `make_encoder`, the Encoder riding the chained default** — `register( )` stops being a no-op: it installs a decode+encode video registration (lossy + lossless, the nine §7.2 format-matrix pixel formats, wire-tag claims `VP90` / `VP09` / `V_VP9`) with both factory paths of the dual-API convention. The **registry Encoder rides the §7.2.6 chain-framed default GOP path** — packet bytes are **byte-identical** to the matching public batch entry (`encode_vp9_lossy_sequence`, `encode_vp9_lossless_sequence` under `lossless=true`, and the format-matrix variants at 10/12-bit and 4:4:4/4:2:2), pinned per-packet; options are `q` (§7.2.9 `base_q_idx`, 1..=255) and `lossless` (8-bit 4:2:0 only — the lossless GOP path's format). The **registry Decoder is the new incremental [`Vp9SequenceDecoder`]** — the stateful form of `decode_vp9_sequence` (that function is now a thin loop over it, corpus-pinned byte-exact), owning the §8.10 reference buffers + `FrameStore[ ]`, the §6.5 previous-frame motion field, the §6.1.2/§7.2 `FrameContext[ 4 ]` banks with §8.4 backward adaptation, and the §7.2.8/§7.2.10 persistent header state — with the §B.2 Annex B split applied per packet, so superframes / hidden alt-refs / `show_existing_frame` work at the registry surface. Under the hood the chained sequence engines gained stateful push forms (`LossyGopEncoder` / `LosslessGopEncoder420`; the batch entries are thin loops over them, byte-for-byte — the staged r441 fixture identity tests pin it). Registry coverage: a whole-corpus packet-by-packet sweep equal to the batch decode (43 fixtures; the 4:4:0 stream asserts its no-framework-label `Unsupported` surface), byte-identity pins against four batch entries, stride-padded input de-striding, `reset( )` fresh-stream semantics, pts passthrough + keyframe packet flags, and a parameter-rejection sweep (round 445)

- **`encode_lossy_matrix` fuzz target + in-CI deterministic smoke** — a third oracle-carrying harness: fuzz-derived `(format selector over all seven public-entry §7.2 formats, width/height 1..=64, base_q_idx, cycled bit-depth-masked content)` runs the matching matrix keyframe entry (`encode_vp9_lossy` / `_444` / `_422` / `_hbd` / `_hbd_422`) with the stream-the-encoder-emitted-MUST-decode oracle (the self-encoded frame runs the full §8.1 chain — elected §8.8 filter and skip-elected leaves included). A 28-case LCG-deterministic smoke of the same body (`lossy_matrix_smoke_over_random_geometries`) runs in standard CI; the fuzz workflow's stale two-target header comment is refreshed to the actual seven-target roster (round 441)

- **three round-441 fixture packages built + wired (staging pending)** — `lossy-444-gop` (the corpus's first self-encoded non-4:2:0 lossy stream: profile 1 chain framing through the public `encode_vp9_lossy_sequence_444`), `lossy-hbd10-gop` (the first self-encoded high-bit-depth lossy stream: profile 2, 10-bit), and `lossy-lf-deltas-gop` (the first stream with a `loop_filter_delta_update = 1` frame: the delta election codes a mode-delta update mid-GOP and a later frame filters on the §7.2.8 **persisted** value update-free, so the byte-exact sweep pins the persistence fold against the reference decode). Each package (input.ivf + black-box expected.yuv) is generated deterministically (`stage_round_441_fixtures_when_requested` under `OXIDEAV_VP9_STAGE_DIR`) and locally verified **byte-exact** between the reference decoder and this crate's own decode; in-crate wiring is complete — behavior pins (profile/format headers, update-then-persist shape), docs-gated staged-bytes identity, presence-gated corpus-sweep entries, and the `round_441_lf_deltas_fixture_flags_pin_update_then_persist` regeneration guard (round 441)

- **loop-filter delta election** — the chain-framing sequence encoders elect the six §6.2.8 / §8.8.1 delta axes (`loop_filter_ref_deltas[ 4 ]`: INTRA / LAST / GOLDEN / ALTREF; `loop_filter_mode_deltas[ 2 ]`: `ZEROMV` class vs other inter modes) on every P-frame, after the `(level, sharpness)` election: §8.8.1 derives each block's strength as `lvlSeg + (ref_deltas[ ref ] << nShift) + (mode_deltas[ mode ] << nShift)`, so mixed content whose block classes want *different* strengths — static `ZEROMV` regions any smoothing degrades next to moving `NEWMV` regions the filter helps — reaches per-class strengths the single frame level cannot express. Bounded coordinate descent (6 axes x ≤11 candidates, each a full §8.8 replay) accepting only **strict SSE wins**, because unlike level/sharpness a moved slot costs rate (a §6.2.8 update is 1 + 7 bits); only slots that moved off the §7.2.8 persistent baseline are coded, and the writer threads that baseline across the chain exactly as the decoder's persistent fold does (`LfDeltaState`: keyframes reset it per §7.2 `setup_past_independence( )`, coded updates persist to every later frame until the next update). Measured on a mixed static/moving probe at `q = 170`, level 32: the election moves `ref_deltas[ LAST ]` 0 → +16 and `mode_deltas[ ZEROMV ]` 0 → −16, SSE 350803 → 349178; through the public chained GOP a mid-GOP frame codes `mode_deltas[ 0 ] = +8` and the following frame codes **no** update while filtering with the persisted value. Pinned by a decoder-mirror test at hand-coded deltas *plus* a no-update successor frame (sample-exact through `decode_vp9_sequence` — any §7.2.8 model mismatch desyncs), never-regress/strict-win/determinism election properties, and **black-box validation** of the delta-electing GOP (byte-exact through the reference decoder, persistence included). Classic-framing paths keep their exact historical bytes; per-segment `SEG_LVL_ALT_L` election stays out of scope while the lossy encoders code single-segment frames (round 441)

- **keyframe skip election** — the r434 "later milestone" closes: `encode_keyframe_lossy_tree_elect_skip_with_state` flips every leaf whose entire quantized residual (all coded blocks, all three planes) is zero to `skip = 1`. §6.4.2: a skip block codes no `residual( )` syntax at all, while a non-skip all-zero block still pays the §6.4.24 EOB-at-zero token per coded block — so the election is a **strict rate win at bit-exact identical reconstruction** (§8.6.2 adds the zero residual either way, and — unlike the inter §6.4.11 `read_tx_size( !skip || !is_inter )` gate — the keyframe's §6.4.6 `intra_frame_mode_info( )` calls `read_tx_size( 1 )`, so the planned transform and its §8.5.1 prediction walk are untouched). Wired into the standalone lossy keyframe APIs (all formats — `encode_vp9_lossy` included) and the **chain-framing** sequence encoders; the classic-framing sequence paths keep their exact historical bytes (the staged `lossy-filtered-gop` package pins them). Measured: a flat 256x192 keyframe drops 59 → 36 bytes (−39%, 704/768 MIs elected) and a half-flat 64x48 probe 675 → 673 with the flat half elected — never larger, pinned by identical-reconstruction + strict-shrink + decoder-mirror + both-streams-decode-identically tests, a dense-content no-op pin (no elected leaf ⇒ byte-identical), a chained-vs-classic keyframe rate pin, and black-box validation of a skip-elected stream (byte-exact through the reference decoder) (round 441)

- **lossy sequence encoding across the full §7.2 format matrix** — [`encode_vp9_lossy_sequence_444`] / [`encode_vp9_lossy_sequence_422`] (8-bit profile 1) and [`encode_vp9_lossy_sequence_hbd`] / [`encode_vp9_lossy_sequence_hbd_422`] (10/12-bit profiles 2/3) bring the whole lossy GOP pipeline — content-adaptive keyframe tree, per-block inter tx selection, quarter/eighth-pel motion search, LAST/GOLDEN election, per-leaf skip election, per-frame §8.8 `(level, sharpness)` filter election with filtered reference chaining — to every §7.2.2 format, on the §7.2.6 **chain framing** (shown non-error-resilient P-frames: prev-MV modeling and the `[ LAST, ALTREF ]` compound election live at every format). Internally the two 4:2:0 sequence bodies collapse into one format-generic `encode_sequence_lossy_planes` core (`chained` selects the framing; `lossless_pframe_header_fmt` carries the §6.2 format so every chroma-geometry / quantizer / §8.5.2 MV-rounding derivation keys off it); `encode_vp9_lossy_sequence` / `_chained` are byte-identical wrappers — the staged `lossy-filtered-gop` identity test still passes. Pinned by a 5-format 4-frame translating-GOP sweep through [`decode_vp9_sequence`] (per-frame distortion-regime bounds catch reference-chain drift; byte-determinism), and **black-box validation**: all five GOP streams (plus the nine keyframe streams) decode byte-exact through the reference decoder against this crate's own decode (round 441)

- **lossy keyframe encoding across the full §7.2 format matrix** — [`encode_vp9_lossy_444`] / [`encode_vp9_lossy_422`] (8-bit profile 1) and [`encode_vp9_lossy_hbd`] / [`encode_vp9_lossy_hbd_422`] (10/12-bit profiles 2/3, native `u16` samples) close the encoder's "lossy is 8-bit 4:2:0" gap on keyframes: the content-adaptive tree planner, the decoder-mirror tree encoder, and the §8.8 `(level, sharpness)` filter election were already format-generic (they thread `subsampling_x` / `subsampling_y` / `BitDepth` from the §6.2 header — the §6.4.22 `get_uv_tx_size` chroma transform derivation, the §8.6.1 per-depth quantizer tables, the §6.4.26 per-depth CAT6 token clamp, and the §8.7 transforms all keyed off them), so the new surface is the §6.2.2 `color_config( )` header plumbing (`LossyFormat`: the §7.2 profile is derived from the depth/subsampling pair) plus format-aware plane unpacking. Pinned by a 9-format decoder-mirror sweep (4:2:0 / 4:4:4 / 4:2:2 / 4:4:0 at 8-bit, 10/12-bit at 4:2:0 and the non-420 geometries, partial-MI 41x29 frames — decoded output equals the encoder's in-loop reconstruction sample-exact on all planes), public-path determinism + per-depth distortion-regime bounds, entry-point rejection sweeps, and **black-box validation**: all nine matrix keyframe streams decode byte-exact through the reference decoder against this crate's own decode (env-gated `dump_matrix_streams_for_black_box_validation` emits the IVF + crate-decode pairs). `encode_vp9_lossy` / the 4:2:0 primitives are byte-identical wrappers over the generalised path — every staged-fixture identity test still passes (round 441)

- **[`encode_vp9_lossy_sequence_chained`] — the lossy GOP on the §7.2.6 chain model, with compound LIVE in ordinary shown GOPs** — `encode_pframe_lossy_tree_motion_with_state` gains the `prev_frame_mvs` model: the previous frame's §6.4.4 motion field feeds every §6.5 predictor derivation in the search (the leaf-level candidate evaluation, the compound second-list re-snap, the final NEARESTMV/NEARMV mode mapping, and the sub-8x8 cell walk) plus the block writer, so shown non-error-resilient lossy chains code with predictors bit-identical to the decoder's `UsePrevFrameMvs == 1` scan. Because a non-error-resilient frame keeps its CODED sign biases (§7.2 `setup_past_independence` only zeroes them on error-resilient frames), the asymmetric-ALTREF bias the sequence encoder always wrote — dead under the error-resilient chain — now genuinely admits `[ LAST, ALTREF ]` compound: the r418 restriction (compound needed a hidden/intra predecessor) dissolves, pinned by a cross-fade-midpoint GOP whose election codes compound leaves on the writer's own §6.4.4 state with every frame shown, decoding midpoint-accurate. The classic `encode_vp9_lossy_sequence` / `_rc` paths pass no prev field and stay byte-identical — every staged-fixture identity test still passes (round 434)

- **`encode_chained_sequence` fuzz target + in-CI deterministic smoke** — a second oracle-carrying harness over the §7.2.6 chain model: fuzz-derived `(width 1..=48, height 1..=48, 2..=4 frames, cycled shifted content)` runs `encode_vp9_lossless_sequence_chained` → `decode_vp9_sequence` with the **full lossless oracle** (every decoded frame must equal its input byte-exact — strictly stronger than "must decode": a writer/decoder prev-field mismatch desyncs the §6.5 predictors and shows up as byte divergence). A 24-case LCG-deterministic smoke of the same body (`chained_sequence_smoke_over_random_geometries`) runs in standard CI so arbitrary partial-MI geometries exercise the chain model on every push; the fuzz sub-crate builds clean against the new API (round 434)

- **[`encode_vp9_lossless_sequence_chained`] — the lossless sequence encoder on non-error-resilient chain framing** — the first production consumer of the §7.2.6 `UsePrevFrameMvs == 1` writer model: every P-frame is shown and non-error-resilient (the decoder scans the previous frame's motion field), and the encoder threads each frame's §6.4.4 write-back into BOTH the next frame's motion-search predictor derivation and its block writer (`encode_pframe_lossless_motion_prev`, with `PrevMotionField::after_intra_frame` modeling the keyframe's all-intra field — pinned equal to the keyframe assembler's actual returned state). A vector the previous frame already coded at the same position reaches the §6.5.10 prev candidate list and maps to `NEARESTMV` / `NEARMV` (no §6.4.20 mv-diff bits), so temporally persistent motion that spatial neighbours mispredict codes fewer bytes: on a 64x128 banded-motion probe (per-8px-band velocities cycling +2/-2/+4/-4 px/frame) the chained P-frames code 1829 B vs the error-resilient chain's 1845 B, deterministic and strict, with both chains byte-exact. The classic `encode_vp9_lossless_sequence` and `encode_pframe_lossless_motion` paths are byte-identical to before (wrappers over the new `_prev` / `_with_state` internals with no prev field) — every staged self-encoded fixture's identity test still passes (round 434)

- **§7.2.6 `UsePrevFrameMvs == 1` writer model — previous-frame-MV modeling, the r418 "later milestone"** — `InterFrameTreePlan` gains `prev_frame_mvs: Option<PrevMotionField>`: the previous decoded frame's §6.4.4 `RefFrames` / `Mvs` write-back arrays (exactly what the `_with_state` assemblers return), fed to the §6.5.10 candidate scan through the same shared `FrameStateMvSource` the decoder reads — so the `NearestMv` / `NearMv` / `BestMv` predictors are bit-identical when the decode-side derivation is 1 (shown same-sized predecessor, non-error-resilient header). Non-`ZEROMV` blocks on non-error-resilient headers no longer require an error-resilient header or a hidden/intra predecessor: shown P-frame chains — **and therefore compound prediction without a hidden predecessor** — are now codeable. Coherence is validated at every level (the prev field on an error-resilient header, alongside the `prev_frame_mvs_absent` assertion, or mis-sized is rejected; the block writer rejects a `use_prev_frame_mvs` flag/field mismatch). Pinned by: a keyframe → P1 → P2 shown non-ER chain where P2 codes `NEARMV` with a vector whose ONLY §6.5.10 source is the prev-frame pass (the identical plan without the field is `Unsupported` — the differential proof the field feeds the predictors), sample-identity of that chain against an error-resilient twin coding the same final vectors as `NEWMV` (the §8 reconstruction is model-invariant while the entropy paths differ; the prev chain decodes through the decoder's real §7.2.6 derivation, so any model mismatch desyncs), a compound `[ LAST, ALTREF ]` frame on a SHOWN chain whose every `ZEROMV` sample equals the independently computed `Round2( LAST + ALTREF, 1 )` average, and the up-front rejection sweep (round 434)

- **multi-tile frame WRITERS — the tree assemblers accept any §6.2.13 tiling** — `assemble_keyframe_tree` / `assemble_inter_frame_tree` (and their `_with_state` variants) drop the `tile_cols_log2 == tile_rows_log2 == 0` guard and mirror the §6.4 `decode_tiles( )` row-major walk exactly: one fresh §9.2 coder bracket per tile, f(32) big-endian `tile_size` prefixes on every tile but the last (§6.4 — the last tile's size is implied), the four `get_tile_offset( )` extents per tile, above-context strips (partition / nonzero / seg-pred) carrying ACROSS tiles with the left strips resetting per superblock row *including each tile's first* (§7.4.2 — a right-hand tile never reads context its left neighbour wrote), the §6.5 candidate scans clamped to each tile's `MiColStart` / `MiColEnd` window, and the §6.4.4 `AvailL = MiCol > MiColStart` clamp at column edges. Pinned by: reconstruction-IDENTITY across tile-row splits at the staged fixture's 2col x 4row tiling (tile rows never change the §8 reconstruction — `AvailU` is the frame-wide `MiRow > 0` — while the entropy layout changes completely, so identity pins the whole tile walk), a degenerate EMPTY tile row (64x192 at `tile_rows_log2 = 2`: `MiRowStart == MiRowEnd`, the writer emits a valid empty §9.2 bracket), an all-inter tiled P-frame with `NEWMV` leaves along the tile boundaries decoding identically to its single-tile assembly (plan-dictated MVs make inter reconstruction tiling-invariant; the per-MI write-back state matches too), a pinned reconstruction *difference* across a column split (intra `AvailL` genuinely vanishes at the boundary — the writer must model the decoder's clamp, not predict across it), and the §6.4.1 tile-size walk consuming the tiled frame's bytes exactly (round 434)

- **staged `tiles-2col-4row-inter` fixture consumed — tile ROWS corpus-validated, 43/43 byte-exact** — the corpus's first `tile_rows_log2 > 0` stream (512x256, `tile_rows_log2 = 2` AND `tile_cols_log2 = 1` on both the keyframe and the P-frame: `Sb64Cols = 8` / `Sb64Rows = 4`, so the §6.4.1 row-major tile walk runs 4x2 = 8 genuine tile payloads per frame — eight §9.2 coder brackets, per-tile above/left context resets interacting with the row traversal, and intra + §8.5.2 inter prediction across tile-row boundaries) decodes **byte-exact with no code change**: the §6.4 tile-row walk was already correct, and the long-standing "custom encoder tooling needed" ledger entry is closed (the black-box encoder clamps tile rows to 0 above one thread; a single-threaded encode emits them — see the fixture's notes.md). The stream joins the whole-corpus byte-exact sweep (presence-gated, 43/43) and a `round_434_tile_rows_fixture_flags_pin_row_split` test pins `tile_rows_log2 = 2` / `tile_cols_log2 = 1` on both frames so a regenerated stream can't silently drop the row split; the now-staged round-420 `lossy-filtered-gop` package is likewise picked up by its presence-gated sweep/flags/identity tests (round 434)

- **`encode_lossy_keyframe` fuzz target — the first oracle-carrying harness** — round-trips fuzz-derived `(width 1..=96, height 1..=96, base_q_idx, cycled content)` through `encode_vp9_lossy` → `decode_vp9`: unlike the pure panic-surface targets, a stream the encoder DID emit must decode (the self-encoded frame runs this crate's full §8.1 chain, elected §8.8 filter included; any `Err` is an encoder bug). A 300-case deterministic smoke of the body passed locally (298 encoded+decoded, 2 correctly-rejected `q == 0`) across random partial-MI geometries and elected filter parameters (round 420)

- **`loop_filter_sharpness` election + the standalone lossy keyframe API elects too** — the election covers both free §6.2.8 axes: `elect_filter_params` runs a bounded two-stage search (the 0..=63 level sweep at the header's sharpness, then the 0..=7 sharpness sweep at the winning level — the §8.8.4 `Clip3( 1, 9 - sharpness, lvl >> shift )` limit derivation trades smoothing strength for edge-detail retention; stage 2 moves only on a strict SSE win, ties keeping the header's sharpness), and both sequence encoders code the elected pair. `encode_keyframe_lossy_420` (public `encode_vp9_lossy`) now closes out through the same election — a standalone keyframe's decoded output IS its filtered reconstruction, so the election lifts display quality at zero rate cost (a 72x56 partial-MI probe elects level 21 and stays byte-exact through the black-box reference decoder); the `_with_recon` primitives stay level-0 for the sequence/fixture callers that run their own election. Encode-side sharpness pinned decoder-mirror sample-exact at sharpness 0/3/7 (with the 0-vs-7 outputs demonstrably different), and the stage-2 never-regress property is test-pinned (round 420)

- **filtered-GOP A/B pin + self-encoded `lossy-filtered-gop` fixture** — the encode-side §8.8 election's rate/quality evidence is test-pinned: on gently-graded translating content at `base_q_idx = 140`, the sequence encoder elects keyframe level 49 and cuts the whole decoded GOP's SSE from 85340 to 78850 (−7.6% distortion) at an **identical 443-byte total rate** vs the same chain with filtering forced off (the §6.2.8 level field is fixed-width, so the election is rate-free on the frame that elects it). `build_lossy_filtered_gop_stream( )` emits the corpus's first stream whose non-zero `loop_filter_level`s are elected by this crate's own encoder (64x64, 4 frames through the public `encode_vp9_lossy_sequence`, per-frame elected levels 19/27/19/24; the existing non-zero-level streams are black-box encodes): byte-deterministic, every header pinned to carry a non-zero level, staging generator + docs-gated staged-bytes identity + presence-gated corpus-sweep/flags-pin wiring, and the staged package (input.ivf + a black-box reference decode for expected.yuv) verified **byte-exact** through the reference decoder against the crate's own decode — including two extra local black-box shapes (a 76x52 partial-MI fixed-q GOP whose filter crosses the visible edge, and a rate-controlled GOP), all byte-exact (round 420)

- **encode-side §8.8 loop filter + per-frame filter-level ELECTION in the lossy sequence encoders** — the encoder's reconstruction path now runs the identical §8.8 chain the decode path runs (the §8.8.1 `loop_filter_frame_init( )` over the §7.2-resolved deltas, then the §8.8 superblock raster) on its own reconstruction, keyed by the writer's final §6.4.4 per-MI arrays: the assemblers gain `_with_state` variants returning the `Vp9FrameState` write-back arrays (bit-identical to the decoder's, and exactly the §8.8.2/§8.8.4 per-MI input), `recon_filter::filter_reconstruction` replays §8.1 step 2 on a `ReconState`, and `recon_filter::elect_filter_level` sweeps every `loop_filter_level` candidate `0..=63` (free encoder choice; the §6.2.8 level field is fixed-width, so the choice never changes the stream length) scoring the filtered reconstruction's SSE against the source over the visible extents, ties resolving to the smaller level. `encode_sequence_lossy_420` / `encode_sequence_lossy_rc_420` (public `encode_vp9_lossy_sequence` / `_rc`) close out every frame — keyframe included — through the election: the coded header carries the elected level and the reference chain threads the **filtered** reconstructions, mirroring the §8.10 post-filter `FrameStore[ ]` every conforming decoder keeps (an encoder that codes a non-zero level but references its unfiltered recon drifts on the next inter frame). Decoder-mirror pinned sample-exact on all three planes for keyframes (the §8.8.1 INTRA ref-delta path) and P-frames (the inter ref/mode-delta paths) at multiple levels, election properties pinned (exact recon elects 0; coarse-q textured content elects non-zero and strictly reduces SSE; deterministic), and the sequence chain test replays the election end-to-end (round 420)

### Changed

- **internal test-only public surface marked `#[doc(hidden)]`** — the crate-root re-exports of the header / compressed-header parsers, coefficient-probability tables, and §8.8 loop-filter leaf primitives (`filter_size`, `adaptive_filter_strength`, `filter_mask`, `narrow_filter`, `wide_filter`, `sample_filtering`, the superblock filter/loop-filter helpers, plus `parse_uncompressed_header` / `parse_compressed_header` and their types) are exposed only for the in-crate tests and fuzz targets; they are now `#[doc(hidden)]` so API tooling stops tracking them as stable surface. The stable API is unchanged: the `decode_vp9` / `decode_vp9_sequence` / `decode_intra_frame` decoders, the pixel-accurate `encode_vp9*` encoders, `split_superframe`, `register`, and the `Vp9DecodedFrame` / `Error` types stay visible. Docs, comments, and attributes only — no signature or visibility changes

### Fixed

- **§7.2 `setup_past_independence( )` was missing two resets: `ref_frame_sign_bias` and `PrevSegmentIds`** — on a key / intra-only / **error-resilient** frame, §7.2 zeroes `ref_frame_sign_bias[ i ]` for all i *after* the §6.2 ref-frames loop consumed the sign-bias bits (the coded values are dead), and clears `PrevSegmentIds[ ][ ]` to zero. The decoder now applies both (alongside the feature-table / loop-filter-delta resets it already modeled): an error-resilient inter frame's effective sign biases are all zero — which makes §6.3.12 `compoundReferenceAllowed` 0 (an error-resilient frame can never code compound prediction) and disables §6.5 candidate sign flips — and its §6.4.14 predictor map is the zero map. The writer side mirrors the semantics: `assemble_inter_frame_tree` derives every bias-dependent value (compound layout, §6.5 scans, the §6.3.12 gate) from the *effective* biases, rejects a non-single `reference_mode` and temporal seg-map updates on error-resilient headers, and now accepts hidden (`show_frame = 0`) inter frames plus a `prev_frame_mvs_absent` plan assertion so a **non**-error-resilient frame with a hidden / intra / resized predecessor (§7.2.6 `UsePrevFrameMvs == 0`) can carry non-`ZEROMV` blocks — the only header shape on which compound is codeable. Found by black-box reference-decoder divergence on the first self-encoded compound stream (the r413 compound election path had never been black-box-validated; every decoder-side compound read was — `superframe-2` is a `REFERENCE_MODE_SELECT` stream — but the writer-side combination "error-resilient + compound" produced streams the reference decoder parses as single-reference). The `lossy-compound-elected` fixture is rebuilt as a valid stream (hidden predecessor + `show_existing_frame` + non-error-resilient compound frame, 26x rate win intact, 41/41 corpus byte-exact); the compound crossfade and compound-sub-8x8 tests restructured the same way, and error-resilient guard rejections are pinned (round 418)


- **§8.8.2 loop-filter views passed at the visible extent instead of the MI-aligned working extent** — the §8.8.2 step-13 `onScreen` predicate tests `x >= 8 * MiCols` / `y >= 8 * MiRows` (the mode-info grid), NOT the visible `FrameWidth` / `FrameHeight`: on a frame whose dimensions are not multiples of 8, edges *between* the visible boundary and the MI-grid boundary are on-screen and are filtered, and the §8.8.5.1 stencil reads the **real** reconstructed samples beyond the visible edge (§6.4 decodes whole mode-info blocks, overhang included). `decode_single_frame` handed the filter `SuperblockFilterPlane` views sized to the visible crop, so those q-side reads were edge-replicated and the corresponding writes dropped — silently desynchronising every visible row/column the filter touches from across the frame edge (§8.10 crops *after* filtering, so only visible samples showed it). Found root-causing the new `partial-mi-58x36-yuv444` fixture (3 differing V-plane samples on the bottom visible row of every frame, keyframe included: the horizontal edge at `y == FrameHeight == 36` filters with rows 36..39 as its q side); the views now carry the MI-aligned working extents, matching the module's documented contract, and the whole corpus — including both new partial-MI streams — decodes byte-exact (round 412)

### Added

- **§6.4.12 temporal-predicted segment-id writer branch — the last §6.4.11 writer arm** — `write_inter_block` codes the temporal-update path of `inter_segment_id( )`: the §6.4.14 spatial-min predictor is derived over the caller-supplied `PrevSegmentIds[ ][ ]` plane (`InterBlockFrameCtx::prev_segment_ids`), `seg_id_predicted` is written under `segmentation_pred_prob[ ctx ]` with the §9.3.2 `LeftSegPredContext[ MiRow ] + AboveSegPredContext[ MiCol ]` ctx (flag = 1 exactly when the planned id equals the predictor — the shortest encoding; only a non-predicted id pays the §6.4.7 tree escape), and the §6.4.12 trailing ctx-strip write-back runs over the block's `bw` / `bh` through the same shared `SegPredContextState::write_back` the decoder now uses (deduplicated out of the §6.4.12 decode driver). `assemble_inter_frame_tree` threads the state: `InterFrameTreePlan` gains `prev_segment_ids`, the writer-side strips reset per §7.4.1/§7.4.2 (above per tile, left per superblock row, mirroring `decode_tile`), and a temporal-update header without a correctly-sized prev map is rejected up front. Round-trip-pinned through the real §6.4.12 path-4 decode walk: predicted 8x8 + 32x32 blocks (the min-over-region predictor), tree-escape blocks, ctx strips carrying between blocks on both sides, and all four missing-input rejections (round 418)

- **self-encoded `temporal-seg-predicted` fixture (39/39 corpus)** — the corpus's first stream whose temporal seg-map frames are *writer* output with hand-planned predicted/escape placement (the black-box encoders only emit `segmentation_temporal_update = 1` through AQ heuristics with uncontrollable block placement): `build_temporal_segmap_stream( )` codes a keyframe (pattern A), a hidden intra-only frame (pattern B → slot 1), a P-frame establishing a visible two-segment map non-temporally (a `SEG_LVL_REF_FRAME = GOLDEN` band on MI rows 0..3 — band blocks reconstruct pattern B), two **temporal-update** P-frames shifting the band (rows 1..4 then 2..5: unchanged rows code `seg_id_predicted = 1` against §6.4.14 `PrevSegmentIds`, the two changed rows per frame code the §6.4.7 tree escape, with the §7.4 ctx strips threading across each frame), and a level-0 copy frame pinning the §8.10 store. In-crate pins: all five shown frames decode byte-exact against the band composites (the map semantics are *visible* through the GOLDEN override), the F3/F4 headers carry `temporal_update = 1` + the coded `segmentation_pred_prob`, the stream is byte-deterministic, and a docs-gated identity test asserts the staged fixture bytes ARE the builder's output; `expected.yuv` is a black-box reference decode, the stream joins the whole-corpus byte-exact sweep (39/39), and a `round_418_fixture_flags_pin_their_feature_classes` test pins the header classes (round 418)
- **sub-8x8 ELECTION in the lossy partition search** — the content-adaptive planner (`plan_inter_partitions`) now probes each 8x8 MI cell's four 4x4 quadrants with independent integer full searches and elects a **below-8x8 leaf** where divergent quadrant motion beats the cell's best single-vector SAD by a per-coded-vector syntax margin: `PARTITION_VERT` (4x8) when only the left/right halves differ, `PARTITION_HORZ` (8x4) when only the top/bottom halves differ, `PARTITION_SPLIT` (4x4) otherwise — and a cell with an elected split never merges upward. Elected leaves flow through `encode_pframe_lossy_tree_motion` as real §6.4.16 per-`(idy, idx)` walks (per-cell `NEWMV` / `ZEROMV` over `LAST`, each vector snapped §6.4.20-codeable against the leaf's §6.5.12 `BestMv` under the §6.5.13 `use_mv_hp` gate), predict via the decoder-mirror per-`blockIdx` §8.5.2 walk, and run the same trial-quantization skip / strict-SSE-improvement guard as `>= 8x8` leaves at the forced `TX_4X4`. The r415 sub-8x8 writer branches are now *searchable*, not just plannable — `encode_sequence_lossy_420` / `_rc_420` run with the probe on. Rate/quality evidence pinned by test: on content with opposing quadrant motion inside 8x8 cells, the sub-8x8-enabled encode is **56 B with SSE 0** against the target where the 8x8-limited encode needs **147 B with SSE 957** — smaller *and* strictly closer — with the coded stream decoding byte-exact against the encoder's reconstruction; the planner election (VERT / HORZ / SPLIT shape + per-quadrant vectors, and no election with the probe off or on uniform motion) is pinned by a dedicated planner test (round 418)
- **self-encoded `lossy-sub8x8-elected` fixture (40/40 corpus)** — the corpus's first stream whose sub-8x8 inter blocks are placed by the encoder's **own search** (the hand-planned `sub8x8-inter-mvs` fixture pins the writer branches; this one pins the election path): a lossless keyframe of an alias-free hash texture, then a lossy P-frame whose content carries opposing 4x4-quadrant motion in three 8x8 cells, so the partition probe elects all three below-8x8 shapes (VERT 4x8, HORZ 8x4, SPLIT 4x4) with per-cell `NEWMV` vectors that predict exactly (the elected leaves skip), plus a copy frame pinning the §8.10 store. In-crate pins: the decoded P-frame equals the displaced target sample-exact, byte-determinism, the docs-gated staged-bytes identity test, header flags (error-resilient lossy `base_q_idx = 80` P-frame over a lossless keyframe), and the whole-corpus byte-exact sweep at **40/40**; `expected.yuv` is a black-box reference decode (round 418)
- **sub-8x8 inter writer branches — the §6.4.16 per-`(idy, idx)` MV walk** — `write_inter_block` accepts `MiSize < BLOCK_8X8` blocks: each visited cell writes its own `inter_mode` token (the block-level `ModeContext` row, per §9.3.2) and §6.4.18 `assign_mv( )`, with the §6.5.14 `append_sub8x8_mvs( )` predictor rewrite for `NEARESTMV` / `NEARMV` cells (the block-0 candidate pair, the block-1/2 seed from `BlockMvs[ 0 ]`, and the block-3 seed from `BlockMvs[ 2 ]` with the idx-1..0 dedup walk — shared decode code, so the predictors are bit-identical), replicating each cell's vector across its `(num4x4h × num4x4w)` span into `BlockMvs` exactly as the decoder does. `InterBlockSpec` gains a per-cell `sub` plan (`InterSubBlockSpec`: modes + per-list MVs); the §6.4.3 tree assembler's `InterTreeLeaf` carries it through `assemble_inter_frame_tree`, so partition layouts may now split `BLOCK_8X8` nodes into 4x4 / 4x8 / 8x4 leaves (single-leaf dispatch per the §6.4.3 sub-8x8 arm), including non-skip leaves coding the §6.4.21 inter residual at the `Max( MiSize, BLOCK_8X8 )` grid. Round-trip-pinned through the real §6.4.11/§6.4.16 decode walk (per-cell NEWMV, the NEARESTMV/NEARMV seeds, compound sub-8x8, 4x8/8x4 replication, non-skip residual) and end-to-end through `decode_vp9_sequence`; uncodeable plans (missing sub spec, non-TX_4X4 tx, SEG_LVL_SKIP on a sub-8x8 shape, NEWMV cells without an error-resilient header) are rejected (round 415)
- **lossless layout P-frame encoder + self-encoded `sub8x8-inter-mvs` fixture (37-fixture corpus)** — `encode_pframe_lossless_layout` encodes a lossless P-frame over a caller-chosen §6.4.3 layout, predicting every leaf with exactly the vectors it codes — sub-8x8 leaves via a decoder-mirror per-`blockIdx` §8.5.2 walk (the per-plane 4x4 grid of the 8x8 MI cell; the shared driver resolves per-cell luma vectors and averaged sub-8x8 chroma vectors) — and coding the §8.7.2 WHT residual so `prediction + residual == target` holds sample-exact. `build_sub8x8_inter_stream( )` + an env-gated staging test emit the corpus's first stream with *planned* per-sub-block motion (no black-box encoder wrapper exposes it): six sub-8x8 nodes (two SPLIT → 4x4, two HORZ → 8x4, two VERT → 4x8) carrying NEWMV (integer + quarter-pel), NEARESTMV, NEARMV and ZEROMV cells with live sub-8x8 WHT residual, every other block an exact-copy ZEROMV skip, plus a copy frame pinning the §8.10 store. In-crate pins: byte-exact decode against the lossless composite targets, byte-determinism, and a docs-gated identity test asserting the staged fixture bytes ARE the builder's output; `expected.yuv` is a black-box reference decode and the stream joins the whole-corpus byte-exact sweep (round 415)
- **compound + 4:4:4 / 4:2:2 / 4:4:0 / 10-bit sub-8x8 verified end-to-end** — `encode_pframe_lossless_layout` gains an optional second reference: leaves pairing `[ LAST, ALTREF ]` (the §6.3.18 fixed/variable layout under asymmetric-ALTREF sign biases) predict compound — the sub-8x8 per-`blockIdx` walk included, so the §8.5.2 `Round2( p0 + p1, 1 )` average runs per 4x4 cell — and the frame codes `reference_mode = SELECT`. Byte-exact end-to-end pins: a compound sub-8x8 P-frame (two-list per-cell NEWMV, compound NEARESTMV via the per-list §6.5.14 seeds, a full compound 8x8 leaf) drawing LAST from the keyframe and ALTREF from a hidden intra-only slot; a **4:4:4** sub-8x8 P-frame (full-resolution chroma reads each 4x4 cell's own `blockIdx` vector — no sub-8x8 MV averaging, a distinct §8.5.2 arm from 4:2:0); a **4:2:2 / 4:4:0** pair (half-resolution chroma on one axis averages exactly *two* luma cell vectors per chroma 4x4 — the third averaging arm), a **10-bit** profile-2 sub-8x8 P-frame (bit-depth-scaled convolution clamps + HBD-range WHT residual), and a switchable per-block `interp_filter` on a sub-8x8 block (token order between the absent block-level `inter_mode` and the per-cell walk) (round 415)
- **self-encoded `render-size-128x72` fixture — the §6.2.3 `render_and_frame_size_different = 1` arm (38/38 corpus)** — the last fixture-less signalling axis of the encoder-tooling-gap ledger closes: every coded frame of the stream writes the explicit `render_width_minus_1` / `render_height_minus_1` pair (64x64 coded, 128x72 render) across all three `render_size( )` call sites — the §6.2 key-frame arm (F0, pattern A), the intra-only arm (F1, hidden, pattern B → slot 1), and the §6.2.5 `frame_size_with_refs( )` explicit-size inter arm (F2 over the intra-only slot, F3 copy frame). The black-box encoder wrappers only signal display geometry through container-level aspect metadata (their bitstream render fields stay 0), so the axis is only mintable by the in-crate writers (`build_render_size_stream( )` + env-gated staging + docs-gated staged-bytes identity test). In-crate pins: 3 shown frames byte-exact against the source patterns and every parsed header carrying the 128x72 override; `expected.yuv` is a black-box reference decode, and a `round_415_fixture_flags_pin_their_feature_classes` test asserts both new fixtures' header classes (render override on all four frames; error-resilient lossless sub-8x8 P-frame) (round 415)

- **§6.2 intra-only + hidden-inter header-writer branches; intra-only frames self-encodable** — `write_uncompressed_header` gains the intra-only branch (`show_frame = 0`, `intra_only = 1`: the explicit flag, `reset_frame_context`, mid-stream `frame_sync_code`, the `Profile > 0` `color_config( )` / profile-0 implicit BT.601-4:2:0-8-bit validation, `refresh_frame_flags f(8)`, explicit `frame_size` + `render_size`) and the hidden-inter case (`show_frame = 0` inter frames code an explicit `intra_only = 0` flag). A *shown* header claiming `intra_only` is rejected (§6.2 only reads the flag when `show_frame == 0`). The keyframe assemblers (`assemble_keyframe` / `assemble_keyframe_tree`) and `encode_keyframe_lossless` now accept hidden intra-only headers — §6.4.5 `mode_info( )` dispatches on `FrameIsIntra`, and the §9.3.2 partition / §6.4.6 mode probabilities key on `FrameIsIntra`, not `frame_type`, so both intra classes code the identical §6.3/§6.4 body. `build_intra_only_stream( )` + an env-gated staging test emit the corpus's `intra-only` fixture byte-deterministically: keyframe (pattern A) → **hidden intra-only frame** (pattern B → slot 1, `reset_frame_context = 3` — the corpus's first non-zero reset, resetting all four §6.1.2 banks mid-stream) → `show_existing_frame` of slot 1 → all-skip `ZEROMV` P-frame whose `LAST` is slot 1. In-crate pin: 3 shown frames decode byte-exact against the *source patterns* (A, B, B — an independent oracle); the staged fixture's `expected.yuv` is a black-box reference decode of the same stream (round 412)

- **self-encoded odd-luma stream — `odd-dims-59x37`** — truly odd luma dimensions in both axes (chroma 30x19 per the `(w + 1) >> 1` rounding): the common black-box encoder pipelines round input dimensions to even, so the stream is emitted by `build_odd_dims_stream( )` (public `encode_vp9_lossless_sequence` — keyframe + 3 lossless P-frames of diagonally-translating content with real `NEWMV` motion at the odd frame edges) + an env-gated staging test, and the staged fixture's `expected.yuv` is a black-box reference decode (the reference decoder emits the same odd geometry). In-crate pin: 4 frames decode byte-exact back to the source content at exactly 59x37 (round 412)

- **whole-corpus sweep at 35/35 byte-exact — corpus extension x9, round-412 flags pin** — the round-412 fixtures join `full_corpus_sequences_byte_exact`: `odd-dims-59x37` (truly odd luma, self-encoded), `profile-1-yuv440-8bit-inter` (4:4:0 — the §8.5.2 y-only chroma MV rounding + subY-only §6.4.22/§8.8 chroma geometry, previously untested), `profile-2-yuv420-12bit-inter` + `profile-3-yuv422-12bit-inter` (12-bit **inter** — CAT6 18-bit tokens through motion compensation + §8.4 adaptation; closes the HBD x chroma matrix), `cyclic-refresh-aq` (**`segmentation_temporal_update=1`** P-frames — the §6.4.12 `seg_id_predicted` branch over §6.4.14 `PrevSegmentIds` corpus-validated for the first time, plus inter-frame `SEG_LVL_ALT_Q` rewrites), `tiles-4col-inter` (`tile_cols_log2=2`: four §9.2 coder brackets + three interior tile-boundary context resets per frame), `color-bt709-full-range` (CS_BT_709 + full-swing range signalling), `rgb-8bit-inter` (CS_RGB on an inter GOP), and `intra-only`. A `round_412_fixture_flags_pin_their_feature_classes` test asserts each stream's headers actually carry its feature class — chroma geometry, bit depth, tiling, color signalling, temporal-seg-map frames (with `segmentation_pred_prob` present), and the intra-only packet layout (round 412)

- **segment-feature-aware inter block writer** — `write_inter_block` (and the §6.4.3 inter tree assembler, whose `InterTreeLeaf` gains a per-leaf `segment_id`) now models the §6.4.9 `seg_feature_active` no-bits arms: on a `SEG_LVL_SKIP` segment §6.4.8 hardwires `skip = 1` (no skip bit) and §6.4.16 forces `y_mode = ZEROMV` (no `inter_mode` token); on a `SEG_LVL_REF_FRAME` segment §6.4.13 derives `is_inter` and §6.4.17 derives the reference pair from `FeatureData` (no bits for either) — the writer validates the plan against the feature table (a non-skip plan on a SKIP segment, or a mismatched reference on a REF segment, is uncodeable) and otherwise skips exactly the elements the decoder never reads. `InterBlockFrameCtx` carries the full §6.2.11 `SegmentationParams`; the assembler threads the header's `segmentation_tree_probs` so a live (non-temporal) `update_map` codes each leaf's segment id through the §6.4.7 tree. Round-trip-pinned through the real §6.4.11 decode walk: SKIP-segment and REF-segment blocks recover their forced skip / ZEROMV / derived reference with no bits coded, and both uncodeable plans are rejected (round 412)

- **self-encoded segment-features stream — `seg-features-skip-ref-altl` (36/36 corpus)** — the three segmentation features no black-box encoder emits (`SEG_LVL_SKIP` / `SEG_LVL_REF_FRAME` / `SEG_LVL_ALT_L` — only `SEG_LVL_ALT_Q` appears in the AQ modes), plus the corpus's first **non-zero `loop_filter_sharpness`** (the §8.8.4 `shift` / clipped-`limit` derivation): `build_seg_features_stream( )` codes a keyframe (pattern A), a hidden intra-only frame (pattern B → slot 1), an all-skip P-frame with a live four-segment map striped by superblock row (`LAST` = A, `GOLDEN` = B; segment 1 SKIP-forced, segment 2 REF-overridden to GOLDEN, segment 3 ALT_L +32; `loop_filter_level = 16`, `sharpness = 3`), and a level-0 copy frame pinning that the §8.10 reference stores hold **post-§8.8** samples. In-crate pins: the REF-override stripe reconstructs from pattern B and the others from pattern A on filter-untouched interior samples, the §8.8 filter demonstrably ran at the stripe boundary, the copy frame equals the feature frame byte-for-byte, and the stream is byte-deterministic; the staged fixture's `expected.yuv` is a black-box reference decode and the whole stream decodes byte-exact against it (round 412)

- **corpus extension x2 — partial-MI geometry** — `partial-mi-58x36-yuv420` (keyframe + 7 P-frames: non-multiple-of-8 luma on both axes, odd 29-wide 4:2:0 chroma planes, §8.4 backward adaptation live) and `partial-mi-58x36-yuv444` (same geometry at full-resolution chroma — the §8.8.2 regression stream above). Black-box generation + reference decodes, commands + SHA-256 in each fixture's notes.md; both join the whole-corpus byte-exact sweep (round 412)

- **corpus extension x3 — 24/24 byte-exact** — three new black-box-generated stream classes (commands + SHA-256 in each fixture's notes.md): `lossless-inter` (the §8.7.2 lossless WHT on **inter** residuals — prior lossless coverage was keyframe-only), `tiles-2col-inter` (`tile_cols_log2=1` on real P-frames: per-tile §9.2 coder brackets + §7.4 tile-boundary context resets interleaving with §8.5.2 motion compensation; tile **rows** recorded as an encoder-tooling gap — the black-box wrapper emits `tile_rows_log2=0` regardless of its knob), and `hbd-backward-adaptation` (profile-2 10-bit with `frame_parallel_decoding_mode=0`: §8.4 backward adaptation over the §6.4.26 extended-CAT6 high-bit-depth token counts). A flag-pinning test asserts each fixture's headers actually carry its feature class (round 409)
- **§8.5.2.3 scaled-reference decode corpus-validated — 21/21** — the reference-scaling path (an inter frame sampling a live reference of a *different* coded size) graduates from unit tests to corpus validation via the new `scaled-reference` fixture (`docs/video/vp9/fixtures/scaled-reference/`). The #249-part-2 docs entry records that no black-box encoder CLI mints such a stream, so it is **self-encoded** by the in-crate writers (`build_scaled_reference_stream( )` + an env-gated staging test emit it byte-deterministically): a 128x128 lossless keyframe, then all-skip inter frames at 64x64 (reference = exactly **2x** — the §6.2.5 conformance extreme, `stepX = 32`), 128x128 over the 64x64 recon (1/2x upscale, half-pel phases), 96x96 over the keyframe (fractional 4/3 ratio — non-power-of-two `fracX`/`fracY`), and an error-resilient `NEWMV [8, 16]` frame over the 2x reference (§8.5.2.1-§8.5.2.3 MV scaling). `expected.yuv` is a black-box reference decode (`-noautoscale` keeps native per-frame sizes) and the whole stream decodes **byte-exact**; the in-crate test additionally pins two closed-form §8.5.2.3 *phase-0 identities* (2x + zero/even MV ⇒ exact 2:1 decimation of the reference, for both the ZEROMV and the scaled-NEWMV frame) — an independent derivation, not an implementation replay (round 409)
- **§6.1.2 `refresh_probs( )` backward adaptation wired — non-frame-parallel streams decode** — `decode_vp9_sequence` now runs the full §6.1.2 branch when `error_resilient_mode == 0 && frame_parallel_decoding_mode == 0`: `load_probs( idx )` reloads the pre-frame bank (discarding the frame's forward updates on every table except `tx_probs` / `skip_prob`, which `load_probs( )` does not cover), §8.4.3 `adapt_coef_probs( )` folds the frame's `counts_token` / `counts_more_coefs` into the bank's coefficient probabilities (updateFactor 112/128 selected from `FrameIsIntra` and the newly-tracked §7.2 `LastFrameType`), and on inter frames `load_probs2( idx )` + §8.4.4 `adapt_noncoef_probs( )` adapt everything else; `save_probs( idx )` persists the result. Corpus-validated by the new `backward-adaptation` fixture (`docs/video/vp9/fixtures/backward-adaptation/`, the corpus's first `frame_parallel_decoding_mode=0` stream — keyframe + 9 P-frames): **byte-exact through the whole GOP**, where every frame's entropy decode runs on probabilities adapted from the previous frame's counts (negative control: with adaptation disabled the same stream fails to decode at all). Corpus: **20/20 fixtures byte-exact** (round 409)
- **§9.3.4 non-coefficient syntax-element counting** — every remaining counted element of the §9.3.4 table is now accumulated at its decode site with the same ctx the §9.3.2 probability selection used: `partition` (via a new `LeafSink::record_partition` hook), `skip`, `is_inter`, `tx_size`, `intra_mode` / `sub_intra_mode` / `uv_mode`, `comp_mode` / `comp_ref` / `single_ref_p1` / `single_ref_p2`, `inter_mode` (per sub-block in the sub-8x8 walk), `interp_filter`, and the full mv family (`mv_joint`, `mv_sign`, `mv_class`, `mv_class0_bit`, `mv_bit`, `mv_class0_fr`, `mv_class0_hp`, `mv_fr`, `mv_hp`). Two §9.3 step-2 subtleties are implemented and pinned by anchored tests: the **corner-inferred `PARTITION_SPLIT`** (`hasRows == 0 && hasCols == 0` — the §9.3.1 tree selection returns an integer without reading bits, and the counting process still runs) and the **absent hp bit** (`UseHp == 0` fixes `mv_hp` / `mv_class0_hp` to 1 bit-free — still counted). Elements the syntax table skips (seg-feature overrides, inferred tx sizes, non-SWITCHABLE filters) are correctly NOT counted; `segment_id` / `seg_id_predicted` / `default_intra_mode` / `default_uv_mode` are NA per the table (round 409)
- **`uv_mode_probs` joins the persisted `FrameContext` bank** — §7.1.2 `save_probs( )` persists "each probability table" and §8.4.4 `adapt_noncoef_probs( )` adapts `uv_mode_probs[ INTRA_MODES ][ … ]`, so the inter-frame `uv_mode` table (read by §6.4.15 intra blocks inside inter frames, §9.3.2 `ctx = y_mode`) is bank state, not a static default. `FrameContext` / `Vp9CompressedHeaderInter` now carry it (the §6.3 compressed header has no forward update for it — the working copy is the loaded bank's), the §6.4.15 decode reads the threaded copy instead of the static §10.5 table (bit-identical for the all-parallel-mode corpus, where the bank never leaves the defaults), and §8.4.4 adapts it per y-mode row (round 409)
- **§9.3.4 coefficient syntax-element counting** — the decode-side `tokens( )` driver now accumulates the `counts_token[txSz][plane>0][is_inter][band][ctx][Min(2,syntax)]` and `counts_more_coefs[…][syntax]` arrays the §8.4.3 backward adaptation consumes, in a new per-frame `FrameCounts` bank (§8.3 `clear_counts( )` = one fresh bank per decoded frame). The `more_coefs` counting implements the §9.3.4 special case that is **absent from the v0.7 spec text** and was reconstructed in `docs/video/vp9/vp9-errata-and-clarifications.md` (#249 part 1): a `counts_more_coefs` element is updated **only at scan positions where the `more_coefs` element is actually decoded** (inside the `checkEob` branch, at that position's band/ctx) — never implied at `checkEob == 0` positions following a `ZERO_TOKEN`, and no phantom end-of-block count is charged when a zero run reaches `segEob` (the §7.4.16 NOTE case). Anchored regression tests pin the positive rule, the negative rule, the ctx placement, and the sum property `counts[0] + counts[1] == #eob-checks` against an independent reference walk (round 409)

### Fixed

- **fuzz-found: `get_uv_tx_size( )` out-of-range lookup on a §7.4.3-nonconformant (MiSize, subsampling) pair** — a malformed header whose subsampling leaves a coded block with no valid chroma plane shape (`ss_size_lookup` → `BLOCK_INVALID`) drove `max_txsize_lookup[ BLOCK_INVALID ]` before the §6.4.21 residual walk's own INVALID check could reject the block. The helper now returns TX_4X4 for the malformed pair and the block is rejected as `InvalidBitstream`; pinned with the minimised 20-byte artifact (`invalid_chroma_plane_size_is_rejected_not_panicking`), found and re-verified by a seeded 7-minute bounded fuzz of the decode surface over the corpus packets (round 406)
- **corpus-found: unclipped §8.5.2 prediction store on frame-edge inter leaves** — a §6.4.3 `hasRows` / `hasCols`-admitted inter block that overhangs the visible frame (partial superblocks: any dimensions not a multiple of 64) wrote its predicted samples past the MiCols*8 x MiRows*8 working planes and panicked out-of-bounds on a **legal** stream; §8.5.1 `predict_intra` and §8.6.2 `reconstruct` already clipped their stores, §8.5.2 `predict_inter` now does the same. Found by (and pinned with) the new 176x144 `qcif-inter-gop` corpus fixture — 12 frames of continuous zoom, byte-exact after the fix (round 406)
- **§8.1 step-2 loop-filter gate: `loop_filter_level == 0` disables the whole §8.8 process** — the frame loop filter was invoked unconditionally after reconstruction; §8.1 step 2 runs it only "if loop_filter_level is not equal to 0". With `loop_filter_delta_enabled = 1`, the §8.8.1 `LvlLookup` init adds the ref/mode deltas to the (zero) frame level, so the default +1 INTRA ref-delta lifted intra edges to `lvl = 1` and filtered them even on level-0 frames — the `superframe-2` corpus divergence (scattered ±1 samples on every frame, all of which code `level=0` with live deltas). With the gate, `superframe-2` decodes **byte-exact across all 16 shown frames** (hidden alt-refs included) and every fixture in the 16-stream staged corpus is now byte-exact; pinned by `superframe2_keyframe_byte_exact` + the new full-sequence `superframe2_sequence_byte_exact` (round 406)
- **§7.2.10 segmentation feature persistence across frames** — `decode_vp9_sequence` parsed every uncompressed header independently, so an inter frame with `segmentation_update_data = 0` decoded with an all-zero `FeatureEnabled` / `FeatureData` table instead of keeping the previous frame's values (§7.2.10: "the segmentation parameters should keep their existing values"). Skip=0 blocks on such frames dequantized at `base_q_idx` instead of the segment-adjusted qindex (`SEG_LVL_ALT_Q`), and the `SEG_LVL_SKIP` / `SEG_LVL_REF_FRAME` / `SEG_LVL_ALT_L` features were likewise lost. The feature table (+ `abs_or_delta_update`) now persists across the sequence, cleared by §7.2 `setup_past_independence( )` on key / intra-only / error-resilient frames and rewritten by `update_data = 1` frames. The `segments-aq-mode` corpus fixture — whose P-frames all carry `update_data = 0` — goes from 524/1224 differing bytes on frames 2/3 (max |delta| 26) to **byte-exact across all four frames**; the divergence-bound regression test is replaced by full-sequence exactness (round 406)
- **§7.2.8 loop-filter delta persistence across frames** — same family: `loop_filter_ref_deltas` / `loop_filter_mode_deltas` from a `loop_filter_delta_update = 1` frame now persist into later `delta_update = 0` frames (per-delta: an individually absent update keeps the prior value), reset to the `[1, 0, -1, -1]` / `[0, 0]` defaults by `setup_past_independence( )`. Previously every frame resolved absent deltas against the past-independence defaults, which is only correct for intra frames or when no prior frame ever updated them (round 406)

- **whole-corpus sequence validation** — new `full_corpus_sequences_byte_exact` test: all 16 staged fixtures decode fully byte-exact through `decode_vp9_sequence` (IVF demux → Annex B split → sequence decode). This corpus-validates inter paths previously covered only by unit tests: the profile-1/2/3 P-frames exercise §8.5.2 motion compensation at 4:4:4 chroma (no sub-8x8 MV averaging) and 10/12-bit depth (bit-depth-scaled convolution clamps), and the two `auto-alt-ref` streams carry 64 + 117 real compound (`ref_frame[1] > NONE`) blocks, so the §8.5.2 `Round2( p0 + p1, 1 )` compound average is now corpus-validated end-to-end (round 406)

- **corpus extension: 4:2:2 inter + intra-blocks-in-inter** — two new staged fixtures generated with the black-box reference binaries (commands + SHA-256 in each fixture's notes.md): `profile-1-yuv422-8bit-inter` (the corpus's first 4:2:2 stream — keyframe + 3 P-frames driving the `subsampling_x=1 / subsampling_y=0` chroma geometry through §8.5.2 motion compensation, §6.4.22 UV tx sizing and the §8.8 loop filter) and `intra-blocks-in-inter` (a mid-GOP scene cut under fixed keyframe interval, coding 62 intra blocks inside P-frames — the §6.4.13 `is_inter=0` arm, §6.4.15 intra mode info and §8.5.1 intra prediction inside an inter frame). Both decode byte-exact and join the whole-corpus sweep (round 406)

### Other

- **NEARESTMV / NEARMV mode mapping** — both P-frame encoders map a searched vector that equals a §6.5 predictor onto the predictor-referencing §6.4.16 mode instead of `NEWMV`: `NEARESTMV` / `NEARMV` code **no** §6.4.20 mv-diff bits (the decoder recovers the vector from the same shared `find_mv_refs` / `find_best_ref_mvs` scan the writer verifies against), so uniform-motion regions pay the MV syntax once and reference it thereafter; compound blocks map only when **both** lists match. Pinned at the assembler level: a multi-leaf frame coding the established vector as `NEARESTMV` is strictly smaller than the all-`NEWMV` equivalent (round 391)
- **compound inter encode** — the tree encoder's per-leaf candidate sweep gains the `[ LAST, ALTREF ]` compound pair whenever a second reference is present and the header's sign biases admit it (§6.3.12 `compoundReferenceAllowed`; the pair is exactly the §6.3.18 fixed/variable layout): compound `ZEROMV` scores the §8.5.2 `Round2( p0 + p1, 1 )` average of both co-located references (the cross-fade predictor, via the new decoder-mirror `predict_inter_leaf2`), compound `NEWMV` pairs the per-reference searched winners with the ALTREF-list vector re-snapped against its own §6.5.12 `BestMv` parity gate. Such frames code `reference_mode = ReferenceModeSelect`; the lossy sequence encoders set `ref_frame_sign_bias = [0, 0, 1]` (ALTREF = slot 1 = the keyframe) so compound is live through the public API. Pinned: a cross-fade frame (pixel average of keyframe and previous frame) codes 2x+ fewer bytes than with compound forbidden, and decodes to exactly the encoder's reconstruction (round 391)
- **multi-reference inter encode** — `encode_pframe_lossy_tree_motion` gains an optional `GOLDEN` reference: every leaf evaluates each available reference (leaf-level integer full search + sub-pel refinement, ZEROMV vs NEWMV per reference, §6.5 predictors derived with the candidate's own `ref_frame`) and codes the winner's §6.4.17 `ref_frame`. The lossy sequence encoders park the keyframe's reconstruction as a long-term GOLDEN (`ref_frame_idx = [0, 1, 1]`; the keyframe fills every §8.10 slot, P-frames refresh only slot 0). Pinned: on A→B→A content the returning frame codes 4x+ fewer bytes than LAST-only, mirror-exact through `decode_vp9_sequence`'s slot threading (round 391)
- **sub-pel motion search** — `refine_leaf_mv_subpel` refines each leaf's vector around the integer winner by scoring candidates with the decoder's own §8.5.2 interpolation (`predict_inter`, two-pass 8-tap `subpel_filters` convolution), a coarse-to-fine descent at half- → quarter- → eighth-pel (the last only under the §6.5.13 `use_mv_hp` gate; even steps preserve the §6.4.20 difference parity so every candidate stays codeable). Both P-frame encoders use it (and probe pure sub-pel motion on blocks whose integer winner is `(0, 0)`). Pinned on exact half-pel translation: lossless and lossy encodes both code fewer bytes than full-pel-only, byte-exact / mirror-exact through the decoder (round 391)
- **content-adaptive inter partition tree + per-block inter transform-size selection** — the lossy P-frame encoder graduates from the fixed all-`BLOCK_8X8` / inferred-`TX_8X8` layout: `plan_inter_partitions` merges uniform-motion regions into leaves up to `BLOCK_64X64` (per-8x8 integer MV field, bottom-up merge on vector agreement), and `select_inter_leaf_tx` elects each non-skip leaf's §6.4.10 transform size by trial forward-DCT + §8.6 quantization at every codeable size (cost = nonzero tokens + per-block overhead, ties to the larger transform; inter blocks are `DCT_DCT` at every size per §6.4.25) under `TX_MODE_SELECT`. A **skip-if-no-gain guard** codes a leaf's residual only when it strictly reduces the leaf's SSE — static-noise P-frames drop 182 B → 20 B at q=60 (all-skip once the keyframe is as close as the quantizer allows) and the chain reaches its quantized fixed point instead of re-coding noise every frame. `quantize_block_tx` breaks the half-step tie toward zero (equal error, cheaper token). Pinned: planner merge/split, tx-election adaptation (smooth 64x64 residual → `TX_32X32`, localised dense noise → small tx), tree-vs-fixed rate win, full decoder-mirror equality (round 391)
- **§6.4.3 inter tree assembler** (`assemble_inter_frame_tree`) — the inter counterpart of `assemble_keyframe_tree`: arbitrary partition trees with per-leaf `tx_size` (coded through the §6.4.10 tree exactly when `read_tx_size( allowSelect = !skip )` codes it, validated against the inferred size otherwise — `TX_MODE_SELECT` inter frames now assemble), per-leaf `ref_frame` pair / mode / MVs / switchable filter via an `InterTreePlanner` called in decode order over the shared `Vp9FrameState`, and the §6.3.18 `setup_compound_reference_mode` shared-code compound config. The legacy all-8x8 `assemble_inter_frame_planned` delegates through it (pinned byte-identical). Pinned: mixed 64x64/HORZ/VERT/SPLIT all-skip trees copy their reference verbatim, per-leaf `TX_32X32`/`TX_16X16`/`TX_8X8`/`TX_4X4` mixes decode, and the leaf-validation rejections (round 391)
- **decoder OOM guard** — a fuzz-found (scheduled-run artifact) out-of-memory: a syntactically valid §6.2 header can claim up to 65536×65536 and `decode_single_frame` allocated the MI-padded `CurrFrame` planes (~17 GiB worst case) before any tile data was validated. Frames whose MI-padded luma picture size exceeds 35 651 584 samples — the largest `Max luma picture size` any VP9 level defines (levels 6/6.1/6.2) — are now rejected as `Unsupported` before any frame-geometry-sized allocation, on both public decode entries. Regression pinned with the original 41-byte fuzz artifact (round 391)

- **per-block skip election for P-frames** — the `InterBlockPlanner` contract gains a `skip` decision: a skip block codes no §6.4.21 residual (the decoder reconstructs it from §8.5.2 prediction alone), elected only when the block's quantized residual is all-zero so the reconstruction is bit-identical minus the end-of-block bits. Lossy P-frames pre-compute every transform block's quantized tokens right after prediction (same §6.4.21 grid the residual writer walks), elect skip per MI, replay the decoder's reconstruction immediately for non-skip blocks, and serve cached tokens through the coefficient callback; lossless P-frames elect skip on exactly-predicted blocks (the WHT of a zero residual is zero tokens), preserving byte-exactness. Pinned: an exact-prediction lossy P-frame codes < 100 B all-skip and reconstructs equal to its reference; static-sequence P-frames converge an order of magnitude below the keyframe; a static lossless pair stays byte-exact (round 387)
- **rate control** — new public `encode_vp9_lossy_sequence_rc(frames, w, h, target_bytes_per_frame)`: every frame is coded at the lowest `base_q_idx` whose coded size fits the budget, via an exact per-frame binary search over `1..=255` (≤ 8 trial encodes; the whole chain is byte-deterministic so the accepted probe's encode is reused). Keyframe probes rerun the content-adaptive planner per candidate quantizer; P-frames motion-search against the chosen previous reconstruction, keeping the decoder mirror exact at whatever quantizer each frame lands on. A budget below the syntax floor returns the `q == 255` encode best-effort (still decodable). Budget compliance, monotone quality-vs-budget, best-effort, and rejection paths pinned (round 387)
- **lossy P-frames upgrade to the §6.4.10 inferred `TX_8X8`** — `assemble_inter_frame_planned` gains a `tx_mode` parameter (blocks code the inferred `Min( maxTxSize, biggest-for-mode )` size, no per-block tx bits; `TxModeSelect` rejected as a later step, lossless pinned to `Only4x4`); `encode_pframe_lossy_motion` codes `Allow8x8`, so each `BLOCK_8X8` inter block's luma residual is one `TX_8X8` DCT (chroma follows §6.4.22) through the dqDenom-aware quantizer — the lossy-sequence chain-mirror tests now exercise `TX_8X8` P-frames end-to-end unchanged (round 387)
- **content-adaptive partition + transform planner** (`plan_keyframe_tree`) wired into the public lossy path — an encoder-side heuristic on the superblock tree: split where the four quadrant means deviate from the node mean by more than one §8.6.1 AC quantizer step (or at uncontained frame-edge nodes); leaves code the largest §6.4.10-codeable transform under `TX_MODE_SELECT` and pick `y_mode` / `uv_mode` by trial §8.5.1 prediction SAD at the leaf's transform-block granularity (`select_leaf_modes`). Pinned: flat content plans one `BLOCK_64X64`/`TX_32X32` leaf per superblock, quadrant-contrast content four 32x32 leaves, the threshold scales with q, and mixed content codes fewer bytes than the fixed all-4x4 engine at the same quantizer (round 387)
- **tree-plan lossy keyframe encoder** (`encode_keyframe_lossy_tree`) — the decoder-mirror loop generalised over every partition / transform size a `KeyframeTreePlan` elects: §8.5.1 prediction at the block's actual tx size, forward transform with the decoder-derived §6.4.25 `TxType`, §8.6.2 `dqDenom`-aware quantization, and the decoder's integer reconstruction replayed — decoder output equals encoder in-loop state bit-for-bit for any plan (pinned across `TX_32X32` / `TX_16X16` / `TX_8X8` uniform trees, ADST-mode 16x16 mixes, and partial-superblock geometries). The §8.5.1 / §8.6.2 stores are clipped at the allocated working extent, fixing a decoder-side out-of-bounds panic on legal streams whose §6.4.3 `hasRows`/`hasCols`-admitted blocks overhang the frame edge (regression test decodes an overhanging-32x32-leaf layout) (round 387)
- **tree-plan keyframe assembler** (`assemble_keyframe_tree`) — arbitrary §6.4.3 partition trees with per-leaf `tx_size` / modes / skip / segment (coded through the §6.4.10 tree under `TX_MODE_SELECT`, validated against the inferred size otherwise; `mi_size` cross-checked against the tree's `subsize`). Pinned through the full decoder: TX_32X32 dqDenom == 2 and TX_16X16 DC-residual probes, non-square HORZ/VERT leaves, inferred-tx validation both ways, mixed-depth mixed-tx trees, and byte-determinism (round 387)
- **general §6.4.3 partition-tree writer** (`write_partition_tree`) — any caller-chosen NONE/HORZ/VERT/SPLIT layout, mirroring `decode_partition( )` arm-for-arm (frame-edge conditional second leaf, uncodeable-edge-pick rejection, shared §9.3.2 context threading); round-trips pinned against the real decode recursion across uniform 32x32/16x16, non-square 64x32/32x64, mixed-depth sibling trees, and frame edges (round 387)
- **forward ADST8 / ADST16 + TX_32X32 quantization** — the §8.7.1.7 / §8.7.1.8 inverse ADST networks are rotation cascades whose ideal real map is invertible; the forward bases are derived from the in-crate transcription itself (scaled-impulse response matrices, Gauss-Jordan-inverted, OnceLock-cached), so `forward_transform_2d` covers every `TxType` at every size (`TX_32X32` stays `DCT_DCT`-only exactly as §6.4.25 forces). `quantize_block_tx` applies the §8.6.2 `dqDenom` (TX_32X32 tokens minimise the truncating `(tok*q)/2` dequant, error ≤ `quant/2 + 1`) and clamps into the §6.4.26-codeable CAT6 magnitude range per bit depth (`max_codeable_coef`). Round-trips through the decoder's integer inverse pinned within the DCT path's fixed-point tolerance, plus a per-impulse F·M == I probe (round 387)
- **lossy video sequence encoder** — new public `encode_vp9_lossy_sequence(frames, w, h, base_q_idx)`, the round's capstone: a lossy keyframe followed by lossy P-frames with per-block `ZEROMV` / `NEWMV` integer motion search, each quantizing the forward-DCT inter residual (§6.4.25: inter blocks are `DCT_DCT`) against the previous frame's in-loop **reconstruction** — `encode_pframe_lossy_motion` motion-searches over the reconstructed (not source) reference and replays the decoder's §8.6.2 reconstruction in place, so encoder and decoder never drift across the chain. Pinned by a chain-level decoder-mirror test: a 4-frame translating sequence decodes with bounded per-frame MSE (no drift), the final hop re-encodes byte-identical from the *decoder's* frame-2 output as reference, and its returned `ReconState` equals `decode_vp9_sequence`'s final frame sample-for-sample; empty/lossless-qindex/short-buffer rejections pinned (round 384)
- **NEWMV integer motion search** for the lossless P-frame encoder — the inter assembler gains a planner API (`assemble_inter_frame_planned` + `InterBlockPlanner`): the per-block planner is called in §6.4.3 partition (= decode) order with the shared `Vp9FrameState` *before* each block is written, returning the block's `(y_mode, mv)`. `encode_pframe_lossless_motion` full-searches each 8x8 luma block over ±8 integer pixels (edge-clamped SAD matching the §8.5.2.4 full-pel sampling), derives the §6.5.12 `BestMv` with the **shared** `find_mv_refs` / `find_best_ref_mvs` over the same state the writer reads, elects `NEWMV` on a clear SAD win, snaps the MV difference to the §6.4.20-codeable grid when the §6.5.13 `use_mv_hp( BestMv )` gate disables the eighth-pel bit (the no-hp decode fixes `hp == 1`, so only even-magnitude differences are codeable; the snap merely shifts the prediction, which the exact WHT residual absorbs), and §8.5.2-predicts each block with the vector actually coded. P-frames switch to **error-resilient** framing (with `allow_high_precision_mv`), pinning the §7.2.6 `UsePrevFrameMvs == 0` derivation identically on both sides — eliminating a latent encoder/decoder candidate-scan asymmetry the all-`ZEROMV` streams never tripped (the writer holds no previous-frame motion field; a `NEWMV` plan on a non-error-resilient header is now rejected). Pinned: on translating content (pattern shifted (3, 5) px) the motion-search P-frame codes **less than half** the forced-`ZEROMV` bytes and both stay byte-exact through `decode_vp9_sequence`; all prior sequence tests (moving 3-frame, 5-frame chain, partial-SB, mostly-static) now run the motion path unchanged (round 384)
- forward ADST4 + **intra mode selection** — `forward_transform_2d` generalises the forward transform over all four §6.4.25 `TxType`s: a new `fwd_adst4_1d` inverts the §8.7.1.6 inverse ADST4 (the inverse-DST-VII basis with amplitude `A = 2√2/3` — every `SINPI_i_9` constant equals `round(16384·A·sin(iπ/9))` — inverted via the DST-VII orthogonality `Σ sin² = 9/4`), round-trip-validated within ±4 through the decoder's integer inverse for all four `TxType`s. On top of it, `select_keyframe_modes` picks each MI block's `y_mode` / `uv_mode` from all ten §7.4.5 intra modes by trial §8.5.1 prediction SAD against the target, and the lossy encoder predicts/transforms/reconstructs each block with the §6.4.25 `TxType` the decoder derives for the coded mode (`mode2txfm_map`), keeping the bit-exact decoder mirror (the recon pin now runs on the mode-selected path). On vertical-stripe content the selection elects directional luma modes and codes a strictly smaller stream than forced-DC at the same quantizer with distortion in the same near-transparent regime (pinned) (round 384)
- **lossy keyframe encoder** — new public `encode_vp9_lossy(pixels, w, h, base_q_idx)` (`1..=255`): per coded 4x4 block the encoder predicts with the decoder's §8.5.1 process over its in-loop reconstruction planes, forward-DCT-transforms the `target − prediction` residual (`forward_dct_2d`), quantizes with the §8.6.1 quantizers (`quantize_block`, round-to-nearest so the dequantized coefficient error is ≤ `quant / 2`), and replays the decoder's §8.6.2 dequant + **integer** inverse + `Clip1` reconstruction — so the encoder's reference state and the decoder's output are **bit-identical** (pinned by a test comparing the returned `ReconState` against `decode_intra_frame` sample-for-sample on all three planes). Distortion and stream size scale correctly with `base_q_idx` (MSE(q=40) ≤ MSE(q=200), size(q=200) ≤ size(q=40), pinned), `base_q_idx == 1` is near-lossless (max sample error ≤ 12 on noise, pinned), and the lossless-qindex/short-buffer/degenerate-geometry rejections are pinned (round 384)
- **lossless inter (P-frame) sequence encoder** — new public `encode_vp9_lossless_sequence(frames, w, h)`: a keyframe followed by `ZEROMV` P-frames each coding the exact `frame − prediction` residual, decoding **byte-exact frame-for-frame** through `decode_vp9_sequence` (the §8.5.2 motion-compensation and §8.10 reference-buffer threading exercised with real coded content for the first time on the encode side). The inter assembler is generalised (`assemble_inter_frame_zeromv`) to carry a per-block coefficient source next to the all-skip path; the encoder predicts every MI block with the decoder's own §8.5.2 `predict_inter` (visible-extent reference planes exactly like the §8.10 `FrameStore` crop, padded-region prediction edge-clamped via `lastX`/`lastY`), forward-WHT-transforms the residual, and relies on the lossless `Clip1( pred + residual ) == target` invariant so each frame's reconstruction *is* the next frame's reference. The §6.4.4 `EobTotal == 0 ⇒ skip` rewrite stays symmetric through the shared `decode_block_apply`. Validated: 3-frame moving-content chain (translating gradient + moving square, 48x32), 5-frame chain (32x24), non-multiple-of-8 geometry (36x20), and a mostly-static pair whose P-frame codes >4x smaller than its keyframe; empty/short-input rejections pinned (round 384)
- lossless keyframe encoding across **all four VP9 profiles** — new public `encode_vp9_lossless_444` (profile 1: 8-bit 4:4:4) and `encode_vp9_lossless_hbd` (profile 2: 10/12-bit 4:2:0; profile 3: 10/12-bit 4:4:4, native `u16` sample planes), generalising the `pixel_encoder` reconstruction-mirror over the §6.2.2 profile / bit-depth / subsampling triple. The high-bit-depth path exercises the §6.4.26 CAT6 `5 + BitDepth - e` high-bit token prefix with real content (10/12-bit residual ranges) and the exact WHT round-trip at the wider ranges. All validated sample-exact through `decode_intra_frame` (pseudo-random noise per profile), with range / bit-depth / length rejections pinned (round 384)
- **lossless pixel-exact keyframe encoder** — `encode_vp9` now encodes the input samples: it emits a lossless (`base_q_idx == 0`) keyframe that the full decoder reconstructs **byte-exact** back to the input planar frame (`decode_vp9( encode_vp9( pixels ) ) == pixels`, bit-for-bit). The new `pixel_encoder` module mirrors the decoder's own reconstruction loop: per coded transform block (visited in exactly the §6.4.21 `residual( )` decode order via the frame assembler's coefficient callback) it runs the decoder's §8.5.1 `predict_intra` over encoder-held reconstruction planes (zero-initialised like `CurrFrame`, threaded with the decoder's `AvailL || x > 0` / `AvailU || y > 0` / `not_on_right` availability derivation), forms the `target − prediction` residual, forward-WHT-transforms it exactly, and replays the decoder's §8.6.2 `reconstruct_block` so the next block's prediction sees the decoder's state. Targets are edge-replicated to the MI-padded working extents. Validated byte-exact through `decode_intra_frame` / `decode_vp9` across pseudo-random noise (64x64, 40x24, 128x96), 0/255 checkerboard extremes (CAT6 tokens), gradients, degenerate geometries (1x1 / 3x5 / 8x1 / 1x16), and an 11-geometry public-API sweep (1x1 through 256x144); plus byte-determinism, content-sensitivity, and bad-input rejection (round 384)
- forward transforms (`fwd_transform`) — the encoder-side forward maps derived exclusively from the spec's §8.7 inverse listings. `forward_wht_2d` is a **perfect** inverse of the §8.7.2 lossless decode path: the §8.7.1.10 butterfly at `shift == 0` is proven an exact integer involution (`s ± u` parity argument documented in the module), so the forward map is the same butterfly in the opposite pass order, and the §8.6.1 lossless quantizer (4) cancels the row-pass `>> 2` bit-exactly — 2000-vector random + 8/10/12-bit extreme-range round-trips through the decoder's dequant + inverse-WHT are asserted exact, with worst-case coefficient magnitude pinned inside the §6.4.26 CAT6 codeable range. `forward_dct_2d` evaluates the forward DCT-II basis matching the §8.7.1.3 inverse-DCT-III (`1/√2` DC row, `2/N` per-pass normalization, `2^Min(6, n+2)` pre-compensation of the §8.7.2 column rounding), validated to invert the decoder's integer inverse within a small fixed-point tolerance across all four transform sizes (round 384)

- §6.2 / §6.3 / §6.4 inter **frame assembler** + public `encode_vp9_pframe_sequence` — the capstone: `encode_vp9` can now produce a **complete, decoder-reconstructible inter (P-)frame** in addition to the keyframe. `assemble_inter_frame_all_skip_zeromv` threads the round's writers into a frame — the §6.2 inter uncompressed header, the §6.3 inter compressed header, and a single-tile §6.4 payload walking the all-`BLOCK_8X8` partition recursion (`PartitionProbsKind::Inter`) writing each leaf via `write_inter_block` as an all-skip, single-reference-`LAST`, `ZEROMV` block. With zero motion and no residual every block copies its co-located reference samples, so the P-frame reconstructs to a verbatim copy of its `LAST` reference. The new public `encode_vp9_pframe_sequence(width, height, num_pframes)` emits a keyframe + N P-frames in decode order. Validated **end-to-end through the full decoder** (`decode_vp9_sequence`, incl. §8.5.2 motion compensation + the §8.10 reference-buffer threading): the P-frame reconstructs **byte-exact** against the keyframe's flat-DC fill across 64x64, 128x64 (two-superblock partition/neighbour threading), and 40x24 (frame-edge partition splits); plus byte-determinism, the keyframe rejection, a 3-P-frame public-API sequence pinned byte-exact frame-for-frame, the zero-pframe (keyframe-only) case, and the degenerate-geometry rejection. This takes the VP9 encoder past keyframe-only: it now assembles decoder-reconstructible inter frames end-to-end. The residual/MV machinery to carry a *non-trivial* inter encode (forward transform + motion search) is the next milestone; the structural inter path is complete and corpus-decoder-validated (round 381)
- §6.3 inter **compressed-header writer** — `write_compressed_header_inter` emits a conformant §6.3 inter compressed header that leaves every probability bank at its §10.5 default (no forward updates), inverting `parse_compressed_header_inter_with_ctx` field-for-field. After the intra-shared prefix (§6.3.1 / §6.3.2 / §6.3.7 / §6.3.8) it codes the inter tail: §6.3.9 `read_inter_mode_probs`, the §6.3.10 `read_interp_filter_probs` (only when the frame filter is SWITCHABLE), §6.3.11 `read_is_inter_probs`, §6.3.12 `frame_reference_mode` (the new `write_frame_reference_mode` derives `compoundReferenceAllowed` from the §6.2.5 sign-bias exactly as the parser does, and codes `non_single_reference` / `reference_select` or no bits), §6.3.13 `frame_reference_mode_probs` (the three `reference_mode`-gated sweeps), §6.3.14 `read_y_mode_probs`, §6.3.15 `read_partition_probs`, and §6.3.16 `mv_probs` (the four-phase cell layout incl. the conditional high-precision tail) — every `diff_update_prob` / `update_mv_prob` coded as a no-update `B(252) == 0`. 7 tests round-trip the written header back through `parse_compressed_header_inter` and assert the parsed `reference_mode` / `tx_mode` match and every bank (inter_mode / is_inter / comp_mode / single_ref / comp_ref / y_mode / partition / mv / interp_filter) equals its §10.5 default: single / compound / select reference modes, switchable filter, high-precision MV, all five tx-modes, and the compound-when-not-allowed rejection. No decode-path change (round 381)
- §6.2 inter **uncompressed-header writer** — `write_uncompressed_header` now emits the inter (non-intra-only, shown) frame branch in addition to the key-frame branch: `frame_type = 1`, the `reset_frame_context f(2)` (when not error-resilient), `refresh_frame_flags f(8)`, the three `ref_frame_idx f(3)` + `ref_frame_sign_bias f(1)` pairs, the §6.2.5 explicit-`frame_size` path (every `found_ref` flag coded 0 followed by the explicit `frame_size` — the writer never adopts a reference's dimensions), `allow_high_precision_mv f(1)`, and the §6.2.7 `interpolation_filter` (the new `write_interpolation_filter` inverts the `literal_to_type` table). 7 new tests round-trip inter headers back through `parse_uncompressed_header_with_refs`: minimal, high-precision MV, all five interpolation filters (incl. SWITCHABLE), reset-context / frame-context-idx, error-resilient (which forces `frame_context_idx = 0`), and the intra-only-inter rejection. The intra-only inter branch (`show_frame == 0`) remains `Error::Unsupported`. No decode-path change (round 381)
- §6.4.11 / §6.4.16 inter **block writer** — `inter_block_writer::write_inter_block`, the inverse of `BlockDecoder::decode_block_inter( )` for `MiSize >= BLOCK_8X8`, integrates the round's leaf writers into a complete inter-block encode. It re-walks the §6.4.11 sequence — §6.4.12 `inter_segment_id` (non-temporal path), §6.4.8 `read_skip`, §6.4.13 `read_is_inter`, §6.4.10 `read_tx_size( !skip )`, §6.4.17 `read_ref_frames`, the §6.5 MV-reference scan, the `inter_mode` + switchable `interp_filter` tokens, §6.4.18 `assign_mv`, the §6.4.21 inter residual — writing each element a caller `InterBlockSpec` dictates. The MV prediction is the **shared decode code**: the writer runs `geom.find_mv_refs( ) / find_best_ref_mvs( )` over the same `Vp9FrameState` the decoder reads, so the `NearestMv` / `NearMv` / `BestMv` predictors and the `ModeContext` selecting the inter-mode probability row are bit-identical, and `NEWMV` codes the difference onto the derived `BestMv`. The §6.4.4 fan-out via `decode_block_apply` threads the per-block ref-frames / interp-filter / MVs into the frame-wide arrays so the next block reads the right neighbour context. A new `write_residual_inter` adds the inter residual arm (unconditional `DCT_DCT`, `is_inter` token context). A `#[cfg(test)] decode_inter_blocks_for_test` helper decodes a written block list at the mode-info + residual-token level (mirroring `decode_block_inter`'s §6.4.11 arg assembly, omitting only the §8.5.2 motion-comp pixel reconstruction, which emits no syntax). 8 tests round-trip: single ZEROMV, NEWMV (full MV-prediction chain), switchable interp filter, compound reference, two-block neighbour-context threading, non-skip DC residual, TX_MODE_SELECT tx-size coding, and the sub-8x8 rejection. No decode-path change (round 381)
- §6.4.13 / §6.4.16 / §6.4.17 inter **mode-info writers** — `inter_mode_writer`, the inverse of the `read_is_inter( )` / `read_ref_frames( )` / `inter_mode` / `interp_filter` decode primitives, completes the non-MV inter mode-info encode surface. `write_is_inter` codes the §6.4.13 `is_inter` flag (`BINARY_TREE` under `is_inter_prob[ is_inter_context( ) ]`, no bits on the SEG_LVL_REF_FRAME override path). `write_ref_frames` inverts §6.4.17 across all three reference modes: under `REFERENCE_MODE_SELECT` it codes the `comp_mode` bit (`comp_mode_context`), then for a compound pair recovers `comp_ref` from which `CompVarRef` entry sits in the slot complementary to `CompFixedRef` (`comp_ref_context`), and for a single pair codes `single_ref_p1` (LAST vs golden/altref) and the conditional `single_ref_p2` (GOLDEN vs ALTREF) under `single_ref_p1_context` / `single_ref_p2_context` — rejecting any pair illegal for the active mode. `write_inter_mode` codes the per-block §6.4.16 inter `y_mode` as the `INTER_MODE_TREE` offset `y_mode − NEARESTMV` under `inter_mode_probs[ ModeContext ]`, and `write_interp_filter` codes the switchable `INTERP_FILTER_TREE` token (only when the frame filter is `SWITCHABLE`). 8 tests round-trip every value back through the real `read_is_inter` / `read_ref_frames` / `tree_decode`: both is_inter values (+ the seg-active no-bits path), all single references, both compound variable refs, the SELECT-mode single+compound pairs, all four inter modes across all 7 contexts, and the switchable / non-switchable filter paths. Probability tables sourced from the shared `FrameContext::default()` (§10.5). No decode-path change (round 381)
- §6.4.18 / §6.4.19 / §6.4.20 motion-vector **writers** — `mv_writer`, the inverse of the `assign_mv( )` / `read_mv( )` / `read_mv_component( )` decode primitives, lands the first inter-frame encode leaf. `write_mv_component` decomposes a signed eighth-pel difference component into its §6.4.20 fields — `mv_sign`, `mv_class` (recovered by `mv_class_of`: class 0 is magnitude 1..=16, class `k>0` is the band `[base_k+1, 2·base_k]` with `base_k = CLASS0_SIZE << (k+2)`), and either the class-0 `bit`/`fr`/`hp` triple or the higher-class LSB-first `mv_bit` offset loop + `fr`/`hp` — writing each with the matching decode probability. `write_mv` derives the §6.4.20 `mv_joint` from which difference components are non-zero (gating `UseHp` on the shared §6.5.13 `use_mv_hp( BestMv )`), and `write_assign_mv` inverts §6.4.18: `NEWMV` writes a per-list `read_mv( )` difference onto `BestMv`, while `NEARESTMV` / `NEARMV` / `ZEROMV` code no MV bits and the writer verifies the supplied vector equals the corresponding predictor. 8 tests round-trip every value back through the real `mv::read_mv_component` / `read_mv` / `assign_mv` (incl. the class-band boundary derivation). No decode-path change (round 381)
- top-level keyframe **frame assembly** — `encode_vp9` now produces a complete, decoder-reconstructible VP9 keyframe instead of returning `Error::NotImplemented`. The new `frame_writer` assembler threads the encoder writers into a frame: the §6.2 uncompressed header (with `header_size_in_bytes` set to the compressed-header length), the §6.3 intra default-probability compressed header, and a single-tile §6.4 payload built by walking the §6.4.3 all-`BLOCK_8X8` partition recursion (`partition_writer`) and writing each leaf's §6.4.4 mode info + §6.4.21 residual (`block_writer`) into one §9.2 bool encoder. The emitted frame is an all-skip `DC_PRED` keyframe (a flat DC reconstruction) — structurally complete but not yet a pixel-accurate encode of the input samples. Validated end-to-end through `decode_intra_frame` / `decode_vp9`: single-SB, partial-SB (40x24 frame-edge splits), two-SB-wide (128x64), an all-skip-flat-128 reconstruction pin, a non-skip DC-residual pin reconstructing the top-left block to `128 + r` (independently computed via §8.6.1 dequant + §8.7 inverse transform), per-segment-id segmentation, profile-2 10-bit, and byte-determinism. A public `tests/encode_keyframe.rs` suite sweeps the encode → decode round-trip across 1x1 through 256x144 (incl. degenerate strips), and an `encode_keyframe` cargo-fuzz target pins the no-panic contract over the whole encode → decode path (round 378)
- §6.4.4 keyframe intra **block writer** — `block_writer`, the inverse of `BlockDecoder::decode_block_intra( )` for `MiSize >= BLOCK_8X8`. Derives the §9.3.2 neighbour bundles (`NeighbourSkips` / `NeighbourTxSizes` / `IntraFrameNeighbours`) from the shared `Vp9FrameState`, writes the §6.4.7 segment id, the §6.4.6 mode info (`read_skip` / `read_tx_size(1)` / `default_intra_mode` / `default_uv_mode`), the §6.4.21 residual, then fans the per-MI values into the frame-wide arrays via `decode_block_apply` so the next block reads the correct neighbour context. A `#[cfg(test)] decode_keyframe_blocks_for_test` helper walks a fixed block list through the real `decode_block_intra`; 5 tests round-trip single 8x8, two adjacent 8x8 (neighbour threading), skip=true, BLOCK_16X16 under TX_MODE_SELECT, and the sub-8x8 rejection. No decode-path change (round 378)
- §6.4.21 **residual encode driver** — `residual_writer`, the inverse of `BlockDecoder::residual( )`. Mirrors the per-plane / per-4x4 grid walk: per-plane tx-size (§6.4.22 `get_uv_tx_size`), §6.4.25 `TxType` selection (chroma / TX_32X32 / 4x4-lossless `DCT_DCT` overrides), `get_scan` order, per-block `TokenBlockCtx`, the `write_tokens` emit, and the §6.4.21 trailing nonzero write-back into the `AboveNonzeroContext` / `LeftNonzeroContext` strips. 4 tests re-decode written residuals through the real `tokens( )` decoder across the multi-block nz write-back chain (8x8 DC-only, dense 4x4 grid, 16x16 high-magnitude, skip no-op). No decode-path change (round 378)
- §6.4.24 block-level **`write_tokens` driver** — the residual encode counterpart to the `tokens( )` decode driver. Given a quantized transform block in raster order (length `segEob`), it walks the §6.4.25 `scan` order and replays the §9.3.2 `ctx` derivation **exactly** as the decoder does — DC context from the OR-reduced `nz` above/left non-zero strips over the block's `1 << txSz` 4-sample units, AC context `(1 + cache[nb0] + cache[nb1]) >> 1` from `token_cache_neighbours` over a running `ENERGY_CLASS` token cache — using only coefficients written at strictly-earlier scan positions, so the encode/decode contexts agree bit-for-bit. It emits `more_coefs == 1` up to the end-of-block (the scan index one past the last non-zero coefficient), suppressing the `more_coefs` flag immediately after a `ZERO_TOKEN` to mirror the decoder's `check_eob` latch, then `more_coefs == 0` unless the block fills all `segEob` positions, and returns the same non-zero flag `tokens( )` returns for the §6.4.21 `nz` write-back. The per-symbol path composes the existing `write_token` / `write_coef` primitives under `build_token_probs(cell)`. 8 tests round-trip blocks through the real `tokens( )` decoder and assert the recovered block + non-zero flag match: DC-only, all-zero, interior `ZERO_TOKEN` runs, a full block with no terminator, a non-zero DC-context, ADST neighbour selection, a dense pseudo-random 8x8 block, and a CAT6 high-magnitude 16x16 block at 10-bit. No decode-path change (round 375)
- §6.4.3 **partition-syntax writer** — `partition_writer`, the inverse of the §6.4.3 `decode_partition( )` recursion, lands the frame-body partition layer the keyframe encoder's tile walk drives. `write_partition_type` inverts §6.4.3 `decode_partition_type`: it mirrors the §9.3.1 tree selection (interior `partition_tree[6]` under `probs[node]`; right-edge `cols_partition_tree[2]` at `probs[1]`; bottom-edge `rows_partition_tree[2]` at `probs[2]`; corner = inferred `PARTITION_SPLIT`, no bit), rejecting any partition illegal for the active edge tree. `write_partition_8x8` re-walks the §6.4.3 recursion in lock-step with the decoder — threading the same `PartitionContextState` strips, resolving `ctx` via the shared §9.3.2 `partition_plane_context`, and applying the §6.4.3 tail write-back — for an all-`BLOCK_8X8`-leaf layout (interior 8x8 → `PARTITION_NONE`; larger / frame-edge nodes → `PARTITION_SPLIT`), invoking a per-leaf callback at every §6.4.4 block call site in TL→TR→BL→BR order. `PartitionProbsKind::row_for_writer` re-exposes the decoder's own §9.3.2 probability row so encoder and decoder code each branch with the identical probability. 5 tests round-trip the written partition stream back through the real `decode_partition` and assert the leaf set matches exactly: a single 64x64 superblock (64 leaves), a 16x16 frame (4 leaves), a 24x40 non-multiple-of-8 frame (frame-edge split arms), a 128x64 two-superblock frame, and a 1x1-MI corner frame (all splits inferred). No decode-path change (round 375)
- §6.4.6 keyframe intra **mode-info writer** — `mode_writer`, the inverse of the §6.4.6/§6.4.7/§6.4.8/§6.4.10 decode primitives, completes the per-block keyframe-intra encode surface. A generic `tree_encode` resolves any §9.3.1 tree's bit path to a target leaf by reproducing the decoder's `n = tree[ n + bit ]` walk, and the element writers build on it: `write_skip` (§6.4.8 `BINARY_TREE` under `skip_prob[ctx]`, no bits when `seg_feature_active(SKIP)`), `write_segment_id` (§6.4.7 7-leaf `SEGMENT_TREE`), `write_default_intra_mode` / `write_default_uv_mode` (§6.4.6 `INTRA_MODE_TREE` under the `kf_y_mode_probs[above][left]` / `kf_uv_mode_probs[y_mode]` rows), and `write_tx_size` (§6.4.10, coding the size-specific `TX_SIZE_{8,16,32}_TREE` only on the `TX_MODE_SELECT && MiSize >= BLOCK_8X8` path). `tx_size_is_coded` / `inferred_tx_size` expose the decoder's bit-presence gate so encoder and decoder agree. 8 tests round-trip every value back through the matching `mode_info` decoder: both skip flags across all three contexts (+ the seg-skip no-bits path), all 8 segment ids, all 10 Y modes across five (above,left) contexts, all 10 UV modes, and the full TX-size select tree (probability row derived via the decoder's own `tx_size_context`). No decode-path change (round 372)
- §6.4.24 coefficient-**token writer** — `token_writer`, the inverse of the `tokens` decode primitives, lands the per-symbol residual-encode surface that the keyframe encoder's `residual( )` will drive. `write_more_coefs` inverts the §6.4.24 EOB flag; `write_token` resolves the §9.3.3 `TOKEN_TREE` bit path to a target leaf by reproducing the decoder's `n = TOKEN_TREE[ n + bit ]` walk (picking, at each internal node, the child whose subtree contains the leaf) and codes each branch under `probs[ n >> 1 ]`; `write_coef` inverts the §6.4.26 magnitude extra-bits including the CAT6 `5 + BitDepth − e` high-bit prefix at 10/12-bit depth; and `write_coef_token` composes the EOB / token / magnitude / `L(1)` sign sequence, with `token_for_magnitude` mapping a coefficient magnitude to its `EXTRA_BITS` category. 9 tests round-trip coefficient blocks back through the in-crate `read_coef_token`: small ±1..4 tokens, interleaved zeros, every CAT1..6 boundary at 8-bit, CAT6 high-bit paths at 10- and 12-bit, a single DC coefficient, and a 64-coefficient deterministic pseudo-random block. No decode-path change (round 372)
- §6.3 compressed-header **writer** (intra, default-probability path) — `compressed_writer::write_compressed_header_intra` emits a conformant §6.3 intra compressed header that leaves every probability bank at its §10.5 default (no forward updates), driven by the new §9.2 `BoolEncoder`. It inverts `parse_compressed_header_intra_prefix` field-for-field: §6.3.1 `read_tx_mode` (`L(2)` + the `ALLOW_32X32`/`TX_MODE_SELECT` `L(1)` select, lossless → no bits), the conditional §6.3.2 `tx_mode_probs` no-update sweep (`B(252) == 0` per cell, only for `TX_MODE_SELECT`), the §6.3.7 `read_coef_probs` one-`L(1)==0`-per-active-tx-size sweep, and the §6.3.8 `read_skip_prob` three `B(252) == 0` flags. 8 tests round-trip the written header back through the real `parse_compressed_header` and assert the parsed `tx_mode` matches and the `tx_probs` / `coef_probs` / `skip_prob` banks equal their §10.5 defaults — for all five tx-modes (incl. `TX_MODE_SELECT`) plus the lossless `ONLY_4X4` case and the lossless-rejects-non-4x4 guard. No decode-path change (round 372)
- §6.2 uncompressed-header **writer** — `header_writer::write_uncompressed_header`, the inverse of `parse_uncompressed_header`, is the second encoder-bootstrap piece. A minimal MSB-first `BitWriter` provides the `f(n)` / `s(n)` / byte-aligning `trailing_bits()` primitives mirroring `BitReader`, and the header walker emits the same §6.2 field order the parser reads: frame_marker / profile (+ Profile-3 reserved bit) / show_existing_frame sentinel, then the key-frame body (frame_sync_code, §6.2.2 color_config across all four profiles incl. the Profile-2 10/12-bit and Profile-3 RGB-4:4:4 constraints, §6.2.4 frame_size, §6.2.3 render_size), the error-resilient-gated refresh_frame_context / frame_parallel_decoding_mode tail + frame_context_idx, §6.2.8 loop_filter_params (delta_enabled / per-ref + per-mode `s(6)` deltas), §6.2.9 quantization_params (`read_delta_q` inverse), §6.2.11 segmentation_params (tree/pred probs with the §6.2.12 prob_coded sentinel, the temporal_update pred-prob gate, and the §6.2.11 feature loop with the per-feature `SEGMENTATION_FEATURE_BITS` / `_SIGNED` widths), and the §6.2.13 tile_info increment chain (min/max-log2 bounded, tile_rows). 14 tests round-trip written headers back through the parser to equal field values: minimal keyframe, render override, error-resilient, loop-filter deltas, quant deltas, abs + temporal segmentation, 4K multi-tile-column, Profile-2 10-bit, Profile-3 RGB, and the show_existing_frame sentinel. Inter-frame headers are explicitly `Error::Unsupported` (next round). No decode-path change (round 372)
- §9.2 Boolean (range) **encoder** — `bool_encoder::BoolEncoder`, the arithmetic-coder inverse of the §9.2 decoder, is the first piece of the VP9 encoder bootstrap. Derived entirely from the §9.2 decode equations (no external encoder source): `write_bool( b, p )` keeps the low sub-interval (`range = split`) for `b == 0` and the high sub-interval (`low += split`, `range -= split`) for `b == 1`, where `split = 1 + (((range - 1) * p) >> 8)` is the same value the decoder computes; renormalisation settles the determined high bits of `low` into the output MSB-first with a `0xff`-run carry ripple, exactly inverting the decoder's "while range < 128 shift in a bit" loop. `new( )` emits the §9.2.1 marker bit so `init_bool( )` consumes it; `finish( )` flushes the residual interval (32 trailing zero-bits) and guarantees the final byte is not a §9.2.3 superframe marker (`(b & 0xe0) == 0xc0`). `write_literal( )` inverts §9.2.4. Validated by round-tripping every coded sequence back through the in-crate §9.2 `BoolCoder` decoder: single bits across the probability range, carry-heavy `0xff`-run and `p=1` worst cases, literals, and 256 deterministic pseudo-random bit/probability streams — all decode bit-exact. 8 tests; no decode-path change (round 372)
- §8.5.1 intra-prediction whole-mode invariants — two sweeps over *all ten* predictor modes (previously only the six directionals were pinned as a group). `every_mode_preserves_a_flat_neighbourhood` confirms each mode reproduces a uniform value when the above row / left column / corner are all that value (each predictor is an affine edge combination whose weights sum to one — the `Round2` averages, the `V`/`H`/`D*` copies, the DC mean, and `TM = left + above − corner` collapsing to the corner). `every_mode_output_is_clip1_bounded` drives every mode and transform size with deterministic pseudo-random in-range neighbours plus the saturating extremes that make `TM_PRED`'s `left + above − corner` overshoot both ends, and asserts no output sample escapes `[0, (1<<BitDepth)−1]` — a dropped `Clip1` would surface here as a local failure rather than as a corrupt reconstructed sample downstream. No impl change (round 369)
- §9.3.2 coefficient-context neighbour causality invariant — a new structural pin walks every scan table (`DEFAULT` / `COL` / `ROW`, all four transform sizes, 4x4 through 32x32) for every `tx_type` and asserts that both neighbour positions `token_cache_neighbours( )` returns for the token at scan index `c` appear at a *strictly earlier* scan index than the position at `c`. This is the fundamental causality requirement of the §9.3.2 context model — the context for a coefficient may only read coefficients already decoded — checked across all ~14k `(scan, tx_type, c)` pairs via an inverse-permutation of each scan that recovers the neighbour's scan index. A neighbour-derivation bug that reaches forward into a not-yet-decoded coefficient is now caught as a local structural failure rather than only as a downstream arithmetic-decoder desync deep in a corpus replay. No impl change — the derivation was already causal (round 369)
- §8.7 inverse-transform independent cross-validation — the integer inverse DCT, ADST4, and WHT are now checked against from-spec closed forms / matrix identities that share no code with the butterfly network. The §8.7.1.3 `inverse_dct` is validated against the orthonormal inverse-DCT-III basis `x[n] = (k==0 ? 1/√2 : 1)·T[k]·cos((2n+1)kπ/2N)` (the form the §8.7.1.1 `cos64( angle ) == round(16384·cos(angle·π/64))` note encodes, with the DC term scaled by `1/√2` and no `2/N` normalization — recovered empirically from the DC-only response, ratio 0.70703125): single-impulse basis-row pins for every `(N, k)` over all four sizes (`N ∈ {4,8,16,32}`), plus 400 deterministic pseudo-random coefficient vectors per size cross-checked within a `log2(N)+3` fixed-point error bound, plus a code-free linearity property. The §8.7.1.6 `inverse_adst4` is validated against the inverse-DST-VII basis `x[n] = A·T[k]·sin((n+1)(2k+1)π/9)` (amplitude `A` recovered from the impulse response so no `SINPI` constant is shared), 400 random vectors within ±3, plus a linearity property pinned directly on the integer ADST4/8/16 networks (certifying the size-specific ADST8/16 butterfly structures, which have no single clean closed form, are at least exactly linear). The §8.7.1.10 `inverse_wht` is validated by recovering its orthogonal `½·[[1,1,1,1],[1,1,-1,-1],[1,-1,-1,1],[1,-1,1,-1]]` matrix from unit impulses and by confirming the transform is a perfect integer involution at `shift==0` (twice == identity, bit-exact, as befits the lossless path). Eight new tests; no impl change — the transforms were already correct, this round adds oracles that share nothing with them so a future refactor that transposes a butterfly or drops a `Round2` is caught independently of the corpus fixtures (round 369)
- full-pipeline panic-surface hardening — a new `decode_frame` cargo-fuzz target carries arbitrary bytes through the *whole* public decode pipeline (`decode_vp9` single-frame, the Annex B `split_superframe` index walk, and the multi-frame `decode_vp9_sequence` driver that threads the §8.10 reference buffers / §6.1.2 entropy contexts / §6.5 motion field), reaching past the two header-only targets (`frame_header` / `compressed_header`) into the §6.4 tile + partition + per-block walk, the §8.7 inverse transforms, §8.5 intra/inter prediction, and the §8.8 loop filter. A companion `decode_robustness` integration test pins the garbage-in contract (an error or empty result, never a panic / overflow / out-of-bounds) into the standard CI run: every truncation length plus a dense first-64-byte sweep and single-byte bit-flips across nine corpus fixtures, 2000 deterministic pseudo-random inputs (from a fixed-seed linear-congruential generator, optionally grafted onto a real chunk prefix and a synthetic superframe-index trailer), and a hand-built degenerate-input table. The probe found the existing decode path already panic-clean across all of these (no impl change needed) — this round locks that in so a future refactor that reintroduces an unguarded slice / divide / overflow is caught on every push rather than only when the scheduled fuzz budget rediscovers it (round 369)

- §8.4.4 non-coefficient probability adaption process — `adapt_noncoef_probs( )` lands the second-half of the §8.4 backward-adaptation transform (the first half, §8.4.3 `adapt_coef_probs`, landed round 349), transcribing the §8.4.4 listing (`vp9-spec.txt` lines 4289-4344) verbatim onto a `FrameContext` probability bank. The new `CountsNonCoef` / `CountsMvComponent` accumulator types mirror every `counts_*` array from the §9.3.4 counting table (lines 6755-6818) with the same context / syntax indexing as the matching probability table, so the wiring layer can fill them directly off the §9.3.4 count rule. The transform walks each table with `adapt_prob` (binary: `is_inter` / `comp_mode` / `comp_ref` / `single_ref` / `skip` / `mv_sign` / `mv_class0_bit` / `mv_bits` / `mv_class0_hp` / `mv_hp`) or `adapt_probs` (tree: `inter_mode` / `intra_mode` / `partition` / `interp_filter` / `tx_size` / `mv_joint` / `mv_class` / `mv_fr`), honouring the three §8.4.4 conditional gates — `interp_filter` only when `interpolation_filter == SWITCHABLE`, `tx_size` only when `tx_mode == TX_MODE_SELECT`, and the per-component `mv_class0_hp` / `mv_hp` tails only when `allow_high_precision_mv == 1`. 11 unit tests pin: zero-counts identity over the whole bank, single binary-cell isolation, the `inter_mode` / `mv_joint` / `mv_class` / `mv_fr` tree adaptations against direct `adapt_probs`, the three conditional gates (off → untouched, on → moved), the three `tx_size` rows with their respective trees (`TX_4X4` never tree-adapted), and the unconditional partition / skip / y_mode block. Pure, fully-tested transform; like §8.4.3 it stays unwired pending the §9.3.4 more_coefs docs gap (#1879) for the coefficient-count half of `refresh_probs( )`, and note the entire staged corpus is `frame_parallel_decoding_mode = 1` (no backward adaptation runs), so this has no corpus-byte delta — it completes the §8.4 primitive set (round 366)
- Divergence profile pinned as regression boundaries + frame-2 diagnosis corrected — the two remaining non-byte-exact corpus fixtures now carry explicit upper-bound regression tests so any future fix toward zero, or an accidental regression, is caught. `superframe2_keyframe_divergence_profile_is_bounded` pins the `superframe-2` keyframe at ≤ 23 differing bytes / `|delta| ≤ 1`, and `segments_aq_divergence_profile_is_bounded` pins the `segments-aq-mode` per-frame profile (frames 0-1 exact; frame 2 ≤ 524 diffs; frame 3 ≤ 1224 diffs; `|delta| ≤ 26`). A per-8x8-cell heatmap corrects the earlier frame-2 diagnosis: the errors are **not** confined to the bottom-right superblock — they scatter across *three* of the four (all `PARTITION_SPLIT`) superblocks, with two distinct signatures (a smooth 16-wide block off by a uniform `+1`, i.e. a prediction off-by-one; and a high-detail block with mixed `-10..+8` residual deltas), and the near-equal Y/U/V error counts (172/169/183) point at a per-block motion/segment-shared decode rather than a luma-only transform issue. The whole §8.5.2.3 `scale_mv` / §8.5.2.4 convolution / §8.6.2 reconstruct / §8.7.2 2D-transform / §8.5.1 intra-edge chain was re-verified line-for-line against the spec and is faithful; isolating the failing block still needs per-transform-block reference bit-trace material the fixture trace (frame/SB-level events only) does not carry. README "Not yet supported" updated to match (round 362)
- Divergence diagnosis refined + adaptation-blocker reassessed — a per-frame / per-8x8-cell byte diff of the two remaining non-byte-exact corpus fixtures sharpens (and corrects) the earlier diagnosis. (1) **Every fixture in the staged corpus carries `frame_parallel_decoding_mode = 1`**, for which §6.1.2 `refresh_probs( )` skips the entire §8.4 adaptation branch and only runs `save_probs`; the current forward-updated-bank save path is therefore already exact for the corpus, and neither divergence is attributable to the un-wired §8.4 backward adaptation (so the §9.3.4 more_coefs docs gap does not block corpus byte-exactness). (2) `superframe-2` diverges by ±1 in ~13-23 samples **from the keyframe onward** (not "later frames"); the keyframe runs with loop-filter `level=0`, so it is a §8.6.2 reconstruction-precision issue, `TX_MODE_SELECT`-specific (the otherwise-identical `q-low` fixture forces `tx_mode=ALLOW_32X32` and is byte-exact, while `superframe-2`'s `TX_MODE_SELECT` keyframe mixes the smaller, ADST-eligible transforms) at very low quantizer (`yac_qi=4`). (3) `segments-aq-mode` is exact through frame 1 and diverges from frame 2 (where the P-frame switches to `tx_mode=ALLOW_32X32`); the frame-2 errors are *localised* to a handful of 8x8 cells in one bottom-right superblock, i.e. a specific larger-transform inter-block configuration, not a global segment-quantizer mismatch. The §8.7 transform primitives (`inverse_adst4` / butterfly / `cos64` / dequant tables) were re-verified line-for-line against §8.7.1.1 / §8.7.1.6 / §8.6.1 and are faithful; isolating the exact failing block needs per-syntax-element reference bit-trace material the fixture trace does not carry. README "Not yet supported" updated to match (round 359)
- §6.1.2 / §7.2 frame-context entropy threading — `decode_vp9_sequence( )` now maintains the persistent `FrameContext[ 4 ]` probability banks `load_probs( frame_context_idx )` / `save_probs( frame_context_idx )` thread across frames. A non-error-resilient frame's §6.3 compressed-header forward updates (`diff_update_prob` / `update_mv_prob`) fold onto the bank the prior frame saved, not the static §10.5 defaults; `refresh_frame_context` saves the forward-updated tables back. §7.2 `setup_past_independence( )` + §6.2 `reset_frame_context` reset the bank(s) on intra / error-resilient frames (all four on a keyframe, forcing `frame_context_idx = 0`). The new `FrameContext` struct bundles every §6.3.1-§6.3.16 table + `MvProbs`; `parse_compressed_header{,_inter}_with_ctx( )` base their sweeps on a supplied bank. Without this threading a P-frame's arithmetic decoder desynchronised partway through the second superblock on any stream with `error_resilient_mode=0` + `refresh_frame_context=1`. Two fixtures now decode byte-exact end-to-end that previously errored: `profile-0-yuv420-8bit` (128x128 keyframe + 3 P-frames, `tx_mode_select`, sub-8x8, 2x2 SB grid) and the full 24-frame `show-existing-frame` `auto-alt-ref=2` sequence — the `show-existing` pin is upgraded from keyframe-boundary to full-sequence byte-exact (round 357)
- §6.4.14 / §8.1 PrevSegmentIds refresh fix — §8.1 step 3 copies `SegmentIds` into `PrevSegmentIds` only after a frame with `segmentation_update_map == 1`. A frame reusing the map (`update_map == 0`) must leave `PrevSegmentIds` pointing at the last map-bearing frame, not its own (`Min`-collapsed) `SegmentIds`. The sequence decoder previously re-sourced the map from the immediately-preceding frame every time, so a run of `update_map == 0` inter frames progressively corrupted it. Tracked separately now from the per-frame MV/ref snapshot (round 357)
- Known remaining divergence — the `segments-aq-mode` (per-segment AQ, 4 frames at 128x128) and `superframe-2` (hidden-ARF superframes) fixtures decode end-to-end but diverge after the first P-frame (`segments-aq-mode`: frames 2-3) / on the low-Q keyframe (`superframe-2`: ~0.4% of bytes). The segment-map threading above is correct (frame 1 stays byte-exact); the residual `segments-aq` divergence is a separate `tx_mode`-varying entropy-context discrepancy, and `superframe-2`'s is a high-detail reconstruction-precision issue — both await a per-syntax-element reference bit-trace to localise (round 357)
- §8.9 / §8.10 `show_existing_frame` output sources the per-slot `FrameStore[ ]`, not a shown-only frame list — `decode_vp9_sequence( )` now maintains an eight-entry `FrameStore` of displayable frames updated by *every* decoded frame per `refresh_frame_flags` (§8.10 step 1), including hidden (`show_frame == 0`) alt-ref frames, rather than only the shown ones. A `show_existing_frame` packet (§8.9) re-displays `FrameStore[ frame_to_show_map_idx ]` with that stored frame's own dimensions / bit depth, so a slot written by a hidden ARF can be re-emitted (previously returned `Error::Unsupported`); a packet targeting a never-written slot is `Error::InvalidBitstream`. Three end-to-end tests pin per-slot resolution: `show_existing` of any keyframe-refreshed slot re-emits the keyframe; after `[keyframe, P-frame]` (`refresh_mask = 0x01`) slot 0 re-emits the P-frame while slot 1 still re-emits the keyframe; and an unwritten slot is rejected (round 354)
- §8.4 backward probability adaptation primitives — a new `prob_adapt` module transcribing the §8.4.1 `merge_prob` (preProb + ct0/ct1 + countSat + maxUpdateFactor → outProb), the §8.4.2 recursive `merge_probs` decode-tree walk, and the §8.4 `adapt_prob` / `adapt_probs` wrappers (defaults `COUNT_SAT = 20` / `MAX_UPDATE_FACTOR = 128`), plus the §8.4.3 `adapt_coef_probs` coefficient-adaption transform (verbatim `small_token_tree[6]` / `binary_tree[2]`, the `CountsToken` / `CountsMoreCoefs` table shapes mirroring `CoefProbs`, the nested `t/i/j/k/l` walk with `maxL = (k==0)?3:6`, `countSat = 24`, and the `updateFactor` 112/128 selection from `FrameIsIntra` / `LastFrameType`). Thirteen tests pin the `Round2`/`Clip3` arithmetic with hand-computed worked examples, the recursive tree accumulation, the per-cell coef update against direct `merge_probs` for both factor paths, and the band-0 `maxL=3` restriction. These are pure, fully-tested transforms; wiring them into the decode loop's §6.1.2 `refresh_probs( )` is blocked on a v0.7 docs gap — the §9.3.4 "special case (for more_coefs)" the spec references is absent from the PDF (page 126 ends at the `more_coefs` table row; the promised paragraph is blank), so coefficient count-collection cannot be made bit-exact (round 349)
- scaled-reference + compound inter prediction validated against an independent §8.5.2.3 / §8.5.2.4 spec re-derivation — two new `predict_inter` tests cross-check the driver's scaled output against a from-spec re-implementation of the §8.5.2.4 two-pass 8-tap convolution (not the crate's own `block_inter_predict`): a half-size 32×32 reference for a 64×64 frame over a non-flat ramp (so the filter taps actually fire, unlike a flat pass-through), and compound prediction over two distinct references that each carry their own size (one half-size, one full-size) — confirming the driver scales each reference list independently before the `Round2( p0 + p1, 1 )` average. Moves the scaled-reference / compound path from "wired" to "unit-tested vs spec re-derivation" (round 346)
- Annex B superframe splitting — the new public `split_superframe( )` parses the §B.2.1 superframe index (trailing `superframe_marker` `0b110`, `bytes_per_framesize_minus_1`, `frames_in_superframe_minus_1`, then the little-endian `frame_sizes[ ]` between the two §B.2.2 header bytes) and returns the enclosed coded-frame slices in decode order, falling back to the whole chunk per §B.4 when no valid index is present (wrong marker, short chunk, mismatched leading byte, or declared sizes overrunning the payload). This is VP9-intrinsic Annex-B framing — every chunk a decoder receives may or may not carry the index, and the split must precede the §6.2 per-frame header walk. 9 unit tests cover single/multi-frame, multi-byte sizes, the hidden-ARF-then-visible shape, and every §B.4 fallback (round 346)
- four-frame inter sequence validated byte-exact — the `frame-parallel-mode` corpus fixture (a keyframe + three consecutive single-reference P-frames at 64x64, `error_resilient=1` / `parallel_mode=1` / `refresh_ctx=0` on every frame, i.e. no inter-frame entropy adaptation, matching the crate's per-frame-reset context model) reconstructs to its `expected.yuv` with 0 differing bytes across all 4 frames, exercising the §8.10 reference threading across more than the single P-frame the embedded pin covers. A second pin routes the IVF chunks through `split_superframe( )` (the §B.4 single-frame fallback, since these chunks carry no index) before decode and confirms identical output (round 346)
- end-to-end inter-frame (P-frame) decode — the §6.4.4 `decode_block( )` inter arm is wired into the §6.4.3 partition walk: the §6.4.11 `inter_frame_mode_info( )` prelude + §6.4.5 dispatch (§6.4.16 `inter_block_mode_info( )` / §6.4.15 `intra_block_mode_info( )`), the §6.4.21 `residual( )` inter arm that runs §8.5.2 `predict_inter( )` per plane (single + compound; sub-8x8 per-4x4 + `>= BLOCK_8X8` whole-plane) before the §6.4.24 token / §8.6.2 reconstruct loop, and the §6.4.4 fan-out of `RefFrames` / `Mvs` / `SubMvs` / `InterpFilters` into the frame-wide arrays. The new public `decode_vp9_sequence( )` multi-frame driver threads the §8.10 `RefBuffers` update (`refresh_frame_flags`-masked, post-loop-filter), the inherited color config, the §6.5 previous-frame motion field, the §7.2.6 `UsePrevFrameMvs` derivation, the §6.4.14 previous-segment map, and `show_existing_frame` re-emit between frames. Validated byte-exact against the `i-frame-then-p-frame-64x64` corpus fixture — both the keyframe and the single-reference-LAST high-precision-MV P-frame reconstruct to `expected.yuv` with 0 differing bytes across all planes (round 343)
- inter-frame decode adapters — `FrameStateMvSource` (a §6.5 `MvCandidateSource` over the current-frame `RefFrames` / `Mvs` / `SubMvs` / `YModes` arrays plus an optional previous-frame `PrevRefFrames` / `PrevMvs` snapshot) and `build_ref_planes` (resolves a per-block `ref_frame[ refList ]` pair through the §6.2 `ref_frame_idx[ ]` map to §8.10 `FrameStore` slots and packages the per-plane samples + geometry into the §8.5.2 `RefPlanes`). These bridge the frame-wide §6.4.4 state + §8.10 buffers to the §6.5 MV-reference scan and the §8.5.2 driver so the full inter path can compose `inter_frame_mode_info( )` → `predict_inter( )` (round 339)
- §6.2 inter (non-intra-only) uncompressed-header parse — `parse_uncompressed_header_with_refs( )` walks the inter-frame branch the parser previously rejected: `ref_frame_idx[ 3 ]` / `ref_frame_sign_bias`, §6.2.5 `frame_size_with_refs( )` (resolved against caller-supplied §8.10 reference dimensions through the new `RefFrameState`), `allow_high_precision_mv`, and §6.2.7 `read_interpolation_filter( )` (`literal_to_type[ ]`). Pinned byte-exact against the `i-frame-then-p-frame-64x64` corpus P-frame (frame_size_with_refs → 64x64, ref_frame_idx=[0,1,2], header_size=3, uncompressed_header_size=10). `parse_uncompressed_header( )` stays the intra-only entry point (round 339)
- §8.10 reference frame-buffer state — `RefBuffers`, the `NUM_REF_FRAMES = 8` `FrameStore[ ]` slots with per-slot `RefFrameWidth` / `RefFrameHeight` / sub-sampling / bit-depth geometry; the §8.10 reference frame update process (`refresh_frame_flags`-masked per-slot copy with visible-extent crop); and the §8.5.2.3 / §8.5.2.4 `resolve_ref_idx` (`ref_frame_idx[ ref_frame[ refList ] - LAST_FRAME ]`). The persistent buffer half of the §8.5.2 inter-prediction wiring (round 339)
- §8.5.2 inter prediction driver — `predict_inter` chains the §8.5.2.1 `select_mv` / §8.5.2.2 `clamp_mv` / §8.5.2.3 `scale_mv` / §8.5.2.4 `block_inter_predict` steps into a region prediction written into `CurrFrame`, for both single reference (`preds[ 0 ]`) and compound (`Round2( preds[0] + preds[1], 1 )`). Derives the §8.5.2.4 `lastX` / `lastY` per-plane from the reference frame's luma dimensions; pure function of caller-supplied geometry + `RefPlanes` (round 339)
- §8.5.2.1 / §8.5.2.2 / §8.5.2.3 motion-vector selection, clamping, and scaling — the three steps that turn a decoded `BlockMvs[ ]` entry into the `startX` / `startY` / `stepX` / `stepY` sampling inputs the §8.5.2.4 leaf consumes. `select_mv` picks the per-`blockIdx` vector for luma / `>= BLOCK_8X8` blocks and rounds-averages the covered luma vectors for sub-sampled sub-8x8 chroma (`round_mv_comp_q2` / `round_mv_comp_q4`); `clamp_mv` converts to plane precision (`(2 * mv) >> s`) and clamps against the `INTERP_EXTEND` border; `scale_mv` folds in the reference-frame size ratio (`xScale` / `yScale`) to produce the 1/16 th-sample start position and per-sample step, deriving the fractional part from the luma block location even for chroma. Pure functions of caller-supplied geometry; the §8.5.2 driver that chains them into the §8.5.2.4 leaf and writes `CurrFrame` lands on top (round 336)
- §8.5.2.4 block inter prediction process — the two-pass 8-tap sub-pixel convolution leaf of the §8.5.2 inter prediction process. Transcribes the `subpel_filters[4][16][8]` kernels (EIGHTTAP / EIGHTTAP_SMOOTH / EIGHTTAP_SHARP / BILINEAR) and runs the horizontal-then-vertical interpolation over a caller-supplied edge-clamped reference plane, producing a `w × h` prediction block. Pure function of the §8.5.2.3 scaled sampling inputs (`startX` / `startY` / `xStep` / `yStep`); the §8.5.2.1-3 selection / clamping / scaling steps and the driver that writes into `CurrFrame` land on top (round 331)
- §6.4.11 inter_frame_mode_info( ) driver — ties the per-block inter-frame mode-info prelude into one pass: §6.4.12 `inter_segment_id( )`, §6.4.8 `read_skip( )`, §6.4.13 `read_is_inter( )`, and §6.4.10 `read_tx_size( !skip || !is_inter )`, resolving the §6.4.9 `seg_feature_active( )` predicates (`SEG_LVL_SKIP` / `SEG_LVL_REF_FRAME`) against the just-decoded `segment_id`, then dispatching the §6.4.5 arm to either §6.4.16 `inter_block_mode_info( )` or §6.4.15 `intra_block_mode_info( )` and surfacing `segment_id` / `skip` / `is_inter` / `tx_size` plus the arm-specific block products (round 325)
- §6.4.16 inter_block_mode_info( ) driver — ties §6.4.17 `read_ref_frames( )`, §6.5.1 `find_mv_refs( )` + §6.5.12 `find_best_ref_mvs( )`, the §9.3.1 `inter_mode_tree` / `interp_filter_tree` tree decodes (with §9.3.2 `ModeContext[ ref_frame[ 0 ] ]` / switchable interp-filter contexts), §6.5.14 `append_sub8x8_mvs( )` and §6.4.18 `assign_mv( )` into the full per-block inter mode-info decode, producing `ref_frame[ ]` / `y_mode` / `interp_filter` / `BlockMvs[ ][ ]` for both `MiSize >= BLOCK_8X8` and the sub-8x8 `(idy, idx)` walk (round 321)
- §6.4.17 read_ref_frames( ) driver — threads the §9.3.2 `comp_mode` / `comp_ref` / `single_ref_p1` / `single_ref_p2` context derivations against the per-block neighbour ref-frame pairs, resolving `ref_frame[ 0 ]` / `ref_frame[ 1 ]` for single + compound + segment-override paths (round 317)
- §9.3.2 comp_mode_context — `comp_mode` probability-context derivation (5-context, neighbour ref-frame `*Single` / `*Intra` / `CompFixedRef` predicates) toward the §6.4.17 read_ref_frames driver (round 314)

## [0.0.12](https://github.com/OxideAV/oxideav-vp9/compare/v0.0.11...v0.0.12) - 2026-06-15

### Other

- §6.4.18 assign_mv( ) per-reference-list motion-vector resolver
- §6.5.14 append_sub8x8_mvs — sub-8x8 inter motion-vector predictor builder (round 305)
- §6.5.1 find_mv_refs candidate scan + §6.5.6-6.5.11 helpers
- §6.5.2/§6.5.3/§6.5.4/§6.5.5/§6.5.12 motion-vector reference geometry — clamp + find_best_ref_mvs primitives (round 293)
- §6.4.19/§6.4.20 motion-vector residual syntax — read_mv + read_mv_component leaf primitives (round 288)
- §6.4/§6.4.4/§8.8 top-level intra decode wiring — decode_vp9 decodes keyframes end-to-end
- stand cargo-fuzz back up — frame_header + compressed_header panic-surface targets + tracked seed corpus (round 282)
- §8.8 loop filter process — frame-level raster driver + 3-plane CurrFrame (round 281)
- §8.8.2 superblock loop filter — full per-plane per-pass driver (steps 1-17)
- §8.8.2 superblock loop filter per-edge predicate derivation (steps 1-14)
- §8.8.5 sample_filtering outer driver (round 267)
- Round 259: §8.8.5.3 wide_filter( ) — per-edge low-pass leaf primitive
- Round 255: §8.8.5.2 narrow_filter( ) — per-edge sample-mutation leaf primitive
- Round 253: §8.8.5.1 filter_mask( ) — per-edge filter-mask leaf primitive
- Round 250: §8.8.4 adaptive_filter_strength( ) — per-edge filter-strength leaf primitive
- drop release-plz.toml — use release-plz defaults across the workspace
- Round 244: §8.8.3 filter_size( ) — per-edge filter-size leaf primitive
- Round 37: §8.8.1 loop_filter_frame_init( ) — public LvlLookup builder
- Round 36: §6.4 lines 2306-2311 byte-walk lifted to a public primitive — tile_payload_sizes
- Round 35: §6.3 parse_compressed_header_inter integration-test coverage
- Round 34: §6.3 if (FrameIsIntra == 0) outer dispatch — parse_compressed_header_inter entry point
- Round 33: §6.4 decode_tiles( ) outer driver — frame-level tile walk
- Round 32: §6.4.1 get_tile_offset + §6.4.2 decode_tile — tile-driver primitive layer
- Round 31: §6.4.4 decode_block( ) driver — pure-state fan-out primitive
- Round 30: §6.3.16 mv_probs() compressed-header outer sweep
- Round 29: §6.3.12 frame_reference_mode() compressed-header outer driver
- Round 28: §6.3.18 setup_compound_reference_mode() pure-compute leaf

### Added

* **Round 309: §6.4.18 `assign_mv( isCompound )` — the per-reference-list
  motion-vector resolver, added to the `mv` module as `assign_mv` plus
  the `MvPredictors` predictor bundle.** Threads the round-288
  `read_mv( )` leaf together with the round-293 / round-305 predictors
  to produce the final `Mv[ 0 ]` / `Mv[ 1 ]` an inter block uses.
  * §6.4.18 listing implemented verbatim: `Mv[ 1 ]` is pre-set to the
    §3 `ZeroMv` before the loop; for each active reference list `i` in
    `0..1 + isCompound`, `y_mode == NEWMV` reads one §6.4.19
    `read_mv( i )` difference onto `BestMv[ i ]`, `NEARESTMV` /
    `NEARMV` copy `NearestMv[ i ]` / `NearMv[ i ]`, and the remaining
    arm (`ZEROMV`, including the §6.4.16 `SEG_LVL_SKIP` forced case)
    yields `ZeroMv`.
  * `MvPredictors { nearest, near, best }` carries the §6.5.12
    `find_best_ref_mvs( )` (or §6.5.14 `append_sub8x8_mvs( )`) outputs
    for one list slot, so `assign_mv( )` stays a pure function of the
    bool coder, the §6.3.16 `MvProbs` bundle, the predictor pair, and
    `allow_high_precision_mv` — no frame-wide state to thread until the
    §6.4.16 `inter_block_mode_info( )` driver lands.
  * 7 new unit tests (lib 641 -> 648); intra decode unchanged (still
    byte-exact on the 13-fixture corpus).

* **Round 305: §6.5.14 `append_sub8x8_mvs( )` — the sub-8x8 inter
  motion-vector predictor builder, added to the `mv_ref` module as
  `MvRefGeometry::append_sub8x8_mvs`.** Composes round 299's §6.5.1
  `find_mv_refs( )`: for one sub-block of a sub-8x8 inter block it
  derives the `[NearestMv, NearMv]` pair the §6.4.18 `assign_mv( )`
  driver consumes when `y_mode` is `NEARESTMV` / `NEARMV`.
  * §6.5.14 listing implemented verbatim: `block == 0` takes both
    `RefListMv[ ]` candidates; `block <= 2` seeds slot 0 from
    `BlockMvs[ refList ][ 0 ]`; the `block == 3` arm seeds from
    `BlockMvs[ refList ][ 2 ]` then walks sub-blocks 1 then 0 adding
    any that differ from slot 0; remaining slots fill from the
    `RefListMv[ ]` candidates (skipping a slot-0 duplicate), then a §3
    `ZeroMv` backfills.
  * The §6.5.14 `refList` index is resolved by the caller — `block_mvs`
    is the `BlockMvs[ refList ]` row and the return value is the
    per-`refList` `[NearestMv, NearMv]` pair, so the predictor stays a
    pure function of geometry plus candidate data.
  * +10 unit tests (lib 631 -> 641): the three `block` arms, the
    `RefListMv` / `BlockMvs` dedup against slot 0, the `ZeroMv`
    backfill, and that the `block` index threads through to the
    `find_mv_refs( )` sub-block selection. Intra decode unchanged
    (still byte-exact on the 13-fixture corpus).
* **Round 299: §6.5.1 `find_mv_refs( )` candidate scan plus the
  §6.5.6-6.5.11 helpers (`add_mv_ref_list( )` /
  `if_same_ref_frame_add_mv( )` / `if_diff_ref_frame_add_mv( )` /
  `scale_mv( )` / `get_block_mv( )` / `get_sub_block_mv( )`), added to
  the `mv_ref` module.** The layer above round 293's clamps:
  `find_mv_refs( refFrame, block )` walks the
  `mv_ref_blocks[ MiSize ]` neighbour positions to build the two
  `RefListMv[ ]` predictors and the `ModeContext[ refFrame ]` value
  that `find_best_ref_mvs( )` and the §6.4.16 inter driver consume.
  * §6.5.1 three-pass scan: positions 0..2 read the candidate's
    sub-block vector (§6.5.11 `get_sub_block_mv( )` via the
    `idx_n_column_to_subblock[ ]` table) on a same-reference match;
    positions 2..`MVREF_NEIGHBOURS` use the §6.5.7
    `if_same_ref_frame_add_mv( )` whole-block helper; then, when any
    in-frame neighbour was seen, a §6.5.8 `if_diff_ref_frame_add_mv( )`
    pass fills any remaining slot with a sign-scaled
    different-reference vector (§6.5.9 `scale_mv( )`).
  * `UsePrevFrameMvs` adds the previous frame's vector at
    `(MiRow, MiCol)` through the `usePrev` arm of §6.5.10
    `get_block_mv( )`.
  * `contextCounter` accumulates `mode_2_counter[ YModes[ ][ ] ]` over
    the pass-1 neighbours; `counter_to_context[ contextCounter ]`
    yields `ModeContext[ refFrame ]`. The `mv_ref_blocks` /
    `mode_2_counter` / `counter_to_context` / `idx_n_column_to_subblock`
    tables are transcribed verbatim from the §6.5.1 listing.
  * §6.5.6 `add_mv_ref_list( )` dedup (cap 2, drop a duplicate of
    `RefListMv[ 0 ]`) and the §6.5.3 `clamp_mv_ref( )` of both final
    candidates.
  * Neighbour mode-info is read through a new `MvCandidateSource` trait
    so the scan stays a pure function of geometry plus candidate data,
    directly testable against a synthetic frame; the §6.4.4
    `decode_block` fan-out's per-MI arrays will back it once the inter
    decode driver threads them.
  * +11 unit tests (lib 620 -> 631): empty neighbourhood, pass-1
    same-reference match, `add_mv_ref_list` dedup, two distinct
    candidates, the different-reference fill pass, `scale_mv`
    sign-bias negation, `UsePrevFrameMvs`, the `contextCounter`
    classification, `is_inside` out-of-frame exclusion, the final
    clamp, and the §6.5.11 sub-block index selection. Intra decode
    unchanged (still byte-exact on the 13-fixture corpus).

* **Round 293: §6.5.2 / §6.5.3 / §6.5.4 / §6.5.5 / §6.5.12
  motion-vector reference geometry — `is_inside( )` /
  `clamp_mv_ref( )` / `clamp_mv_row( )` / `clamp_mv_col( )` /
  `find_best_ref_mvs( )` primitives (new module `mv_ref`).** The layer
  above round 288's `read_mv( )` — `find_best_ref_mvs( )` produces the
  `BestMv[ ref ]` predictor `read_mv( )` consumes:
  * §6.5.4 `clamp_mv_row( mvec, border )` / §6.5.5 `clamp_mv_col(
    mvec, border )` — `Clip3` of a component into
    `[mbToTopEdge - border, mbToBottomEdge + border]` (and the
    left/right analogue), with the edges derived from `MiRow` /
    `MiCol` / `MiRows` / `MiCols` / `MiSize` in eighth-pel units.
  * §6.5.3 `clamp_mv_ref( i )` — both component clamps with the §3
    `MV_BORDER = 128` border.
  * §6.5.2 `is_inside( candidateR, candidateC )` — candidate-position
    gate: whole-frame rows (`0 .. MiRows`) but per-*tile* columns
    (`MiColStart .. MiColEnd`), since tile column edges are not
    crossable.
  * §6.5.12 `find_best_ref_mvs( refList )` — odd eighth-pel components
    rounded toward zero when `!allow_high_precision_mv ||
    !use_mv_hp( )`, then the wide
    `(BORDERINPIXELS - INTERP_EXTEND) << 3 == 1248` clamp, yielding
    `NearestMv` / `NearMv` / `BestMv`.
  All clamps are pure functions of a per-block `MvRefGeometry`. 10 new
  unit tests (lib 610 -> 620). Still deferred for end-to-end inter:
  §6.5.1 `find_mv_refs( )` candidate scan, §6.4.16-18
  `inter_block_mode_info( )` / `read_ref_frames( )` / `assign_mv( )`,
  and §8.5.2 inter prediction.

* **Round 288: §6.4.19 / §6.4.20 motion-vector residual syntax —
  `read_mv( )` / `read_mv_component( )` leaf primitives.** The first
  step of the inter-block motion-vector decode (new module `mv`):
  * §6.5.13 `use_mv_hp( deltaMv )` — the high-precision predicate
    `(Abs(deltaMv[0]) >> 3) < COMPANDED_MVREF_THRESH && (Abs(deltaMv[1])
    >> 3) < COMPANDED_MVREF_THRESH` that, combined with the frame-level
    `allow_high_precision_mv`, derives the local `UseHp`.
  * §6.4.20 `read_mv_component( comp )` — `mv_sign` + `mv_class`
    (`mv_class_tree`) and the two magnitude arms: the class-0 path
    (`mv_class0_bit` / `mv_class0_fr` over `mv_fr_tree` /
    `mv_class0_hp`) with `mag = ((bit<<3)|(fr<<1)|hp)+1`, and the
    class-`n` path (`mv_bit` offset loop, `mag = CLASS0_SIZE <<
    (mv_class+2)`, then `mv_fr` / `mv_hp`). The §9.3.3 rule that
    `mv_class0_hp` / `mv_hp` are absent and read as `1` when `UseHp ==
    0` is honoured.
  * §6.4.19 `read_mv( ref )` — `mv_joint` (`mv_joint_tree`) selects
    which of the (row, col) components are read, then the decoded
    difference is added to the §6.5.3 `BestMv[ ref ]` predictor to
    yield the final `Mv[ ref ]`. The §9.3.2 per-component probability
    selection drives every read against the `MvProbs` bundle the
    §6.3.16 compressed header parsed.
  * 9 unit tests over constructed bool-coder buffers cover the
    `use_mv_hp` threshold boundary, the joint-zero fast path, the
    class-0 minimum-magnitude formula, the no-hp fixed bit, and the
    `mv_class_tree` / `mv_joint_tree` leaf coverage.

* **Round 284: top-level intra decode wiring — `decode_vp9` /
  `decode_intra_frame` decode whole keyframes end-to-end.** The
  §6.4 / §6.4.4 / §8.8 composition round: every previously-landed
  primitive is now driven by a real frame walk (new module
  `decode_frame`):
  * §6.2 + §6.3 headers → §6.4 `decode_tiles( )` (per-tile
    `init_bool` / `exit_bool`, §7.4.1 `clear_above_context` once per
    frame, §7.4.2 `clear_left_context` per superblock row) → §6.4.2
    superblock raster → §6.4.3 `decode_partition( )` → §6.4.4
    `decode_block( )` at every leaf, with the block syntax decoded
    inline from the same §9.2 coder as the partition syntax.
  * §6.4.4 block composition: §6.4.6 `intra_frame_mode_info( )`
    (with the §6.4.7 segment-id decode hoisted so the §6.4.9
    `SEG_LVL_SKIP` gate sees the decoded segment), the §6.4.21
    `residual( )` walk decoding §6.4.24 `tokens( )` inline and
    reconstructing each transform block (§8.5.1 `predict_intra` with
    per-`blockIdx` sub-8x8 modes → §8.6 dequant → §8.7 inverse
    transform → `Clip1` add), then the §6.4.4 fan-out via
    `decode_block_apply`.
  * §8.8 loop filter wired over the reconstructed frame:
    `loop_filter_frame_init` from the §6.2.8 deltas resolved against
    the §7.2 `setup_past_independence` defaults, then
    `frame_loop_filter` with the §6.4.4 frame-wide arrays.
  * §8.10 output crop: `Vp9DecodedFrame` carries the planar `u16`
    samples plus geometry; `to_planar_bytes( )` packs 8-bit content
    one byte per sample and 10/12-bit as little-endian pairs.
  * `decode_partition` / `decode_tile` now invoke a `LeafSink` at
    every §6.4.4 call site (a `Vec<LeafBlock>` sink preserves the
    old leaf-log behaviour for partition-only streams).
  * Validation (+7 integration tests in `tests/decode_vp9.rs`):
    byte-exact decodes of the staged corpus fixtures
    `tiny-i-only-16x16`, `lossless-i-only` (§8.7.1.10 WHT path) and
    `q-low` (embedded verbatim so standalone CI runs them), plus a
    workspace-checkout sweep decoding the leading keyframe of all 13
    intra-leading `docs/video/vp9/fixtures/` entries byte-exactly
    against `expected.yuv` (4:2:0 + 4:4:4, 8/10/12-bit, RGB,
    2-tile-column, segmentation-AQ, lossless, q extremes), and
    truncation / `show_existing_frame` error-path checks.

* **Round 282: cargo-fuzz scaffold — `fuzz/` stood back up so the
  scheduled Fuzz workflow runs again.** Two panic-surface targets,
  auto-discovered by the org reusable fuzz workflow:
  * `frame_header` — `parse_uncompressed_header` plus the frame
    walk that hangs off it (§6.3 compressed-header slice via
    `header_size_in_bytes` + the header-derived `Lossless` flag,
    then the §6.4 tile-size prefix chain via `tile_payload_sizes`).
  * `compressed_header` — the §9.2 Boolean-decoder walkers
    (`parse_compressed_header` / `parse_compressed_header_inter`)
    with a leading control byte steering the caller-supplied flags
    (`Lossless`, intra vs. inter, `SWITCHABLE` interpolation
    filter, `allow_high_precision_mv`, §6.2.5
    `ref_frame_sign_bias`).
  * 9-entry tracked seed corpus (`fuzz/corpus/*/seed-*`) derived
    from the crate's synthetic test vectors.
  * Local soak: 320 s per target under AddressSanitizer — 96.4 M +
    43.6 M execs, zero findings.
  * `fuzz.yml` preamble rewritten to describe the new target set
    (the old preamble described pre-rebuild harnesses).

* **Round 281: §8.8 `loop filter process` — the frame-level driver —
  [`frame_loop_filter`] + the 3-plane [`CurrFrame`] container.**
  Lands the outermost layer of the §8.8 loop-filter arc per
  `vp9-spec.txt` lines 5436-5455:
  * `frame_loop_filter(curr: &mut CurrFrame, frame:
    &SuperblockFilterFrame)` walks the §8.8 four-deep raster — `row`
    over `0, 8, .. < MiRows`, `col` over `0, 8, .. < MiCols`,
    `plane` over `0..2`, `pass` over `0..1` — invoking the
    round-278 §8.8.2 [`superblock_loop_filter`] driver at each step
    (lines 5451-5455), in exactly the listing's nesting order per
    the §8.8 ordering NOTE (lines 5458-5460: many samples filter
    more than once, so each call mutates the plane in place before
    the next call reads it).
  * The §8.8 first step — the §8.8.1 frame init (line 5441) — is
    the caller's [`loop_filter_frame_init`] invocation; its
    `LvlLookup` output arrives via
    `SuperblockFilterFrame::lvl_lookup`.
  * New public type `CurrFrame` — the §8.8 input/output (lines
    5437-5438): three [`SuperblockFilterPlane`] views, Y at
    `FrameWidth x FrameHeight` and U / V at the §8.10 subsampled
    extents (lines 5944-5948).
  * Up-front consistency panics: luma extent vs. the §7.2.6
    `MiCols = (FrameWidth + 7) >> 3` / `MiRows = (FrameHeight + 7)
    >> 3` grid (lines 1760-1761); chroma extents vs. the §8.10
    subsampled extents.
  * Validation (+10 lib tests, 591 -> 601; +6 integration tests in
    `tests/frame_loop_filter.rs`): flat-frame identity on all three
    planes; the step-17 `lvl > 0` gate at frame level; sample-exact
    equivalence against the §8.8 raster transcribed directly from
    the listing over individual §8.8.2 calls on order-sensitive
    noise frames (full 2x2-superblock 4:2:0, partial-superblock
    `MiCols = MiRows = 12`, non-MI-aligned 52x36 / 26x18 extents,
    and 10-bit); a cross-superblock vertical boundary at `x = 64`
    filtering via the `col = 8` call's edge 0; chroma routing
    through the subsampled raster; extent-mismatch panics.

* **Round 278: §8.8.2 `superblock loop filter process` — the full
  per-plane, per-pass driver landed as a public entry point —
  [`superblock_loop_filter`].** Composes every previously-landed
  loop-filter primitive into the complete §8.8.2 process per
  `vp9-spec.txt` lines 5491-5586, modifying a `CurrFrame[ plane ]`
  sample plane in place:
  * `superblock_loop_filter(plane_buf: &mut SuperblockFilterPlane,
    frame: &SuperblockFilterFrame, plane: u8, pass: u8, row: u32,
    col: u32)` walks the §8.8.2 `edge ∈ 0..(16 >> sub) - 1` /
    `i ∈ 0..edgeLen - 1` raster (lines 5524-5525) using the
    round-274 [`superblock_filter_geometry`] header, runs the
    round-274 steps 1-14 predicate bundle
    ([`superblock_filter_edge`]), then threads steps 15-17: §8.8.3
    [`filter_size`] (lines 5579-5581), §8.8.4
    [`adaptive_filter_strength`] at `(loopRow, loopCol)` (lines
    5582-5583), and — when `applyFilter == 1 && lvl > 0` — §8.8.5
    [`sample_filtering`] at `(x >> subX, y >> subY)` along
    `(dx, dy)` (lines 5584-5586), including the §8.8.5.1 16-sample
    stencil gather / write-back (lines 5703-5727).
  * Step 6's chroma `txSz` is resolved through the §6.4.22
    `get_uv_tx_size( )` helper (lines 2871-2876) from the `MiSize` /
    `tx_size` read at `(loopRow, loopCol)` — the first caller to
    thread it outside the §6.4 residual path.
  * New public type `SuperblockFilterPlane` — a mutable
    `data / stride / width / height` view of one `CurrFrame[ plane ]`
    sample plane (`i32` samples, matching the §8.8.5 working type).
  * New public type `SuperblockFilterFrame` — the per-frame decode
    state: the six row-major `MiRows x MiCols` per-MI arrays
    (`MiSizes` / `TxSizes` / `Skips` / `RefFrames[..][..][0]` /
    `YModes` / `SegmentIds`), the frame scalars (`mi_cols` /
    `mi_rows` / `subsampling_x` / `subsampling_y` /
    `loop_filter_sharpness` / `bit_depth`), and the §8.8.1
    [`LvlLookup`].
  * Right / bottom off-screen raster positions are short-circuited
    *before* the steps 4-9 per-MI reads: step 13 forces
    `applyFilter = 0` there, so the reads are dead, and the
    short-circuit keeps every array access inside `MiRows x MiCols`.
    Out-of-plane stencil reads (possible only for the unused outer
    ring per the §8.8.5.1 NOTE) are edge-clamped; write-back drops
    positions whose true coordinate is outside the plane.
  * `pub use superblock_loop_filter::{superblock_loop_filter,
    SuperblockFilterFrame, SuperblockFilterPlane};` on the crate
    root.
  * Validation: +13 lib tests (lib total 578 → 591) + 8 integration
    tests in `tests/superblock_loop_filter.rs`. Covers flat-plane
    identity on both passes, the step-17 `lvl > 0` gate
    (`loop_filter_level == 0` no-op), vertical / horizontal /
    4:2:0-chroma step responses cross-checked against the §8.8.4 +
    §8.8.5 primitives invoked directly on the same stencil, the
    step-14 skip / block-edge / tx-edge gating threaded end-to-end,
    the step-13 left / top frame-edge exclusions, the per-segment
    `SEG_LVL_ALT_L` lvl partition (step-16 indexing at
    `(loopRow, loopCol)`), a mid-superblock frame end (MiCols =
    MiRows = 6) with no out-of-bounds access, the 10-bit path, and
    the up-front plane-view / per-MI-array consistency panics.

* **Round 274: §8.8.2 `superblock loop filter process` per-edge
  predicate derivation (steps 1-14) lifted to a public leaf primitive
  — [`superblock_filter_edge`] + [`superblock_filter_geometry`].** The
  §8.8.2 driver's per-edge book-keeping that turns the raster position
  `(pass, row, col, edge, i)` plus the per-MI decode state at the
  resolved `(loopRow, loopCol)` into the
  `(x, y, loopRow, loopCol, isBlockEdge, isTxEdge, is32Edge, onScreen,
  applyFilter)` bundle the §8.8.2 steps 15-17 hand-off consumes, per
  `vp9-spec.txt` §8.8.2 lines 5491-5586.
  * `superblock_filter_geometry(pass, sub_x, sub_y) ->
    SuperblockFilterGeometry` lifts the §8.8.2 `dx` / `dy` / `sub` /
    `edgeLen` header (lines 5510-5519): vertical edges (`pass == 0`)
    give `dx=1, dy=0, sub=subX, edgeLen=64>>subY`; horizontal edges
    give `dx=0, dy=1, sub=subY, edgeLen=64>>subX`. The driver iterates
    `edge ∈ 0..(16>>sub)-1` and `i ∈ 0..edgeLen-1`.
  * `superblock_filter_edge(pass, row, col, edge, i, sub_x, sub_y,
    mi_cols, mi_rows, &SuperblockFilterMi) -> SuperblockFilterEdge`
    runs steps 1-14: the §8.8.2 step-1 `x`/`y` luma coordinates, the
    step-2/3 `loopCol`/`loopRow` sub-sampling align-down, the step-7
    `sbSize = sub==0 ? MiSize : Max(BLOCK_16X16, MiSize)`, step-10
    `isBlockEdge` against `8*num_8x8_blocks_{wide,high}_lookup[sbSize]`,
    step-11 `isTxEdge` (including the chroma horizontal-boundary
    right-image-edge suppression), step-12 `is32Edge` (the §8.8.3
    filter-size input), step-13 `onScreen` (right/bottom + implicit
    left/top frame-edge exclusion), and the step-14 `applyFilter`
    gate `onScreen && (isBlockEdge || (isTxEdge && (isIntra ||
    !skip)))`.
  * `txSz` is supplied already-resolved by the caller (step 6's
    `(plane>0) ? get_uv_tx_size( ) : tx_size`), exactly as the §8.8.3
    [`filter_size`] caller does; `SuperblockFilterMi` carries
    `(mi_size, tx_sz, skip, ref_frame_0)` read at `(loopRow,
    loopCol)`.
  * `pub use superblock_filter::{superblock_filter_edge,
    superblock_filter_geometry, SuperblockFilterEdge,
    SuperblockFilterGeometry, SuperblockFilterMi};` on the crate root.
  * Validation: +30 lib tests (lib total 548 → 578) + 8 integration
    tests in `tests/superblock_filter.rs`. Covers the luma / 4:2:0
    chroma geometry, the step-1 `x`/`y` and step-2/3 align-down, the
    `isBlockEdge` block-size scaling (incl. the chroma `sbSize`
    promotion to `BLOCK_16X16`), the `isTxEdge` tx-size multiples plus
    the chroma right-edge suppression, the `is32Edge` multiple-of-8
    rule, the `onScreen` frame-edge exclusions, and every `applyFilter`
    arm (block edge / intra-tx-edge-even-when-skip / inter-tx-edge skip
    vs non-skip).

* **Round 267: §8.8.5 `sample filtering process` outer driver lifted
  to a public leaf primitive — [`sample_filtering`].** New per-edge
  dispatcher composing the three §8.8.5 sub-processes (§8.8.5.1
  [`filter_mask`], §8.8.5.2 [`narrow_filter`], §8.8.5.3
  [`wide_filter`]). Signature: `sample_filtering(samples:
  &SampleFilterSamples, limit: u8, blimit: u8, thresh: u8,
  filter_size: u8, bit_depth: u8) -> SampleFilterOutput` per
  `vp9-spec.txt` §8.8.5 lines 5662-5684.
  * Runs §8.8.5.1 `filter_mask` on the 16-sample stencil first
    (lines 5672-5674), then dispatches per the §8.8.5 table (lines
    5678-5684): `filterMask == 0` → no filter; `filterSize ==
    TX_4X4 || flatMask == 0` → §8.8.5.2 narrow (fed `hevMask`);
    `filterSize == TX_8X8 || flatMask2 == 0` → §8.8.5.3 wide
    `log2Size = 3`; otherwise → wide `log2Size = 4`.
  * The `flatMask` / `flatMask2` reads sit behind `filterSize`
    short-circuits, so the §8.8.5.1 `None` returns are never
    dereferenced.
  * `SampleFilterSamples` carries the `p7..p0` / `q0..q7` stencil;
    `SampleFilterOutput` carries the full 16-sample post-filter
    stencil with positions outside the mutation window echoed
    through, so the caller writes the whole stencil back to
    `CurrFrame` unconditionally.
  * `pub use sample_filtering::{sample_filtering,
    SampleFilterOutput, SampleFilterSamples};` on the crate root.
  * Validation: +8 lib tests (lib total 546 → 554) + 8 integration
    tests in `tests/sample_filtering.rs`. Covers the flat-region
    identity at BitDepth 8/10/12, the `filterMask == 0` no-op, and
    all four dispatch arms (narrow / wide-log2-3 / wide-log2-4 /
    `flatMask2 == 0` drop-back) cross-checked against the three
    sub-process primitives run directly.

* **Round 259: §8.8.5.3 `wide filter process` lifted to a public
  leaf primitive — [`wide_filter`].** New per-edge low-pass
  the §8.8.5 outer driver will call after the round-253 §8.8.5.1
  [`filter_mask`] step picks the wide branch via the §8.8.5
  dispatch table at `vp9-spec.txt` lines 5681-5684. Signature:
  `wide_filter(samples: &WideFilterSamples, log2_size: u32,
  bit_depth: u8) -> WideFilterOutput` per
  `vp9-spec.txt` §8.8.5.3 lines 5855-5888.
  * `log2_size == 3` (8-tap kernel, `n == 3`) per lines
    5681-5682: loop walks `i ∈ [-3, 2]` producing six mutated
    outputs at positions `p2..p0`, `q0..q2`. The remaining
    `op6..op3`, `oq3..oq6` fields echo the corresponding input
    through unchanged so the caller can write all 14 fields
    without branching.
  * `log2_size == 4` (16-tap kernel, `n == 7`) per lines
    5683-5684: loop walks `i ∈ [-7, 6]` producing fourteen
    mutated outputs at positions `p6..p0`, `q0..q6`.
  * Kernel verbatim from lines 5868-5885:
    `F[ i ] = Round2( CurrFrame[i] + sum_{j=-n..n}
    CurrFrame[Clip3(-(n+1), n, i+j)], log2Size )` with
    `n = (1 << (log2Size - 1)) - 1` (lines 5864-5865) and
    `Round2( t, k ) = (t + (1 << (k - 1))) >> k` (§3). Total
    samples summed per output: `2n + 2`.
  * `Clip3( -(n+1), n, i+j )` edge-replication (line 5879) pulls
    in duplicates of the outermost in-range sample when the
    index walk overshoots either side of the stencil window.
  * Unlike §8.8.5.2 the wide filter operates directly on
    unsigned pixel values — no `0x80 << (BitDepth - 8)` working-
    range offset, no `filter4_clamp` BitDepth scaling. The
    `bit_depth` parameter is carried for API symmetry with
    [`narrow_filter`] only.
  * `WideFilterSamples` carries the 16-sample stencil
    (`p7..p0`, `q0..q7`) the §8.8.5 outer driver assembles from
    `CurrFrame[ plane ][ y +/- dy*k ][ x +/- dx*k ]` per
    §8.8.5.1 lines 5703-5727.
  * `WideFilterOutput` carries up to 14 mutated samples
    (`op6..op0`, `oq0..oq6`) the caller writes back to
    `CurrFrame` at the matching `(y + i*dy, x + i*dx)` for
    `i ∈ [-n, n-1]` per lines 5884-5885.
  * `log2_size ∉ {3, 4}` panics with `§8.8.5.3: log2_size must
    be 3 or 4 per §8.8.5 dispatch table` — the §8.8.5 outer
    driver's two-arm dispatch (lines 5682 / 5684) is the only
    producer of `log2_size` values.
  * Public surface: `wide_filter` + `WideFilterSamples` +
    `WideFilterOutput` exposed at the crate root.
  * +12 lib tests and +9 integration tests in
    `tests/wide_filter.rs`: unity-gain on flat stencils at
    `(3, 8)`, `(4, 8)`, `(3, 10)`, `(4, 12)`; outer-field echo
    on `log2_size == 3`; hand-traced step response producing
    exact `(op2, op1, op0, oq0, oq1, oq2) = (13, 25, 38, 63,
    75, 88)` for a 0→100 step on the 8-tap kernel; `Clip3` edge-
    replication isolating `p3 = 80` driving `op2 = 30`; 16-tap
    boundary `op0 = 56` for the (0 → 128) step; `Round2` half-up
    rounding verified at the boundary; `log2_size` precondition
    panics on `2`, `5`, `7`.

* **Round 255: §8.8.5.2 `narrow filter process` lifted to a public
  leaf primitive — [`narrow_filter`].** New per-edge sample-mutation
  the §8.8.5 outer driver will call after the round-253 §8.8.5.1
  [`filter_mask`] step picks the narrow branch per spec
  `vp9-spec.txt` §8.8.5.2 lines 5795-5853. Signature:
  `narrow_filter(samples: &NarrowFilterSamples, hev_mask: bool,
  bit_depth: u8) -> NarrowFilterOutput`.
  * `hev_mask == 1` (high edge variance) per lines 5809-5811:
    modifies only `op0` and `oq0`, leaves `op1` / `oq1` equal to
    the input. The filter is derived from all four input samples
    via `filter = filter4_clamp(ps1 - qs1)` (line 5838) → `filter
    = filter4_clamp(filter + 3 * (qs0 - ps0))` (line 5839).
  * `hev_mask == 0` (smooth / low variance) per lines 5806-5808
    and 5846-5852: modifies all four samples. The filter's
    `ps1 - qs1` term drops out so `filter` starts at 0, and a
    half-strength pass via `Round2(filter1, 1)` is added to
    `op1` / `oq1`.
  * `filter4_clamp` (lines 5824-5826) clips into the signed range
    `[-(1 << (BitDepth - 1)), (1 << (BitDepth - 1)) - 1]` per
    `Clip3` (§3); the `0x80 << (BitDepth - 8)` offset (lines
    5834-5837) is applied and undone verbatim per
    `BitDepth ∈ {8, 10, 12}` (§6.2.2).
  * `filter1 = filter4_clamp(filter + 4) >> 3` and
    `filter2 = filter4_clamp(filter + 3) >> 3` (lines 5840-5841)
    bias the rounding for `oq0` vs `op0` asymmetrically.
  * `NarrowFilterSamples` carries the 4-sample stencil
    (`p1`, `p0`, `q0`, `q1`) the §8.8.5 outer driver assembles
    from `CurrFrame[ plane ][ y +/- dy*k ][ x +/- dx*k ]` per
    lines 5830-5833.
  * `NarrowFilterOutput` carries the four mutated samples
    (`op1`, `op0`, `oq0`, `oq1`) the caller writes back to
    `CurrFrame` at the matching `(y +/- dy*k, x +/- dx*k)` per
    lines 5844-5851.
  * Public surface: `narrow_filter` + `NarrowFilterSamples` +
    `NarrowFilterOutput` exposed at the crate root.
  * +12 lib tests and +9 integration tests in
    `tests/narrow_filter.rs`: baseline flat-stencil no-op at
    8/10/12-bit on both hev / smooth branches, hev branch
    outer-pair preservation, smooth branch outer-pair mutation
    via `Round2(filter1, 1)`, `filter4_clamp` saturation at the
    8-bit and 10-bit signed-range edges, `filter1` / `filter2`
    asymmetric rounding for `qs0` vs `ps0` outputs, matched
    outer samples collapsing the hev `ps1 - qs1` term, and a
    `op0 + oq0` symmetry property over a 5×5 stencil grid.

* **Round 253: §8.8.5.1 `filter mask process` lifted to a public
  leaf primitive — [`filter_mask`].** New per-edge mask derivation
  the §8.8.5 outer driver will call before dispatching to the
  §8.8.5.2 narrow filter or the §8.8.5.3 wide filter per spec
  `vp9-spec.txt` §8.8.5.1 lines 5685-5792. Signature:
  `filter_mask(samples: &FilterMaskSamples, limit: u8, blimit: u8,
  thresh: u8, filter_size: u8, bit_depth: u8) -> FilterMask`.
  * `hevMask` per lines 5730-5734: `(Abs(p1 - p0) > threshBd) ||
    (Abs(q1 - q0) > threshBd)` with `threshBd = thresh <<
    (BitDepth - 8)`.
  * `filterMask` per lines 5737-5750: seven inner abs-diff pair
    tests against `limitBd = limit << (BitDepth - 8)` plus the
    boundary term `Abs(p0 - q0) * 2 + Abs(p1 - q1) / 2 >
    blimitBd`. `filterMask = (mask == 0)`.
  * `flatMask` per lines 5753-5774: six abs-diff tests over the
    inner four samples on each side relative to `p0` / `q0`,
    gated by `filterSize >= TX_8X8` (returned as `None`
    otherwise per line 5697).
  * `flatMask2` per lines 5777-5792: eight abs-diff tests over
    the outer four samples on each side relative to `p0` / `q0`,
    gated by `filterSize >= TX_16X16` (returned as `None`
    otherwise per line 5698).
  * `FilterMaskSamples` carries the 16-sample stencil `p7..p0` /
    `q0..q7` the §8.8.5 outer driver assembles from `CurrFrame[
    plane ][ y +/- dy*k ][ x +/- dx*k ]` per lines 5703-5727.
  * Public surface: `filter_mask` + `FilterMask` +
    `FilterMaskSamples` exposed at the crate root.
  * +15 lib tests and +9 integration tests in
    `tests/filter_mask.rs`: baseline, lead-paragraph gating
    (`TX_4X4` / `TX_8X8` / `TX_16X16`), per-side `hevMask`
    triggers, equality-vs-strict-`>` cutoff, every `filterMask`
    reset path including the integer-division floor on `/ 2`,
    inner-region `flatMask` reset, outer-ring `flatMask2`
    reset, rising-slope mixed stencil, and BitDepth scaling at
    10-bit and 12-bit.

* **Round 250: §8.8.4 `adaptive_filter_strength( )` lifted to a
  public leaf primitive — [`adaptive_filter_strength`].** New per-
  `(loopRow, loopCol)` filter-strength derivation built from the
  `(lvl_lookup, segment_id, ref_frame, y_mode, loop_filter_sharpness)`
  inputs the §8.8.2 superblock raster walk will supply per spec
  `vp9-spec.txt` §8.8.4 lines 5626-5661. Signature:
  `adaptive_filter_strength(lvl_lookup: &LvlLookup, segment_id:
  usize, ref_frame: i32, y_mode: u8, loop_filter_sharpness: u8) ->
  Option<FilterStrength>`. Returns `None` for an out-of-range axis
  (`segment_id >= MAX_SEGMENTS` or `ref_frame` outside `0..=3`).
  * Step 1 `lvl` derivation per lines 5632-5639: reads the §8.8.1
    [`LvlLookup`] at `(segment_id, ref_frame, modeType)`, where
    `modeType = 1` for `NEARESTMV` / `NEARMV` / `NEWMV` and
    `modeType = 0` for intra modes (0..=9) or `ZEROMV` per lines
    5637-5638.
  * Step 2 `shift` derivation per lines 5642-5645: `shift = 2` when
    `loop_filter_sharpness > 4`, `shift = 1` when
    `loop_filter_sharpness > 0`, and `shift = 0` otherwise.
  * Step 3 `limit` derivation per lines 5648-5651: sharpness > 0
    → `limit = Clip3( 1, 9 - loop_filter_sharpness, lvl >> shift
    )`; sharpness = 0 → `limit = Max( 1, lvl >> shift )`. Both
    branches enforce `limit >= 1`.
  * Step 4 `blimit` per line 5660: `blimit = 2 * (lvl + 2) +
    limit`. The §8.8.1 `Clip3( 0, MAX_LOOP_FILTER, … )` ceiling
    bounds `blimit <= 2 * 65 + 63 = 193 < u8::MAX`.
  * Step 5 `thresh` per line 5661: `thresh = lvl >> 4`, the §8.8.5.1
    high-edge-variance threshold.
  * New public constants verbatim from §7.4.11 (`vp9-spec.txt`
    lines 3957-3961): `NEARESTMV: u8 = 10`, `NEARMV: u8 = 11`,
    `ZEROMV: u8 = 12`, `NEWMV: u8 = 13`.
  * New public helper `mode_to_mode_type(mode: u8) -> usize` —
    exposes the §8.8.4 step-1 classification so a future §8.8.2
    raster walker can derive `modeType` directly from `YModes[ ][
    ]` without re-reading the lookup.
  * 11 new lib-side `adaptive_filter_strength::tests` (lib total
    496 -> 507): mode→modeType classification across the §7.4.11
    inter modes and the §7.4.5 intra modes, sharpness = 0 baseline
    `(lvl=16, limit=16, blimit=52, thresh=1)`, sharpness = 5 shift =
    2 + Clip3, sharpness = 1 shift = 1 + Clip3, sharpness = 0 Max
    lower clip at `lvl = 0`, sharpness > 0 Clip3 lower clip at `lvl
    = 0`, sharpness = 7 Clip3 cap at `limit = 2`, blimit high-water
    mark at `lvl = 63` / sharpness = 1, modeType dispatch picks the
    correct `LvlLookup[s][ref][m]` column under non-zero mode-
    delta, segment override propagates into the lookup, out-of-
    range axes return `None` without panic.
  * 7 new integration tests in `tests/adaptive_filter_strength.rs`:
    end-to-end `level = 25 / sharpness = 0 / intra` returns
    `(lvl=25, limit=25, blimit=79, thresh=1)`; end-to-end
    NEARESTMV / LAST_FRAME with `delta_enabled = 1`; modeType
    column routing under non-zero mode-delta; full `0..=7`
    sharpness sweep at `lvl = 40` against an independent
    re-derivation of the §8.8.4 formulas; `thresh` partition over
    `lvl ∈ {15, 16, 31, 32, 47, 48, 63}`; public `mode_to_mode_type`
    surface; `MAX_LOOP_FILTER` caps `thresh` at 3.
  * Out of scope: §8.8.2 superblock raster walk, §8.8.5 sample
    filtering, §6.2.5 frame_size_with_refs.
* **Round 244: §8.8.3 `filter_size( )` lifted to a public leaf
  primitive — [`filter_size`].** New per-edge filter-size derivation
  built from the `(tx_sz, is_32_edge, pass, x, y, sub_x, sub_y,
  mi_cols, mi_rows)` inputs the §8.8.2 superblock raster walk will
  supply per spec `vp9-spec.txt` §8.8.3 lines 5587-5625. Signature:
  `filter_size(tx_sz: u8, is_32_edge: bool, pass: u8, x: u32, y:
  u32, sub_x: u8, sub_y: u8, mi_cols: u32, mi_rows: u32) -> u8`.
  * Step 1 `baseSize` derivation per lines 5609-5611: the `txSz ==
    TX_4X4 && is32Edge == 1 → baseSize = TX_8X8` promotion (the
    §8.8.3 lead paragraph "minimum size of TX_8X8 for boundaries
    on a multiple of 32 samples" rule) and the otherwise-branch
    `baseSize = Min(TX_16X16, txSz)` clip (cap below `TX_32X32`).
  * Step 2 vertical chroma right-edge clip per lines 5615-5619:
    `pass == 0 && sub_x == 1 && baseSize == TX_16X16 && (x >> 3)
    == MiCols - 1 → TX_8X8`. Realises the §8.8.3 lead paragraph
    "reduce the width of chroma filters" rule.
  * Step 2 horizontal chroma bottom-edge clip per lines 5620-5624:
    mirror gate on `pass == 1 && sub_y == 1 && baseSize ==
    TX_16X16 && (y >> 3) == MiRows - 1 → TX_8X8`.
  * Otherwise `filterSize = baseSize` per line 5625.
  * New public constants verbatim from §7.4.8 (`vp9-spec.txt`
    lines 3937-3940): `TX_4X4: u8 = 0`, `TX_8X8: u8 = 1`,
    `TX_16X16: u8 = 2`, `TX_32X32: u8 = 3`. Two §8.8.3 pass-
    direction integers: `PASS_VERTICAL: u8 = 0` and
    `PASS_HORIZONTAL: u8 = 1`.
  * 14 new lib-side `filter_size::tests` (lib total 482 -> 496):
    `Min` clip on `TX_8X8` interior, `Min` cap of `TX_32X32` at
    `TX_16X16`, `TX_4X4` interior keeps `TX_4X4`, `TX_4X4 +
    is_32_edge` promotion to `TX_8X8`, vertical chroma right-edge
    clip fires, vertical clip skipped on horizontal pass, vertical
    clip skipped when `sub_x = 0`, vertical clip skipped when
    `baseSize < TX_16X16`, vertical clip skipped on interior edge,
    horizontal chroma bottom-edge clip fires, horizontal clip
    skipped on vertical pass, horizontal clip skipped when `sub_y
    = 0`, `is32Edge` promotion doesn't fire the chroma clip
    (`baseSize != TX_16X16` after promotion), and the
    `mi_cols == 0` / `mi_rows == 0` no-clip edge case.
  * 8 new integration tests in `tests/filter_size.rs`: `Min` clip
    via public API, `is_32_edge` promotion via public API,
    vertical chroma-clip sweep over `mi_cols ∈ [1, 8]`, horizontal
    chroma-clip sweep over `mi_rows ∈ [1, 8]`, luma 8x8 grid
    stays unclipped on both passes, `TX_*` constants match §7.4.8
    values, pass-direction constants verified, and the `TX_32X32`
    right-edge chroma clip via the intermediate `TX_16X16`
    `baseSize`.

* **Round 37: §8.8.1 `loop_filter_frame_init( )` lifted to a public
  primitive — [`loop_filter_frame_init`].** New per-frame book-keeping
  function building the `LvlLookup[ MAX_SEGMENTS ][ MAX_REF_FRAMES ][
  MAX_MODE_LF_DELTAS ]` filter-strength lookup table per spec
  `vp9-spec.txt` §8.8.1 lines 5465-5488. Signature:
  `loop_filter_frame_init(lf: &LoopFilterParams, seg:
  &SegmentationParams, ref_deltas: [i8; 4], mode_deltas: [i8; 2]) ->
  LvlLookup`.
  * Covers all four §8.8.1 steps: step 1 `lvlSeg = loop_filter_level`,
    step 2 `seg_feature_active( SEG_LVL_ALT_L )` segment override
    (with §6.2.11 abs/delta mode handling + §8.8.1 step 2.c
    `Clip3( 0, MAX_LOOP_FILTER, lvlSeg )` saturation), step 3
    `delta_update == 0` per-segment broadcast, and step 4
    `delta_enabled == 1` per-(ref, mode) delta-apply walk (with the
    §8.8.1 line 5481 / 5482-5487 split: `INTRA_FRAME / mode 0` writes
    line 5481, `LAST_FRAME..ALTREF_FRAME / 0..MAX_MODE_LF_DELTAS - 1`
    writes lines 5482-5487; the `INTRA_FRAME / mode 1` cell is never
    touched by step 4).
  * `nShift = loop_filter_level >> 5` line 5468: the deltas scale by
    `<< nShift` so a `level >= 32` doubles every `±1` delta into
    `±2` (and `level >= 64` would 4x, but `MAX_LOOP_FILTER = 63`
    caps the input).
  * Caller supplies resolved `ref_deltas[ 4 ]` / `mode_deltas[ 2 ]`
    (post-`Option::unwrap_or(prev)`) per §7.2's "previous value"
    rule. The §7.2 `setup_past_independence` defaults are
    `loop_filter_ref_deltas = [1, 0, -1, -1]` and
    `loop_filter_mode_deltas = [0, 0]`.
  * New `pub struct LvlLookup { pub levels: [[[u8; 2]; 4]; 8] }` with
    `LvlLookup::zeros()` no-filter identity constructor and a
    bounds-checked `get(segment_id: usize, ref_frame: i32, mode:
    usize) -> Option<u8>` read-back.
  * New public constants: `MAX_MODE_LF_DELTAS: usize = 2` (§3
    `vp9-spec.txt` line 513), `MAX_LOOP_FILTER: i32 = 63` (§3 line
    515). Crate-local `SEG_LVL_ALT_L: usize = 1` (§3 line 476).
  * 13 new lib-side `loop_filter::tests` (lib total 469 -> 482): the
    all-disabled zero base case, the step-3 broadcast, the
    `delta_update + delta_enabled` step-4 cover excluding `INTRA / 1`,
    the `nShift = 1` threshold at level 32, both `Clip3` saturations
    (0 and 63), step 2.a abs-mode replacement, step 2.b delta-mode
    addition, step 2.c underflow + overflow clips, the §6.4.9
    `segmentation_enabled == 0` gate that makes step 2 a no-op even
    when `feature_enabled[ ][ SEG_LVL_ALT_L ] == 1`, the
    `INTRA_FRAME / 1` cell retention when step 3 broadcasts then step
    4 partial-overwrites, and the `LvlLookup::get` bounds-check.
  * 5 new integration tests in `tests/loop_filter.rs` (suite total
    499 -> 517): step-3 broadcast via public API, `nShift` threshold
    sweep at levels 31 / 32 / 63 with `Clip3` saturation, step 3 +
    step 4 composition leaving `INTRA_FRAME / 1` at broadcast value,
    step 2 segment-specific override (only the configured segment
    sees the alt level), and `LvlLookup::zeros()` identity.

* **Round 36: §6.4 lines 2306-2311 byte-walk lifted to a public
  primitive — [`tile_payload_sizes`].** Factors the pure
  byte-arithmetic prefix walk out of the round-33 `decode_tiles`
  outer driver into a new public function:
  `tile_payload_sizes(data, sz, tile_rows_log2, tile_cols_log2) ->
  Result<Vec<u32>, Error>`. The helper walks the `(1 <<
  tile_rows_log2) x (1 << tile_cols_log2)` grid in row-major order
  per §6.4 lines 2304-2305, reads the `f(32)` length prefix per line
  2310 for every tile except the last, applies the
  `sz -= tile_size + 4` running subtraction per line 2311 with
  checked arithmetic, assigns `tile_size = sz` per line 2308 to the
  last tile, and range-checks every declared body against `data`.
  The §9.2 bool coder and the §6.4.2 `decode_tile( )` body are not
  invoked — this is the demuxer slice a caller needs to split a
  frame's tile payload into per-tile bool-coder sub-streams without
  decoding any block content.
  * `decode_tiles` is refactored to call `tile_payload_sizes` for
    the prefix walk; the per-tile slice fetch can then trust that
    every tile body is in-bounds, removing the duplicate
    range-check from the per-tile loop.
  * `Error::UnexpectedEof` — non-last tile's 4-byte prefix runs
    past the end of `data`, or a declared `tile_size` extends past
    the available byte slice.
  * `Error::InvalidBitstream` — declared `tile_size + 4` would
    underflow the running `sz` budget per §6.4 line 2311.
  * 5 new partition::tests cases (lib total 464 -> 469): single-tile
    pass-through returning `[sz]`; two-tile horizontal layout
    matching the `docs/video/vp9/fixtures/tile-cols-2` per-frame
    trace (`tile_size` 662 + 635 totalling 1301 bytes with one
    4-byte prefix); 2x2 grid emitting four distinguishable sizes in
    row-major order (would catch a transpose); 3-byte input
    rejected with `UnexpectedEof` at the first `f(32)` prefix;
    declared `tile_size = u32::MAX` rejected with
    `InvalidBitstream` at the §6.4 line 2311 underflow.
  * `pub use partition::tile_payload_sizes;` exposes the helper on
    the crate root.

* **Round 35: §6.3 `parse_compressed_header_inter` integration-test
  coverage.** Pins the round-34 inter outer-dispatch entry point at
  the public-API boundary in `tests/compressed_header.rs`. Ten new
  integration tests cover the zero-buffer default-table pass-through
  across the full §6.3.1..§6.3.16 chain, the §6.3.10
  `interpolation_filter == SWITCHABLE` gate, the §6.3.12
  `compoundReferenceAllowed` short-circuit vs. bool-coder-reading
  arm, the §6.3.16 `allow_high_precision_mv` tail gate, lossless and
  non-lossless intra-prefix parity with `parse_compressed_header`,
  shared `init_bool` error surface (empty buffer + non-zero marker)
  against the intra walker, and the
  `RefFrameSignBias::from_inter_biases` / `get` public-surface
  round-trip across all eight §6.2.5 sign-bias tuples (the §3
  `INTRA_FRAME` slot stays 0). Anchors §10.5 default values
  transcribed verbatim from the spec listing: `default_is_inter_prob
  = {9, 102, 187, 225}`, `default_inter_mode_probs[ 0 ] = {2, 173,
  34}`, `default_mv_class0_hp_prob = {160, 160}`, `default_mv_hp_prob
  = {128, 128}`, plus the §6.3.2 / §6.3.7 / §6.3.8 anchors reused
  from the existing intra tests. Suite total 484 → 494 (+10
  integration tests).

* **Round 34: §6.3 `if ( FrameIsIntra == 0 )` outer dispatch —
  [`parse_compressed_header_inter`] entry point.** Wires the
  inter-frame arm of the §6.3 compressed-header listing
  (`vp9-spec.txt` lines 1964-1974) into a new public entry point
  composing the round-22..30 inter-only primitives in spec order.
  * `parse_compressed_header_inter(data, lossless, inputs) ->
    Vp9CompressedHeaderInter` per §6.3. Runs the intra-shared prefix
    (§6.3.1 / §6.3.2 / §6.3.7 / §6.3.8) via an extracted crate-local
    helper, then walks the inter-only tail: §6.3.9
    `read_inter_mode_probs( )` → §6.3.10 `read_interp_filter_probs( )`
    (gated on `interpolation_filter == SWITCHABLE`) → §6.3.11
    `read_is_inter_probs( )` → §6.3.12 `frame_reference_mode( )`
    (which also fires §6.3.18 `setup_compound_reference_mode( )` on
    non-`SingleReference` arms) → §6.3.13
    `frame_reference_mode_probs( )` → §6.3.14 `read_y_mode_probs( )` →
    §6.3.15 `read_partition_probs( )` → §6.3.16 `mv_probs( )` (with
    §6.3.17 `update_mv_prob( )` per cell, plus the conditional
    high-precision tail).
  * `Vp9CompressedHeaderInterInputs { interpolation_filter_is_switchable,
    ref_frame_sign_bias, allow_high_precision_mv }`: bundles the
    three §6.2-derived flags the inter tail needs from the
    uncompressed-header walker (§6.2.7 `read_interpolation_filter( )`
    + §6.2.5 `ref_frame_sign_bias[ ]` + §6.2.7
    `allow_high_precision_mv`).
  * `Vp9CompressedHeaderInter { intra, inter_mode_probs[7][3],
    interp_filter_probs[4][2], is_inter_prob[4], reference_mode,
    compound_reference_config, comp_mode_prob[5],
    single_ref_prob[5][2], comp_ref_prob[5], y_mode_probs[4][9],
    partition_probs[16][3], mv_probs }`: post-§6.3.16 state of every
    inter-only probability table plus the §6.3.12 frame-level
    `reference_mode` decision and (when compound is active) the
    §6.3.18 fixed-vs-variable ref-frame partition. `intra` is a
    `Vp9CompressedHeader` matching what [`parse_compressed_header`]
    returns on the same intra-shared prefix bit-for-bit.
  * `RefFrameSignBias`, `ReferenceMode`, `CompoundReferenceConfig`,
    `MvProbs` promoted from `pub(crate)` to `pub` (they surface in
    `Vp9CompressedHeaderInter` / `Vp9CompressedHeaderInterInputs`).
  * +11 lib tests (lib 453 → 464; suite 473 → 484): zero-buffer
    preserves all §10 / §10.5 defaults; intra-shared prefix matches
    intra-only walker (non-lossless + lossless); §6.3.10 gate skips
    walker on `interpolation_filter != SWITCHABLE`; §6.3.12
    `compoundReferenceAllowed == 0` short-circuit (sign-bias
    `(0,0,0)`) vs. mixed-bias path; §6.3.16 high-precision tail
    gating on `allow_high_precision_mv`; empty buffer surfaces same
    `InvalidBitstream` error as intra walker; full composed walk
    bit-identical to explicit independent hand-walk against every
    §6.3.x primitive in spec order; `RefFrameSignBias::from_inter_biases`
    / `get` round-trip across all eight sign-bias tuples; inputs
    bundle is `Copy`.

* **Round 33: §6.4 `decode_tiles( )` outer driver — frame-level tile
  walk.** Composes the round-32 §6.4.1 / §6.4.2 primitives into the
  full `(1 << tile_rows_log2) × (1 << tile_cols_log2)` frame walk per
  `vp9-spec.txt` lines 2300-2331.
  * `decode_tiles( data, sz, tile_rows_log2, tile_cols_log2, mi_rows,
    mi_cols, ctx_state, probs_kind )` per §6.4: derives `tileCols` /
    `tileRows` from the §7.2.11 log2 fields, fires
    `PartitionContextState::clear_above( )` (the §7.4.1
    `clear_above_context( )` reset) once before the tile walk, then
    iterates `(tileRow, tileCol)` in row-major order. For every tile
    except the last it reads `tile_size  f(32)` (big-endian) from the
    byte stream and runs `sz -= tile_size + 4`; on the last tile
    `tile_size = sz`. Per tile it derives the four MI extents via the
    §6.4.1 helper, brackets a fresh `BoolCoder` with `init_bool(
    tile_size ) / exit_bool( )` per §9.2.1 / §9.2.3, and invokes the
    §6.4.2 `decode_tile( )` primitive. Returns `Vec<DecodedTile>`
    where each entry carries `(tile_row, tile_col, mi_row_start,
    mi_row_end, mi_col_start, mi_col_end, tile_size, leaves)` for
    downstream replay.
  * `PartitionContextState::clear_above( )` per §7.4.1: the dual of
    the round-32 `clear_left( )` reset, zeroes
    `AbovePartitionContext[ ]` once per `decode_tiles( )` invocation.
  * `DecodedTile { tile_row, tile_col, mi_row_start, mi_row_end,
    mi_col_start, mi_col_end, tile_size, leaves }`: per-tile record
    bundling the §6.4 listing's four `get_tile_offset( )` outputs,
    the `tile_size` byte budget, and the per-tile §6.4.2 leaf log.
  * Bitstream-error surface: §6.4 line 2310 underflow on the f(32)
    read → `Error::UnexpectedEof`; declared `tile_size` whose `(+ 4)`
    addend would exceed remaining `sz` → `Error::InvalidBitstream`;
    declared `tile_size` larger than the available byte stream →
    `Error::UnexpectedEof`; per-tile `init_bool( )` marker rejection
    or `exit_bool( )` non-zero-padding → `Error::InvalidBitstream`.
  * +13 lib tests (lib 440 → 453; suite 460 → 473): single-tile
    `lastTile = true` consuming the full payload; §6.4 line 2303
    `clear_above_context( )` zeroing a pre-poisoned strip before the
    first tile; two-tile horizontal split reading one `f(32)` prefix
    and `MiColStart` / `MiColEnd` matching the §6.4.1 split at
    `(0, 8, 16)`; 2×2 grid iterating `(0,0) → (0,1) → (1,0) →
    (1,1)`; last-tile skipping `f(32)` prefix (back-to-back bodies
    with one prefix only); output `Vec<DecodedTile>` length matching
    `tileRows * tileCols`; truncated 3-byte stream raising
    `UnexpectedEof` at the `f(32)` fetch; oversized declared
    `tile_size = u32::MAX` raising `InvalidBitstream`; truncated tile
    body (declared 8, supplied 6) raising `UnexpectedEof`;
    nonzero-marker first byte (`0x80`) raising `InvalidBitstream`
    from `init_bool( )`; 1×2 vertical split partitioning MI rows at
    `(0, 8, 16)`; full 2×2 grid invariant that consecutive tiles are
    contiguous within rows AND within columns; and
    `PartitionContextState::clear_above( )` zero-strip dual to the
    round-32 `clear_left` invariant.

* **Round 32: §6.4.1 `get_tile_offset( )` + §6.4.2 `decode_tile( )` —
  tile-driver primitive layer.** Lifts the §6.4.3 recursive partition
  driver landed in round 19 into the §6.4.2 superblock-row driver and
  the §6.4.1 per-tile-axis offset arithmetic that §6.4
  `decode_tiles( )` composes them with.
  * `get_tile_offset( tile_num, mis, tile_sz_log2 )` per §6.4.1
    (`vp9-spec.txt` lines 2335-2338): three-line pure-u32 helper —
    `sbs = (mis + 7) >> 3`, `offset = ((tile_num * sbs) >>
    tile_sz_log2) << 3`, `Min( offset, mis )`. Used by the §6.4
    outer driver four times per tile to derive `MiRowStart` /
    `MiRowEnd` / `MiColStart` / `MiColEnd`.
  * `decode_tile( coder, mi_row_start, mi_row_end, mi_col_start,
    mi_col_end, mi_rows, mi_cols, ctx_state, probs_kind, leaves )` per
    §6.4.2 (`vp9-spec.txt` lines 2343-2349): outer `r ∈ [Start, End)`
    step-8 loop firing `PartitionContextState::clear_left( )` (the
    §7.4.2 `clear_left_context( )` reset) once per superblock-row
    start, inner `c ∈ [Start, End)` step-8 loop calling
    `decode_partition( r, c, BLOCK_64X64, ... )` once per superblock
    origin.
  * +12 lib tests covering: §6.4.1 single-tile (`tile_sz_log2 == 0`)
    cases for sb64-aligned and non-aligned `mis`, the past-end clamp;
    two-tile case (`tile_sz_log2 == 1`, `mis = 16`) producing
    `(0, 8, 16)`; the `Min` clamp on `tile_sz_log2 == 2`,
    `mis = 8`; consecutive-pair cover proof; an 8-alignment sweep
    across `mis ∈ {8, 16, 32, 64, 256}` and `tile_sz_log2 ∈
    {0, 1, 2, 3}`; §6.4.2 empty-window early-return; single-sb64
    tile producing one leaf; two-sb-wide row producing leaves in
    `c` order; two-sb-tall column producing leaves in `r` order plus
    sentinel-proof that `clear_left_context( )` fires at the START
    of the second row; 2×2 sb64 row-major traversal order; sub-tile
    MI window starting at `(8, 8)`; §6.4.1 + §6.4.2 composition
    splitting a 16-MI-wide frame into two tiles.
  * Surface stays internal-only (`pub(crate)` with
    `#[allow(dead_code)]` on `get_tile_offset` / `decode_tile`).
    Public API still exposes `parse_uncompressed_header`,
    `parse_compressed_header` and their result types exclusively.

* **Round 31: §6.4.4 `decode_block( r, c, subsize )` driver — pure-state
  fan-out primitive.** Lands the §6.4.4 per-leaf driver as a standalone
  book-keeping primitive that consumes the per-MI outputs of
  `mode_info( )` and `residual( )` (decoded by the §6.4.5 / §6.4.6 /
  §6.4.15 / §6.4.21 primitives landed in earlier rounds) and fans them
  into the frame-wide §6.4.4 arrays at every `(r + y, c + x)` cell for
  `y ∈ 0..num_8x8_blocks_high_lookup[ subsize ]`,
  `x ∈ 0..num_8x8_blocks_wide_lookup[ subsize ]`.
  * `decode_block_apply( state, r, c, subsize, result )` per §6.4.4
    (`vp9-spec.txt` lines 2395-2437): two phases — the `skip = 1`
    rewrite under `is_inter ∧ subsize ≥ BLOCK_8X8 ∧ EobTotal = 0`
    (lines 2405-2407), then the `num_8x8_blocks_*_lookup[ subsize ]`
    fan-out (lines 2408-2436) writing ten cells per `(y, x)` step
    (`Skips` / `TxSizes` / `MiSizes` / `YModes` / `SegmentIds` /
    `RefFrames[ 0..2 ]` + `InterpFilters` / `Mvs[ 0..2 ]` /
    `SubMvs[ 0..2 ][ 0..4 ]` on `is_inter`, `SubModes[ 0..4 ]` on
    `!is_inter`). Returns the rewritten `skip` value.
  * `DecodedBlockResult { skip, tx_size, y_mode, segment_id,
    ref_frame[ 2 ], is_inter, eob_total, interp_filter,
    block_mvs[ 2 ][ 4 ], sub_modes[ 4 ] }` bundles the per-MI values
    upstream §6.4.5 / §6.4.6 / §6.4.15 / §6.4.21 produce. `Default`
    seeds `ref_frame = [INTRA_FRAME = 0, NONE = -1]` per §6.4.6
    lines 2469-2470 (intra-block init).
  * `Vp9FrameState { mi_cols, mi_rows, skips, tx_sizes, mi_sizes,
    y_modes, segment_ids, ref_frames, interp_filters, mvs, sub_mvs,
    sub_modes }` owns the `MiRows × MiCols` (× 2 / × 4 for the
    per-`refList` / per-sub-block strides) §6.4.4 write-back arrays
    in row-major order. Accessors return `Option<T>` for out-of-frame
    coordinates per §7.4.3 defensive bounds.
  * +13 lib tests covering: §6.4.4 intra-default top-left write;
    BLOCK_8X8 single-cell write with `sub_modes` propagation;
    BLOCK_16X16 2×2 fan-out; BLOCK_64X64 full-8×8-MI-frame fan-out;
    the §6.4.4 `skip = 1` rewrite firing under all three preconditions
    and the three non-firing cases (sub-8×8, `EobTotal > 0`,
    intra block); inter-branch `Mvs` / `SubMvs` / `InterpFilters`
    write-back; `ref_frame[ 0..2 ]` writes on both branches; §7.4.3
    out-of-frame clip on a 32×32 block at the edge of an 8×8 MI frame;
    `skip = 1` propagating into every cell of the fan-out; and §10.2
    `num_8x8_blocks_*_lookup[ ]` table pinning.
  * Lib total 415 → 428; suite total 435 → 448.
  * Out of scope: wiring `decode_block_apply` into the §6.4.3
    [`partition::decode_partition`] driver — the swap is mechanical
    (the existing leaf log carries `(r, c, subsize)`) but requires a
    frame-state allocator + per-leaf §6.4.5 `mode_info( )` invocation
    which sits outside the §6.4.4 scope.

* **Round 30: §6.3.16 `mv_probs( )` compressed-header outer sweep.**
  Closes the §6.3.x primitives chain by landing the final 65/69-cell
  MV-probability walk that drives the §6.3.17 [`update_mv_prob`]
  per-cell primitive across nine `mv_*_prob[ ]` arrays:
  * `mv_probs( coder, probs, allow_high_precision_mv )` per §6.3.16
    (`vp9-spec.txt` lines 2234-2259). Three unconditional phases —
    joint probs (3 cells), per-component bulk (2 × 22 = 44 cells:
    sign + class + class0_bit + bits) and per-component fractional (2
    × 9 = 18 cells: class0_fr + fr) — plus one conditional tail
    (high-precision: 2 × 2 = 4 cells, gated on
    `allow_high_precision_mv`). Totals: **65 cells** (no HP), **69
    cells** (HP). Every cell consumes one `B(252)` `update_mv_prob`
    flag plus, on flag-set, seven extra `L(7)` literal bits.
  * `MvProbs { joint_probs, sign_prob, class_probs, class0_bit_prob,
    bits_prob, class0_fr_probs, fr_probs, class0_hp_prob, hp_prob }`
    bundles the nine arrays as a single mutable target; the
    `MvProbs::defaults()` constructor seeds every slot from the §10.5
    listings (single source of truth in `mode_info.rs`).
  * §3 MV-constants transcribed into `mode_info.rs`: `MV_JOINTS = 4`
    (line 508), `MV_CLASSES = 11` (line 509), `CLASS0_SIZE = 2`
    (line 510), `MV_OFFSET_BITS = 10` (line 511), `MV_FR_SIZE = 4`
    (line 458). Nine §10.5 default tables transcribed verbatim:
    `DEFAULT_MV_JOINT_PROBS = [32, 64, 96]`,
    `DEFAULT_MV_SIGN_PROB = [128, 128]`,
    `DEFAULT_MV_CLASS_PROBS` (2 × 10),
    `DEFAULT_MV_CLASS0_BIT_PROB = [216, 208]`,
    `DEFAULT_MV_BITS_PROB` (2 × 10),
    `DEFAULT_MV_CLASS0_FR_PROBS` (2 × 2 × 3),
    `DEFAULT_MV_FR_PROBS` (2 × 3),
    `DEFAULT_MV_CLASS0_HP_PROB = [160, 160]`,
    `DEFAULT_MV_HP_PROB = [128, 128]`.
  * +13 lib tests covering: cell-count constants (3 + 44 + 18 = 65,
    +4 HP); §10.5 default-table transcription cross-check; zero-buffer
    pass-through with `hp ∈ {false, true}` on both defaulting bundle
    and custom-starts path; cursor-equivalence proofs at 65 and 69
    cells; four-flag-catch-up cursor proof that the HP tail
    contributes exactly 4 bool-coder reads; explicit phase-walk
    equivalence against a hand-coded §6.3.16 listing walker (two
    starts × `hp ∈ {false, true}`); HP-field preservation under
    `allow_high_precision_mv == false`; §3 constant pinning; and a
    defaults-vs-`mode_info` single-source-of-truth audit.
  * Lib test count 402 → 415; suite total 422 → 435. §6.3.x
    primitives chain (§6.3.1 → §6.3.18 inclusive) is now complete
    modulo wiring into the outer dispatch.

* **Round 29: §6.3.12 `frame_reference_mode( )` compressed-header
  outer driver.** Two-`L(1)` walker that gates the §6.3.18
  [`setup_compound_reference_mode`] caller and decides the frame-
  level `reference_mode`:
  * `frame_reference_mode( coder, ref_frame_sign_bias )` per §6.3.12
    (`vp9-spec.txt` lines 2170-2191). Computes
    `compoundReferenceAllowed` via the §3 loop
    `for ( i = 1; i < REFS_PER_FRAME; i++ )` against
    `ref_frame_sign_bias[ 1 ]` (`LAST_FRAME`). All-agree sign-bias
    tuples `(0, 0, 0)` / `(1, 1, 1)` short-circuit to
    `SingleReference` with zero bool-coder reads; other six tuples
    read `L(1) non_single_reference` and, on 1, `L(1)
    reference_select` then invoke §6.3.18
    [`setup_compound_reference_mode`].
  * Returns `(ReferenceMode, Option<CompoundReferenceConfig>)`:
    `SingleReference` arms return `None`; `CompoundReference` and
    `ReferenceModeSelect` arms return the §6.3.18 partition of
    `{LAST_FRAME, GOLDEN_FRAME, ALTREF_FRAME}` into
    `(CompFixedRef, CompVarRef[ 2 ])`.
  * `REFS_PER_FRAME = 3` constant transcribed from §3
    (`vp9-spec.txt` line 457) into `mode_info.rs`.
  * +11 lib tests covering: all-agree short-circuit on `(0,0,0)` /
    `(1,1,1)`, zero-bool-read cursor proof; the six allowed tuples'
    one-`L(1)` SingleReference path with cursor-equivalence;
    brute-forced 16-bit prefix-space searches for `(L(1)=1, L(1)=0)`
    CompoundReference and `(L(1)=1, L(1)=1)` ReferenceModeSelect
    buffers; two-`L(1)` cursor-equivalence proofs on each compound
    arm; cross-check that the returned CompoundReferenceConfig
    matches §6.3.18 directly; exhaustive 8-tuple allowed-vs-not
    predicate match against the inline §6.3.12 loop; step-walk
    equivalence between production code and a re-derived listing
    walker across all 32 (sign-bias × buffer) combinations.
  * Lib test count 391 → 402; suite total 411 → 422.

* **Round 28: §6.3.18 `setup_compound_reference_mode( )`
  compressed-header pure-compute leaf.** Closes the §6.3.x primitives
  chain modulo the still-deferred §6.3.12 `frame_reference_mode( )`
  and §6.3.16 `mv_probs( )` outer drivers:
  * `setup_compound_reference_mode( ref_frame_sign_bias )` per §6.3.18
    (`vp9-spec.txt` lines 2279-2296). Pure compute — no bool-coder
    reads. Partitions the three §3 inter reference frames
    (`LAST_FRAME`, `GOLDEN_FRAME`, `ALTREF_FRAME`) into a
    `CompFixedRef` plus `CompVarRef[ 2 ]` pair based on the §6.2.5
    `ref_frame_sign_bias[ ]` `f(1)` flags via the three-arm if/else
    chain: branch 1 (`LAST == GOLDEN` => fixed = `ALTREF`); branch 2
    (`LAST != GOLDEN AND LAST == ALTREF` => fixed = `GOLDEN`); branch
    3 (else => fixed = `LAST`).
  * §3 ref-frame enumeration transcribed into `mode_info.rs` alongside
    the existing `INTRA_FRAME = 0`: `LAST_FRAME = 1`, `GOLDEN_FRAME =
    2`, `ALTREF_FRAME = 3`, `MAX_REF_FRAMES = 4` (spec line 470).
  * `RefFrameSignBias` newtype + `from_inter_biases(last, golden,
    altref)` constructor enforces the §6.2.5 "inter slots only"
    invariant; `CompoundReferenceConfig { fixed_ref, var_ref }`
    bundles the §6.3.18 output for downstream §6.4.16 `comp_ref` /
    §6.5 MV-reference consumption.
  * +9 lib tests covering §3 sentinel pinning, each of the three
    branches, exhaustive 8-tuple truth-table sweep, branch-1
    precedence on `(0,0,0)` / `(1,1,1)`, pairwise-distinct-and-
    permutation-of-inter-set invariant, inter-only population on
    `RefFrameSignBias`, and pure-compute / type-level signature pin.
  * Lib test count 382 → 391; suite total 402 → 411.

## [0.0.11](https://github.com/OxideAV/oxideav-vp9/compare/v0.0.10...v0.0.11) - 2026-05-29

### Other

- Round 27: §6.3.17 update_mv_prob() compressed-header primitive
- Round 26: §6.3.15 read_partition_probs() compressed-header sweep
- Round 25: §6.3.13 frame_reference_mode_probs( ) compressed-header sweep
- Round 24: §6.3.14 read_y_mode_probs compressed-header sweep
- Round 23: §6.3.9 read_inter_mode_probs + §6.3.10 read_interp_filter_probs
- Round 22: §6.3.11 read_is_inter_probs() compressed-header sweep
- Round 21: §6.4.13 read_is_inter + §9.3.2 is_inter ctx + §10.5 default_is_inter_prob
- Round 20: §6.4.12 inter_segment_id + §6.4.14 get_segment_id + §7.4 seg-pred ctx
- Round 19: §6.4.3 recursive decode_partition() driver
- Round 18: §6.4.3 decode_partition_type() per-call partition reader
- §6.4.15 intra_block_mode_info() inter-frame intra-block reader
- roadmap reflects round 17 landing intra_frame_mode_info()
- Round 17: §6.4.6 intra_frame_mode_info() keyframe driver
- Round 16: §6.4.7 intra_segment_id + §9.3.1 segment_tree
- vp9 round 15: §6.4.8 read_skip + §6.4.10 read_tx_size + §9.3.3 tree_decode
- vp9 round 14: §6.4.21 residual() intra driver
- vp9 round 13: §6.4.24 tokens() per-block coefficient driver
- vp9 round 12: §6.4.25 get_scan scan-order selection
- round 11 — §8.6.2 reconstruct driver (reconstruct module)
- round 10 — §8.5.1 intra prediction process (intra module)
- round 9: §8.7 inverse transform process (idct module)
- round 8: §8.6.1 dequantization functions (dequant module)
- §6.4.24 / §6.4.26 coefficient-token decoder (round 7)
- round 6: §6.3.7 read_coef_probs 6D sweep + default_coef_probs
- Round 5: §6.3.2 tx_mode_probs + §6.3.8 read_skip_prob sweeps
- round 4: §6.3.3 diff_update_prob chain + §6.3.4..§6.3.6 helpers + INV_MAP_TABLE
- round 3: §9.2 Boolean decoder + §6.3.1 read_tx_mode walk
- round 2: full §6.2 uncompressed-header walk + §6.1.1 trailing_bits
- round 1: uncompressed-header walker per VP9 spec v0.7 §6.2
- orphan rebuild: clean-room scaffold post 2026-05-20 audit

### Added

* **Round 27: §6.3.17 `update_mv_prob( prob )` compressed-header
  per-cell primitive.** Lands the per-call MV-probability-update
  helper consumed by every cell of the still-deferred §6.3.16
  `mv_probs( )` sweep:
  * `update_mv_prob( coder, prob )` per §6.3.17 (`vp9-spec.txt` lines
    2261-2275). Two-stage primitive — read one `B(252)`
    `update_mv_prob` flag and, on 1, pull a 7-bit `L(7)` `mv_prob`
    literal and rewrite `prob = (mv_prob << 1) | 1`. Otherwise the
    caller's `prob` is returned unchanged.
  * Distinct from §6.3.3 `read_diff_update_prob`: the diff-update
    primitive uses `decode_term_subexp` + `inv_remap_prob` and the
    output depends on the previous probability; the MV-update
    primitive ignores the previous probability entirely on the
    flag-set branch and produces a fresh value purely from the 7-bit
    literal. The `<< 1 | 1` rewrite forces odd parity and the
    `[1, 255]` step-2 range (MV probabilities can't be 0 because the
    §6.5.x MV tree decode treats 0 as an unconditional branch).
  * 8 new unit tests covering: zero-buffer pass-through (each base in
    `{0, 1, 7, 64, 127, 128, 129, 200, 254, 255}` returned unchanged);
    cursor-equivalence on the zero-buffer fast path (one `B(252)`
    consumed); brute-forced flag-set buffer producing a deterministic
    output independent of input base; cursor-equivalence on the
    flag-set branch (one `B(252)` + one `L(7)` consumed); a parity +
    range invariant sweep across every L(7) value 0..=127; baseline
    cross-check confirming the flag-set output is input-independent;
    a direct distinction test against §6.3.3 `read_diff_update_prob`
    proving the two primitives are not aliases (different output on
    the same flag-set buffer with the same base prob); and an explicit
    step-walk equivalence against a hand-coded §6.3.17 listing walker
    (zero buffer + flag-set buffer × 6 base values).
  * Surface stays internal-only (`pub(crate)` with
    `#[allow(dead_code)]`). Wiring into `parse_compressed_header`
    waits on §6.3.16 `mv_probs( )` and §6.3.12 `frame_reference_mode( )`,
    which need reference-buffer + `ref_frame_sign_bias[ ]` state the
    uncompressed-header walker still rejects with `Error::Unsupported`.

* **Round 26: §6.3.15 `read_partition_probs( )` compressed-header
  sweep.** Lands the unconditional `PARTITION_CONTEXTS = 16` ×
  `PARTITION_TYPES - 1 = 3` = 48-cell `diff_update_prob` walk that
  populates the running inter-frame `partition_probs[ ][ ]` table:
  * `read_partition_probs( coder, partition_probs )` per §6.3.15
    (`vp9-spec.txt` lines 2227-2232). 48 sequential
    `read_diff_update_prob` calls — one `B(252)` `update_prob` flag
    per cell and, on 1, a `decode_term_subexp( )` + `inv_remap_prob( )`
    cascade — updating `partition_probs[0..PARTITION_CONTEXTS][0..PARTITION_TYPES - 1]`
    in place.
  * §3 constants `PARTITION_CONTEXTS = 16` (line 463) and
    `PARTITION_TYPES = 4` (line 497) reused from the round-18
    `partition` module transcription. `DEFAULT_PARTITION_PROBS`
    (§10.5 lines 7623-7651) reused as the round-18 single source of
    truth.
  * `DEFAULT_PARTITION_PROBS_TABLE` re-export in `compressed.rs` keeps
    `partition::DEFAULT_PARTITION_PROBS` as the single source of truth
    (mirroring the round-22..25 staging pattern of one re-export per
    sweep). Same constant feeds the §6.4.3 `decode_partition_type( )`
    per-call partition decoder on inter frames via the §9.3.2
    `partition_plane_context( )` ctx.
  * 9 new unit tests covering: §3 `PARTITION_CONTEXTS = 16` and
    `PARTITION_TYPES = 4` pinning; verbatim §10.5 transcription of
    `default_partition_probs` (16-row × 3-col table with the four
    block-size-group / (above, left) split annotations preserved);
    the zero-buffer `update_prob = 0` pass-through preserving the
    starting table; all-cells-visited check with a non-uniform custom
    starting table; cursor-equivalence proof that the sweep consumes
    exactly 48 `B(252)` flags against a parallel-coder walker;
    row-major walk equivalence against a parallel coder for two
    distinct starting tables; tuple-sweep across distinct starting
    probabilities (`0, 1, 7, 64, 127, 128, 129, 200, 254, 255`)
    surviving zero-buffer pass-through; and a single-source-of-truth
    check that the `compressed.rs` re-export equals the
    `partition::DEFAULT_PARTITION_PROBS` constant.
  * Surface stays internal-only (`pub(crate)` with
    `#[allow(dead_code)]` on the function + re-export const). Wiring
    into `parse_compressed_header` waits on §6.3.12
    `frame_reference_mode( )` (and §6.3.16 `mv_probs( )` / §6.3.17),
    which need reference-buffer + `ref_frame_sign_bias[ ]` state the
    uncompressed-header walker still rejects with `Error::Unsupported`.

* **Round 25: §6.3.13 `frame_reference_mode_probs( )` compressed-header
  sweep.** Extends the §6.3 inter-arm primitives chain by the three
  reference-mode-gated sweeps over `comp_mode_prob`, `single_ref_prob`,
  `comp_ref_prob`, alongside the round-22..24 §6.3.9 / §6.3.10 / §6.3.11
  / §6.3.14 primitives:
  * `read_frame_reference_mode_probs( coder, reference_mode,
    comp_mode_prob, single_ref_prob, comp_ref_prob )` per §6.3.13
    (`vp9-spec.txt` lines 2195-2210). Conditional dispatch gated by
    the §3 sentinels:
    * `REFERENCE_MODE_SELECT` fires the `COMP_MODE_CONTEXTS = 5` cell
      `comp_mode_prob` sweep;
    * `!= COMPOUND_REFERENCE` fires the `REF_CONTEXTS × 2 = 10` cell
      `single_ref_prob` sweep;
    * `!= SINGLE_REFERENCE` fires the `REF_CONTEXTS = 5` cell
      `comp_ref_prob` sweep.
    Each cell consumes one `B(252)` `update_prob` flag and, on 1, a
    `decode_term_subexp( )` + `inv_remap_prob( )` cascade.
  * `pub enum ReferenceMode` mirrors §3 / §6.3.12 sentinels
    (`SingleReference = 0`, `CompoundReference = 1`,
    `ReferenceModeSelect = 2`).
  * §3 constants `COMP_MODE_CONTEXTS = 5`, `REF_CONTEXTS = 5`
    transcribed verbatim from `vp9-spec.txt` lines 472-473.
  * `DEFAULT_COMP_MODE_PROB`, `DEFAULT_COMP_REF_PROB`,
    `DEFAULT_SINGLE_REF_PROB` (`mode_info`) transcribed verbatim from
    §10.5 lines 7694-7710. `DEFAULT_COMP_MODE_PROB_TABLE` /
    `DEFAULT_COMP_REF_PROB_TABLE` / `DEFAULT_SINGLE_REF_PROB_TABLE`
    re-exports in `compressed.rs` keep `mode_info` as the single source
    of truth (mirroring round-22..24 staging patterns).
  * 12 new unit tests covering: §3 `COMP_MODE_CONTEXTS = 5` and
    `REF_CONTEXTS = 5` pinning; verbatim §10.5 transcription of each
    default table; `SingleReference` only touching `single_ref_prob`;
    `CompoundReference` only touching `comp_ref_prob`;
    `ReferenceModeSelect` firing all three sweeps; cursor-equivalence
    proofs that each branch consumes exactly its 5 / 10 / 20 `B(252)`
    flags against a parallel walker; row-major walk equivalence against
    a parallel coder for `ReferenceModeSelect` with two starting-table
    triples; and single-source-of-truth checks tying each
    `compressed.rs` re-export back to its `mode_info` constant.
  * Surface stays `pub(crate) + #[allow(dead_code)]` on the function +
    re-export consts; only `ReferenceMode` is `pub` so the §6.3.12
    walker can land it. Wiring into `parse_compressed_header` waits on
    §6.3.12 `frame_reference_mode( )` which needs `ref_frame_sign_bias[ ]`
    state the uncompressed-header walker still rejects with
    `Error::Unsupported`.

* **Round 24: §6.3.14 `read_y_mode_probs( )` compressed-header
  sweep.** Extends the §6.3 inter-arm primitives chain by one cell
  alongside the round-22 §6.3.11 `read_is_inter_probs( )` and
  round-23 §6.3.9 / §6.3.10 sweeps:
  * `read_y_mode_probs( coder, y_mode_probs )` per §6.3.14
    (`vp9-spec.txt` lines 2220-2225) — `BLOCK_SIZE_GROUPS = 4`
    (§3 line 460) × `INTRA_MODES - 1 = 9` (§3 line 505) = 36-cell
    row-major `read_diff_update_prob` sweep against the §9.3 / §10.5
    `default_y_mode_probs[ BLOCK_SIZE_GROUPS ][ INTRA_MODES - 1 ]`
    table.
  * `DEFAULT_Y_MODE_PROBS_TABLE` re-export in `compressed.rs`
    preserves `mode_info::DEFAULT_Y_MODE_PROBS` as the single source
    of truth (same constant feeds the (still-deferred) §7.4.5
    intra-mode tree decoder of `inter_block_mode_info( )`).
  * 8 new unit tests covering: §3 `BLOCK_SIZE_GROUPS = 4` and
    `INTRA_MODES = 10` constant pinning; verbatim §9.3 default-table
    transcription (row annotations preserved 0 = block_size < 8x8 …
    3 = block_size >= 32x32); zero-buffer `update_prob = 0`
    pass-through; all-cells-visited check with a non-uniform custom
    starting table; cursor-equivalence proof that the sweep consumes
    exactly 36 `B(252)` flags; explicit row-major walk equivalence
    against a parallel-coder reference (two starting tables); and
    a single-source-of-truth check tying
    `DEFAULT_Y_MODE_PROBS_TABLE` back to `mode_info::DEFAULT_Y_MODE_PROBS`.
  * Surface stays `pub(crate) + #[allow(dead_code)]` — wiring into
    `parse_compressed_header` waits on §6.3.12 (`frame_reference_mode( )`)
    and §6.3.13 (`frame_reference_mode_probs( )`) which need
    `ref_frame_sign_bias[ ]` state the uncompressed-header walker
    still rejects with `Error::Unsupported`.

* **Round 23: §6.3.9 `read_inter_mode_probs( )` + §6.3.10
  `read_interp_filter_probs( )` compressed-header sweeps.** Extends
  the §6.3 inter-arm primitives chain alongside the round-22 §6.3.11
  `read_is_inter_probs( )`:
  * `read_inter_mode_probs( coder, inter_mode_probs )` per §6.3.9
    (`vp9-spec.txt` lines 2138-2143) — `INTER_MODE_CONTEXTS = 7`
    × `INTER_MODES - 1 = 3` = 21-cell row-major
    `read_diff_update_prob` sweep against the §10.5
    `default_inter_mode_probs` table.
  * `read_interp_filter_probs( coder, interp_filter_probs )` per
    §6.3.10 (`vp9-spec.txt` lines 2146-2151) —
    `INTERP_FILTER_CONTEXTS = 4` × `SWITCHABLE_FILTERS - 1 = 2`
    = 8-cell row-major `read_diff_update_prob` sweep against the
    §10.5 `default_interp_filter_probs` table. The §6.3.10 listing
    swaps the loop-index names (outer `j`, inner `i`) — visit order
    matches the `[INTERP_FILTER_CONTEXTS][SWITCHABLE_FILTERS - 1]`
    layout.
  * §3 constants `INTER_MODES = 4`, `INTER_MODE_CONTEXTS = 7`,
    `SWITCHABLE_FILTERS = 3`, `INTERP_FILTER_CONTEXTS = 4`
    transcribed verbatim from `vp9-spec.txt` lines 506-507 / 487 / 495.
  * `DEFAULT_INTER_MODE_PROBS` (`mode_info`) transcribed verbatim
    from §10.5 lines 7758-7766 — row annotations preserved
    (0 = both zero mv … 6 = two intra neighbors).
  * `DEFAULT_INTERP_FILTER_PROBS` (`mode_info`) transcribed verbatim
    from §10.5 lines 7769-7775.
  * `DEFAULT_INTER_MODE_PROBS_TABLE` and `DEFAULT_INTERP_FILTER_PROBS_TABLE`
    re-exports in `compressed.rs` preserve `mode_info` as the single
    source of truth.
  * 16 new unit tests (+ 5 for inter-mode, 5 for interp-filter, plus
    layout / constants / re-export equality) covering: §3
    constant pinning; verbatim §10.5 default-table transcription;
    zero-buffer `update_prob = 0` pass-through; all-cells visited
    with custom starts; cursor-equivalence proofs that each sweep
    consumes exactly its prescribed cell count of `B(252)` flags
    (21 / 8); explicit row-major walk equivalence against a
    parallel-coder reference; single-source-of-truth checks tying
    the `compressed.rs` re-exports back to `mode_info`.
* **Round 22: §6.3.11 `read_is_inter_probs( )` compressed-header
  sweep.** Unconditional `IS_INTER_CONTEXTS = 4` `diff_update_prob`
  walk over the §10.5 `default_is_inter_prob[ IS_INTER_CONTEXTS ] =
  {9, 102, 187, 225}` initials, populating the running
  `is_inter_prob[ ]` table the round-21 §6.4.13 `read_is_inter( )`
  per-block decoder consumes via the §9.3.2 ctx:
  * `read_is_inter_probs( coder, is_inter_prob )` per §6.3.11
    (`vp9-spec.txt` lines 2154-2167) — four sequential
    `read_diff_update_prob` calls, one `B(252)` `update_prob` flag per
    slot and on 1 a `decode_term_subexp` + `inv_remap_prob` cascade
    updating `is_inter_prob[ ]` in place.
  * `DEFAULT_IS_INTER_PROB_TABLE` re-export of the round-21
    `mode_info::DEFAULT_IS_INTER_PROB` constant — single source of
    truth for the §10.5 default table across both the §6.4.13
    per-block decoder and the §6.3.11 compressed-header sweep.
  * 7 unit tests covering the §10.5 default re-export equality, the
    zero-buffer `update_prob = 0` path passing every cell through
    unchanged, four-context cell-count visiting with a custom prob
    array, equivalence between the sweep and an explicit
    `read_diff_update_prob` × 4 call sequence (probs + cursor parity),
    the §3 `IS_INTER_CONTEXTS = 4` constant pin, an exhaustive
    starting-tuple round-trip on the zero buffer, and a
    cursor-equivalence check against four explicit `B(252)` reads.
* **Round 21: §6.4.13 `read_is_inter( )` + §9.3.2 `is_inter` ctx +
  §10.5 `default_is_inter_prob`.** Adds the per-block inter/intra
  decoder the §6.4.11 `inter_frame_mode_info( )` driver fires after
  `read_skip( )`:
  * `SEG_LVL_REF_FRAME = 2` / `IS_INTER_CONTEXTS = 4` constants from §3.
  * `default_is_inter_prob[IS_INTER_CONTEXTS] = {9, 102, 187, 225}`
    transcribed verbatim from §10.5.
  * `IsInterNeighbours { above: Option<i32>, left: Option<i32> }` —
    the §6.4.11 above/left `RefFrames[ ][ ][ 0 ]` view (`None` = §6.4.11
    "unavailable → force to `INTRA_FRAME`" rule).
  * `is_inter_context( nb )` (§9.3.2) — the four-branch ctx derivation:
    both available + both intra → 3; both available + one intra → 1;
    both available + neither intra → 0; only above / only left →
    `2 * intra_flag`; neither → 0. Returns `0..=3` indexing
    `is_inter_prob[ ]`.
  * `read_is_inter( coder, seg_feature_ref_frame_active,
    segment_ref_frame_data, is_inter_prob, nb )` (§6.4.13) — the
    two-path reader: when `seg_feature_active( SEG_LVL_REF_FRAME )` is
    set, `is_inter = FeatureData[ segment_id ][ SEG_LVL_REF_FRAME ] !=
    INTRA_FRAME` without consuming any coder bits; otherwise the §9.3.3
    `BINARY_TREE` walk under `is_inter_prob[ ctx ]`.
  * 15 unit tests pinning the §10.5 default constants, the §3
    `SEG_LVL_REF_FRAME` value, every branch of `is_inter_context` (both
    unavailable / both-intra / one-intra / neither-intra / only-above
    intra-and-inter / only-left intra-and-inter / `NONE` ref-frame
    sentinel treated as intra), the §6.4.13 seg-feature path for both
    `INTRA_FRAME` and each of `LAST/GOLDEN/ALTREF_FRAME` overrides, the
    zero-coder bit=0 path, the bias-coder bit=1 path with both-intra
    neighbours, the ctx-indexes-into-`is_inter_prob` sweep across all
    four ctxs, and the path-1 short-circuit ignoring both neighbours
    and the coder.
* **Round 20: §6.4.12 `inter_segment_id( )` + §6.4.14 `get_segment_id( )`
  + §7.4 segmentation-prediction context strips.** Lands the inter-frame
  companion to the round-16 `intra_segment_id` primitive — the per-block
  segment-id reader the §6.4.11 `inter_frame_mode_info( )` driver fires
  before `read_skip( )` / `read_is_inter( )` / `read_tx_size( )`:
  * §10.2 `num_8x8_blocks_high_lookup[ BLOCK_SIZES ]` =
    `{1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8}` transcribed verbatim into
    the `partition` module alongside the existing `_WIDE_LOOKUP`.
  * `PrevSegmentIds<'a>` — borrowed row-major `MiRows × MiCols` view of
    the previous frame's segment-id plane.
  * `get_segment_id( prev, mi_row, mi_col, mi_size )` (§6.4.14) — the
    `bw` / `bh` clamp via `Min( MiCols - MiCol, bw )` /
    `Min( MiRows - MiRow, bh )` and the `seg = 7; seg = Min( seg,
    PrevSegmentIds[ … ] )` spatial-min sweep.
  * `SegPredContextState { above[MiCols], left[MiRows] }` — the §7.4.1
    / §7.4.2 strip storage with `new( )` zero-init, `clear_left( )`
    per-superblock-row reset, and `above( )` / `left( )` ctx accessors.
  * `read_seg_id_predicted( )` — the §9.3.2 `ctx =
    LeftSegPredContext[ MiRow ] + AboveSegPredContext[ MiCol ]`
    derivation + §9.3.1 `binary_tree` one-bit decode under
    `segmentation_pred_prob[ ctx ]`.
  * `inter_segment_id( )` (§6.4.12) — the four-path orchestrator:
    `!enabled` → 0; `enabled && !update_map` → `predictedSegmentId`;
    `update_map && !temporal_update` → `read_segment_id`;
    `update_map && temporal_update` → `read_seg_id_predicted` then
    either `predictedSegmentId` or a fresh `read_segment_id`, followed
    by the trailing write-back of `seg_id_predicted` into
    `AboveSegPredContext[ MiCol + i ]` / `LeftSegPredContext[ MiRow +
    i ]` over the `num_8x8_blocks_*_lookup` sub-strips.
  * 12 unit tests: `get_segment_id` (interior 2x2 min, partial-edge
    clamp, all-7 fallback), the §7.4 zero-init contract, `clear_left`
    not touching Above, the §9.3.2 ctx wiring of
    `read_seg_id_predicted`, each of the four §6.4.12 paths,
    `Error::InvalidBitstream` on missing `tree_probs` / `pred_prob`,
    and a partial-edge `BLOCK_32X32` write-back clamp.
  * Provenance: VP9 Bitstream & Decoding Process Specification v0.7
    (`docs/video/vp9/vp9-spec.txt` §6.4.4 lines 2395-2437, §6.4.7 lines
    2480-2494, §6.4.12 lines 2562-2586, §6.4.14 lines 2607-2620, §7.4.1
    lines 3824-3830, §7.4.2 lines 3831-3838, §9.3.2 lines 6313-6314,
    §10.2 line 7117).

* **Round 19: §6.4.3 recursive `decode_partition( )` driver (extending
  the crate-local `partition` module).** Composes the round-18
  `decode_partition_type( )` primitive into the recursive §6.4.3
  partition driver — the per-superblock walker the §6.4.2
  `decode_tile( )` outer loop fires at every `(r, c, BLOCK_64X64)`
  cell:
  * `decode_partition( coder, r, c, bsize, mi_rows, mi_cols,
    ctx_state, probs_kind, leaves )` — walks the §6.4.3 listing
    line-for-line: the `(r >= MiRows || c >= MiCols)` quadrant
    short-circuit, the `num8x8 = num_8x8_blocks_wide_lookup[bsize]`
    / `halfBlock8x8 = num8x8 >> 1` / `hasRows = (r + halfBlock8x8) <
    MiRows` / `hasCols = (c + halfBlock8x8) < MiCols` derivation, the
    `partition` decode via [`decode_partition_type`] (using the
    §9.3.2 `partition_plane_context` ctx + the per-frame probability
    source), the four-way dispatch on the decoded `PARTITION_*` value
    (with the HORZ second-leaf gated by `hasRows`, the VERT
    second-leaf gated by `hasCols`, and SPLIT recursing in spec
    order TL → TR → BL → BR per spec lines 2381-2384), and the
    §6.4.3 tail write-back into the partition-context strips
    (gated by `bsize == BLOCK_8X8 || partition != PARTITION_SPLIT`,
    writing `15 >> b_width_log2_lookup[ subsize ]` into
    `AbovePartitionContext[ c + i ]` and `15 >>
    b_height_log2_lookup[ subsize ]` into `LeftPartitionContext[ r +
    i ]` for `i ∈ 0..num8x8`).
  * `PartitionContextState` — the `AbovePartitionContext[ ]` /
    `LeftPartitionContext[ ]` strips (sized `Sb64Cols * 8` /
    `Sb64Rows * 8` per the §7.4 listing). Exposes
    `new( mi_cols, mi_rows )` with the §7.4 zero-reset, and
    `clear_left( )` for the §6.4.2 per-superblock-row reset
    invoked by the §6.4.2 tile driver.
  * `PartitionProbsKind` — the per-frame probability source enum:
    `Keyframe` indexes [`KF_PARTITION_PROBS`] directly per the
    §9.3.2 `FrameIsIntra == 1` arm; `Inter(&[[u8; 3]; 16])` indexes
    the caller's running `partition_probs` table (typically
    initialised from [`DEFAULT_PARTITION_PROBS`] and conditionally
    updated by the §6.3 `read_partition_probs( )` sweep — still
    pending in a later round).
  * `LeafBlock { r, c, subsize }` log records — emitted in §6.4.3
    traversal order in lieu of the §6.4.4 `decode_block( r, c,
    subsize )` call site (the per-block `mode_info` / `residual`
    decode is downstream of this driver and not yet wired). The
    deferred-leaf log is the validation surface for the recursion
    layout this round.
  * Test-only minimal range encoder (`RangeEncoder` in the
    `partition::tests` module) — a forward-simulation bounded
    brute-force search over `BoolValue ∈ 0..128` plus a DFS over
    per-renorm refill bits. For each `(bool_value, stream)`
    candidate, the §9.2.2 decoder is forward-simulated against the
    target `(bit, p)` sequence; the first candidate that produces
    every target bit wins. The trailing tail is zero-padded so any
    further renorm reads past the strictly-required bits resolve to
    0. The search loop walks the §9.2.2 listing verbatim.
  * 8 new unit tests covering the recursive driver: a `RangeEncoder`
    roundtrip across an arbitrary 8-element `(bit, p)` sequence; a
    roundtrip with extreme probabilities (`p ∈ { 1, 128, 255 }`); a
    single-leaf 64x64 `PARTITION_NONE` hand-built bitstream (one
    leaf at `{ 0, 0, BLOCK_64X64 }` + §6.4.3 tail `15 >> 4 = 0`
    write-back); a four-leaf SPLIT-into-32x32-NONE hand-built
    bitstream (four leaves in TL → TR → BL → BR order at
    `{ (0,0), (0,4), (4,0), (4,4), BLOCK_32X32 }` + §6.4.3 tail
    `15 >> 3 = 1` write-back per child but not the parent SPLIT); a
    mixed HORZ/VERT quadrant hand-built bitstream (8 leaves: TL
    HORZ → 2 at BLOCK_32X16, TR VERT → 2 at BLOCK_16X32, BL HORZ,
    BR VERT, exercising both the HORZ / VERT second-leaf paths and
    the §9.3.2 ctx-derivation lockstep against the successively
    populated strip state); the `(r >= mi_rows || c >= mi_cols)`
    short-circuit invariant (no leaves emitted, strips untouched);
    the `PartitionContextState::clear_left( )` zero-the-left-strip
    invariant (above strip unchanged); and the
    `PartitionProbsKind::Inter` table dispatch matching the
    caller's row across `ctx ∈ 0..16`.

  Out of scope for round 19 (deferred):
  * The §6.3 `read_partition_probs( )` compressed-header sweep
    (`PARTITION_CONTEXTS × (PARTITION_TYPES - 1) = 16 × 3 = 48`
    `diff_update_prob` cells against `DEFAULT_PARTITION_PROBS`) —
    the driver consumes the `Inter` running table, but constructing
    it lands in a later round.
  * The §6.4.4 `decode_block( )` mode-info + residual decode that
    `LeafBlock` stands in for — wiring it into this driver is
    downstream of all the §6.4 mode-info readers landing first.
  * The §6.4.2 `decode_tile( )` outer loop (the `r += 8, c += 8`
    superblock walk + per-row `clear_left_context( )`) — composes
    this driver but is a separate round.
  * The §8.4 `counts_partition` probability-adaption accumulator
    (§9.3.4 bookkeeping) for inter-frame `partition_probs[ ]`
    adaption.

  The round-19 surface stays internal-only (`pub(crate)`); the
  public API still exposes `parse_uncompressed_header`,
  `parse_compressed_header` and their result types exclusively.

* **§6.4.3 `decode_partition_type( )` per-call partition reader (new
  crate-local `partition` module).** The single-call decoder the
  recursive §6.4.3 `decode_partition( r, c, bsize )` driver (later
  round) fires once per `(r, c, bsize)` quadrant inside a tile:
  * §9.3.1 partition trees `PARTITION_TREE[6]`, `COLS_PARTITION_TREE[2]`
    and `ROWS_PARTITION_TREE[2]` transcribed verbatim from
    `docs/video/vp9/vp9-spec.txt`.
  * §3 partition enumeration: `PARTITION_NONE = 0`, `PARTITION_HORZ = 1`,
    `PARTITION_VERT = 2`, `PARTITION_SPLIT = 3`, plus dimensions
    `PARTITION_TYPES = 4` and `PARTITION_CONTEXTS = 16`.
  * §10.2 lookups transcribed verbatim: `B_WIDTH_LOG2_LOOKUP` /
    `B_HEIGHT_LOG2_LOOKUP` (the §6.4.3 tail `15 >>
    b_*_log2_lookup[subsize]` write-back inputs),
    `MI_WIDTH_LOG2_LOOKUP` (the §9.3.2 `bsl` derivation input),
    `NUM_8X8_BLOCKS_WIDE_LOOKUP` (the §6.4.3 `num8x8` input).
  * §10.2 `SUBSIZE_LOOKUP[4][13]` (`PARTITION → child block size`)
    transcribed verbatim, with `BLOCK_INVALID = 14` for the
    horizontal / vertical / split combinations that have no legal
    child at non-square parents.
  * §10.4 `KF_PARTITION_PROBS[16][3]` (keyframe / intra-only fixed
    probabilities) and §10.5 `DEFAULT_PARTITION_PROBS[16][3]` (inter
    frame initial probabilities, prior to the §6.3
    `read_partition_probs( )` sweep) transcribed verbatim. Each
    table has a shape + listing-anchor + §9.2-minimum-prob test.
  * `partition_plane_context( bsize, above_ctx, left_ctx )` — the
    §9.3.2 `ctx = bsl * 4 + left * 2 + above` derivation, with
    `bsl = mi_width_log2_lookup[bsize]`, `boffset = 3 - bsl`, and
    an OR-fold of the `AbovePartitionContext[ ]` /
    `LeftPartitionContext[ ]` strips across `num8x8` cells.
  * `decode_partition_type( coder, has_rows, has_cols, probs )` —
    the §6.4.3 reader proper: dispatches on `(has_rows, has_cols)`
    per the §9.3.1 tree-selection rule (interior → 6-entry tree,
    right-edge → 2-entry `cols_partition_tree`, bottom-edge →
    2-entry `rows_partition_tree`, corner → return
    `PARTITION_SPLIT` without consuming bits) and remaps the §9.3.3
    walker's node index per the §9.3.2 `node2` rule (interior:
    `node2 = node`, right-edge: `node2 = 1`, bottom-edge:
    `node2 = 2`). Returns one of the four `PARTITION_*` constants.
  * 37 new unit tests covering: every §3 constant (4 partition
    values + 2 dimensions); the four §10.2 lookups against the
    spec listings; `SUBSIZE_LOOKUP` `PARTITION_NONE` identity /
    `PARTITION_SPLIT` superblock anchors / `PARTITION_HORZ` +
    `PARTITION_VERT` superblock anchors / `BLOCK_INVALID` at
    non-square parents; all three §9.3.1 trees verbatim;
    `KF_PARTITION_PROBS` + `DEFAULT_PARTITION_PROBS` shape + four
    listing anchors each + §9.2 min-prob sanity;
    `partition_plane_context` zero-strip + above-only + left-only +
    both-bits-set cases across each of the four superblock sizes,
    the OR-fold across the strip, unrelated-bit masking, the
    panic-on-invalid-bsize / mismatched-strip guards, and an
    exhaustive sweep proving the 16 ctx values 0..=15 are all
    reachable; `decode_partition_type` against the zero coder
    (every arm picks its first leaf), the all-ones coder (interior
    walks every right-branch → `PARTITION_SPLIT`), the
    one-then-zero coder (each arm's first-right-then-left walk),
    the corner case (consumes zero bits + leaves bool-coder
    untouched), and an exhaustive arm × buffer × probability
    smoke-test confirming every output stays in `0..=3`.

  The recursive §6.4.3 `decode_partition( )` driver itself (which
  threads `SUBSIZE_LOOKUP[partition][bsize]` into four recursive
  calls when `PARTITION_SPLIT` and writes back the
  `AbovePartitionContext[ ]` / `LeftPartitionContext[ ]` strips with
  `15 >> b_*_log2_lookup[subsize]`) and the §6.3
  `read_partition_probs( )` compressed-header sweep both land in a
  later round; the round-18 surface is internal-only, `pub(crate)`.

* **§6.4.15 `intra_block_mode_info( )` inter-frame intra-block reader
  (extending the crate-local `mode_info` module).** The companion to
  the §6.4.6 keyframe driver, for intra blocks within non-keyframe
  frames:
  * §9.3.2 `SIZE_GROUP_LOOKUP[BLOCK_SIZES]`
    (`{0,0,0,1,1,1,2,2,2,3,3,3,3}`) plus §9.3
    `DEFAULT_Y_MODE_PROBS[BLOCK_SIZE_GROUPS][INTRA_MODES - 1]` (4 × 9)
    and `DEFAULT_UV_MODE_PROBS[INTRA_MODES][INTRA_MODES - 1]` (10 × 9)
    transcribed verbatim from `docs/video/vp9/vp9-spec.txt` — the
    compressed-header `y_mode_probs` / `uv_mode_probs` defaults
    (distinct from the §10.5 keyframe `kf_*_mode_probs`).
  * `intra_mode( coder, y_mode_probs, mi_size )` (§9.3.2 ctx =
    `size_group_lookup[MiSize]`), `sub_intra_mode( coder, y_mode_probs )`
    (ctx = 0), and `uv_mode( coder, uv_mode_probs, y_mode )` (ctx =
    `y_mode`) — §9.3.3 walks over `INTRA_MODE_TREE` with the §9.3
    compressed-header rows.
  * `intra_block_mode_info( )` (§6.4.15) returning
    `Vp9IntraBlockModeInfo { ref_frame_0, ref_frame_1, y_mode,
    sub_modes[4], uv_mode }`. Sets `ref_frame[0] = INTRA_FRAME`,
    `ref_frame[1] = NONE`; the `MiSize >= BLOCK_8X8` arm decodes one
    `intra_mode` replicated across `sub_modes[ ]`, the sub-8x8 arm
    walks the `(idy, idx)` grid decoding one `sub_intra_mode` per cell
    (`y_mode` = last decoded). Reads modes only — `segment_id` / `skip`
    / `tx_size` are decoded by the §6.4.11 driver beforehand.
  * §6.4.5 `mode_info( )` dispatch: a `Vp9ModeInfo` enum
    (`IntraFrame` / `InterFrameIntraBlock`) plus
    `inter_frame_intra_block_mode_info( )` wiring the §6.4.15 path
    alongside the existing §6.4.6 keyframe path.
  * Per-table shape + anchor + §9.2 min-prob tests for
    `SIZE_GROUP_LOOKUP` / `DEFAULT_Y_MODE_PROBS` / `DEFAULT_UV_MODE_PROBS`,
    instrumented-callback ctx-row tests for each reader, hand-traced
    bias-buffer decodes, and a per-block decode scenario (BLOCK_8X8
    bias buffer → `y_mode = D207_PRED`, `uv_mode = D153_PRED`). The
    surface stays crate-internal (`pub(crate)`).
* **Round 17: §6.4.6 `intra_frame_mode_info( )` keyframe driver
  (extending the crate-local `mode_info` module).** Wires the rounds
  15 / 16 primitives into the top-level §6.4.6 per-block mode-info
  reader for keyframe (and intra-only) frames:
  * §9.3.1 `intra_mode_tree[18]` constant
    `{ -DC_PRED, 2, -TM_PRED, 4, -V_PRED, 6, 8, 12, -H_PRED, 10,
    -D135_PRED, -D117_PRED, -D45_PRED, 14, -D63_PRED, 16, -D153_PRED,
    -D207_PRED }` transcribed verbatim — the 18-entry / 10-leaf tree
    shared by `default_intra_mode` / `default_uv_mode` / `intra_mode`
    / `sub_intra_mode` / `uv_mode`.
  * §10.5 `KF_Y_MODE_PROBS[10][10][9]` (a 900-byte 3D table indexed by
    `[abovemode][leftmode][node]` per the §9.3.2 `default_intra_mode`
    listing) transcribed verbatim from the spec listing
    (lines 7463–7599).
  * §10.5 `KF_UV_MODE_PROBS[10][9]` (a 90-byte 2D table indexed by
    `[y_mode][node]` per the §9.3.2 `default_uv_mode` listing)
    transcribed verbatim from the spec listing (lines 7602–7613).
  * `default_intra_mode( coder, abovemode, leftmode )` and
    `default_uv_mode( coder, y_mode )` — §9.3.3 walks over
    `INTRA_MODE_TREE` with the respective `kf_*_mode_probs` row.
  * `intra_frame_mode_info()` (§6.4.6) — the orchestrator threading
    `intra_segment_id( )` + `read_skip( )` + `read_tx_size( 1 )` +
    `default_intra_mode` + `default_uv_mode` into a
    `Vp9IntraMiBlock { segment_id, skip, tx_size, ref_frame_0,
    ref_frame_1, is_inter, y_mode, sub_modes[4], uv_mode }`. The
    §6.4.6 `ref_frame[0] = INTRA_FRAME = 0` / `ref_frame[1] = NONE =
    -1` / `is_inter = false` triple is hardwired per the spec
    listing. Handles both the `MiSize >= BLOCK_8X8` single-mode
    partition (one `default_intra_mode` decode replicated into all
    four `sub_modes[ ]` cells) and the `MiSize < BLOCK_8X8` sub-mode
    walk (the §6.4.6 `(idy, idx)` grid stepped by
    `num_4x4_blocks_high_lookup[MiSize]` /
    `num_4x4_blocks_wide_lookup[MiSize]` — 4 reads for BLOCK_4X4, 2
    for BLOCK_4X8 / BLOCK_8X4 — with each cell receiving its own
    decoded mode replicated across the (num4x4h × num4x4w)
    `sub_modes[ ]` sub-grid; `y_mode` set to the *last* decoded
    `default_intra_mode`).
  * `IntraFrameNeighbours` bundle — per-MI-block neighbour state a
    tile driver builds from its frame-wide `SubModes[ ][ ][ ]` array
    (positions {2, 3} of the above neighbour, positions {1, 3} of the
    left neighbour, plus the §7.4.4 `AvailU` / `AvailL` flags). The
    §9.3.2 listing reads only those four cells; `DC_PRED` is
    substituted when the corresponding `avail_*` flag is false.
* **Round 16: §6.4.7 `intra_segment_id( )` + §9.3.1 `segment_tree[14]`
  (extending the crate-local `mode_info` module).** Lands the next
  slice of the §6.4.6 `intra_frame_mode_info()` orchestrator's
  primitives that round 15 left deferred:
  * The §9.3.1 `segment_tree[14]` constant
    `{ 2, 4, 6, 8, 10, 12, 0, -1, -2, -3, -4, -5, -6, -7 }` transcribed
    verbatim — the 7-leaf binary tree used by every `segment_id`
    decode site (intra §6.4.7 + inter §6.4.12).
  * `read_segment_id( coder, tree_probs )` — the §9.3.3 walk over the
    new `SEGMENT_TREE` with per-node probability
    `segmentation_tree_probs[node]` per the §9.3.2 listing's
    `segment_id` entry. Returns the decoded segment id in `0..=7`.
  * `intra_segment_id( coder, segmentation_enabled,
    segmentation_update_map, tree_probs )` (§6.4.7) — the
    `segmentation_enabled && segmentation_update_map` gate around
    `read_segment_id`, falling through to `segment_id = 0` otherwise
    (the intra-only path has no `segmentation_temporal_update` /
    `seg_id_predicted` machinery — that's inter-only and lands when
    the §6.4.12 syntax does).
* **Round 15: §6.4.8 `read_skip` + §6.4.10 `read_tx_size` + §9.3.3
  `tree_decode` (crate-local `mode_info` module).** The first slice of
  the §6.4 per-block mode-info decode that the round-14
  `residual_intra` driver currently consumes via a caller-supplied
  bundle — unblocks the per-block `BoolCoder`-driven mode-info wiring
  the §6.4.6 `intra_frame_mode_info()` orchestrator will need.
  * `tree_decode( coder, tree, prob )` — the §9.3.3 generic tree
    decoding loop `do { n = T[n + read_bool(P(n >> 1))] } while (n >
    0)` that every tree-coded syntax element routes through. The
    probability callback is a `FnMut(usize) -> u8` so call-sites can
    splice the right §9.3.2 row in without the helper needing to know
    which syntax element it's decoding.
  * §9.3.1 trees `tx_size_8_tree[2]` / `tx_size_16_tree[4]` /
    `tx_size_32_tree[6]` and `binary_tree[2]` transcribed verbatim
    from the spec listing.
  * `skip_context( nb )` (§9.3.2) — the `Skips[MiRow-1][MiCol] +
    Skips[MiRow][MiCol-1]` ctx derivation with `AvailU` / `AvailL`
    gating; `tx_size_context( nb, max_tx_size )` (§9.3.2) — the
    `(above + left) > maxTxSize` ctx derivation that consults
    neighbour `TxSizes[ ]` only on unskipped MI blocks (and mirrors
    the side when a neighbour is unavailable).
  * `read_skip( coder, seg_feature_skip_active, skip_prob, nb )`
    (§6.4.8) — the §6.4.9 `seg_feature_active(SEG_LVL_SKIP)`
    early-return rule plus the §9.3.2 binary tree decode under
    `skip_prob[skip_context(nb)]`.
  * `read_tx_size( coder, allow_select, tx_mode, mi_size, tx_probs,
    nb )` (§6.4.10) — the `allow_select && tx_mode == TX_MODE_SELECT
    && MiSize >= BLOCK_8X8` path picking the §9.3.1 tree by
    `max_txsize_lookup[MiSize]` and the §9.3.2 ctx, falling through
    to `Min(maxTxSize, tx_mode_to_biggest_tx_size[tx_mode])` per the
    spec's `else` branch.
  * `NeighbourSkips` / `NeighbourTxSizes` — the per-MI-block
    neighbour-state bundles a tile driver builds from its
    frame-wide `Skips[ ][ ]` / `TxSizes[ ][ ]` arrays.
  * 22 unit tests: the §9.3.1 tree-listing anchors (verbatim
    transcription check), the §9.3.3 walker with a zero-coder
    (every read yields bit=0, every tree picks its first leaf),
    a "bias buffer" prefix `[0x7F, 0x00, ...]` whose post-marker
    coder state lets the first `read_bool(255)` flip to 1 (one
    right-branch step in any tree), the node-index argument-order
    invariant for `tree_decode`'s prob callback, exhaustive
    `skip_context` cases (no neighbours, single-side, both-sides
    mixed and matching), `tx_size_context` against the §9.3.2
    listing across max_tx_size 0..=3 plus the skipped-neighbour
    fallback and the `!AvailL` / `!AvailU` mirroring, the §6.4.8
    `seg_feature_active` early-return path, `read_skip` against
    both the zero coder (always false) and the bias coder + p=255
    (true), the §6.4.10 `else`-branch `Min(max, biggest)` fallback
    for `allow_select == false` / non-SELECT `tx_mode` / sub-8x8
    `MiSize`, the §9.3.1 tree-dispatch for `BLOCK_8X8` /
    `BLOCK_16X16` / `BLOCK_32X32`, and the row-by-ctx selection
    correctness via the spec-derived ctx derivation lockstep
    (both ctx=0 and ctx=1 evaluated against `tx_size_context`).
    Every test consumes the §9.2 BoolCoder through valid byte
    buffers (marker-bit conformant) hand-derived by walking the
    §9.2 listing.
  * Out of scope this round: the §6.4.6 `intra_frame_mode_info()`
    orchestrator (which wires `read_skip` + `read_tx_size` + the
    deferred §6.4.7 `intra_segment_id` + §6.4.15
    `intra_block_mode_info` into a single `Vp9IntraMiBlock`); the
    `Skips[ ][ ]` / `TxSizes[ ][ ]` frame-wide array write-back
    (left to the §6.4.6 driver); inter-frame mode info (§6.4.11+,
    needs reference-buffer state); and the §8.4 `counts_skip` /
    `counts_tx_size` probability-adaption accumulators. The
    round-15 surface is internal-only; the public API still
    exposes `parse_uncompressed_header`, `parse_compressed_header`
    and their result types exclusively.
* **Round 14: §6.4.21 `residual( )` intra driver (crate-local `residual`
  module).** The §6.4.21 outer loop for the intra path — the per-plane,
  per-4x4-sub-block walk that owns the `AboveNonzeroContext` /
  `LeftNonzeroContext` write-back across a whole MI block, drives the
  round-13 §6.4.24 `tokens( )` per-block decode, and feeds the round-11
  §8.6.2 `reconstruct_block` with real per-block `Tokens` arrays,
  availability flags and plane/quantizer state.
  * §10.2 `num_4x4_blocks_wide_lookup[13]` / `num_4x4_blocks_high_lookup[13]`,
    §6.4.10 `max_txsize_lookup[13]`, and §6.4.23 `ss_size_lookup[13][2][2]`
    tables transcribed verbatim, alongside the `BLOCK_4X4 .. BLOCK_64X64`
    / `BLOCK_INVALID` `subsize` constants from §3.
  * `get_plane_block_size( subsize, plane, subsampling_x, subsampling_y )`
    (§6.4.23) and `get_uv_tx_size( tx_size, mi_size, subsampling_x,
    subsampling_y )` (§6.4.22) — the chroma-plane block-size /
    transform-size derivations that key the per-plane loop.
  * `ResidualBlockCtx` — the per-MI-block / per-frame bundle (`MiCol` /
    `MiRow` / `MiCols` / `MiRows`, `MiSize`, `tx_size`, `subsampling_x` /
    `y`, `skip`, `Lossless`, `BitDepth`, the per-block `PredMode` for
    luma and chroma, and the per-plane DC/AC quantizers from round 8);
    plus `AvailFlags` for §7.4.4 `AvailL` / `AvailU` and a
    `PlaneBuffers` wrapper for the three `CurrFrame[ plane ]` planes.
  * `residual_intra( planes, nz, block, avail, token_source )` — the
    §6.4.21 driver proper: per plane, computes `bsize = MiSize <
    BLOCK_8X8 ? BLOCK_8X8 : MiSize`, the per-plane `planeSz` +
    `num4x4w` / `num4x4h` dimensions and chroma `txSz`, then walks the
    `(y, x)` 4x4 grid stepping by `step = 1 << txSz`. For each in-bounds
    transform block (`startX < maxx && startY < maxy`) it calls the
    round-10 `predict_intra` with the resolved `have_left` /
    `have_above` / `not_on_right` flags, pulls `Tokens[ ]` from a
    per-block `TokenSource` callback (when `!skip`), derives the §6.4.25
    `TxType` (chroma / `TX_32X32` / lossless force `DCT_DCT`; luma intra
    uses round-11 `tx_type_for_intra`), runs the round-11
    `reconstruct_block`, and writes
    `AboveNonzeroContext[ plane ][ x4 + i ] = LeftNonzeroContext[
    plane ][ y4 + i ] = nonzero` for `i ∈ 0..step` per the §6.4.21
    trailing write-back.
  * 12 unit tests: the §10.2 / §6.4.10 / §6.4.23 table-anchor checks
    (luma-identity invariant + 4:2:0 / asymmetric subsampling
    anchors), the §6.4.22 `get_uv_tx_size` chroma cap and the sub-8x8
    short-circuit, the `skip = true` path leaving every strip cell at 0
    (no token decode), the full `skip = false` walk firing
    `token_source` exactly 16 luma + 4 U + 4 V times for a `BLOCK_16X16`
    MI block at `tx_size = TX_4X4` (each call recorded with `(plane,
    block_idx, tx_sz)`), the `nonzero = true` strip write-back over
    `step = 1 << tx_sz` 4-sample units for `tx_size = TX_8X8`, the
    out-of-bounds block skip with intact zero context, a DC-only luma
    block at MI (1,1) lockstep against an independent `predict_intra` +
    `reconstruct_block` probe, and the `bsize = max(MiSize, BLOCK_8X8)`
    widening for a `BLOCK_4X4` MI block. Every formula and table is
    transcribed directly from the §6.4.21 / §6.4.22 / §6.4.23 / §10.2
    listings.
  * The `is_inter` branch of §6.4.21 (which calls `predict_inter( )`
    before the per-block loop) is deferred until the §8.5.2 inter
    prediction process and reference-buffer state land; the per-block
    mode-info decode (`y_mode` / `sub_modes` / `tx_size` / `skip` /
    `segment_id` from §6.4) that the residual loop reads is also a
    later-round increment. The round-14 surface is internal-only.

* **Round 13: §6.4.24 `tokens( )` per-block coefficient driver
  (crate-local `tokens` module).** Walks the round-12 §6.4.25 scan
  order and feeds each scan position through the round-7
  `read_coef_token` pipeline, recovering one transform block's
  quantised coefficients into a `Tokens[ ]` array.
  * The §10 band tables — `coefband_4x4[ 16 ]` transcribed verbatim and
    `coefband_8x8plus[ 1024 ]` built from the verbatim 21-entry prefix
    plus the all-`5` tail — selected by `coef_band( c, txSz )` per the
    §6.4.24 `(txSz == TX_4X4) ? coefband_4x4 : coefband_8x8plus` rule.
  * `token_cache_neighbours( c, pos, txSz, txType )` — the §9.3.2
    neighbour pair (`nb[ 0 ]` / `nb[ 1 ]`): `(0, 0)` for the DC
    coefficient, and for `c > 0` the above (`(i-1)*n + j`) / left
    (`i*n + j-1`) raster cells with the `DCT_ADST` (double above) /
    `ADST_DCT` (double left) / first-row / first-column variants
    (`n = 4 << txSz`).
  * `build_token_probs( cell )` — the §9.3.2 10-node probability array:
    node 0 → `cell[1]`, node 1 → `cell[2]`, node `2..=9` →
    `pareto( node, cell[2] )`.
  * `NonzeroContext` (the per-plane `AboveNonzeroContext` /
    `LeftNonzeroContext` 4-sample strips) and `TokenBlockCtx` (the
    per-block / per-frame state `tokens( )` reads — `plane`,
    `is_inter`, resolved `TxType`, `BitDepth`, `x4` / `y4`, `maxX` /
    `maxY`).
  * `tokens( coder, block, txSz, scan, coef_probs, nz, token_cache,
    tokens )` — the §6.4.24 driver: `segEob = 16 << (txSz << 1)`, the
    `checkEob` gating, the §9.3.2 per-coefficient `ctx` (DC from the
    non-zero strips, `c > 0` from `TokenCache`), the
    `coef_probs[txSz][plane>0][is_inter][band][ctx]` cell pick, the
    `more_coefs` / `token` / `read_coef` / `sign_bit` decode, the
    `TokenCache[ pos ] = energy_class[ token ]` write, the
    `ZERO_TOKEN`-clears-`checkEob` rule, the trailing `Tokens[ scan[ i
    ] ] = 0` zero-fill, and the `nonzero = c > 0` return.
  * 15 unit tests: the band tables vs the §10 listing + the
    `coef_band` dispatch, the §9.3.2 neighbour derivation (DC, interior
    DCT_DCT / ADST variants, first row / column, 8x8 width scaling),
    `build_token_probs` node mapping, and the `tokens( )` driver
    (zero-buffer immediate EOB + all-zero fill, the
    `ZERO_TOKEN`-clears-`checkEob` block fill, a lockstep match against
    an independent `read_coef_token` walk, the DC non-zero-context cell
    routing, the trailing zero-fill, and the `NonzeroContext::new`
    all-zero invariant). The band tables and every formula are
    transcribed directly from the §6.4.24 / §9.3.2 / §10 listings. The §6.4.21 residual loop that
    threads `NonzeroContext` across the frame and feeds the round-11
    reconstruct driver lands in a later round; the round-13 surface is
    internal-only.

* **Round 12: §6.4.25 `get_scan` scan-order selection (crate-local
  `scan` module).** The first step of the §6.4.24 `tokens( )` per-block
  driver — it picks the scan order (the sequence of raster positions
  `pos = scan[ c ]` the coefficient loop visits) for a transform block.
  * The §10.1 scan tables transcribed verbatim: `default_scan_4x4` /
    `col_scan_4x4` / `row_scan_4x4` (16 entries), the 8x8 trio (64),
    the 16x16 trio (256), and `default_scan_32x32` (1024). Element
    type `u16` so the 32x32 table's `0..=1023` range fits.
  * `get_scan( plane, txSz, txType )` — the §6.4.25 selection:
    `ADST_DCT` → `row_scan`, `DCT_ADST` → `col_scan`, else
    (`DCT_DCT` / `ADST_ADST`) → `default`, applying the §6.4.25 first
    half (a chroma plane or a `TX_32X32` block forces `TxType =
    DCT_DCT`). The mode-info-dependent `mode2txfm_map[ y_mode ]`
    `TxType` derivation already lives in
    [`reconstruct::tx_type_for_intra`]; the per-block mode-info state
    is owned by the (deferred) §6.4.21 residual driver.
  * `TX_4X4` / `TX_8X8` / `TX_16X16` / `TX_32X32` `txSz` index
    constants (§3).
  * 10 unit tests: every table's spec length, the permutation
    invariant (each raster position appears exactly once), the
    DC-first invariant, §10.1 listing anchors (first four + last
    entry of each table), the §6.4.25 `txType` → table selection for
    4x4 / 8x8 / 16x16, the `TX_32X32`-always-default and
    chroma-forces-default first-half overrides, and the
    `16 << (txSz << 1)` `segEob` length match. The tables are
    transcribed directly from the §10.1 listing.

* **Round 11: §8.6.2 reconstruct driver (crate-local `reconstruct`
  module).** Ties the rounds 7-10 pieces together at the conceptual
  `reconstruct( plane, startX, startY, txSz )` call site of the
  §6.4.21 residual syntax.
  * `tx_type_for_intra( mode )` — the §6.4.25 `mode2txfm_map[ y_mode ]`
    lookup selecting the `TxType` (`DCT_DCT` / `ADST_DCT` / `DCT_ADST`
    / `ADST_ADST`) for a luma intra block from its `PredMode`. The
    10-entry intra prefix of `mode2txfm_map` (§10.5) is transcribed
    verbatim.
  * `reconstruct_block( plane_buf, x, y, tx_sz, tokens, dc_quant,
    ac_quant, tx_type, lossless, bit_depth )` (§8.6.2) — sets
    `dqDenom = 2` for `txSz == TX_32X32` else `1`, `n = 2 + txSz`,
    `n0 = 1 << n`; step 1 `Dequant[i][j] = (Tokens[i*n0+j] *
    get_ac_quant) / dqDenom`; step 2 the `Dequant[0][0] = (Tokens[0] *
    get_dc_quant) / dqDenom` DC override; step 3 the §8.7.2
    `inverse_transform_2d`; step 4 `CurrFrame[plane][y+i][x+j] =
    Clip1( CurrFrame[...] + Dequant[i][j] )`. Integer division
    truncates toward zero per §4.1 (Rust's `i64 /` matches).
  * `reconstruct_intra_block( … )` — the end-to-end one-block driver:
    predicts via §8.5.1 `predict_intra` (round 10), derives the
    `TxType` with the §6.4.25 `TX_32X32` / lossless `DCT_DCT`
    overrides, then runs `reconstruct_block`. The shape the deferred
    §6.4.21 residual loop will call once it threads real availability
    and quantizer state.
  * Crate-local `clip1` (§3) helper operating in `i64` so the
    high-precision residual sum does not overflow before clamping.
  * 10 unit tests: the `mode2txfm_map` intra prefix vs the §10.5
    listing, `clip1` range clamping, an all-zero `Tokens` block
    leaving the prediction unchanged, a DC-only `Tokens` block adding
    a flat residual to a flat prediction, step-4 clipping at both the
    bit-depth max and zero, the `TX_32X32` `dqDenom = 2` halving
    through the real driver, `reconstruct_intra_block` with DC_PRED +
    zero tokens equalling the pure DC prediction, DC_PRED + a known DC
    residual reconstructing the expected pixels, and the lossless WHT
    path driven via `reconstruct_intra_block`.

* **Round 10: §8.5.1 intra prediction process (crate-local `intra`
  module).**
  * `PredMode` — the 10 §7.4.5 intra prediction modes with
    discriminants matching the spec numbering exactly (`DC_PRED` = 0,
    `V_PRED` = 1, `H_PRED` = 2, `D45_PRED` = 3, `D135_PRED` = 4,
    `D117_PRED` = 5, `D153_PRED` = 6, `D207_PRED` = 7, `D63_PRED` = 8,
    `TM_PRED` = 9) plus `from_raw` for the (deferred) mode-info decode.
  * `Plane` — a minimal row-major `i32` plane buffer standing in for
    `CurrFrame[ plane ]`; the §8.5.1 process reads neighbour samples
    from it and writes the prediction back.
  * `predict_intra( plane, x, y, have_left, have_above, not_on_right,
    tx_sz, mode, max_x, max_y, bit_depth )` (§8.5.1) — builds
    `aboveRow[-1 .. 2*size-1]` and `leftCol[0 .. size-1]` per the
    `haveAbove` / `haveLeft` / `notOnRight` availability rules (the
    upper-right extension fires only for `txSz == 0`; missing
    neighbours fill `(1<<(BitDepth-1)) ± 1`), forms the `pred` block
    for the selected mode — `V`/`H` copies; the four `DC` neighbour
    cases (`avg` = `(sum + size) >> (log2Size+1)`, `leftAvg` /
    `aboveAvg` = `(sum + (1<<(log2Size-1))) >> log2Size`, and the
    `1<<(BitDepth-1)` no-neighbour fill); the `D45`/`D63`/`D117`/
    `D135`/`D153`/`D207` directional `Round2` recurrences (including
    the reverse-order `D207` step 5); and `TM` with `Clip1` — then
    stores it back. Neighbour reads clamp with `Min(maxX, .)` /
    `Min(maxY, .)`. Crate-local `round2` (§3) and `clip1` (§3)
    helpers.
  * 16 unit tests: `PredMode::from_raw` round-tripping the §7.4.5
    numbering (and the discriminant values), `round2` / `clip1`
    against their §3 definitions, `V_PRED` / `H_PRED` copy semantics,
    all four `DC_PRED` neighbour cases, the `TM_PRED` formula plus
    out-of-range clipping, a constant-neighbour invariant collapsing
    every directional mode to the neighbour constant across all four
    transform sizes, the `D207_PRED` bottom-row / step-2 formulas, the
    `notOnRight`-gated upper-right `aboveRow` extension (via
    `D45_PRED`, enabled only for `txSz == 0`), and the `Min(maxX, .)`
    plane-edge clamping of neighbour reads. Every formula is
    transcribed directly from the spec §8.5.1 listing. The §8.6.2 reconstruct driver that
    supplies the real availability flags and adds the round-9
    inverse-transformed residual to this prediction remains deferred
    to a future round; the round-10 surface is internal-only.

* **Round 9: §8.7 inverse transform process (crate-local `idct`
  module).**
  * The §8.7.1.1 butterfly primitives — `B` (butterfly rotation,
    including the `16 + 32*k` two-multiply fast path), `H` (Hadamard
    rotation), `SB` (butterfly into the high-precision `S` array) and
    `SH` (Hadamard rotation + `Round2(·,14)` out of `S`) — plus the
    `cos64` / `sin64` angle functions backed by the verbatim 33-entry
    `COS64_LOOKUP` quarter-wave table and the `brev` bit-reversal
    helper. All fixed-point intermediates are evaluated in `i64`
    (the spec notes `S` needs `24 + BitDepth` bits).
  * `inverse_dct( t, n )` (§8.7.1.2 + §8.7.1.3) — the inverse-DCT
    array permutation (`T[i] = copyT[ brev(n, i) ]`) followed by the
    recursive inverse DCT process for `2 <= n <= 5`.
  * `inverse_adst( t, n )` (§8.7.1.4 .. §8.7.1.9) — the ADST
    input/output permutations and the ADST4 / ADST8 / ADST16
    processes (the `SINPI_1_9 .. SINPI_4_9` constants transcribed
    verbatim) dispatched by `n` for `2 <= n <= 4`.
  * `inverse_wht( t, shift )` (§8.7.1.10) — the in-place inverse
    Walsh-Hadamard transform with the `shift` pre-scaling argument.
  * `inverse_transform_2d( dequant, n, tx_type, lossless )` (§8.7.2)
    — the 2D driver: per-`TxType` row transform then column
    transform over a `(1<<n)` by `(1<<n)` `Dequant` block, the
    lossless WHT path (`shift = 2` rows / `0` columns), and the
    `Round2( T[i], Min(6, n+2) )` column rounding. `TxType` constants
    `DCT_DCT` / `ADST_DCT` / `DCT_ADST` / `ADST_ADST` are defined per
    §3.
  * 20 unit tests: `cos64` quarter-wave symmetry + periodicity,
    `sin64` shift, `brev`, the Hadamard sum/difference + flip
    semantics, the `16+32*k` butterfly fast-path equivalence, the
    DC-only "flat output" property of the 4/8/16/32-point inverse
    DCT, zero-in/zero-out for all ADST sizes, the §8.7.1.5 output
    permutation indices, and the 2D driver's zero-in/zero-out (all
    four `TxType`s, `n = 2..5`) + DC-only flat-block property (lossy
    and lossless paths). The `cos64_lookup` table and `SINPI_*_9`
    constants are transcribed directly from the spec §8.7.1 listings. The §8.6.2
    reconstruct driver that builds the `Dequant` input (round-7 token
    magnitudes scaled by the round-8 quantizers) and adds the
    residual to the prediction remains deferred to a future round.

* **Round 8: §8.6.1 dequantization functions (crate-local `dequant`
  module).**
  * `dc_q( bit_depth, b )` / `ac_q( bit_depth, b )` (§8.6.1) — index
    the `dc_qlookup[3][256]` / `ac_qlookup[3][256]` tables by the
    `(BitDepth - 8) >> 1` row and the `Clip3(0, 255, b)` column.
    Both 256-entry tables are transcribed verbatim from the §8.6.1
    listing into `DC_QLOOKUP` / `AC_QLOOKUP`.
  * `seg_feature_active( seg, segment_id, feature )` (§6.4.9) —
    `segmentation_enabled && FeatureEnabled[ segment_id ][ feature ]`.
  * `get_qindex( seg, quant, segment_id )` (§8.6.1) — applies the
    `SEG_LVL_ALT_Q` segment feature (absolute update replaces
    `base_q_idx`, delta update offsets it, then `Clip3(0, 255, .)`)
    or returns `base_q_idx` when the feature is inactive.
  * `get_dc_quant( plane, .. )` / `get_ac_quant( plane, .. )`
    (§8.6.1) — combine `get_qindex()` with the plane-specific header
    delta (`delta_q_y_dc` luma DC, `delta_q_uv_dc` chroma DC,
    `delta_q_uv_ac` chroma AC; luma AC has none) and dispatch to
    `dc_q` / `ac_q`.
  * `SEG_LVL_ALT_Q` constant (§3 table of constants) plus a private
    `clip3` helper (§5.1).
  * 13 unit tests including table-shape / spec-anchor checks, the
    `clip3` clamp branches, `dc_q` / `ac_q` index clipping + row
    selection, all three `get_qindex` paths, plane-delta selection
    for `get_dc_quant` / `get_ac_quant`, and the high-bit-depth
    divergence of the same qindex across the three table rows. The
    §8.6.2 reconstruct driver that consumes these helpers (scaling
    the round-7 `Tokens` array, with the `dqDenom = 2` halving for
    `TX_32X32`) remains deferred to a future round. No external
    library / source was consulted; the lookup tables are
    transcribed directly from the spec §8.6.1 listing.

* **Round 7: §6.4.24 / §6.4.26 coefficient-token decoder (crate-local
  `tokens` module).**
  * `read_token( coder, &probs )` (§6.4.24, §9.3.3) — walks the
    20-entry `token_tree` returning one of `ZERO_TOKEN` ..
    `DCT_VAL_CATEGORY6`. `probs[0..=9]` are the 10 internal-node
    `read_bool` probabilities pre-derived from
    `coef_probs[...][1]` / `coef_probs[...][2]` via `pareto`.
  * `pareto( node, prob )` (§9.3.2) — short-circuits to `prob` for
    `node < 2`; otherwise looks up
    `PARETO_TABLE[ (prob - 1) / 2 ][ node - 2 ]` (odd `prob`) or
    interpolates two adjacent rows (even `prob`). The full 128×8
    pareto table is transcribed verbatim from spec §10.3.
  * `read_more_coefs( coder, prob )` (§6.4.24, §9.3.2) — single
    `B(p)` returning `true` (continue scan) / `false` (EOB).
  * `read_coef( coder, token, bit_depth )` (§6.4.26) — extra-bits
    decoder. For tokens `ONE`..`FOUR` no bits are read and the base
    coef is returned. For `DCT_VAL_CATEGORY1..6` the `numExtra`
    `B(p)` reads against `cat_probs[cat]` build the magnitude in
    `EXTRA_BITS[token][2] + (extra_bits_value)`. For `CAT6` at
    `bit_depth ∈ {10, 12}` an additional `BitDepth - 8` `B(255)`
    `high_bit` reads prepend MSBs at shift `5 + BitDepth - e`.
  * `read_coef_token( coder, check_eob, more_coefs_prob,
    &token_probs, bit_depth )` — driver returning
    `CoefStep::Eob | Coef { token, value }`. Folds `read_more_coefs`
    + `read_token` + `read_coef` + `L(1) sign_bit` together. The
    `checkEob` flag itself stays in the caller's residual loop per
    §6.4.24.
  * `EXTRA_BITS[11][3]`, `CAT_PROBS[7][14]`, `ENERGY_CLASS[12]`,
    `TOKEN_TREE[20]`, `PARETO_TABLE[128][8]` constants — all
    transcribed verbatim from spec §6.4.26 / §10.2 / §10.3 / §9.3.
  * 28 unit tests including hand-traced golden buffers for
    `ONE_TOKEN` (`0x40 0x00 …`) and `TWO_TOKEN` (`0x60 0x00 …`)
    derived by stepping the §9.2 decoder by hand. No external
    library / source was consulted; the §6.4.21 `residual( )` driver
    that will consume these helpers remains deferred to a future
    round.

* **Round 6: §6.3.7 `read_coef_probs` 6D coefficient-probability
  sweep wired into `parse_compressed_header`.**
  * `read_coef_probs(&mut coder, tx_mode, &mut coef_probs)` (§6.3.7)
    — walks `txSz ∈ [TX_4X4, maxTxSize]` with `maxTxSize =
    tx_mode_to_biggest_tx_size[ tx_mode ]` (§10.5). Per active
    tx-size, reads an outer `L(1) update_probs` flag and, on 1,
    drives a nested `(i, j, k, l, m)` sweep over `BLOCK_TYPES=2 ×
    REF_TYPES=2 × COEF_BANDS=6 × maxL(k) × UNCONSTRAINED_NODES=3`
    cells, with `maxL = (k == 0) ? 3 : 6` per §6.3.7 (band 0 has
    only 3 valid previous-coef contexts). Each cell becomes
    `read_diff_update_prob( coder, cell )`. Fully-active inner
    walk is 396 cells per tx-size, 1584 for a TX_MODE_SELECT
    frame.
  * `tx_mode_to_biggest_tx_size( tx_mode )` const-fn (§10.5) —
    maps `TxMode` to the spec's biggest-tx-size index, with the
    `ALLOW_32X32` and `TX_MODE_SELECT` rows both mapping to
    `TX_32X32 = 3`.
  * `coef_probs::DEFAULT_COEF_PROBS: CoefProbs` constant in the
    new `src/coef_probs.rs` module — the §10
    `default_coef_probs[TX_SIZES=4][BLOCK_TYPES=2][REF_TYPES=2][
    COEF_BANDS=6][PREV_COEF_CONTEXTS=6][UNCONSTRAINED_NODES=3]`
    table (1728 u8 entries) transcribed verbatim from the spec
    listing. Band-0 trailing `{0, 0, 0} // unused` rows preserved
    as in-table sentinels matching the `maxL = 3` clamp.
  * `CoefProbs` public type alias re-exported from the crate root
    (`pub use coef_probs::CoefProbs;`), naming the 6D array shape.
  * `Vp9CompressedHeader` extended with `pub coef_probs:
    CoefProbs`. `parse_compressed_header` now runs the sweeps in
    spec order: `read_tx_mode` → optional `read_tx_mode_probs` →
    `read_coef_probs` → `read_skip_prob`.
  * `Vp9CompressedHeader` no longer derives `Copy` — the 1728-byte
    `coef_probs` field makes silent copies costly. `Clone` is
    retained.
  * 7 new unit tests: `tx_mode_to_biggest_tx_size` against the
    §10.5 listing, `read_coef_probs` zero-buffer passthrough for
    `ONLY_4X4` (1-slab) and `TX_MODE_SELECT` (4-slab) modes, an
    across-mode sweep, `DEFAULT_COEF_PROBS` shape +
    spec-listing anchors (TX_4X4 / block-type 0 / Intra / band 0
    / ctx 0 = {195, 29, 183}; TX_32X32 / block-type 1 / Inter /
    band 5 / ctx 5 = {1, 16, 6}), the band-0 unused-row sentinel
    invariant, and the inner-sweep `2 × 2 × (3 + 5 × 6) × 3 =
    396` cell-count check.
  * 2 new end-to-end integration tests
    (`tests/compressed_header.rs`):
    `end_to_end_tx_mode_select_runs_coef_probs_sweep` driving the
    full TX_MODE_SELECT → tx_mode_probs → coef_probs → skip_prob
    chain through `parse_uncompressed_header` +
    `parse_compressed_header` and verifying two §10 default
    anchors survive verbatim; and
    `end_to_end_only_4x4_visits_only_first_tx_size_coef_slab`
    confirming the outer-loop tx-size clipping for the ONLY_4X4
    path.

* **Round 5: §6.3.2 `tx_mode_probs` + §6.3.8 `read_skip_prob` sweeps
  wired into `parse_compressed_header`.**
  * `read_tx_mode_probs(&mut coder, &mut tx_probs)` (§6.3.2) —
    three nested sweeps (`TX_SIZE_CONTEXTS * (1+2+3) = 12` cells)
    walking `tx_probs_8x8`, `tx_probs_16x16`, `tx_probs_32x32` via
    `read_diff_update_prob`. Gated on
    `tx_mode == TX_MODE_SELECT` per the §6.3 compressed-header
    syntax dispatch.
  * `read_skip_prob(&mut coder, &mut skip_prob)` (§6.3.8) —
    unconditional `SKIP_CONTEXTS = 3` sweep via
    `read_diff_update_prob`.
  * `DEFAULT_TX_PROBS: [[[u8; 3]; 2]; 4]` and
    `DEFAULT_SKIP_PROB: [u8; 3] = [192, 128, 64]` constants
    transcribed verbatim from the §10 default-tables listing.
  * `Vp9CompressedHeader` extended with `tx_probs` and `skip_prob`
    fields exposing the post-sweep tables to callers.
    `parse_compressed_header` runs the sweeps in spec order:
    `read_tx_mode` → optional `read_tx_mode_probs` →
    `read_skip_prob`.
  * 10 new unit tests covering `DEFAULT_TX_PROBS` shape + value
    spot-check, `DEFAULT_SKIP_PROB` value, `read_tx_mode_probs`
    zero-buffer passthrough, the 12-cell sweep count, the row-0
    (`TX_4X4`) non-modification invariant, `read_skip_prob`
    zero-buffer passthrough across `SKIP_CONTEXTS = 3`, and three
    `parse_compressed_header` integration scenarios (ONLY_4X4
    non-lossless, lossless, and TX_MODE_SELECT). 2 new end-to-end
    integration tests in `tests/compressed_header.rs` driving the
    full uncompressed-header splice plus the new sweeps.
  * `read_diff_update_prob`, `decode_term_subexp`,
    `inv_remap_prob`, `inv_recenter_nonneg`, and `INV_MAP_TABLE`
    drop their round-4 `#[allow(dead_code)]` markers — they are
    now driven live by the §6.3.2 / §6.3.8 sweeps.

* **Round 4: §6.3.3 `diff_update_prob` chain (`decode_term_subexp` +
  `inv_remap_prob` + `inv_recenter_nonneg` + 255-entry
  `inv_map_table`).**
  * `read_diff_update_prob( coder, base_prob )` (§6.3.3) — reads the
    `B(252)` `update_prob` flag, on 1 pulls a `decode_term_subexp`
    value and remaps the previous probability through
    `inv_remap_prob`. On 0, passes the base probability straight
    through.
  * `decode_term_subexp( )` (§6.3.4) — the 5-leg
    `L(1) → L(4)` / `L(1) → L(4)+16` / `L(1) → L(5)+32` /
    `L(7) → +64` / `L(7), L(1) → (v<<1)-1+bit` cascade producing a
    value in `0..=254`.
  * `inv_remap_prob( delta_prob, prob )` (§6.3.5) — low-half /
    high-half piecewise remap calling `inv_recenter_nonneg`.
  * `inv_recenter_nonneg( v, m )` (§6.3.6) — pure arithmetic
    helper covering the `v > 2*m` short-circuit plus the
    odd / even split.
  * `INV_MAP_TABLE: [u8; 255]` — the §6.3.5 listing transcribed
    verbatim (a permutation of 1..=254 with a duplicated trailing
    253).
  * 16 new unit tests covering `inv_recenter_nonneg` (all three
    piecewise branches plus the `v == 2*m` boundary),
    `INV_MAP_TABLE` length + spot-checks, `inv_remap_prob` against
    both low-half / high-half branches and the `v > 2m`
    short-circuit, `decode_term_subexp` against hand-derived §9.2
    buffers (leg-1 zero plus a sweep that confirms the result
    stays in `0..=254`), and `read_diff_update_prob` confirming
    the `update_prob == 0` passthrough across the full
    1..=255 base-probability sweep.
  * The chain is structural; no caller in §6.3.2 / §6.3.7+ uses it
    yet, so each helper carries `#[allow(dead_code)]` until the
    next round wires them into the table sweeps.

* **Round 3: §9.2 Boolean decoder primitives + §6.3.1 `read_tx_mode`
  walk.**
  * New `src/bool_coder.rs` module implementing the four §9.2
    primitives: `init_bool( sz )` (§9.2.1) with the marker-bit
    zero-conformance check, `read_bool( p )` (§9.2.2) with the
    `split = 1 + (((BoolRange-1) * p) >> 8)` narrow and the
    `range < 128` renormalisation refill, `read_literal( n )`
    (§9.2.4) folded over `read_bool(128)`, and `exit_bool( )`
    (§9.2.3) consuming the remaining `BoolMaxBits` with a
    zero-pad conformance check. `BoolMaxBits` underflow raises
    `InvalidBitstream` instead of silently injecting 0.
  * New `src/compressed.rs` module with `Vp9CompressedHeader`,
    `TxMode` (5-variant enum mapping §3 `TX_MODES`), and the
    `parse_compressed_header(payload, lossless)` entry point.
    `read_tx_mode( )` (§6.3.1) short-circuits to `ONLY_4X4` when
    `Lossless == 1` (§6.2.9), otherwise reads `L(2)` and (for the
    `ALLOW_32X32` raw value) an extra `L(1)` `tx_mode_select` to
    distinguish `ALLOW_32X32` from `TX_MODE_SELECT`.
  * 9 `bool_coder` unit tests + 7 `compressed` unit tests + 4
    end-to-end integration tests (`tests/compressed_header.rs`)
    splicing a hand-derived §9.2 payload past
    `Vp9FrameHeader::uncompressed_header_size_bytes`. Every byte
    vector used was derived by stepping the §9.2 decoder, not
    borrowed from any third-party VP9 implementation.
  * The §6.3.2+ syntax (`tx_mode_probs`, `read_coef_probs`,
    `read_skip_prob`, `read_inter_mode_probs`,
    `read_interp_filter_probs`, …) all flow through the §6.3.3
    `diff_update_prob` chain (`decode_term_subexp` (§6.3.4) +
    `inv_remap_prob` (§6.3.5) + `inv_recenter_nonneg` (§6.3.6) +
    the 255-entry `inv_map_table` constant) and have been
    deferred to the next round so this drop lands a verifiable
    Boolean-coder primitive plus the §6.3.1 walk in isolation.

* **Round 2: full §6.2 uncompressed-header walk.** Extends the round-1
  walker through the end of `uncompressed_header()` and the §6.1.1
  `trailing_bits()` zero-fill alignment:
  * `s(n)` signed-integer reader per spec §4.9.2 plus
    `BitReader::trailing_bits()` zero-pad consumer with §7.1.1
    zero-bit conformance check (`src/bitreader.rs`).
  * `read_loop_filter_params()` (§6.2.8) with full `delta_enabled` /
    `delta_update` / per-ref / per-mode `s(6)` delta walk.
  * `read_quantization_params()` (§6.2.9) with `read_delta_q()`
    (§6.2.10) for `delta_q_y_dc` / `_uv_dc` / `_uv_ac` and the
    `Lossless` derivation.
  * `read_segmentation_params()` (§6.2.11) with `read_prob()`
    (§6.2.12), the 7 `tree_probs`, the 3 `pred_prob` (with
    `temporal_update` switching between f(0)-implicit-255 and
    `read_prob()`), and the per-segment / per-feature
    `feature_enabled` / `feature_value` / optional `feature_sign`
    loop driven by `segmentation_feature_bits` /
    `segmentation_feature_signed`.
  * `read_tile_info()` (§6.2.13) with `Sb64Cols` computed from
    `FrameWidth` via §6.2.6 (`MiCols = (W+7)>>3`,
    `Sb64Cols = (MiCols+7)>>3`) and `calc_min_log2_tile_cols` /
    `calc_max_log2_tile_cols` per §6.2.14
    (`MIN_TILE_WIDTH_B64 = 4`, `MAX_TILE_WIDTH_B64 = 64`). The
    §7.2.11 `tile_cols_log2 <= 6` conformance constraint is checked.
  * f(16) `header_size_in_bytes`, then `trailing_bits()` consumed so
    `uncompressed_header_size_bytes` exposes the byte-aligned offset
    at which the §6.3 compressed header starts.
  * `refresh_frame_context`, `frame_parallel_decoding_mode`,
    `frame_context_idx` (with the `FrameIsIntra ||
    error_resilient_mode` reset to 0 per §6.2 `setup_past_independence`),
    `reset_frame_context`, `refresh_frame_flags` (0xFF for key
    frames per spec).
  * New public types: `LoopFilterParams`, `QuantizationParams`,
    `SegmentationParams`, `TileInfo`, plus constants `MAX_SEGMENTS`,
    `SEG_LVL_MAX`, `SEGMENTATION_FEATURE_BITS`,
    `SEGMENTATION_FEATURE_SIGNED`. `Vp9FrameHeader` extended with all
    the new fields plus `uncompressed_header_size_bytes`.
  * 6 additional bit-reader tests (`s(n)` round-trip,
    `trailing_bits` accept/reject/no-op) + 2 `tile_info`
    arithmetic tests + 4 additional integration tests
    (loop_filter delta-update, segmentation full update,
    `tile_info` 4K increment walk, nonzero trailing bit rejection).
    Existing integration tests extended with the new tail.

* **Round 1: uncompressed-header walker.** A clean-room implementation
  of the structural portion of VP9 spec v0.7 §6.2 / §7.2:
  * MSB-first `f(n)` bit reader (`src/bitreader.rs`) per spec §9.1.
  * `parse_uncompressed_header()` walking `frame_marker`, `Profile`
    (including the `profile == 3` reserved bit), `show_existing_frame`
    early-return with `frame_to_show_map_idx`, `frame_type`,
    `show_frame`, `error_resilient_mode`, `frame_sync_code`,
    `color_config()` (with full §7.2.2 constraint checks including
    CS_RGB-on-profile-0/2 rejection and `reserved_zero` enforcement),
    `frame_size()` and `render_size()`.
  * Public `Vp9FrameHeader`, `ColorConfig`, `ColorSpace`, `FrameType`
    types in the crate root.
  * `Error::UnexpectedEof`, `Error::InvalidBitstream`,
    `Error::Unsupported` variants in addition to the existing
    `NotImplemented`.
  * 3 internal bit-reader tests plus 8 integration tests
    (`tests/uncompressed_header.rs`) covering all four profiles,
    studio/full-swing color ranges, render-size overrides, the
    `show_existing_frame` early return, the intra-only inter-frame
    branch, and three failure paths (bad `frame_marker`, bad
    `frame_sync_code`, truncated buffer).

  `decode_vp9()` / `encode_vp9()` continue to return
  `Error::NotImplemented`; their full pipelines land in later rounds.

### Changed

* **Orphan rebuild (2026-05-20).** The crate was reset to a clean-room
  scaffold. The prior implementation contained module-level docstrings
  and inline comments whose provenance could not be defended against
  the workspace clean-room rule. Per the workspace's
  Implementer-Round procedure, such audit failures are unrecoverable
  via incremental cleanup and require an orphan rebuild.

  Every public API path returned `Error::NotImplemented`. A
  clean-room re-implementation against the VP9 Bitstream & Decoding
  Process Specification (v0.7) has now begun (see "Added" above).

  No `old` branch is retained; long-standing audit failures forfeit
  the archive per workspace policy.
