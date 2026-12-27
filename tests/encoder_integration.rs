//! The registry encoder as a container pipeline drives it: packet
//! timing, the keyframe interval, and option-bag hygiene.

use oxideav_core::registry::{Decoder, Encoder};
use oxideav_core::{
    CodecId, CodecParameters, Error as CoreError, Frame, Packet, PixelFormat, Rational, TimeBase,
    VideoFrame, VideoPlane,
};
use oxideav_vp9::{Vp9Encoder, Vp9EncoderOptions};

const W: usize = 64;
const H: usize = 48;

/// Smooth translating content with a little texture (so inter frames
/// carry both motion and residual).
fn frame_420(k: usize) -> Vec<u8> {
    let (cw, ch) = (W / 2, H / 2);
    let f = |x: usize, y: usize, s: usize| {
        let (x, y) = (x + 2 * k, y + k);
        (((x * 5 + y * 3 + s) % 200) + ((x ^ y) & 7) * 4) as u8
    };
    let mut px = Vec::with_capacity(W * H + 2 * cw * ch);
    for y in 0..H {
        for x in 0..W {
            px.push(f(x, y, 0));
        }
    }
    for s in [40usize, 90] {
        for y in 0..ch {
            for x in 0..cw {
                px.push(f(x, y, s));
            }
        }
    }
    px
}

fn video_frame(planar: &[u8], pts: i64) -> Frame {
    let (cw, ch) = (W / 2, H / 2);
    let mut planes = Vec::with_capacity(3);
    let mut at = 0usize;
    for (w, h) in [(W, H), (cw, ch), (cw, ch)] {
        planes.push(VideoPlane {
            stride: w,
            data: planar[at..at + w * h].to_vec(),
        });
        at += w * h;
    }
    Frame::Video(VideoFrame {
        pts: Some(pts),
        planes,
    })
}

fn params() -> CodecParameters {
    let mut p = CodecParameters::video(CodecId::new("vp9"));
    p.width = Some(W as u32);
    p.height = Some(H as u32);
    p.pixel_format = Some(PixelFormat::Yuv420P);
    p
}

fn encode(enc: &mut dyn Encoder, n: usize, pts_of: impl Fn(usize) -> i64) -> Vec<Packet> {
    let mut packets = Vec::new();
    for i in 0..n {
        enc.send_frame(&video_frame(&frame_420(i), pts_of(i)))
            .expect("send_frame");
        loop {
            match enc.receive_packet() {
                Ok(p) => packets.push(p),
                Err(CoreError::NeedMore) => break,
                Err(e) => panic!("receive_packet: {e:?}"),
            }
        }
    }
    enc.flush().expect("flush");
    loop {
        match enc.receive_packet() {
            Ok(p) => packets.push(p),
            Err(CoreError::Eof) => break,
            Err(e) => panic!("receive_packet after flush: {e:?}"),
        }
    }
    packets
}

fn decode(packets: &[Packet]) -> Vec<Vec<u8>> {
    let mut dec = oxideav_vp9::make_decoder(&params()).expect("decoder");
    let mut out = Vec::new();
    let take = |dec: &mut dyn Decoder, out: &mut Vec<Vec<u8>>| {
        while let Ok(f) = dec.receive_frame() {
            if let Frame::Video(v) = f {
                out.push(v.planes.iter().flat_map(|p| p.data.clone()).collect());
            }
        }
    };
    for p in packets {
        dec.send_packet(p).expect("send_packet");
        take(dec.as_mut(), &mut out);
    }
    dec.flush().expect("flush");
    take(dec.as_mut(), &mut out);
    out
}

/// Frame-index pts at a declared frame rate: the packets are on the
/// frame-period time base (so pts 0, 1, 2 at 24 fps are 1/24 s apart),
/// each lasts one frame, dts equals pts, and `output_params` reports
/// the same rate.
#[test]
fn packets_are_timed_on_the_frame_period() {
    for (rate, tb) in [
        (Rational::new(24, 1), TimeBase::new(1, 24)),
        (Rational::new(30000, 1001), TimeBase::new(1001, 30000)),
    ] {
        for lossless in [false, true] {
            let mut p = params();
            p.frame_rate = Some(rate);
            if lossless {
                p.options.insert("lossless", "true");
            }
            let mut enc = oxideav_vp9::make_encoder(&p).expect("encoder");
            assert_eq!(enc.output_params().frame_rate, Some(rate));
            let packets = encode(enc.as_mut(), 4, |i| i as i64);
            assert_eq!(packets.len(), 4);
            for (i, pkt) in packets.iter().enumerate() {
                assert_eq!(pkt.time_base, tb, "packet {i} time base");
                assert_eq!(pkt.pts, Some(i as i64));
                assert_eq!(pkt.dts, Some(i as i64));
                assert_eq!(pkt.duration, Some(1), "packet {i} lasts one frame");
                let secs = pkt.time_base.seconds_of(pkt.pts.unwrap());
                let want = i as f64 * rate.den as f64 / rate.num as f64;
                assert!((secs - want).abs() < 1e-9, "packet {i} at {secs} s");
            }
        }
    }
}

/// A caller whose pts are not frame counts names their unit with the
/// `time_base` option; the duration is one frame period in that unit.
#[test]
fn explicit_time_base_is_carried_with_a_frame_long_duration() {
    let mut p = params();
    p.frame_rate = Some(Rational::new(25, 1));
    p.options.insert("time_base", "1/90000");
    let mut enc = Vp9Encoder::new(&p).expect("encoder");
    assert_eq!(enc.time_base(), TimeBase::new(1, 90000));
    let packets = encode(&mut enc, 3, |i| 3600 * i as i64);
    for (i, pkt) in packets.iter().enumerate() {
        assert_eq!(pkt.time_base, TimeBase::new(1, 90000));
        assert_eq!(pkt.pts, Some(3600 * i as i64));
        assert_eq!(pkt.dts, pkt.pts);
        assert_eq!(pkt.duration, Some(3600));
    }

    // 30000/1001 fps on a millisecond clock: 33.37 ms rounds to 33.
    let mut p = params();
    p.frame_rate = Some(Rational::new(30000, 1001));
    p.options.insert("time_base", "1/1000");
    let mut enc = Vp9Encoder::new(&p).expect("encoder");
    let packets = encode(&mut enc, 1, |_| 0);
    assert_eq!(packets[0].duration, Some(33));

    for bad in ["", "0/1", "1/0", "-1/25", "abc", "1:25"] {
        let mut p = params();
        p.options.insert("time_base", bad);
        assert_eq!(
            Vp9Encoder::new(&p).is_err(),
            !bad.is_empty(),
            "time_base {bad:?}"
        );
    }
}

/// No frame rate and no `time_base`: the pts unit is unknown, so the
/// packets keep the pts on the 1/1000 base without claiming a duration.
#[test]
fn unknown_rate_claims_no_duration() {
    let mut enc = oxideav_vp9::make_encoder(&params()).expect("encoder");
    let packets = encode(enc.as_mut(), 2, |i| 40 * i as i64);
    for (i, pkt) in packets.iter().enumerate() {
        assert_eq!(pkt.time_base, TimeBase::MILLIS);
        assert_eq!(pkt.pts, Some(40 * i as i64));
        assert_eq!(pkt.duration, None);
    }
}

/// `gop = N` codes a keyframe every N frames: exactly those packets
/// carry the keyframe flag and a §6.2 `frame_type == KEY_FRAME`
/// header, and a fresh decoder started at any of them reproduces the
/// frames of the full decode from that point on.
#[test]
fn gop_places_seekable_keyframes() {
    for lossless in [false, true] {
        for gop in [0u32, 1, 3, 4] {
            let mut p = params();
            p.options.insert("gop", gop.to_string());
            if lossless {
                p.options.insert("lossless", "true");
            }
            let mut enc = oxideav_vp9::make_encoder(&p).expect("encoder");
            let n = 9usize;
            let packets = encode(enc.as_mut(), n, |i| i as i64);
            assert_eq!(packets.len(), n);
            let full = decode(&packets);
            assert_eq!(full.len(), n);
            for (i, pkt) in packets.iter().enumerate() {
                let want = i == 0 || (gop > 0 && i % gop as usize == 0);
                assert_eq!(pkt.flags.keyframe, want, "gop {gop} packet {i} flag");
                // §6.2: frame_marker (2 bits), profile (2 bits, 0 here),
                // show_existing_frame, then frame_type (0 = KEY_FRAME).
                let coded_key = pkt.data[0] & 0x04 == 0;
                assert_eq!(coded_key, want, "gop {gop} packet {i} frame_type");
                if want {
                    let tail = decode(&packets[i..]);
                    assert_eq!(tail.len(), n - i);
                    assert_eq!(tail[..], full[i..], "gop {gop}: decode from packet {i}");
                }
                if lossless {
                    assert_eq!(full[i], frame_420(i), "lossless frame {i}");
                }
            }
        }
    }
}

/// `gop = 0` (and the option absent) is the single-keyframe stream,
/// byte for byte; the typed builder and the option bag agree.
#[test]
fn gop_zero_is_the_single_keyframe_stream() {
    let mut a = oxideav_vp9::make_encoder(&params()).expect("encoder");
    let mut p = params();
    p.options.insert("gop", "0");
    let mut b = oxideav_vp9::make_encoder(&p).expect("encoder");
    let pa = encode(a.as_mut(), 5, |i| i as i64);
    let pb = encode(b.as_mut(), 5, |i| i as i64);
    for (x, y) in pa.iter().zip(&pb) {
        assert_eq!(x.data, y.data);
    }
    let o = Vp9EncoderOptions::default().with_gop(12).with_q(90);
    assert_eq!((o.gop, o.q), (12, 90));
}

/// `force_keyframe` on the direct API: the next frame is a keyframe
/// and the interval restarts from it.
#[test]
fn forced_keyframe_restarts_the_interval() {
    let mut p = params();
    p.options.insert("gop", "4");
    let mut enc = Vp9Encoder::new(&p).expect("encoder");
    let mut keys = Vec::new();
    let mut packets = Vec::new();
    for i in 0..10usize {
        if i == 2 {
            enc.force_keyframe();
        }
        enc.send_frame(&video_frame(&frame_420(i), i as i64))
            .expect("send_frame");
        let pkt = enc.receive_packet().expect("packet");
        keys.push(pkt.flags.keyframe);
        packets.push(pkt);
    }
    let want: Vec<bool> = (0..10).map(|i| matches!(i, 0 | 2 | 6)).collect();
    assert_eq!(keys, want);
    let full = decode(&packets);
    assert_eq!(decode(&packets[2..])[..], full[2..]);
    assert_eq!(decode(&packets[6..])[..], full[6..]);
}

/// A pipeline forwards container track records to the encoder under
/// container-namespaced keys: those are ignored, the codec's own
/// `vp9.` namespace maps onto the bare options, and unknown keys that
/// are the codec's own (bare or `vp9.`) stay an error.
#[test]
fn foreign_namespaced_options_are_ignored() {
    let mut plain = params();
    plain.options.insert("q", "90");
    let mut a = oxideav_vp9::make_encoder(&plain).expect("encoder");

    let mut p = params();
    p.options.insert("vp9.q", "90");
    p.options.insert("mkv.codec_private", "00ff");
    p.options.insert("mp4.sample_entry", "vp09");
    p.options.insert("avi.fourcc", "VP90");
    p.options.insert("webm.cluster.duration", "1000");
    let mut b = oxideav_vp9::make_encoder(&p).expect("foreign keys are not an error");
    let pa = encode(a.as_mut(), 3, |i| i as i64);
    let pb = encode(b.as_mut(), 3, |i| i as i64);
    for (x, y) in pa.iter().zip(&pb) {
        assert_eq!(x.data, y.data, "vp9.q is q; foreign keys change nothing");
    }

    for bad in ["nonsense", "vp9.nonsense"] {
        let mut p = params();
        p.options.insert(bad, "1");
        assert!(oxideav_vp9::make_encoder(&p).is_err(), "own unknown {bad}");
    }
    let mut p = params();
    p.options.insert("vp9.q", "0");
    assert!(oxideav_vp9::make_encoder(&p).is_err(), "vp9.q is validated");
}

/// The `effort` ladder and the reference search all produce streams
/// the decoder accepts, deterministically; out-of-range efforts are
/// rejected at construction.
#[test]
fn effort_levels_decode_and_are_deterministic() {
    let mut sizes = Vec::new();
    for opts in [
        vec![("effort", "0")],
        vec![("effort", "1")],
        vec![("effort", "2")],
        vec![("effort", "3")],
        vec![("effort", "4")],
        vec![("reference_search", "true")],
        vec![],
    ] {
        let mut p = params();
        for (k, v) in &opts {
            p.options.insert(*k, *v);
        }
        let mut a = oxideav_vp9::make_encoder(&p).expect("encoder");
        let mut b = oxideav_vp9::make_encoder(&p).expect("encoder");
        let pa = encode(a.as_mut(), 5, |i| i as i64);
        let pb = encode(b.as_mut(), 5, |i| i as i64);
        for (x, y) in pa.iter().zip(&pb) {
            assert!(x.data == y.data, "{opts:?}: not deterministic");
        }
        let frames = decode(&pa);
        assert_eq!(frames.len(), 5, "{opts:?}");
        // A lossy round trip of smooth content stays close to the
        // source (mean absolute luma error well under ten levels).
        for (i, f) in frames.iter().enumerate() {
            let src = frame_420(i);
            let err: u64 = f[..W * H]
                .iter()
                .zip(&src[..W * H])
                .map(|(&d, &s)| u64::from(d.abs_diff(s)))
                .sum();
            assert!(err < 10 * (W * H) as u64, "{opts:?} frame {i}: error {err}");
        }
        sizes.push(pa.iter().map(|p| p.data.len()).sum::<usize>());
    }
    assert_eq!(sizes[1], sizes[6], "effort 1 is the default");

    let mut p = params();
    p.options.insert("effort", "5");
    assert!(oxideav_vp9::make_encoder(&p).is_err(), "effort 5");
}

/// A frame wide enough for several tile columns, with motion and
/// texture in every column.
fn wide_frame(w: usize, h: usize, k: usize) -> Frame {
    let f = |x: usize, y: usize, s: usize| {
        let (x, y) = (x + 3 * k, y + k);
        (((x * 3 + y * 5 + s) % 180) + ((x * y) & 15) * 2 + 20) as u8
    };
    let mut planes = Vec::new();
    for (pw, ph, s) in [(w, h, 0usize), (w / 2, h / 2, 50), (w / 2, h / 2, 110)] {
        let mut data = Vec::with_capacity(pw * ph);
        for y in 0..ph {
            for x in 0..pw {
                data.push(f(x, y, s));
            }
        }
        planes.push(VideoPlane { stride: pw, data });
    }
    Frame::Video(VideoFrame {
        pts: Some(k as i64),
        planes,
    })
}

fn encode_wide(
    w: usize,
    h: usize,
    opts: &[(&str, &str)],
    ctx_threads: Option<usize>,
) -> Vec<Vec<u8>> {
    let mut p = CodecParameters::video(CodecId::new("vp9"));
    p.width = Some(w as u32);
    p.height = Some(h as u32);
    p.pixel_format = Some(PixelFormat::Yuv420P);
    for (k, v) in opts {
        p.options.insert(*k, *v);
    }
    let mut enc = oxideav_vp9::make_encoder(&p).expect("encoder");
    if let Some(t) = ctx_threads {
        enc.set_execution_context(&oxideav_core::ExecutionContext::with_threads(t));
    }
    let mut out = Vec::new();
    for k in 0..3 {
        enc.send_frame(&wide_frame(w, h, k)).expect("send_frame");
        out.push(enc.receive_packet().expect("packet").data);
    }
    out
}

/// A frame several superblock rows tall: the keyframe plan and the
/// inter frames (both planned as a wavefront over superblock rows,
/// each superblock reading the reconstruction and motion of its
/// decoded neighbours) code the same bytes at every thread count and
/// every effort, for one tile column and for two.
#[test]
fn tall_frames_code_the_same_bytes_at_every_thread_count() {
    // 4 x 4 superblocks with a partial last row and column, and a
    // 13 x 3 layout wide enough for two tile columns.
    for (w, h) in [(200usize, 232usize), (776, 136)] {
        for effort in ["0", "1", "2", "3", "4"] {
            let serial = encode_wide(w, h, &[("gop", "2"), ("effort", effort)], None);
            for t in ["2", "3", "8"] {
                let threaded = encode_wide(
                    w,
                    h,
                    &[("gop", "2"), ("effort", effort), ("threads", t)],
                    None,
                );
                assert!(
                    serial == threaded,
                    "{w}x{h} effort={effort} threads={t} changed the stream"
                );
            }
        }
    }
}

/// Inter frames that follow inter frames — each loop-filter search
/// starting from the level of the frame before, elected beside the
/// bitstream assembly when there are threads, with and without the
/// six deltas — code the same bytes at every thread count, for one
/// tile column and for two.
#[test]
fn inter_chains_code_the_same_bytes_at_every_thread_count() {
    let chain = |w: usize, h: usize, effort: &str, threads: &str| -> Vec<Vec<u8>> {
        let mut p = CodecParameters::video(CodecId::new("vp9"));
        p.width = Some(w as u32);
        p.height = Some(h as u32);
        p.pixel_format = Some(PixelFormat::Yuv420P);
        p.options.insert("effort", effort);
        p.options.insert("threads", threads);
        p.options.insert("q", "150");
        let mut enc = oxideav_vp9::make_encoder(&p).expect("encoder");
        (0..5)
            .map(|k| {
                enc.send_frame(&wide_frame(w, h, k)).expect("send_frame");
                enc.receive_packet().expect("packet").data
            })
            .collect()
    };
    for (w, h) in [(328usize, 200usize), (776, 136)] {
        for effort in ["0", "1", "3"] {
            let serial = chain(w, h, effort, "1");
            for t in ["2", "5"] {
                assert!(
                    serial == chain(w, h, effort, t),
                    "{w}x{h} effort={effort} threads={t} changed the stream"
                );
            }
        }
    }
}

/// The coded bytes are the same at every thread count — through the
/// `threads` option and through `set_execution_context` — for the
/// default tile layout and for explicit ones, and every layout decodes
/// identically at a serial and a threaded decoder budget.
#[test]
fn threads_never_change_the_bytes() {
    // 768 pixels: 12 superblocks, two tile columns by default.
    let (w, h) = (768usize, 64usize);
    let serial = encode_wide(w, h, &[("gop", "2")], None);
    for t in ["2", "8"] {
        let threaded = encode_wide(w, h, &[("gop", "2"), ("threads", t)], None);
        assert!(serial == threaded, "threads={t} changed the stream");
    }
    let threaded = encode_wide(w, h, &[("gop", "2")], Some(3));
    assert!(
        serial == threaded,
        "execution context threads=3 changed the stream"
    );
    let explicit = encode_wide(w, h, &[("gop", "2"), ("tile_columns", "1")], None);
    assert!(
        explicit == serial,
        "two tile columns by default at this width"
    );
    // The tile layout is a stream property, not a threading one: one
    // column codes a different (valid) stream, also thread-invariant.
    let one = encode_wide(w, h, &[("gop", "2"), ("tile_columns", "0")], None);
    assert!(one != serial);
    let one_t = encode_wide(
        w,
        h,
        &[("gop", "2"), ("tile_columns", "0"), ("threads", "4")],
        None,
    );
    assert!(one == one_t);

    // Every layout decodes, at the serial and a threaded decoder budget,
    // to the same frames.
    for stream in [&serial, &one] {
        let mut frames: Vec<Vec<Vec<u8>>> = Vec::new();
        for budget in [1usize, 4] {
            let mut dec = oxideav_vp9::make_decoder(&params()).expect("decoder");
            dec.set_execution_context(&oxideav_core::ExecutionContext::with_threads(budget));
            let mut out = Vec::new();
            let take = |dec: &mut dyn Decoder, out: &mut Vec<Vec<u8>>| {
                while let Ok(f) = dec.receive_frame() {
                    if let Frame::Video(v) = f {
                        out.push(v.planes.iter().flat_map(|p| p.data.clone()).collect());
                    }
                }
            };
            for (i, data) in stream.iter().enumerate() {
                let pkt = Packet::new(0, TimeBase::new(1, 24), data.clone()).with_pts(i as i64);
                dec.send_packet(&pkt).expect("send_packet");
                take(dec.as_mut(), &mut out);
            }
            dec.flush().expect("flush");
            take(dec.as_mut(), &mut out);
            assert_eq!(out.len(), 3);
            frames.push(out);
        }
        assert!(frames[0] == frames[1], "decoder budgets disagree");
    }

    // Out-of-range layouts are rejected: 448 pixels allow one column.
    let mut p = params();
    p.options.insert("tile_columns", "1");
    assert!(
        oxideav_vp9::make_encoder(&p).is_err(),
        "64 px wide, 2 columns"
    );
    let mut p = params();
    p.options.insert("tile_columns", "-2");
    assert!(oxideav_vp9::make_encoder(&p).is_err());
}

/// Seeded sweep over random geometries (1..=160 by 1..=96), the four
/// 8-bit chroma layouts, efforts, quantizers, keyframe intervals and
/// noisy shifted content: every stream decodes one frame per packet,
/// carries the keyframe flag on exactly the coded keyframes, is
/// byte-identical under a thread budget, and decodes from its last
/// keyframe to the tail of the full decode.
#[test]
fn random_streams_roundtrip_at_every_effort() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..16 {
        let w = 1 + (next() % 160) as u32;
        let h = 1 + (next() % 96) as u32;
        let fmt = [
            PixelFormat::Yuv420P,
            PixelFormat::Yuv422P,
            PixelFormat::Yuv440P,
            PixelFormat::Yuv444P,
        ][(next() % 4) as usize];
        let effort = next() % 5;
        let gop = next() % 4;
        let q = 1 + next() % 255;
        let n_frames = 2 + (next() % 3) as usize;
        let noise = next() % 3 == 0;
        let tag = format!("case {case}: {w}x{h} {fmt:?} effort {effort} gop {gop} q {q}");

        let dims: Vec<(usize, usize)> = (0..3)
            .map(|p| {
                let (pw, ph) = fmt.plane_dimensions(p, w, h).expect("plane");
                (pw as usize, ph as usize)
            })
            .collect();
        let frames: Vec<Frame> = (0..n_frames)
            .map(|k| {
                let planes = dims
                    .iter()
                    .enumerate()
                    .map(|(p, &(pw, ph))| {
                        let mut data = Vec::with_capacity(pw * ph);
                        for y in 0..ph {
                            for x in 0..pw {
                                let (x, y) = (x + 3 * k, y + 2 * k);
                                let v = (x * 7 + y * 11 + p * 40) % 200 + ((x / 5) ^ (y / 3)) % 30;
                                let n = if noise { (next() % 23) as usize } else { 0 };
                                data.push((v + n) as u8);
                            }
                        }
                        VideoPlane { stride: pw, data }
                    })
                    .collect();
                Frame::Video(VideoFrame {
                    pts: Some(k as i64),
                    planes,
                })
            })
            .collect();

        let mut p = CodecParameters::video(CodecId::new("vp9"));
        p.width = Some(w);
        p.height = Some(h);
        p.pixel_format = Some(fmt);
        p.options.insert("q", q.to_string());
        p.options.insert("effort", effort.to_string());
        p.options.insert("gop", gop.to_string());
        let run = |threads: usize| -> Vec<Packet> {
            let mut enc = oxideav_vp9::make_encoder(&p).expect("encoder");
            enc.set_execution_context(&oxideav_core::ExecutionContext::with_threads(threads));
            frames
                .iter()
                .map(|f| {
                    enc.send_frame(f).expect("send_frame");
                    enc.receive_packet().expect("packet")
                })
                .collect()
        };
        let packets = run(1);
        let threaded = run(3);
        assert!(
            packets.iter().zip(&threaded).all(|(a, b)| a.data == b.data),
            "{tag}: threads changed the bytes"
        );
        let full = decode(&packets);
        assert_eq!(full.len(), n_frames, "{tag}: one frame per packet");
        let mut last_key = 0;
        for (i, pkt) in packets.iter().enumerate() {
            let coded_key = pkt.data[0] & 0x04 == 0;
            assert_eq!(pkt.flags.keyframe, coded_key, "{tag}: packet {i} flag");
            assert_eq!(
                coded_key,
                i == 0 || (gop > 0 && (i as u64).is_multiple_of(gop)),
                "{tag}: packet {i} keyframe placement"
            );
            if coded_key {
                last_key = i;
            }
        }
        assert!(
            decode(&packets[last_key..])[..] == full[last_key..],
            "{tag}: decode from keyframe {last_key}"
        );
    }
}
