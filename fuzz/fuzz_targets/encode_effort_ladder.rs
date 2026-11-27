//! Round-trip fuzz for the framework encoder's `effort` ladder — the
//! pattern motion search, the top-down partition plan, the
//! rate-distortion keyframe plan and the tile-column passes.
//!
//! The fuzzer derives a geometry (1..=160 by 1..=96, so frames span
//! several superblocks and partial ones), one of the 8-bit chroma
//! layouts, an effort level, a quantizer, a keyframe interval, and 2..=4
//! frames cut from the remaining bytes at a per-frame offset (shifted
//! copies of one byte stream: arbitrary "motion").
//!
//! Oracles:
//!
//! * the stream must decode, one shown frame per packet, with the
//!   keyframe flag on exactly the packets whose §6.2 header says
//!   `KEY_FRAME`;
//! * a second encoder given a thread budget must produce the identical
//!   bytes (threads never change the output);
//! * a decoder started at the last keyframe must reproduce the tail of
//!   the full decode (every keyframe is a random access point).

#![no_main]

use libfuzzer_sys::fuzz_target;
use oxideav_core::{
    CodecId, CodecParameters, Decoder, Encoder, ExecutionContext, Frame, Packet, PixelFormat,
    VideoFrame, VideoPlane,
};
use oxideav_vp9::{Vp9Decoder, Vp9Encoder};

fn decode(packets: &[Packet]) -> Vec<Vec<u8>> {
    let mut dec = Vp9Decoder::new();
    let mut out = Vec::new();
    let take = |dec: &mut Vp9Decoder, out: &mut Vec<Vec<u8>>| {
        while let Ok(f) = dec.receive_frame() {
            if let Frame::Video(v) = f {
                out.push(v.planes.iter().flat_map(|p| p.data.clone()).collect());
            }
        }
    };
    for p in packets {
        dec.send_packet(p).expect("self-encoded packet must decode");
        take(&mut dec, &mut out);
    }
    dec.flush().expect("flush");
    take(&mut dec, &mut out);
    out
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 8 {
        return;
    }
    let w = 1 + (u32::from(data[0]) | (u32::from(data[1]) << 8)) % 160;
    let h = 1 + (u32::from(data[2]) | (u32::from(data[3]) << 8)) % 96;
    let fmt = [
        PixelFormat::Yuv420P,
        PixelFormat::Yuv422P,
        PixelFormat::Yuv440P,
        PixelFormat::Yuv444P,
    ][(data[4] & 3) as usize];
    let effort = u32::from((data[4] >> 2) % 3);
    let gop = u32::from((data[4] >> 4) % 4);
    let n_frames = 2 + (data[5] as usize) % 3;
    let q = 1 + u32::from(data[6]) % 255;
    let shift = 1 + (data[7] as usize) % 97;
    let content = &data[8..];

    let dims: Vec<(usize, usize)> = (0..3)
        .map(|p| {
            let (pw, ph) = fmt.plane_dimensions(p, w, h).expect("plane");
            (pw as usize, ph as usize)
        })
        .collect();
    let frames: Vec<Frame> = (0..n_frames)
        .map(|i| {
            let mut at = (i * shift) % content.len().max(1);
            let planes = dims
                .iter()
                .map(|&(pw, ph)| {
                    let data: Vec<u8> = if content.is_empty() {
                        vec![128; pw * ph]
                    } else {
                        content
                            .iter()
                            .copied()
                            .cycle()
                            .skip(at)
                            .take(pw * ph)
                            .collect()
                    };
                    at = (at + pw * ph) % content.len().max(1);
                    VideoPlane { stride: pw, data }
                })
                .collect();
            Frame::Video(VideoFrame {
                pts: Some(i as i64),
                planes,
            })
        })
        .collect();

    let mut params = CodecParameters::video(CodecId::new("vp9"));
    params.width = Some(w);
    params.height = Some(h);
    params.pixel_format = Some(fmt);
    params.options.insert("q", q.to_string());
    params.options.insert("effort", effort.to_string());
    params.options.insert("gop", gop.to_string());

    let run = |threads: usize| -> Vec<Packet> {
        let mut enc = Vp9Encoder::new(&params).expect("bounded valid parameters");
        enc.set_execution_context(&ExecutionContext::with_threads(threads));
        frames
            .iter()
            .map(|f| {
                enc.send_frame(f).expect("bounded valid frame must encode");
                enc.receive_packet().expect("one packet per frame")
            })
            .collect()
    };
    let packets = run(1);
    let threaded = run(3);
    for (i, (a, b)) in packets.iter().zip(&threaded).enumerate() {
        assert!(a.data == b.data, "packet {i}: threads changed the bytes");
    }

    let full = decode(&packets);
    assert_eq!(full.len(), n_frames, "one shown frame per packet");
    let mut last_key = 0;
    for (i, p) in packets.iter().enumerate() {
        // §6.2: frame_marker(2) profile(2) [reserved] show_existing_frame
        // frame_type — profile 0 puts frame_type at bit 2, profile 1
        // (the non-4:2:0 layouts) at the same position.
        let coded_key = p.data[0] & 0x04 == 0;
        assert_eq!(p.flags.keyframe, coded_key, "packet {i}: keyframe flag");
        if coded_key {
            last_key = i;
        }
    }
    let tail = decode(&packets[last_key..]);
    assert!(
        tail[..] == full[last_key..],
        "decode from keyframe {last_key} differs"
    );
});
