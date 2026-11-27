//! Encode raw planar video through the framework [`Vp9Encoder`] into an
//! IVF file and report the wall time per frame.
//!
//! ```text
//! cargo run --release --example encode_yuv -- in.yuv WIDTH HEIGHT out.ivf \
//!     [fps=24] [fmt=yuv420p] [frames=N] [key=value ...]
//! ```
//!
//! `fmt` is one of `yuv420p`, `yuv422p`, `yuv440p`, `yuv444p` and their
//! `10le` / `12le` forms (two little-endian bytes per sample). Every
//! other `key=value` pair is handed to the encoder as an option (`q`,
//! `gop`, `effort`, `threads`, `lossless`, ...).

use std::io::Write;
use std::time::Instant;

use oxideav_core::{
    CodecId, CodecParameters, Encoder, Error, Frame, PixelFormat, Rational, VideoFrame, VideoPlane,
};
use oxideav_vp9::Vp9Encoder;

fn pixel_format(name: &str) -> PixelFormat {
    match name {
        "yuv420p" => PixelFormat::Yuv420P,
        "yuv422p" => PixelFormat::Yuv422P,
        "yuv440p" => PixelFormat::Yuv440P,
        "yuv444p" => PixelFormat::Yuv444P,
        "yuv420p10le" => PixelFormat::Yuv420P10Le,
        "yuv422p10le" => PixelFormat::Yuv422P10Le,
        "yuv440p10le" => PixelFormat::Yuv440P10Le,
        "yuv444p10le" => PixelFormat::Yuv444P10Le,
        "yuv420p12le" => PixelFormat::Yuv420P12Le,
        "yuv422p12le" => PixelFormat::Yuv422P12Le,
        "yuv440p12le" => PixelFormat::Yuv440P12Le,
        "yuv444p12le" => PixelFormat::Yuv444P12Le,
        other => panic!("unknown pixel format {other}"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert!(
        args.len() >= 5,
        "usage: encode_yuv in.yuv WIDTH HEIGHT out.ivf [fps=24] [fmt=yuv420p] [frames=N] [key=value ...]"
    );
    let data = std::fs::read(&args[1]).expect("read input");
    let width: u32 = args[2].parse().expect("width");
    let height: u32 = args[3].parse().expect("height");

    let mut fps = 24i64;
    let mut fmt_name = "yuv420p".to_string();
    let mut max_frames = usize::MAX;
    let mut params = CodecParameters::video(CodecId::new("vp9"));
    for kv in &args[5..] {
        let (k, v) = kv.split_once('=').expect("key=value");
        match k {
            "fps" => fps = v.parse().expect("fps"),
            "fmt" => fmt_name = v.to_string(),
            "frames" => max_frames = v.parse().expect("frames"),
            _ => params.options.insert(k, v),
        }
    }
    let fmt = pixel_format(&fmt_name);
    params.width = Some(width);
    params.height = Some(height);
    params.pixel_format = Some(fmt);
    params.frame_rate = Some(Rational::new(fps, 1));

    let bps = if fmt_name.ends_with("le") { 2usize } else { 1 };
    let dims: Vec<(usize, usize)> = (0..3)
        .map(|p| {
            let (w, h) = fmt.plane_dimensions(p, width, height).expect("plane");
            (w as usize, h as usize)
        })
        .collect();
    let frame_bytes: usize = dims.iter().map(|&(w, h)| w * h * bps).sum();
    let n = (data.len() / frame_bytes).min(max_frames);

    let mut enc = Vp9Encoder::new(&params).expect("encoder");
    let mut packets: Vec<(i64, bool, Vec<u8>)> = Vec::new();
    let drain = |enc: &mut Vp9Encoder, packets: &mut Vec<(i64, bool, Vec<u8>)>| loop {
        match enc.receive_packet() {
            Ok(p) => packets.push((p.pts.unwrap_or(0), p.flags.keyframe, p.data)),
            Err(Error::NeedMore) | Err(Error::Eof) => break,
            Err(e) => panic!("encode: {e}"),
        }
    };
    let start = Instant::now();
    for i in 0..n {
        let mut at = i * frame_bytes;
        let planes = dims
            .iter()
            .map(|&(w, h)| {
                let len = w * h * bps;
                let plane = VideoPlane {
                    stride: w * bps,
                    data: data[at..at + len].to_vec(),
                };
                at += len;
                plane
            })
            .collect();
        let frame = Frame::Video(VideoFrame {
            pts: Some(i as i64),
            planes,
        });
        enc.send_frame(&frame).expect("send_frame");
        drain(&mut enc, &mut packets);
    }
    enc.flush().expect("flush");
    drain(&mut enc, &mut packets);
    let secs = start.elapsed().as_secs_f64();

    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[4]).expect("create output"));
    let mut hdr = Vec::with_capacity(32);
    hdr.extend_from_slice(b"DKIF");
    hdr.extend_from_slice(&0u16.to_le_bytes());
    hdr.extend_from_slice(&32u16.to_le_bytes());
    hdr.extend_from_slice(b"VP90");
    hdr.extend_from_slice(&(width as u16).to_le_bytes());
    hdr.extend_from_slice(&(height as u16).to_le_bytes());
    hdr.extend_from_slice(&(fps as u32).to_le_bytes());
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&(packets.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&0u32.to_le_bytes());
    out.write_all(&hdr).expect("write");
    let mut total = 0usize;
    let mut keys = 0usize;
    for (pts, key, data) in &packets {
        out.write_all(&(data.len() as u32).to_le_bytes())
            .expect("write");
        out.write_all(&pts.to_le_bytes()).expect("write");
        out.write_all(data).expect("write");
        total += data.len();
        keys += usize::from(*key);
    }
    eprintln!(
        "{n} frames, {} packets ({keys} key), {total} bytes, {:.3} s ({:.4} s/frame)",
        packets.len(),
        secs,
        secs / n.max(1) as f64
    );
}
