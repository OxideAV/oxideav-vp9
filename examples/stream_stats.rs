//! Where a VP9 stream's bits go, and what its encoder decided.
//!
//! ```text
//! cargo run --release --features bit-accounting --example stream_stats -- input.ivf [frames]
//! ```
//!
//! Decodes the IVF file serially and prints, per frame (with `frames`)
//! and summed per frame class (key, shown inter, hidden), the bits of
//! each syntax category — every decoded boolean charged its ideal
//! arithmetic-coding cost — and the decoded decisions: block sizes,
//! transform sizes, skipped area, reference use, inter modes and
//! interpolation filters. It reads any encoder's stream.

use oxideav_core::{Decoder, Frame, Packet, TimeBase};
use oxideav_vp9::Vp9Decoder;
use oxideav_vp9::bit_account::{CATEGORIES, FrameAccount, take};

const BLOCKS: [&str; 13] = [
    "4x4", "4x8", "8x4", "8x8", "8x16", "16x8", "16x16", "16x32", "32x16", "32x32", "32x64",
    "64x32", "64x64",
];
/// Area of each block size in 8x8 units (sub-8x8 shapes share one 8x8).
const BLOCK_AREA: [u32; 13] = [1, 1, 1, 1, 2, 2, 4, 8, 8, 16, 32, 32, 64];

#[derive(Default)]
struct Class {
    frames: u32,
    bytes: [usize; 3],
    bits: [f64; 12],
    block_sizes: [u32; 13],
    ref_area: [u32; 4],
    intra_area: u32,
    skip_area: u32,
    tx_area: [u32; 4],
    inter_modes: [u32; 4],
    filters: [u32; 4],
    area: u32,
    q_sum: u32,
}

impl Class {
    fn add(&mut self, f: &FrameAccount) {
        self.frames += 1;
        for i in 0..3 {
            self.bytes[i] += f.bytes[i];
        }
        for i in 0..12 {
            self.bits[i] += f.bits[i];
        }
        for i in 0..13 {
            self.block_sizes[i] += f.block_sizes[i];
        }
        for i in 0..4 {
            self.ref_area[i] += f.ref_area[i];
            self.tx_area[i] += f.tx_area[i];
            self.inter_modes[i] += f.inter_modes[i];
            self.filters[i] += f.filters[i];
        }
        self.intra_area += f.intra_area;
        self.skip_area += f.skip_area;
        self.area += f.area;
        self.q_sum += f.base_q_idx;
    }

    fn print(&self, name: &str) {
        if self.frames == 0 {
            return;
        }
        let pct = |a: u32| 100.0 * f64::from(a) / f64::from(self.area.max(1));
        println!(
            "== {name}: {} frames, {} bytes ({} uncompressed header, {} compressed header), mean q {:.1}",
            self.frames,
            self.bytes[0],
            self.bytes[1],
            self.bytes[2],
            f64::from(self.q_sum) / f64::from(self.frames)
        );
        let total: f64 = self.bits.iter().sum();
        print!("   bytes by category:");
        for (i, c) in CATEGORIES.iter().enumerate() {
            if self.bits[i] > 0.0 {
                print!(
                    " {c} {:.0} ({:.1}%)",
                    self.bits[i] / 8.0,
                    100.0 * self.bits[i] / total
                );
            }
        }
        println!();
        print!("   area by block size:");
        for (i, b) in BLOCKS.iter().enumerate() {
            if self.block_sizes[i] > 0 {
                print!(" {b} {:.1}%", pct(self.block_sizes[i] * BLOCK_AREA[i]));
            }
        }
        println!();
        println!(
            "   skipped {:.1}%; transform area 4x4 {:.1}% 8x8 {:.1}% 16x16 {:.1}% 32x32 {:.1}%",
            pct(self.skip_area),
            pct(self.tx_area[0]),
            pct(self.tx_area[1]),
            pct(self.tx_area[2]),
            pct(self.tx_area[3])
        );
        println!(
            "   intra {:.1}%; LAST {:.1}% GOLDEN {:.1}% ALTREF {:.1}% compound {:.1}%",
            pct(self.intra_area),
            pct(self.ref_area[0]),
            pct(self.ref_area[1]),
            pct(self.ref_area[2]),
            pct(self.ref_area[3])
        );
        println!(
            "   inter blocks by mode: NEAREST {} NEAR {} ZERO {} NEW {}; by filter: regular {} smooth {} sharp {} bilinear {}",
            self.inter_modes[0],
            self.inter_modes[1],
            self.inter_modes[2],
            self.inter_modes[3],
            self.filters[0],
            self.filters[1],
            self.filters[2],
            self.filters[3]
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: stream_stats input.ivf [frames]");
    let per_frame = args.get(2).is_some();
    let data = std::fs::read(path).expect("read input");
    assert!(
        data.len() >= 32 && &data[0..4] == b"DKIF",
        "not an IVF file"
    );
    let mut pos = u16::from_le_bytes([data[6], data[7]]) as usize;
    let mut dec = Vp9Decoder::new();
    let mut packets = 0usize;
    while pos + 12 <= data.len() {
        let size = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 12;
        let end = (pos + size).min(data.len());
        let pkt = Packet::new(0, TimeBase::new(1, 1000), data[pos..end].to_vec())
            .with_pts(packets as i64);
        dec.send_packet(&pkt).expect("decode");
        while let Ok(Frame::Video(_)) = dec.receive_frame() {}
        packets += 1;
        pos = end;
    }
    let _ = dec.flush();
    while let Ok(Frame::Video(_)) = dec.receive_frame() {}

    let frames = take();
    let mut classes = [
        Class::default(),
        Class::default(),
        Class::default(),
        Class::default(),
    ];
    for (n, f) in frames.iter().enumerate() {
        if per_frame {
            let coef = f.bits[9] / 8.0;
            let side = (f.bits.iter().sum::<f64>() - f.bits[9] - f.bits[11]) / 8.0;
            println!(
                "frame {n:3}: {} {} q {:3} lf {:2} refresh {:08b} refs {:?} bias {:?} filter {} seg {} | {} bytes, coef {:.0}, modes {:.0}, headers {}",
                if f.key {
                    "key  "
                } else if f.intra_only {
                    "intra"
                } else {
                    "inter"
                },
                if f.shown { "shown " } else { "hidden" },
                f.base_q_idx,
                f.filter_level,
                f.refresh,
                f.ref_idx,
                f.sign_bias.map(u8::from),
                f.interp_filter,
                u8::from(f.segmentation),
                f.bytes[0],
                coef,
                side,
                f.bytes[1] + f.bytes[2]
            );
        }
        let k = if f.key || f.intra_only {
            0
        } else if f.shown {
            1
        } else {
            2
        };
        classes[k].add(f);
        classes[3].add(f);
    }
    println!("{packets} packets, {} coded frames", frames.len());
    classes[0].print("intra frames");
    classes[1].print("shown inter frames");
    classes[2].print("hidden inter frames");
    classes[3].print("all");
}
