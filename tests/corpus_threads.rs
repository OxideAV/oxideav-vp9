//! Run the separate corpus checks with `cargo test --test corpus_threads -- --ignored`.
//!
//! Whole-corpus thread-budget invariance: every staged fixture under
//! `docs/video/vp9/fixtures/` decodes through the framework
//! [`oxideav_vp9::Vp9Decoder`] to the same bytes at every thread budget
//! (serial, 2, 4, 8, 18 and auto) and matches the complete reference.

use oxideav_core::{Decoder, ExecutionContext, Frame, Packet, TimeBase};

fn ivf_packets(ivf: &[u8]) -> Vec<Packet> {
    assert!(ivf.len() >= 32 && &ivf[..4] == b"DKIF", "IVF signature");
    let hdr = u16::from_le_bytes([ivf[6], ivf[7]]) as usize;
    let mut out = Vec::new();
    let mut at = hdr;
    while at + 12 <= ivf.len() {
        let size = u32::from_le_bytes([ivf[at], ivf[at + 1], ivf[at + 2], ivf[at + 3]]) as usize;
        at += 12;
        assert!(
            size > 0 && size <= ivf.len() - at,
            "truncated or empty IVF packet"
        );
        out.push(Packet::new(
            0,
            TimeBase::MILLIS,
            ivf[at..at + size].to_vec(),
        ));
        at += size;
    }
    assert_eq!(at, ivf.len(), "incomplete IVF header");
    assert!(!out.is_empty(), "no IVF packets");
    out
}

/// Concatenated planar bytes of every shown frame.
fn decode_bytes(packets: &[Packet], exec: &ExecutionContext) -> Vec<u8> {
    let mut dec = oxideav_vp9::Vp9Decoder::new();
    dec.set_execution_context(exec);
    let mut out = Vec::new();
    let mut drain = |dec: &mut oxideav_vp9::Vp9Decoder| {
        while let Ok(f) = dec.receive_frame() {
            // Mid-stream shape changes arrive as `StreamParams` events
            // ahead of the first frame of the new shape; skip them.
            if let Frame::Video(v) = f {
                for plane in &v.planes {
                    out.extend_from_slice(&plane.data);
                }
            }
        }
    };
    for p in packets {
        dec.send_packet(p).expect("decode");
        drain(&mut dec);
    }
    dec.flush().expect("flush");
    drain(&mut dec);
    out
}

#[test]
#[ignore = "requires the separate docs/video/vp9/fixtures checkout"]
fn corpus_is_thread_budget_invariant_and_matches_ground_truth() {
    let root = std::path::Path::new("../../docs/video/vp9/fixtures");
    let budgets = [
        ExecutionContext::with_threads(2),
        ExecutionContext::with_threads(4),
        ExecutionContext::with_threads(8),
        ExecutionContext::with_threads(18),
        ExecutionContext::auto(),
    ];
    let mut swept = 0usize;
    let mut dirs: Vec<_> = std::fs::read_dir(root)
        .expect("fixtures dir")
        .map(|e| e.expect("fixture directory entry"))
        .filter(|e| e.file_type().expect("fixture file type").is_dir())
        .map(|e| e.path())
        .collect();
    dirs.sort();
    for dir in dirs {
        let ivf_path = dir.join("input.ivf");
        let name = dir.file_name().unwrap().to_string_lossy().into_owned();
        let packets = ivf_packets(&std::fs::read(&ivf_path).expect("input.ivf"));
        let serial = decode_bytes(&packets, &ExecutionContext::serial());
        for exec in &budgets {
            let got = decode_bytes(&packets, exec);
            assert!(
                got == serial,
                "{name}: output differs from serial at {} threads",
                exec.threads
            );
        }
        let expected = std::fs::read(dir.join("expected.yuv"))
            .unwrap_or_else(|e| panic!("{name}: expected.yuv: {e}"));
        assert!(!expected.is_empty(), "{name}: empty reference");
        assert_eq!(expected.len(), serial.len(), "{name}: sequence length");
        assert!(expected == serial, "{name}: differs from expected.yuv");
        swept += 1;
    }
    assert!(swept >= 56, "corpus sweep covered {swept} fixtures");
}
