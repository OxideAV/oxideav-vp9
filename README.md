# oxideav-vp9

[![CI](https://github.com/OxideAV/oxideav-vp9/actions/workflows/ci.yml/badge.svg)](https://github.com/OxideAV/oxideav-vp9/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/oxideav-vp9.svg)](https://crates.io/crates/oxideav-vp9) [![docs.rs](https://docs.rs/oxideav-vp9/badge.svg)](https://docs.rs/oxideav-vp9) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Pure-Rust, clean-room VP9 codec for the
[oxideav](https://github.com/OxideAV/oxideav-workspace) framework,
implemented against the VP9 Bitstream & Decoding Process Specification
v0.7.

[Engineering notes](ENGINEERING.md) cover frame parsing, inter prediction, encoder decisions, registry options and validation.

## Encode and decode a keyframe

```toml
[dependencies]
oxideav-vp9 = "0.0.15"
```

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A 16 × 16 frame of planar 8-bit YUV 4:2:0.
    let pixels = vec![128; 16 * 16 + 2 * 8 * 8];
    let keyframe = oxideav_vp9::encode_vp9(&pixels, 16, 16)?;
    let decoded = oxideav_vp9::decode_vp9(&keyframe)?;
    assert_eq!(decoded, pixels);
    Ok(())
}
```

## Scope

`decode_vp9` takes an intra frame. Use `decode_vp9_sequence` to keep
reference pictures across P-frames, and demux WebM before calling either
function. Decoded bytes are planar Y, U, V, with 10- and 12-bit samples
stored as little-endian `u16`. Call `oxideav_vp9::register` to expose the
decoder and the lossy and lossless encoder paths in a runtime context.

## Provenance

Single source of truth: the VP9 Bitstream & Decoding Process
Specification v0.7 (`docs/video/vp9/vp9-spec.txt`) plus any clean-room
trace material staged under `docs/video/vp9/`. The workspace
clean-room rule applies in full: only material in this project's
`docs/` tree informs the code. Black-box binary invocations remain
permissible as opaque validators but are not derived from.

## License

MIT. See `LICENSE`.
