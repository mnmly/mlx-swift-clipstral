# mlx-swift-clipstral

Mistral Multimodal Embed ("Clipstral", text/image/video → 1024-d) on mlx-swift. `ClipstralSession` (library)
is the shared driver for the CLI (`Examples/clipstral`) and any app frontend. Keep model, preprocessing,
batching and hyperparameters in the library; frontends only decode files, loop and present.

- Network: `Layers.swift` / `TextModel.swift` / `VisionModel.swift` / `TemporalEncoder.swift` /
  `ClipstralModel.swift` port the HF remote code `modeling_mistral_contrastive.py` of
  mistralai/Mistral-Multimodal-Embed-1B at revision bfdaf7bd op-for-op (module tree = checkpoint keys;
  only the patch conv is transposed OIHW→OHWI in `sanitize`). Two deliberate deviations, both covered by
  `KernelTests` + parity: a fused Metal kernel for the interleaved RoPE (same fp32 math), and fused
  `MLXFast.rmsNorm` (rounds once after the weight multiply instead of before). Re-run `make test` after
  touching any op; float32 parity must stay at cosine 1.0000000.
- Preprocessing: `Processing/AreaResize.swift` is a port of OpenCV `INTER_AREA` on float32 (three code
  paths, selected like resize.cpp); `ImageProcessor` ports `image_transforms.py` (Python half-even
  rounding, torchvision center-crop offsets). Parity ≤ 1e-6. Don't swap in CoreGraphics/vImage scaling.
- Decoding (`MediaLoader`: ImageIO / AVFoundation) is *not* bit-identical to PIL / OpenCV, and the model
  is input-sensitive (amax pooling): per-asset cosine to the reference is 0.95–0.99 on decoded JPEGs,
  equally for the reference fed ImageIO bytes. End-to-end gate = demo retrieval agreement
  (`EndToEndTests.testDemoRetrieval`), not cosine.
- Checkpoints: the official PyTorch-layout repo and MLX conversions with the same keys load through one
  path. `config.json` `quantization` + the `.scales` keys present decide which modules become
  `QuantizedLinear`/`QuantizedEmbedding` (`Loading.swift`). `QuantizedCheckpointTests` covers the
  nativ-community variants that are in the HF cache (skips the rest).
- M5 GPUs run float32 matmuls in TF32 unless `MLX_ENABLE_TF32=0` (tests set it in `class setUp`).
- Build/test with `xcodebuild` (`make test`); `swift test` can't load MLX's Metal library. Quick compile:
  `xcrun swift build`. Benchmark in Release only (`make bench`, `make bench-torch`).
- Parity fixtures are generated, not committed (`Tests/Fixtures/`, gitignored): `make test` creates them on
  first run (`cd Tools && uv run gen_fixtures.py`; never pip/python3). Tests `XCTSkip` when missing.

## Documentation

`MLXClipstral` ships DocC reference docs (`Sources/MLXClipstral/Documentation.docc/`,
`Scripts/build_docs.sh`, published by `make docs-publish` to the `gh-pages` branch, no CI) at
https://mnmly.github.io/mlx-swift-clipstral/. **`///` comments on public symbols are published.**

- Every `public` declaration gets a `///` comment: a one-sentence summary, then the *why* if it isn't
  obvious. Document parameters with `- Parameter name:`, using the **internal** name.
- Cross-reference with double-backtick links (`` ``ClipstralSession/embed(texts:)`` ``). They are
  signature-sensitive.
- File new top-level symbols under the right `## Topics` group in `Documentation.docc/MLXClipstral.md`
  (grouped by user task).
- Verify with `make docs`: exit 0 and no "doesn't exist at" / "external name used to document
  parameter" warnings.
