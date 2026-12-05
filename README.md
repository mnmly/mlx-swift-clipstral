# mlx-swift-clipstral

📖 [API documentation](https://mnmly.github.io/mlx-swift-clipstral/) (after `make docs-publish`)

[Mistral Multimodal Embed](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B) ("Clipstral") on
Apple Silicon with [mlx-swift](https://github.com/ml-explore/mlx-swift): one 1024-d embedding space for
**multilingual text, images and videos** (text→image/video search, visual search, zero-shot classification,
deduplication). Loads the official bf16 checkpoint directly, with no conversion step.

- **Ported from:** HF remote code of `mistralai/Mistral-Multimodal-Embed-1B` at revision
  `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff` (`modeling_mistral_contrastive.py`, `image_transforms.py`,
  `processing_mistral_contrastive.py`), demo assets from
  [mistral/mistral-multimodal-embed](https://github.com/mistral/mistral-multimodal-embed) at `efb6abb3`.
- **Architecture:** causal 14-layer Mistral-style text tower (EOS pooling) · 24-layer 2D-RoPE ViT, 2×2 patch
  merge, amax pooling · 4-layer 3D-RoPE temporal encoder over all frames' tokens (video).

## Usage

```swift
import MLXClipstral

let session = try await ClipstralSession.load()            // downloads to the HF cache on first use
let texts = try await session.embed(texts: ["iconic windmill", "a gothic cathedral"])
let image = try MediaLoader.image(URL(filePath: "photo.jpg"))
let video = try await MediaLoader.video(URL(filePath: "clip.mp4"))   // 16 evenly spaced frames
let media = try await session.embed([.image(image), .video(video)])

ClipstralSession.similarity(media[0], texts[0])             // cosine (unit vectors)
session.probabilities(query: media[0], candidates: texts)   // zero-shot, trained temperature
```

Large collections: `session.embed(count:load:onResult:)` decodes lazily, batches texts by length and images
by size, overlaps CPU preprocessing with the GPU and streams results. `ClipstralSessionConfiguration` sets
towers (a text-only index skips the vision side), dtype, image transform/size, video size and batch budgets.

### CLI

```bash
make build
B=.xcdd-rel/Build/Products/Release/clipstral
$B search -q "text:a water ride" -q "text:famous statue" --top 3 photos/*.jpg clips/*.mp4
$B classify --labels "Paris,Stockholm,Rome" --prompt "a photo from {}" photo.jpg
$B embed --items-file items.txt > embeddings.jsonl     # one JSON line per item
$B bench
```

## Checkpoints

The default is the official bf16 checkpoint. `--repo` / `ClipstralSessionConfiguration.repo` also take MLX
conversions with the same key names, including nativ-community's quantized ones. These quantize the text
tower's layers and token embedding; vision and video stay bf16, so image and video embeddings don't change.
Quantization comes from `config.json`. Measured with `QuantizedCheckpointTests` on an M5 Max:

| `nativ-community/Mistral-Multimodal-Embed-1B-…` | params | text cosine vs reference fp32 | demo retrieval top-1 agreement |
|---|---:|---:|---:|
| official `mistralai/…` (bf16) | 2368 MB | 0.99991 | 42/42 |
| `-bf16` | 2368 MB | 0.99991 | 42/42 |
| `-8bit` | 1670 MB | 0.99971 | 42/42 |
| `-mxfp8` | 1647 MB | 0.99838 | 42/42 |
| `-6bit` | 1484 MB | 0.99889 | 42/42 |
| `-5bit` | 1391 MB | 0.99607 | 42/42 |
| `-4bit` | 1298 MB | 0.97402 | 42/42 |
| `-mxfp4` | 1275 MB | 0.97108 | 42/42 |
| `-nvfp4` | 1298 MB | 0.96073 | 42/42 |

The loader is exact. nativ's tensors are bit-identical to `mx.quantize` of the official weights, and the
loaded 4-bit model matches the official model quantized in process (max |Δ| 0). The lower 4-bit cosines
are the format's cost (9–12 % weight error), not a loading defect. Quantization saves memory (resident
about 1.3 GB instead of 2.4 GB for 4-bit) but not time on an M5 Max. A single query is a little faster
(2.6 ms vs 3.1 ms), but batched text is slower (130 tokens ×16: 74 ms vs 48 ms), because dequantization
costs more than the memory it saves. Use a quantized variant for memory-constrained devices, and keep
every vector in one index from the same variant.

## Parity

Reference: the upstream PyTorch code on CPU. Fixtures come from `Tools/gen_fixtures.py` (`make fixtures`);
tests run with `make test` (19 tests).

| Check | Result |
|---|---|
| Network, float32 (text / images / dense batch / video) vs reference float32 | cosine **1.0000000**, max \|Δ\| ≤ 1.1e-6 |
| Network, bf16 vs reference float32 (text / images / video) | 0.99991 / 0.99953 / 0.99937 |
| Network, bf16 vs reference bf16 | 0.99993 / 0.99992 / 0.99987 |
| Reference's own bf16 vs float32 (for scale) | 0.99997 / 0.99960 / 0.99936 |
| Preprocessing (OpenCV INTER_AREA port; 5 images × 5 transforms) | max \|Δ\| ≤ 1e-6 |
| Tokenizer (14 cases incl. multilingual, emoji, special-looking text) | identical ids |
| Demo retrieval: 27 images + 15 videos decoded by `MediaLoader`, 42 captions | top-1 agreement **42/42**; R@1 41/42 (= reference); city classification 9/9 identical |

**Decoding caveat.** `MediaLoader` uses ImageIO and AVFoundation. Their pixels differ slightly from
PIL/libjpeg-turbo and OpenCV/FFmpeg (JPEG mean 0.3–0.4, max 17–37 levels). The model is sensitive to small
input changes: sub-LSB noise (σ = 0.5 levels) already moves the reference's own embedding to cosine
0.996–0.999. So a file decoded on Apple frameworks lands at cosine 0.95–0.99 from the Python embedding of
the same file. The reference fed the ImageIO bytes deviates by the same amount, so this comes from decoding,
not the port. Rankings agree (table above). Don't mix Python-built and Swift-built embeddings of the same
media in one index if you need exact duplicate matching. Pass your own `RGBImage` bytes for bit-level
agreement.

## Benchmarks

Apple M5 Max (128 GB), macOS 27.2, Xcode 27.2, mlx-swift 0.33.0, Release build, bf16. Torch 2.15 on MPS via
`Tools/bench_torch.py`. Same inputs, forward pass only, median of 20.

| Case | mlx-swift forward ms | Torch MPS forward ms |
|---|---:|---:|
| text query ×1 | 3.5 | 5.9 |
| text query ×64 | 16.1 | 21.2 |
| text 130 tokens ×16 | 63–71 | 82.6 |
| image 1024×768 (→448×336) ×1 | 19.5 | 22.9 |
| image 1024×768 ×8 | 128 | 162 |
| video 16 frames 640×360 (→224×140) | 51 | 65 |
| cold model load | 0.3 s | 16.8 s |

Streaming (`embed(count:load:onResult:)`, preprocessing included): ~480 texts/s, ~55 images/s (1024×768),
~17 videos/s (16 frames). Swift preprocessing costs 7 ms per 1024×768 image on the CPU (OpenCV: 6 ms). The
streaming path runs it in parallel.

**Memory.** Active memory stays flat at about 2.4 GB (the weights) over 300 mixed text/image/video runs
in one process. The buffer cache is bounded at 1 GB by default (`cacheLimit`). Check with `clipstral bench`.

## Layout

```
Sources/MLXClipstral/   Layers (RMSNorm, RoPE kernel, attention) · TextModel · VisionModel · TemporalEncoder
                        ClipstralModel (+ Loading) · ClipstralSession · MediaLoader
                        Processing/ AreaResize (cv2 INTER_AREA) · ImageProcessor · TextProcessor
Examples/clipstral/     CLI (embed / search / classify / bench)
Tools/                  gen_fixtures.py (parity oracle) · bench_torch.py   — `uv run …`
Tests/                  model, preprocessing, tokenizer, kernel and end-to-end parity
```

## License

Apache-2.0, like the upstream model and code.
