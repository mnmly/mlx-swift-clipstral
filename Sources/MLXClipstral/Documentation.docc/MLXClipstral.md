# ``MLXClipstral``

Text, image and video embeddings with Mistral Multimodal Embed ("Clipstral") on Apple silicon, in
one 1024-dimensional space.

## Overview

Clipstral is a dual encoder: a causal Mistral-style text tower pooled at the end-of-sequence token,
and a 2D-RoPE vision transformer pooled with a global max. Videos add a 4-layer temporal encoder
that attends across the tokens of all frames. Every input becomes one L2-normalized vector, so a dot
product is a cosine similarity. Matching text and visuals land close together, which gives you
text-to-image and text-to-video search, visual search, zero-shot classification and deduplication.

``ClipstralSession`` is the entry point. It loads the checkpoint (downloading
`mistralai/Mistral-Multimodal-Embed-1B` into the Hugging Face cache on first use), tokenizes and
preprocesses inputs exactly like the reference processor, and batches forward passes.

```swift
import MLXClipstral

let session = try await ClipstralSession.load()

let captions = try await session.embed(texts: ["iconic windmill", "a gothic cathedral"])
let photo = try MediaLoader.image(photoURL)
let clip = try await MediaLoader.video(movieURL)          // 16 evenly spaced frames
let media = try await session.embed([.image(photo), .video(clip)])

let ranked = ClipstralSession.rank(query: captions[0], candidates: media)
let probs = session.probabilities(query: media[0], candidates: captions)  // zero-shot
```

Each input is embedded on its own. To combine modalities, embed them separately and average the
vectors (late fusion). For class names, ``ClipstralSession/prototype(prompts:)`` averages several
prompt projections the way the upstream zero-shot evaluator does.

For large collections use the streaming form. It loads inputs lazily, batches texts by length and
images by size, overlaps CPU preprocessing with GPU work and reports per-item failures without
stopping:

```swift
try await session.embed(count: urls.count, load: { i in
    .image(try MediaLoader.image(urls[i]))
}) { index, result in
    // completion order; store result for `index`
}
```

Media is passed *materialized*: an ``RGBImage`` or an array of decoded frames. ``MediaLoader``
decodes files with ImageIO and AVFoundation. Sandboxed apps should call it while they still have
access to the file.

### Checkpoints

The default is the official bf16 checkpoint. ``ClipstralSessionConfiguration/repo`` also accepts
MLX conversions that keep the official key names, such as nativ-community's
`Mistral-Multimodal-Embed-1B-<variant>` repositories. Those quantize only the text tower (4, 5, 6
or 8-bit affine, mxfp4, mxfp8, nvfp4), which is where most of the weights live. The vision side
stays bf16, so image and video embeddings are unchanged. Quantization is read from
`config.json` (``ClipstralConfiguration/quantization``).

```swift
var config = ClipstralSessionConfiguration()
config.repo = "nativ-community/Mistral-Multimodal-Embed-1B-8bit"
let session = try await ClipstralSession.load(config)
```

Compare embeddings only within one checkpoint variant. A text vector from a 4-bit text tower is
close to, but not interchangeable with, one from the bf16 tower.

### Accuracy

In float32 the port matches the upstream PyTorch implementation to cosine 1.0000000. In bf16 it
stays within the reference's own bf16 drift (cosine ≥ 0.9993). Image preprocessing reproduces
OpenCV's `INTER_AREA` resize to 1e-6. Decoding is the one source of difference: ImageIO and
AVFoundation don't produce exactly PIL's or OpenCV's pixels, and the model is sensitive to small
input changes. A file decoded here lands at cosine 0.95–0.99 from the Python embedding of the
same file, while retrieval rankings agree. Pass your own ``RGBImage`` bytes if you need
bit-level agreement with embeddings built in Python.

## Topics

### Embedding and search

- ``ClipstralSession``
- ``ClipstralSession/InputLoader``
- ``ClipstralSessionConfiguration``
- ``ClipstralInput``

### Decoding media

- ``MediaLoader``
- ``RGBImage``

### Preprocessing

- ``ImageProcessor``
- ``ImageTransform``
- ``PixelValues``
- ``TextProcessor``
- ``TextBatch``

### Model

- ``ClipstralModel``
- ``ClipstralTowers``
- ``ClipstralConfiguration``
- ``resolveModelDirectory(repo:)``

### Errors

- ``ClipstralError``
