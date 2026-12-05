"""Reference benchmark: the upstream HF remote code on PyTorch/MPS, same cases as `clipstral bench`.

    cd Tools && uv run bench_torch.py [--dtype bfloat16|float32] [--iterations 20]

Forward-only timings (inputs preprocessed once), synchronized with torch.mps.synchronize().
"""

import argparse
import statistics
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

REPO = "mistralai/Mistral-Multimodal-Embed-1B"
REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    dtype, dev = getattr(torch, args.dtype), torch.device(args.device)
    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)

    t0 = time.perf_counter()
    model = AutoModel.from_pretrained(REPO, revision=REVISION, trust_remote_code=True, dtype=dtype).eval().to(dev)
    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    proc = AutoImageProcessor.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)
    vproc = AutoImageProcessor.from_pretrained(REPO, revision=REVISION, trust_remote_code=True, size=224)
    sync()
    print(f"load: {time.perf_counter() - t0:.2f} s  ({args.device}, {args.dtype}, torch {torch.__version__})")

    rng = np.random.default_rng(0)
    photo = Image.fromarray(rng.integers(0, 256, (768, 1024, 3), dtype=np.uint8))
    frame = Image.fromarray(rng.integers(0, 256, (360, 640, 3), dtype=np.uint8))
    query = "a statue in a sunny square"
    caption = "A long, detailed caption of a busy street scene at dusk. " * 10

    def text_case(texts):
        def prep():
            t = tok(texts, padding=True, return_tensors="pt")
            return t.input_ids.to(dev), t.attention_mask.to(dev)
        return prep, lambda x: model.get_text_features(*x)

    def image_case(n):
        def prep():
            return [p.to(dev, dtype) for p in proc([photo] * n)["pixel_values"]]
        return prep, model.get_image_features

    def video_case():
        def prep():
            return [torch.stack(vproc([frame] * 16)["pixel_values"]).to(dev, dtype)]
        return prep, model.get_video_features

    cases = [
        ("text query ×1", *text_case([query]), 1),
        ("text query ×64", *text_case([query] * 64), 64),
        ("text 130 tok ×16", *text_case([caption] * 16), 16),
        ("image 1024×768 ×1", *image_case(1), 1),
        ("image 1024×768 ×8", *image_case(8), 8),
        ("video 16×640×360 ×1", *video_case(), 1),
    ]
    print("\ncase                  preprocess ms  forward ms  per-item ms")
    with torch.inference_mode():
        for name, prep, fwd, n in cases:
            x = prep()
            fwd(x).cpu()
            sync()
            p, f = [], []
            for _ in range(args.iterations):
                a = time.perf_counter()
                x = prep()
                sync()
                b = time.perf_counter()
                fwd(x).cpu()
                sync()
                c = time.perf_counter()
                p.append((b - a) * 1e3)
                f.append((c - b) * 1e3)
            mp, mf = statistics.median(p), statistics.median(f)
            print(f"{name:<22} {mp:13.2f}  {mf:10.2f}  {(mp + mf) / n:11.2f}")


if __name__ == "__main__":
    main()
