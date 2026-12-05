"""Reference fixtures for parity tests of the Swift port.

Runs the upstream HF remote code (`modeling_mistral_contrastive.py`, `image_transforms.py`) of
mistralai/Mistral-Multimodal-Embed-1B at a pinned revision on CPU, in float32 (the reference
precision) and bfloat16 (the checkpoint's dtype), and writes inputs, preprocessed tensors,
per-stage activations and final embeddings to Tests/Fixtures/*.safetensors plus index.json.
Generated, not checked in.

    cd Tools && uv run gen_fixtures.py

Image tensors are stored HWC (`[H, W, 3]`, `[T, H, W, 3]`), the layout the Swift port uses.
"""

import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors.numpy import save_file
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

REPO = "mistralai/Mistral-Multimodal-Embed-1B"
REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
ASSETS_COMMIT = "efb6abb3c548c395a31062c6f64a798ea57381aa"
ASSETS = f"https://raw.githubusercontent.com/mistral/mistral-multimodal-embed/{ASSETS_COMMIT}/assets"
OUT = Path(__file__).parent.parent / "Tests/Fixtures"

TEXTS = [
    "iconic windmill",
    "a gothic cathedral",
    "a statue in a sunny square",
    "Un moulin à vent au bord d'un canal, sous un ciel nuageux.",
    "夕暮れの古い大聖堂",
    "Собака бежит по пляжу 🐕 — 2026",
    "  leading spaces,\ttabs and\nnewlines  ",
]
# Tokenizer-only cases (ids compared, no model run).
TOKENIZER_EXTRA = [
    "",
    "Hello, world!",
    "a" * 50,
    "naïve café résumé",
    "数字123と記号!?",
    "[INST] special-looking text [/INST]",
    "x = f(a, b) // 2",
]


def c(a) -> np.ndarray:
    """Contiguous numpy copy (safetensors writes raw buffers; views would be scrambled)."""
    if isinstance(a, torch.Tensor):
        a = a.detach().float().numpy() if a.is_floating_point() else a.detach().numpy()
    return np.ascontiguousarray(a)


def hwc(pixel_values: torch.Tensor) -> np.ndarray:
    return c(pixel_values.movedim(-3, -1))


def fetch(name: str) -> Path:
    path = OUT / "media" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{ASSETS}/{name}", path)
    return path


def synthetic_image(height: int, width: int, seed: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    rng = np.random.RandomState(seed)
    img = np.stack(
        [
            128 + 100 * np.sin(xx / (7 + 10 * rng.rand())),
            128 + 100 * np.cos(yy / (9 + 10 * rng.rand())),
            255 * (xx + yy) / (height + width),
        ],
        axis=-1,
    )
    cy, cx, r = height * 0.5, width * 0.4, min(height, width) * 0.25
    img[(yy - cy) ** 2 + (xx - cx) ** 2 < r**2] = [230, 40, 40]
    img += rng.randn(height, width, 3) * 12
    return np.clip(img, 0, 255).astype(np.uint8)


def read_frames(path: Path, num_frames: int = 16) -> list[np.ndarray]:
    """The README's OpenCV frame reader: `num_frames` evenly spaced RGB frames."""
    capture = cv2.VideoCapture(str(path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for index in np.linspace(0, frame_count - 1, num_frames).round().astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, bgr = capture.read()
        assert ok, f"could not decode frame {index} of {path}"
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames


def load_models():
    kw = dict(revision=REVISION, trust_remote_code=True)
    f32 = AutoModel.from_pretrained(REPO, dtype=torch.float32, **kw).eval()
    bf16 = AutoModel.from_pretrained(REPO, dtype=torch.bfloat16, **kw).eval()
    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    return f32, bf16, tokenizer


def processor(transform: str, size: int):
    return AutoImageProcessor.from_pretrained(
        REPO, revision=REVISION, trust_remote_code=True, transform=transform, size=size
    )


class Recorder:
    """Forward hooks capturing named module outputs (first call only)."""

    def __init__(self, modules: dict[str, torch.nn.Module]):
        self.out: dict[str, np.ndarray] = {}
        self.handles = [m.register_forward_hook(self._hook(name)) for name, m in modules.items()]

    def _hook(self, name):
        def hook(_module, _inputs, output):
            if name not in self.out:
                self.out[name] = c(output[0] if isinstance(output, tuple) else output)

        return hook

    def close(self):
        for h in self.handles:
            h.remove()


CITIES = ["Paris", "Stockholm", "New York", "London", "Bologna", "Rome", "Barcelona", "Madrid", "Copenhagen"]
CITY_PROMPT = "a photo from {}"  # app.py


def retrieval(f32, tokenizer) -> dict:
    """Reference float32 embeddings of every demo asset (PIL / OpenCV decoding, as app.py) and of
    their descriptions, the demo queries and the city prompts."""
    manifest = json.loads(fetch("manifest.json").read_text())
    images = [e["file"] for e in manifest["images"]]
    videos = [e["file"] for e in manifest["videos"]]
    descriptions = [e["description"] for e in manifest["images"] + manifest["videos"]]
    queries = manifest["queries"]
    cities = [CITY_PROMPT.format(c) for c in CITIES]
    keep, vproc = processor("keep_ratio", 448), processor("keep_ratio", 224)

    def texts(strings):
        tok = tokenizer(strings, padding=True, return_tensors="pt")
        return c(f32.get_text_features(tok.input_ids, tok.attention_mask))

    with torch.inference_mode():
        out = {
            "images": c(torch.cat([f32.get_image_features(keep(Image.open(fetch(f)).convert("RGB"))["pixel_values"])
                                   for f in images])),
            "videos": c(torch.cat([f32.get_video_features(
                [torch.stack([vproc(Image.fromarray(fr))["pixel_values"][0] for fr in read_frames(fetch(f))])])
                for f in videos])),
            "descriptions": texts(descriptions),
            "queries": texts(queries),
            "cities": texts(cities),
        }
    save_file(out, OUT / "retrieval.safetensors")
    return {"images": images, "videos": videos, "descriptions": descriptions, "queries": queries,
            "cities": cities, "classification_examples": manifest["classification_examples"]["images"]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    f32, bf16, tokenizer = load_models()
    index: dict = {"repo": REPO, "revision": REVISION, "assets_commit": ASSETS_COMMIT}

    # --- tokenizer ---------------------------------------------------------------------------
    index["tokenizer"] = [{"text": t, "ids": tokenizer(t).input_ids} for t in TEXTS + TOKENIZER_EXTRA]

    # --- text --------------------------------------------------------------------------------
    tok = tokenizer(TEXTS, padding=True, return_tensors="pt")
    with torch.inference_mode():
        text = {
            "input_ids": c(tok.input_ids.int()),
            "attention_mask": c(tok.attention_mask.int()),
            "text_embeds_f32": c(f32.get_text_features(tok.input_ids, tok.attention_mask)),
            "text_raw_f32": c(f32.get_text_features(tok.input_ids, tok.attention_mask, normalize=False)),
            "text_embeds_bf16": c(bf16.get_text_features(tok.input_ids, tok.attention_mask)),
        }
    save_file(text, OUT / "text.safetensors")
    index["texts"] = TEXTS

    # --- preprocessing -----------------------------------------------------------------------
    images = {
        "image_00": np.asarray(Image.open(fetch("images/image_00.jpg")).convert("RGB")),
        "image_05": np.asarray(Image.open(fetch("images/image_05.jpg")).convert("RGB")),
        "synthetic_small": synthetic_image(150, 200, 1),  # upscaled by keep_ratio 448
        "synthetic_square": synthetic_image(896, 896, 2),  # exact 2x / 4x area paths
        "synthetic_strip": synthetic_image(100, 1000, 3),  # one axis up, the other down
    }
    cases = [
        ("keep_ratio", 448),
        ("keep_ratio", 224),
        ("squash", 448),
        ("squash", 224),
        ("center_crop", 336),
    ]
    pre: dict[str, np.ndarray] = {}
    index["preprocess"] = []
    for name, rgb in images.items():
        pre[f"rgb.{name}"] = c(rgb)
        for transform, size in cases:
            pv = processor(transform, size)(Image.fromarray(rgb))["pixel_values"][0]
            key = f"pv.{name}.{transform}_{size}"
            pre[key] = hwc(pv)
            index["preprocess"].append({"image": name, "transform": transform, "size": size, "key": key})
    save_file(pre, OUT / "preprocess.safetensors")

    # --- image model -------------------------------------------------------------------------
    keep = processor("keep_ratio", 448)
    names = ["image_00", "image_05", "synthetic_small"]
    pvs = [keep(Image.fromarray(images[n]))["pixel_values"][0] for n in names]
    vm = f32.vision_model
    rec = Recorder({"ln_pre": vm.ln_pre, "layer0": vm.layers[0], "layer23": vm.layers[23],
                    "patch_merger": vm.patch_merger})
    with torch.inference_mode():
        x = f32.get_image_features(pvs)
        rec.close()
        img = {
            "image_embeds_f32": c(x),
            "image_embeds_bf16": c(bf16.get_image_features([p.bfloat16() for p in pvs])),
        }
    for i, p in enumerate(pvs):
        img[f"pixel_values.{i}"] = hwc(p)
    # Stages of the first image (hooks fire on the first group = first image's shape).
    for k, v in rec.out.items():
        img[f"stage.{k}"] = v
    # Dense batch path: two squash-224 images in one (B, 3, H, W) tensor.
    sq = processor("squash", 224)
    batch = sq([Image.fromarray(images[n]) for n in names[:2]], return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        img["batch.pixel_values"] = hwc(batch)
        img["batch.image_embeds_f32"] = c(f32.get_image_features(batch))
    save_file(img, OUT / "image.safetensors")
    index["image_names"] = names

    # --- video -------------------------------------------------------------------------------
    frames = read_frames(fetch("videos/video_02.mp4"))
    vproc = processor("keep_ratio", 224)
    clip = torch.stack([vproc(Image.fromarray(f))["pixel_values"][0] for f in frames])
    # Also through the uint8-tensor path the README documents for decoded frames.
    clip_t = torch.stack(vproc(torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2))["pixel_values"])
    assert torch.equal(clip, clip_t)
    short = torch.stack([vproc(Image.fromarray(synthetic_image(120, 160, 10 + i)))["pixel_values"][0]
                         for i in range(4)])
    rec = Recorder({"temporal": f32.temporal_encoder})
    with torch.inference_mode():
        vid = {
            "frames": c(np.stack(frames)),
            "pixel_values": hwc(clip),
            "video_embeds_f32": c(f32.get_video_features([clip])),
            "video_embeds_bf16": c(bf16.get_video_features([clip.bfloat16()])),
            "short.pixel_values": hwc(short),
            "short.video_embeds_f32": c(f32.get_video_features([short])),
        }
    rec.close()
    vid["stage.temporal"] = rec.out["temporal"]
    save_file(vid, OUT / "video.safetensors")

    # --- retrieval over the demo assets (end-to-end gate) --------------------------------------
    index["retrieval"] = retrieval(f32, tokenizer)

    index["logit_scale"] = float(f32.logit_scale.item())
    (OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    print(f"wrote fixtures to {OUT}")


if __name__ == "__main__":
    main()
