#!/usr/bin/env python3
"""Extract color priors from the training cache with a pretrained (no-adapter) VLM.

For every source image in a linear cache directory (see build_linear_cache.py):
  {base_id}.npy -> Gray-World illuminant estimate -> white balance -> sRGB (float32)
  -> the pretrained VLM lists 2-6 reliable color anchors
     {object, location, expected color, reason}
  -> saved to {out_dir}/{base_id}.json

These priors are then injected into the training prompt by
build_train_dataset.py --use_color_prior. Only needed for the color-prior
variant; the baseline pipeline skips this step entirely.

Usage:
  CUDA_VISIBLE_DEVICES=0 python scripts/train/extract_priors.py \
      --cache_dir /path/to/ccaug_cache/nus8 \
      --out_dir   /path/to/ccaug_cache/priors/nus8
  # shard across GPUs: --shard 0 --num_shards 2
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

VLM_CC_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(VLM_CC_ROOT / "src"))
sys.path.insert(0, str(VLM_CC_ROOT / "scripts" / "common"))

from color_prior import PRIOR_EXTRACTION_PROMPT, parse_priors
from llamafactory.chat import ChatModel
from llamafactory.data.ccaug import linear_to_srgb, load_source_meta

DEFAULT_MODEL = "OpenGVLab/InternVL3_5-1B-HF"


def gray_world_illum(img_lin: np.ndarray) -> np.ndarray:
    mean_rgb = np.mean(img_lin, axis=(0, 1))
    return mean_rgb / np.linalg.norm(mean_rgb)


def white_balance_srgb(img_lin: np.ndarray, illum: np.ndarray, rgb_cam: np.ndarray) -> np.ndarray:
    illum_gain = illum / illum[1]
    img_corrected = img_lin / illum_gain
    img_corrected = img_corrected / (np.max(img_corrected) + 1e-9)
    return linear_to_srgb(img_corrected, rgb_cam)


def gw_srgb_pil(npy_path: str) -> Image.Image:
    """Gray-World white-balanced sRGB view of a cached image, float32 precision preserved."""
    img_lin = np.load(npy_path)
    meta = load_source_meta(npy_path)
    gw = gray_world_illum(img_lin)
    srgb = white_balance_srgb(img_lin, gw, meta["rgb_cam"]).astype(np.float32)
    srgb = np.clip(srgb, 0.0, 1.0)
    pil = Image.fromarray((srgb * 255).astype(np.uint8))
    pil._float32_data = srgb
    return pil


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache_dir", required=True,
                    help="Linear cache directory produced by build_linear_cache.py")
    ap.add_argument("--out_dir", required=True, help="Where {base_id}.json prior files go")
    ap.add_argument("--model_path", default=DEFAULT_MODEL,
                    help="Pretrained VLM (no adapter) used to extract priors")
    ap.add_argument("--template", default=None,
                    help="Chat template; inferred from --model_path if omitted")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--max_retries", type=int, default=2,
                    help="Re-query if fewer than 2 priors were parsed")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    npy_files = sorted(glob.glob(os.path.join(args.cache_dir, "*.npy")))
    npy_files = npy_files[args.shard::args.num_shards]
    todo = [p for p in npy_files
            if not os.path.exists(os.path.join(args.out_dir, os.path.splitext(os.path.basename(p))[0] + ".json"))]
    print(f"shard {args.shard}/{args.num_shards}: {len(todo)}/{len(npy_files)} to do")
    if not todo:
        return

    template = args.template or ("intern_vl" if "intern" in args.model_path.lower() else "qwen2_vl")
    chat_model = ChatModel({
        "model_name_or_path": args.model_path,
        "template": template,
        "infer_backend": "huggingface",
        "infer_dtype": "float32",
        "trust_remote_code": True,
        "max_new_tokens": 512,
        "temperature": 0.000001,
        "top_p": 0.9,
    })

    n_fail = 0
    for i, npy_path in enumerate(todo):
        base_id = os.path.splitext(os.path.basename(npy_path))[0]
        out_path = os.path.join(args.out_dir, base_id + ".json")
        try:
            image = gw_srgb_pil(npy_path)
            priors, response = [], ""
            for _ in range(args.max_retries + 1):
                messages = [{"role": "user", "content": PRIOR_EXTRACTION_PROMPT}]
                response = chat_model.chat(messages, images=[image])[0].response_text.strip()
                priors = parse_priors(response)
                if len(priors) >= 2:
                    break
            if len(priors) < 2:
                n_fail += 1
            with open(out_path, "w") as f:
                json.dump({"base_id": base_id, "priors": priors, "raw_response": response}, f,
                          ensure_ascii=False, indent=1)
        except Exception as e:
            print(f"ERROR {base_id}: {e}")
            n_fail += 1
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(todo)} (fail={n_fail})")
    print(f"done. total={len(todo)} fail={n_fail}")


if __name__ == "__main__":
    main()
