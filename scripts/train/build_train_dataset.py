#!/usr/bin/env python3
"""Build a ccaug training JSON from a linear cache directory.

For every cached source image ({base_id}.npy + {base_id}.meta.json, see
build_linear_cache.py), sample one residual illuminant per angular error in the
theta schedule (Rodrigues rotation of the white point around a random
perpendicular axis), and emit one training record per sample:

  - image: a virtual spec "ccaug://{npy}?illum={r},{g},{b}" — the cast image is
    synthesized online during training, no PNG is written to disk;
  - label: the dominant channel of the residual illuminant ("Red." / "Green." / "Blue.");
  - prompt: the same direction prompt used at inference (scripts/eval/direction_iteration.py).

Samples with theta < 0.1 degrees are dropped (no perceivable cast to judge).
The dataset is also registered in data/dataset_info.json so that it can be
referenced by name from a training YAML.

With --use_color_prior, each source image's extracted color priors (see
extract_priors.py) are injected into the prompt as a **Color priors** block —
the prompt is otherwise identical to the baseline, so the prior information is
the only variable between the two dataset variants.

Usage:
  python scripts/train/build_train_dataset.py \
      --cache_dir /path/to/ccaug_cache/nus8 --name nus8_train
  # color-prior variant (requires extract_priors.py output):
  python scripts/train/build_train_dataset.py \
      --cache_dir /path/to/ccaug_cache/nus8 --name nus8_train_prior \
      --use_color_prior --prior_dir /path/to/ccaug_cache/priors/nus8
"""

import argparse
import glob
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

VLM_CC_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = VLM_CC_ROOT / "data"
sys.path.insert(0, str(VLM_CC_ROOT / "scripts" / "common"))

from color_prior import build_prior_prompt

# Must stay identical to PROMPT in scripts/eval/direction_iteration.py:
# the model is trained and evaluated with the same instruction.
PROMPT = """**Task** Look at the attached image and decide which primary colour channel-Red, Green, or Blue-dominates the illuminant.
**Private reasoning steps**
1. **Locate neutral references** Mentally pick up to three regions that should be colour-neutral (e.g., grey concrete, white clouds, metal railings). Avoid vividly coloured or saturated areas, deep shadows, and highlights.
2. **Compare channel strengths** For each selected region, judge the average R, G, B intensities and note which channel appears strongest.
3. **Aggregate** Combine evidence across the chosen regions to identify the single channel with the consistently highest relative intensity.
4. **Think silently** Keep all deliberation internal; do **not** reveal your reasoning.

**Answer format** Reply with exactly one of the tokens below (including the period) and nothing else:
- Red.
- Green.
- Blue."""

# Angular-error schedule (degrees): dense near zero, sparser toward large casts.
# 0.1-3.4 step 0.1, 3.5-9.5 step 0.3, 10-17.5 step 0.5 -> 71 samples per image.
PART1 = [i / 10 for i in range(0, 35)]
PART2 = [3.5 + i * 0.3 for i in range(int((10 - 3.5) / 0.3))]
PART3 = [10 + i * 0.5 for i in range(int((18 - 10) / 0.5))]
THETAS_DEFAULT = PART1 + PART2 + PART3

MIN_THETA = 0.1  # below this the cast is not judgeable; sample is dropped


def to_unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def rodrigues_rotate(v: np.ndarray, k: np.ndarray, theta: float) -> np.ndarray:
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    return v * cos_t + np.cross(k, v) * sin_t + k * np.dot(k, v) * (1 - cos_t)


def sample_illum_at_angle(theta_deg: float) -> np.ndarray:
    """Sample a residual illuminant at angular error theta from white [1,1,1]."""
    white = to_unit(np.array([1.0, 1.0, 1.0], dtype=np.float32))
    while True:
        rand = np.random.randn(3).astype(np.float32)
        k = np.cross(white, rand)
        if np.linalg.norm(k) > 1e-6:
            break
    k = to_unit(k)
    cand = to_unit(rodrigues_rotate(white, k, math.radians(theta_deg)))
    return cand * math.sqrt(3.0)  # keep the norm of [1,1,1], as in the offline pipeline


def angular_error(u: np.ndarray, v: np.ndarray) -> float:
    cos = np.clip(float(np.dot(to_unit(u), to_unit(v))), -1.0, 1.0)
    return math.degrees(math.acos(cos))


def dominant_label(illum) -> str:
    r, g, b = illum
    if r > g and r >= b:
        return "Red."
    if b > g and b >= r:
        return "Blue."
    return "Green."


def encode_spec(npy_path: str, illum) -> str:
    r, g, b = (float(x) for x in illum)
    return f"ccaug://{npy_path}?illum={r:.6f},{g:.6f},{b:.6f}"


def register_dataset(name: str, file_name: str):
    info_path = DATA_DIR / "dataset_info.json"
    info = json.load(open(info_path)) if info_path.exists() else {}
    info[name] = {
        "file_name": file_name,
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "images": "images"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"registered '{name}' in {info_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache_dir", required=True,
                    help="Linear cache directory produced by build_linear_cache.py")
    ap.add_argument("--name", required=True,
                    help="Dataset name, e.g. nus8_train; JSON goes to data/{name}.json")
    ap.add_argument("--thetas", type=float, nargs="+", default=THETAS_DEFAULT,
                    help="Angular-error schedule in degrees")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--use_color_prior", action="store_true",
                    help="Inject each source image's color priors into the prompt")
    ap.add_argument("--prior_dir", default=None,
                    help="Directory of {base_id}.json prior files from extract_priors.py "
                         "(required with --use_color_prior)")
    args = ap.parse_args()

    if args.use_color_prior and not args.prior_dir:
        ap.error("--use_color_prior requires --prior_dir")

    random.seed(args.seed)
    np.random.seed(args.seed)

    white = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    npy_files = sorted(glob.glob(os.path.join(args.cache_dir, "*.npy")))
    if not npy_files:
        raise SystemExit(f"No .npy files in {args.cache_dir} — run build_linear_cache.py first.")

    records = []
    n_weak_prior = 0
    for npy_path in npy_files:
        npy_path = os.path.abspath(npy_path)
        base_id = os.path.splitext(os.path.basename(npy_path))[0]

        if args.use_color_prior:
            priors = []
            prior_path = os.path.join(args.prior_dir, f"{base_id}.json")
            if os.path.exists(prior_path):
                with open(prior_path) as f:
                    priors = json.load(f).get("priors", [])
            if len(priors) < 2:
                n_weak_prior += 1
            user_prompt = build_prior_prompt(priors)
        else:
            user_prompt = "<image>\n" + PROMPT

        for theta in args.thetas:
            illum_theta = sample_illum_at_angle(theta)
            if angular_error(illum_theta, white) < MIN_THETA:
                continue
            illum_theta = illum_theta / np.linalg.norm(illum_theta)
            illum_theta = illum_theta.round(6)
            records.append({
                "id": base_id,
                "messages": [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": dominant_label(illum_theta)},
                ],
                "images": [encode_spec(npy_path, illum_theta)],
            })

    out_path = DATA_DIR / f"{args.name}.json"
    with open(out_path, "w") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    labels = Counter(r["messages"][1]["content"] for r in records)
    print(f"{len(records)} records from {len(npy_files)} source images -> {out_path}")
    print(f"label distribution: {dict(labels)}")
    if args.use_color_prior:
        print(f"sources with fewer than 2 parsed priors (fallback line used): {n_weak_prior}")
    register_dataset(args.name, f"{args.name}.json")


if __name__ == "__main__":
    main()
