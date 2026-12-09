# Copyright 2026 the VLM-CC authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ccaug: online white-balance-cast augmentation for color-constancy training.

Instead of pre-rendering every augmented image to a 16-bit PNG on disk, a
training sample's image field can be a virtual spec:

    ccaug://{npy_path}?illum={r},{g},{b}

  - npy_path: float32 linear-RGB cache of the source image, produced by
    scripts/train/build_linear_cache.py (black-level correction, saturation
    clipping, color-chart masking, and short-side resize already applied).
  - illum: the residual illuminant direction (the color cast applied to the
    white-balanced image).
  - {base}.meta.json must sit next to the npy file:
    {"illum_gt": [r,g,b], "rgb_cam": [[...]x3], "camera": str}

mm_plugin synthesizes the cast sRGB image from the cache at training time, in
float32 end to end. This skips the uint16 quantization of an offline PNG
pipeline (per-pixel max |diff| vs. offline 16-bit PNGs is ~2e-5) and saves
terabytes of disk for large augmentation sweeps.
"""

import json
import os

import numpy as np

CCAUG_PREFIX = "ccaug://"


def is_ccaug_spec(image) -> bool:
    return isinstance(image, str) and image.startswith(CCAUG_PREFIX)


def linear_to_srgb(img: "np.ndarray", rgb_cam: "np.ndarray") -> "np.ndarray":
    """Linear camera RGB -> sRGB (CCM + gamma + /max)."""
    img = np.clip(img, 0.0, 1.0)
    original_shape = img.shape
    img_flat = img.reshape(-1, 3)
    img_corrected = np.dot(img_flat, rgb_cam.T)
    img_corrected = img_corrected.reshape(original_shape)
    img_corrected = np.clip(img_corrected, 0.0, 1.0)
    mask = img_corrected <= 0.0031308
    srgb = np.empty_like(img_corrected)
    srgb[mask] = 12.92 * img_corrected[mask]
    srgb[~mask] = 1.055 * np.power(img_corrected[~mask], 1 / 2.4) - 0.055
    srgb = srgb / np.max(srgb)
    return srgb


def synthesize_cast_srgb(img_lin: "np.ndarray", illum_theta: "np.ndarray",
                         illum_gt: "np.ndarray", rgb_cam: "np.ndarray") -> "np.ndarray":
    """Apply the residual cast illum_theta to a preprocessed linear image, then convert to sRGB."""
    illum_gain = illum_theta / illum_gt
    illum_gain = illum_gain / np.max(illum_gain)
    img_theta = img_lin * illum_gain
    img_theta = np.clip(img_theta, 0.0, 1.0)
    return linear_to_srgb(img_theta, rgb_cam)


def parse_spec(spec: str):
    body = spec[len(CCAUG_PREFIX):]
    npy_path, query = body.rsplit("?illum=", 1)
    illum = np.array([float(x) for x in query.split(",")], dtype=np.float64)
    return npy_path, illum


_META_CACHE: dict = {}


def load_source_meta(npy_path: str) -> dict:
    meta_path = os.path.splitext(npy_path)[0] + ".meta.json"
    meta = _META_CACHE.get(meta_path)
    if meta is None:
        with open(meta_path) as f:
            raw = json.load(f)
        meta = {
            "illum_gt": np.array(raw["illum_gt"], dtype=np.float64),
            "rgb_cam": np.array(raw["rgb_cam"], dtype=np.float64),
            "camera": raw.get("camera", ""),
        }
        _META_CACHE[meta_path] = meta
    return meta


def synthesize_from_spec(spec: str) -> "np.ndarray":
    """Synthesize a float32 sRGB [0,1] image (HWC) from a ccaug spec."""
    npy_path, illum_theta = parse_spec(spec)
    meta = load_source_meta(npy_path)
    img_lin = np.load(npy_path)
    srgb = synthesize_cast_srgb(img_lin, illum_theta, meta["illum_gt"], meta["rgb_cam"])
    return srgb.astype(np.float32)
