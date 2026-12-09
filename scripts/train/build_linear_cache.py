#!/usr/bin/env python3
"""Build the float32 linear-RGB cache used by ccaug online augmentation.

For every source image of a training dataset (NUS-8 / Cube+ / Inter-tau / Gehler):
  read the linear image -> black-level correction / saturation clipping /
  color-chart masking / short-side resize to 512 -> save
  {base_id}.npy (float32 linear RGB) + {base_id}.meta.json (illum_gt, rgb_cam, camera).

This is a one-time step; training then synthesizes every augmented view online
from this cache (see src/llamafactory/data/ccaug.py), so no augmented PNGs are
ever written to disk.

Expected dataset layouts (--dataset_root):
  nus8:     {root}/{cam}_PNG/*.PNG and {root}/{cam}_gt.mat        (8 NUS-8 cameras)
  cubeplus: {root}/png_file/*.PNG and {root}/gt_file/ground_truth.mat
  intertau: {root}/tiff/{cam}/{subdir}/*.tiff with a matching *.wp file per image
  gehler:   {root}/png/*.png and {root}/gehler_gt_aligned.mat
            (fields: filenames, gt_illum, cc_coords as ratio coordinates)

Usage:
  python scripts/train/build_linear_cache.py --dataset nus8 \
      --dataset_root /path/to/NUS-8 --out_root /path/to/ccaug_cache
"""

import argparse
import json
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import scipy.io

VLM_CC_ROOT = Path(__file__).resolve().parents[2]
MATRIX_FILE = VLM_CC_ROOT / "data" / "matrices.json"
TARGET_SIZE = 512

NUS8_CAMERAS = ["Canon1DsMkIII", "Canon600D", "FujifilmXM1", "NikonD5200",
                "OlympusEPL6", "PanasonicGX1", "SamsungNX2000", "SonyA57"]
INTERTAU_CAMERAS = ["Canon_5DSR", "Nikon_D810"]
INTERTAU_SUBDIRS = ["field_1_cameras", "field_3_cameras", "lab_printouts", "lab_realscene"]
GEHLER_BLACK_LEVEL = {"canon1d": 0.0, "canon5d": 128.0}


def compute_rgb_cam(camera_name: str) -> np.ndarray:
    """cam -> sRGB color-correction matrix, identical to the eval pipeline."""
    with open(MATRIX_FILE) as f:
        matrices = json.load(f)
    cam_xyz = np.array(matrices[camera_name])
    xyz_rgb = np.array(matrices["xyz_rgb"])
    cam_rgb = cam_xyz @ xyz_rgb
    cam_rgb_norm = cam_rgb / cam_rgb.sum(axis=1, keepdims=True)
    return np.linalg.inv(cam_rgb_norm)


def _resize_short_side(img: np.ndarray, target_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h < w:
        new_h, new_w = target_size, int(w * target_size / h)
    else:
        new_w, new_h = target_size, int(h * target_size / w)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def read_linear(path: str, black_level, saturation_level, cc_coords,
                target_size: int = TARGET_SIZE) -> np.ndarray:
    """Read a linear PNG/TIFF: black level, saturation clip, chart mask, resize."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float32)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img -= black_level
    img /= 65535.0
    img = np.clip(img, 0, saturation_level)
    img /= np.max(img) + 1e-9
    if cc_coords is not None:
        if all(float(c) <= 1.0 for c in cc_coords):  # ratio coordinates
            h, w = img.shape[:2]
            y0, y1, x0, x1 = [int(float(c) * dim) for c, dim in zip(cc_coords, (h, h, w, w))]
        else:
            y0, y1, x0, x1 = map(int, cc_coords)
        img[y0:y1, x0:x1, :] = 0.0
    return _resize_short_side(img, target_size)


def save_one(out_dir: str, base_id: str, img_lin: np.ndarray, illum_gt: np.ndarray,
             rgb_cam: np.ndarray, camera: str):
    np.save(os.path.join(out_dir, f"{base_id}.npy"), img_lin.astype(np.float32))
    with open(os.path.join(out_dir, f"{base_id}.meta.json"), "w") as f:
        json.dump({
            "illum_gt": [float(x) for x in illum_gt],
            "rgb_cam": [[float(x) for x in row] for row in rgb_cam],
            "camera": camera,
        }, f)


# ------------------------------ NUS-8 ------------------------------ #

def _nus8_worker(job, out_dir):
    cam, idx4, mat_path, src = job
    base_id = f"{cam}_{idx4}"
    if os.path.exists(os.path.join(out_dir, f"{base_id}.meta.json")):
        return base_id, "skip"
    mat = scipy.io.loadmat(mat_path)
    idx = int(idx4) - 1
    darkness = mat["darkness_level"].squeeze()
    saturation = mat["saturation_level"].squeeze()
    illum_gt = mat["groundtruth_illuminants"][idx].astype(np.float32)
    cc = mat["CC_coords"][idx]
    img_lin = read_linear(src, darkness, saturation, cc)
    save_one(out_dir, base_id, img_lin, illum_gt, compute_rgb_cam(cam), cam)
    return base_id, "ok"


def build_nus8(root: str, out_dir: str, workers: int):
    jobs = []
    for cam in NUS8_CAMERAS:
        mat_path = os.path.join(root, f"{cam}_gt.mat")
        for p in sorted(Path(root, f"{cam}_PNG").glob("*.PNG")):
            jobs.append((cam, p.stem[-4:], mat_path, str(p)))
    run_jobs(_nus8_worker, jobs, out_dir, workers)


# ------------------------------ Cube+ ------------------------------ #

CUBEPLUS_BLACK = 2048.0
CUBEPLUS_SAT = 1.0
CUBEPLUS_CC_RATIO = (0.6, 1.0, 28 / 37.5, 1.0)  # SpyderCube region (bottom-right)

_CUBE_GT = None


def _cube_gt(root: str):
    global _CUBE_GT
    if _CUBE_GT is None:
        mat = scipy.io.loadmat(os.path.join(root, "gt_file", "ground_truth.mat"))
        filenames = mat["filenames"].flatten()
        mapping = {}
        for i, fn in enumerate(filenames):
            fn = fn[0] if isinstance(fn, np.ndarray) else str(fn)
            mapping[str(fn)] = mat["gt"][i].astype(np.float32)
        _CUBE_GT = mapping
    return _CUBE_GT


def _cubeplus_worker(job, out_dir, root):
    png_path = job
    base_id = Path(png_path).stem
    if os.path.exists(os.path.join(out_dir, f"{base_id}.meta.json")):
        return base_id, "skip"
    illum_gt = _cube_gt(root).get(Path(png_path).name)
    if illum_gt is None:
        return base_id, "no_gt"
    img_lin = read_linear(str(png_path), CUBEPLUS_BLACK, CUBEPLUS_SAT, CUBEPLUS_CC_RATIO)
    save_one(out_dir, base_id, img_lin, illum_gt, compute_rgb_cam("Canon_EOS_550D"), "Canon_EOS_550D")
    return base_id, "ok"


def build_cubeplus(root: str, out_dir: str, workers: int):
    jobs = sorted(str(p) for p in Path(root, "png_file").glob("*.PNG"))
    run_jobs(partial(_cubeplus_worker, root=root), jobs, out_dir, workers)


# ------------------------------ Inter-tau ------------------------------ #

def _intertau_worker(job, out_dir):
    cam, tiff_path, wp_path = job
    base_id = f"{cam}_{Path(tiff_path).stem}"
    if os.path.exists(os.path.join(out_dir, f"{base_id}.meta.json")):
        return base_id, "skip"
    with open(wp_path) as f:
        illum_gt = np.array([float(x) for x in f.readline().strip().split()], dtype=np.float32)
    img_lin = read_linear(str(tiff_path), 0.0, 1.0, None)
    save_one(out_dir, base_id, img_lin, illum_gt, compute_rgb_cam(cam), cam)
    return base_id, "ok"


def build_intertau(root: str, out_dir: str, workers: int):
    jobs = []
    for cam in INTERTAU_CAMERAS:
        for subdir in INTERTAU_SUBDIRS:
            d = Path(root, "tiff", cam, subdir)
            if not d.exists():
                continue
            for tiff in sorted(d.glob("*.tiff")):
                wp = tiff.with_suffix(".wp")
                if wp.exists():
                    jobs.append((cam, str(tiff), str(wp)))
    run_jobs(_intertau_worker, jobs, out_dir, workers)


# ------------------------------ Gehler ------------------------------ #

def _gehler_camera(stem: str) -> str:
    if stem.startswith("IMG_"):
        return "canon5d"
    return "canon1d"


_GEHLER_GT = None


def _gehler_gt(root: str):
    global _GEHLER_GT
    if _GEHLER_GT is None:
        mat = scipy.io.loadmat(os.path.join(root, "gehler_gt_aligned.mat"))
        filenames = [str(fn[0] if isinstance(fn, np.ndarray) else fn) for fn in mat["filenames"].flatten()]
        _GEHLER_GT = {
            fn: (mat["gt_illum"][i].astype(np.float32), mat["cc_coords"][i])
            for i, fn in enumerate(filenames)
        }
    return _GEHLER_GT


def _gehler_worker(job, out_dir, root):
    png_path = job
    base_id = Path(png_path).stem
    if os.path.exists(os.path.join(out_dir, f"{base_id}.meta.json")):
        return base_id, "skip"
    entry = _gehler_gt(root).get(Path(png_path).name) or _gehler_gt(root).get(base_id)
    if entry is None:
        return base_id, "no_gt"
    illum_gt, cc_coords = entry
    camera = _gehler_camera(base_id)
    img_lin = read_linear(str(png_path), GEHLER_BLACK_LEVEL[camera], 1.0, cc_coords)
    save_one(out_dir, base_id, img_lin, illum_gt, compute_rgb_cam(camera), camera)
    return base_id, "ok"


def build_gehler(root: str, out_dir: str, workers: int):
    png_dir = Path(root, "png")
    jobs = sorted(str(p) for p in list(png_dir.glob("*.png")) + list(png_dir.glob("*.PNG")))
    run_jobs(partial(_gehler_worker, root=root), jobs, out_dir, workers)


# ------------------------------ driver ------------------------------ #

def run_jobs(worker, jobs, out_dir, workers):
    if not jobs:
        sys.exit("No source images found — check --dataset_root layout (see module docstring).")
    os.makedirs(out_dir, exist_ok=True)
    done = 0
    with Pool(workers) as pool:
        for base_id, status in pool.imap_unordered(partial(worker, out_dir=out_dir), jobs, chunksize=4):
            done += 1
            if status not in ("ok", "skip"):
                print(f"WARN {base_id}: {status}")
            if done % 200 == 0:
                print(f"{done}/{len(jobs)}")
    print(f"done: {done}/{len(jobs)} -> {out_dir}")


BUILDERS = {
    "nus8": build_nus8,
    "cubeplus": build_cubeplus,
    "intertau": build_intertau,
    "gehler": build_gehler,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(BUILDERS))
    ap.add_argument("--dataset_root", required=True, help="Root folder of the raw dataset")
    ap.add_argument("--out_root", required=True, help="Cache root; files go to {out_root}/{dataset}/")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out_dir = os.path.join(args.out_root, args.dataset)
    BUILDERS[args.dataset](args.dataset_root, out_dir, args.workers)
