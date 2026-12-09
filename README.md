# VLM-CC: White-Balance First, Adjust Later

**Cross-Camera Color Constancy via Vision-Language Evaluation** (CVPR 2026)

[Shuwei Li](https://nothingiknow.github.io), [Lei Tan](https://stone96123.github.io), [Robby T. Tan](https://tanrobby.github.io/) · National University of Singapore

[![Paper](https://img.shields.io/badge/CVPR-2026-blue)](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_White-Balance_First_Adjust_Later_Cross-Camera_Color_Constancy_via_Vision-Language_Evaluation_CVPR_2026_paper.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2605.19613-b31b1b)](https://arxiv.org/abs/2605.19613)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

> 🔥 **New Work (AAAI 2027):** Check out our follow-up work [**CACM**](https://github.com/NothingIknow/CACM), accepted to **AAAI 2027**, which introduces a **camera-agnostic** framework for color constancy with stronger accuracy and efficiency!

---

## 1. 📖 Overview

Learning-based color constancy methods tend to overfit to the spectral response of the
**training camera**, so they generalize poorly to unseen sensors. VLM-CC reframes the problem
as **vision-language evaluation**: rather than regressing the illuminant RGB directly, a
vision-language model judges the dominant **color-cast direction** (Red / Green / Blue) of a
tentatively white-balanced image, and an iterative loop adjusts the illuminant estimate until
the residual cast vanishes, following the "white-balance first, adjust later" strategy.

```
predict direction → update illuminant → apply white balance → re-evaluate → … (until converged)
```

<p align="center">
  <img src="assets/demo/iterative_wb_intel_tau.gif" width="100%" alt="Iterative white-balancing visualization">
</p>
<p align="center"><em>Visualization of the iterative white-balancing process.</em></p>

This VLM-based, evaluation-driven formulation transfers across cameras, reaching or
surpassing prior cross-camera results on the standard benchmarks. The method is implemented as a
LoRA fine-tune on top of **Qwen2.5-VL** (or the lightweight **InternVL3.5-1B**), built on
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) with a 16-bit image-precision patch
(`src/llamafactory/data/mm_plugin.py`) that preserves RAW/sRGB precision through the pipeline.

> **Note.** The default pipeline is the **simplified variant** (without the color prior) for
> ease of reproduction; it already achieves accuracy close to the numbers reported in the
> paper. The full two-step architecture with **color priors** is available behind the
> `--use_color_prior` flag in both training and evaluation (see §6.3). The released adapters
> are trained without priors. The full VLM-CC (Qwen2.5-VL-7B) is
> computationally heavy, whereas the **lightweight InternVL3.5-1B variant requires only about
> 3.0 GB of GPU memory** (see [§5.3 Limited GPU memory](#53-limited-gpu-memory)).

## 2. 📊 Dataset

VLM-CC uses four standard color-constancy datasets: **NUS-8**, **Cube+**, **Inter-tau**, and
**Gehler** (ColorChecker). Models are trained in a **leave-one-out** (cross-dataset) protocol:
train on three datasets, evaluate zero-shot on the held-out one.


## 3. ⚙️ Requirements

- Python ≥ 3.9 (tested on 3.10)
- PyTorch with a matching CUDA toolkit (tested on PyTorch 2.8 / CUDA 12.x)
- GPU memory (peak, measured at inference):
  - **Qwen2.5-VL-7B**: ~17 GB (bfloat16) / ~34 GB (float32)
  - **InternVL3.5-1B**: ~3 GB (bfloat16), fits a single ≥ 4 GB GPU

  For limited GPU memory, see [§5.3 Limited GPU memory](#53-limited-gpu-memory).

```bash
cd VLM-CC
pip install -e .
pip install opencv-python   # required for the 16-bit image pipeline
```

`requirements.txt` pins the core dependencies (transformers, peft, scipy, opencv-python, etc.).

## 4. 🎯 Pretrained Models

The released LoRA adapters are named by their **training datasets and
backbone** (N = NUS-8, C = Cube+, I = Inter-tau, G = Gehler). Each is evaluated zero-shot on the
held-out benchmark.

| Eval benchmark | Adapter directory | Backbone | Base model |
|----------------|-------------------------------------|----------|-----------|
| Gehler | `nus-cube-inter_qwen2.5vl-7b/` | Qwen2.5-VL-7B | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Cube+  | `nus-gehler-inter_qwen2.5vl-7b/` | Qwen2.5-VL-7B | `Qwen/Qwen2.5-VL-7B-Instruct` |
| NUS-8  | `gehler-cube-inter_qwen2.5vl-7b/` | Qwen2.5-VL-7B | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Gehler (efficient) | `nus-cube-inter_internvl3.5-1b/` | InternVL3.5-1B | `OpenGVLab/InternVL3_5-1B-HF` |

The adapters are hosted on HuggingFace ([`PeanutBrain/vlm-cc`](https://huggingface.co/PeanutBrain/vlm-cc)),
not in git. Fetch them into `models/` after cloning:

```bash
pip install huggingface_hub
python scripts/download_models.py            # all adapters
# python scripts/download_models.py --adapter nus-cube-inter_internvl3.5-1b
```

> The **InternVL3.5-1B** adapter is a lightweight alternative for Gehler: a model **7× smaller**
> (**~3 GB** vs. ~17 GB of GPU memory in bfloat16) that remains close to the paper's reported
> accuracy. The LoRA is loaded separately via `--lora`; the `base_model_name_or_path` in
> `adapter_config.json` is **not** used automatically, so always match each adapter with the
> base model listed in the table.

## 5. 🚀 Usage

### 5.1 Quick demo

Run the iterative white balance on the two bundled sample images (no ground truth required):

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval/direction_iteration.py \
    --lora models/nus-cube-inter_qwen2.5vl-7b \
    --base Qwen/Qwen2.5-VL-7B-Instruct \
    --input assets/smoke_test \
    --output outputs/eval \
    --iters 0 \
    --save-inter --save-final
```

Each image's outputs are written under `outputs/eval/`: the prediction `results_<stem>.json`
(the resolved camera is in the `"camera"` field), the per-iteration white-balanced PNGs
(`--save-inter`), and the final corrected image (`--save-final`).

<details>
<summary><b>Full <code>direction_iteration.py</code> CLI flags</b></summary>

| Flag | Long form | Default | Description |
|------|-----------|---------|-------------|
| `-l` | `--lora` | *(required)* | LoRA directory |
| `-i` | `--input` | *(required)* | Image file or folder |
| `-o` | `--output` | `outputs/eval` | Output directory |
| `-b` | `--base` | `Qwen/Qwen2.5-VL-7B-Instruct` | Base VLM (HF id or local path) |
| `-m` | `--matrix` | `data/matrices.json` | CCM matrix file |
| `-t` | `--iters` | `0` | Max steps; `0` = converge |
| `--nogw` | `--no_gw_first` | gw **on** by default | Disable the gray-world first step |
| `--cam` | `--camera` | auto | Override camera type |
| `--dtype` | | `float32` | `float32` (~34 GB) or `bfloat16` (~17 GB) |
| `--save-inter` | | off | Save per-iteration PNGs |
| `--save-final` | | off | Save final smoothed PNG |
| | `--start_angle` / `--end_angle` / `--angle_reduction_factor` | `5` / `0.1` / `0.5` | Rotation schedule |
| | `--img_size` | `256` | Resize for the WB pipeline |
| | `--gehler_gt_mat` | `None` | Path to `gehler_gt_aligned.mat` for masking Gehler color checkers |
</details>

<details>
<summary><b>Camera-type detection</b></summary>

Each image needs a **camera type** for black/saturation calibration and the matching CCM in
`matrices.json`. By default the script auto-detects it from the file path and name, following the
standard naming convention of each dataset, so the bundled samples and the benchmark datasets
are handled automatically.

To override it (e.g. for your own images), pass `--cam <type>`. Valid values:
- **Gehler:** `canon1d`, `canon5d`
- **Cube+:** `Canon_EOS_550D`
- **NUS-8:** `Canon1DsMkIII`, `Canon600D`, `FujifilmXM1`, `NikonD5200`, `OlympusEPL6`, `PanasonicGX1`, `SamsungNX2000`, `SonyA57`
</details>


### 5.2 Evaluation

To evaluate a model on a full dataset, point `--input` at the image folder. For example, to run
the Qwen2.5-VL-7B Gehler adapter on the Gehler test set:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval/direction_iteration.py \
    --lora models/nus-cube-inter_qwen2.5vl-7b \
    --base Qwen/Qwen2.5-VL-7B-Instruct \
    --input /path/to/Gehler/test \
    --gehler_gt_mat /path/to/Gehler/gehler_gt_aligned.mat \
    --output outputs/eval/gehler \
    --img_size 512 --iters 30
```

Per-image predictions are written under `outputs/eval/gehler/`. The camera type (for
calibration and the CCM) is auto-detected from the filenames.

**Color prior (`--use_color_prior`).** For adapters trained on color-prior data (§6.3), add
`--use_color_prior` to run the full two-step architecture: a pretrained (no-adapter) copy of
the base model first lists color anchors in the scene (objects with known colors under neutral
light), the anchors are injected into the cast prompt, and they are re-extracted from the
current image every `--reflection_every` N cast predictions (default 5; `0` = extract once).
Prior extraction records are stored in each image's `results_*.json` (`prior_history`).
Note this loads a second copy of the base model (~2× GPU memory). The released adapters are
trained **without** priors — evaluate them without the flag.

### 5.3 Limited GPU memory

For a smaller GPU, use the **InternVL3.5-1B** model with **bfloat16** and a smaller
`--img_size`. This runs in **~3 GB** of GPU memory (fitting a ≥ 4 GB card), compared with
~17 GB for the Qwen2.5-VL-7B model, at only a small accuracy cost:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval/direction_iteration.py \
    --lora models/nus-cube-inter_internvl3.5-1b \
    --base OpenGVLab/InternVL3_5-1B-HF \
    --input assets/smoke_test --output outputs/eval \
    --dtype bfloat16 --img_size 256 --iters 30
```

Options that reduce memory usage, in order of impact: `--dtype bfloat16` (halves the 7B from
~34 GB to ~17 GB), the InternVL3.5-1B model (~3 GB), and a smaller `--img_size` (e.g. `256`).

## 6. 🏋️ Training

Training uses **online white-balance-cast augmentation** ("ccaug"): instead of pre-rendering
hundreds of thousands of augmented 16-bit PNGs to disk, each raw image is preprocessed **once**
into a float32 linear-RGB cache, and every augmented view is synthesized on the fly inside the
data pipeline (`src/llamafactory/data/ccaug.py`). A training sample's image field is a virtual
spec — `ccaug://{npy}?illum={r},{g},{b}` — that `mm_plugin` turns into a float32 sRGB image at
batch time. This keeps the full 16-bit-and-beyond precision end to end (fp32, `do_rescale=False`)
and saves terabytes of disk (the numerics match the offline 16-bit PNG pipeline to ~2e-5 per pixel,
the uint16 half-step quantization).

### 6.1 Build the linear cache (once per dataset)

```bash
python scripts/train/build_linear_cache.py --dataset nus8     --dataset_root /path/to/NUS-8     --out_root /path/to/ccaug_cache
python scripts/train/build_linear_cache.py --dataset cubeplus --dataset_root /path/to/Cube+     --out_root /path/to/ccaug_cache
python scripts/train/build_linear_cache.py --dataset intertau --dataset_root /path/to/inter-tau --out_root /path/to/ccaug_cache
```

This applies black-level correction, saturation clipping, color-chart masking, and a short-side
resize to 512, then stores `{image}.npy` (float32 linear RGB) plus `{image}.meta.json`
(GT illuminant, camera CCM). Expected raw-dataset layouts are documented in the script docstring
(`gehler` is also supported for other leave-one-out splits).

### 6.2 Build the training JSONs

```bash
python scripts/train/build_train_dataset.py --cache_dir /path/to/ccaug_cache/nus8     --name nus8_train
python scripts/train/build_train_dataset.py --cache_dir /path/to/ccaug_cache/cubeplus --name cubeplus_train
python scripts/train/build_train_dataset.py --cache_dir /path/to/ccaug_cache/intertau --name intertau_train
```

For every source image this samples one residual illuminant per angular error in the schedule
(0.1°–3.4° step 0.1, 3.5°–9.5° step 0.3, 10°–17.5° step 0.5 → 71 samples/image), labels it by the
dominant channel (Red/Green/Blue), and writes `data/{name}.json` with ccaug specs. The dataset is
registered in `data/dataset_info.json` automatically. The prompt is identical to the one used at
inference.

### 6.3 Optional: color priors (`--use_color_prior`)

The full two-step VLM-CC architecture additionally injects **color priors** — objects in the
scene whose color under neutral light is known (asphalt, foliage, paper, signage, …) — into the
cast-direction prompt. To train the prior variant, first extract priors for each cached source
image with the pretrained (no-adapter) base model:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train/extract_priors.py \
    --cache_dir /path/to/ccaug_cache/nus8 \
    --out_dir   /path/to/ccaug_cache/priors/nus8
# repeat for cubeplus / intertau; shard across GPUs with --shard/--num_shards
```

then build the training JSONs with the priors injected (the prompt is otherwise identical to
the baseline, so the prior block is the only difference between the two variants):

```bash
python scripts/train/build_train_dataset.py \
    --cache_dir /path/to/ccaug_cache/nus8 --name nus8_train_prior \
    --use_color_prior --prior_dir /path/to/ccaug_cache/priors/nus8
```

and point the `dataset:` line of the training YAML at the `*_prior` names (a commented line is
already in place). At evaluation time, pass `--use_color_prior` to
`scripts/eval/direction_iteration.py` (see §5.2) — a model trained **with** priors should be
evaluated **with** `--use_color_prior`, and vice versa.

### 6.4 Launch LoRA fine-tuning

```bash
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train configs/train/qwen2_5vl_7b_lora_direction.yaml
# lightweight: configs/train/internvl3_5_1b_lora_direction.yaml
```

The provided configs reproduce the paper's setup (LoRA rank 8 on all layers, lr 4e-4, cosine schedule,
2 epochs / effective batch 512 for Qwen2.5-VL-7B; 4 epochs / effective batch 800 for InternVL3.5-1B). After training,
point `--lora` of `scripts/eval/direction_iteration.py` at
`saves/.../lora/sft/checkpoint-<last>` to evaluate on the held-out benchmark (§5.2).

> **Precision notes.**
> - Keep `bf16: false`: training in fp32 is what preserves the high-bit-depth color signal —
>   bf16's 8-bit mantissa would quantize it away.
> - The cached images are 512×768 = 393,216 px < `image_max_pixels: 400000`, so the resize path
>   never triggers and the float32 data survives the whole pipeline. If you enlarge the source
>   cache or lower `image_max_pixels`, a triggered resize silently falls back to 8-bit.
> - If you enable the optional `tokenized_path` cache in the YAML, delete that directory whenever
>   you regenerate the training JSONs — otherwise the stale tokenized data is loaded silently.

## 7. 🙏 Acknowledgements

Built on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) (the training/inference
framework; the only modification is the 16-bit `mm_plugin` patch). We also thank the authors of
[CCMNet](https://github.com/DY112/CCMNet) for their work on cross-camera color constancy, which
inspired parts of this project. We thank the authors of the NUS-8, Cube+, Inter-tau, and Gehler
ColorChecker datasets.

## 8. 📚 Citation

```bibtex
@InProceedings{Li_2026_CVPR,
    author    = {Li, Shuwei and Tan, Lei and Tan, Robby T.},
    title     = {White-Balance First, Adjust Later: Cross-Camera Color Constancy via Vision-Language Evaluation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {1331-1341}
}
```

## 9. 📄 License

Apache-2.0, inherited from [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). The VLM-CC
additions (16-bit `mm_plugin` patch, direction/iteration eval, configs) are released under the
same license. See [LICENSE](LICENSE).
