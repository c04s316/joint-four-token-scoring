# Joint Four-Token Scoring for Low-Rate Visual Token Transmission

This repository contains the FlexTok experiments for *Joint Four-Token Scoring for Low-Rate Visual Token Transmission*. The sender selects visual-token positions under a bit and decoder-query budget. A frozen FlexTok receiver reconstructs the image using the values and positions in the transmitted packet.

For the cross-dataset study, follow the [unified DIV2K and CLIC experiment guide](unified_study/README.md). It covers fixed numerical settings, multiple seeds, matched-query prefix exchanges, group sizes 1/2/4/8, the MSE control, and standalone latency measurements. The [sampling and measurement protocol](unified_study/PROTOCOL.md) gives the design and packet accounting.

The instructions below reproduce the earlier four-policy CLIC evaluation and its 9-query prefix-swap control. Supply the images and retrieve the public model weights during setup. The programs write packets, logs and figures to local output directories. The original DIV2K spatial-selector implementation follows a separate code path.

**中文速览**　统一复验使用相同的 FlexTok 接收端和评分器比较 DIV2K 与 CLIC。分组、不同搜索预算、多随机种子及发送耗时的运行与核查命令见[统一实验说明](unified_study/README.md)。下列步骤对应早期 CLIC 四策略实验。仓库提供代码和运行文档，图像和权重在本地准备。

## What the four policies do

| Policy in the code | How the sender chooses a packet |
| --- | --- |
| `Joint8` | Starts with the first eight registers. At each step, it scores up to eight candidate quartets by reconstructing with all four tokens added together. |
| `Additive8` | Uses the same proposal rule and width. It scores each token in a candidate quartet individually, sums the four gains, and adds the highest-scoring quartet. |
| `Prefix` | Sends the longest official FlexTok prefix that fits the packet. Prefix positions are implicit, so the packet can carry four more registers than a sparse packet at these budgets. |
| `PrefixLocal9` | Scores nine complete packets independently at each rate. Its candidates are the native prefix, a shorter prefix with explicit positions, six one-quartet swaps and one two-quartet swap. It sends the lowest-loss candidate. The native prefix wins an exact tie for the minimum. |

Every policy uses exactly **112, 136 or 160 bytes per image** (896, 1088 or 1280 bits), including header, token values, position information and CRC. At those rates, sparse packets carry 40, 52 or 64 registers. Native prefixes carry 44, 56 or 68.

## 1. Set up the environment

The reference environment used Python 3.11, PyTorch 2.7.1 with CUDA 12.8, and an NVIDIA RTX 3060 with 12 GB of memory. Full evaluation uses a CUDA GPU with BF16 support. Run the commands from the repository root.

```sh
git clone https://github.com/c04s316/joint-four-token-scoring.git
cd joint-four-token-scoring
```

Create and activate a virtual environment using either Windows PowerShell or a POSIX shell.

| Shell | Create | Activate |
| --- | --- | --- |
| Windows PowerShell | `py -3.11 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| Bash or Zsh | `python3.11 -m venv .venv` | `source .venv/bin/activate` |

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
git clone https://github.com/apple-aiml-research/ml-flextok.git runtime/ml-flextok
git -C runtime/ml-flextok checkout --detach 742f53d7135391069a94d65b897705fa1252c97c
python prepare_inputs.py models
python runtime/check_public_models.py
```

The model preparation command retrieves the pinned FlexTok and CLIP checkpoints and the AlexNet backbone used by LPIPS. The final check verifies checkpoint hashes, runs a small reconstruction, and writes `runtime/public_model_smoke.json`. Keep this file for the second session. [FlexTok checkpoint](https://huggingface.co/EPFL-VILAB/flextok_d12_d12_in1k/tree/fe24b9794f32cc5c002781d25dd81a7768bed71c) · [CLIP checkpoint](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268)

## 2. Prepare the images

1. Extract the **41 original PNGs** from the CLIC 2020 Professional validation release directly into `inputs/images/`. Keep their original filenames. [CLIC Professional validation ZIP](https://downloads.compression.cc/clic2020_professional_valid.zip)
2. Put a separate warm-up image at `inputs/warmup.png`. Both sessions use the same file. The paper used `0145.png` from the DIV2K high-resolution training set. Keep the warm-up outside `inputs/images/` so it is excluded from the evaluation manifest. [DIV2K training images](https://data.vision.ee.ethz.ch/cvl/DIV2K/)
3. Build the manifest. The command records each filename stem, path and SHA-256 digest.

```sh
python prepare_inputs.py manifest inputs/images inputs/manifest.csv
```

## 3. Check the decoder before the full run

```sh
python evaluate_flextok.py inputs/manifest.csv runs/smoke --precision bf16 --cuda-graph --warm-image inputs/warmup.png --smoke-only
```

A successful check writes `runs/smoke/warmup.json` and exits before the image loop. It checks prefix and sparse-packet replay and compares CUDA Graph decoding against eager decoding. Use a separate directory for the full experiment.

## 4. Run and audit both sessions

**Session 1 — joint scoring, additive scoring and native prefix.** The strict audit verifies the emitted packets, recorded selection trajectories and endpoint measurements. Its `summary.json` is an input to Session 2.

```sh
python evaluate_flextok.py inputs/manifest.csv runs/base --precision bf16 --cuda-graph --trace-steps --warm-image inputs/warmup.png
python audit_endpoints.py inputs/manifest.csv runs/base/endpoints.csv runs/base/summary.json --packet-root runs/base --strict
```

**Session 2 — prefix swaps with a same-session native-prefix timing control.** Use the same manifest, GPU and software environment. The evaluator checks the first session's fingerprints and replays the native prefix before accepting the comparison.

```sh
python evaluate_prefix_local9.py inputs/manifest.csv runs/base runs/local --warm-image inputs/warmup.png
python audit_prefix_local9.py inputs/manifest.csv runs/base runs/local runs/local/summary.json
```

A complete evaluation produces 369 image–rate–policy records in `runs/base/endpoints.csv` and 123 in `runs/local/endpoints.csv`. The second audit checks all 1,107 local candidate packets and their 123 winners. The native-prefix timing control is recorded in the local rows. To resume an interrupted run, repeat the same command with the same directory and settings. Use fresh directories for a new comparison.

## 5. Generate the table and reconstruction figure

```sh
python render_external_table.py runs/base/summary.json runs/table.tex --followup runs/local/summary.json
python render_prefix_swap_examples.py --run runs/base --local runs/local --manifest inputs/manifest.csv --pdf runs/examples.pdf --selection runs/examples.csv
```

`runs/table.tex` contains the four-policy table. `runs/examples.pdf` compares the four reconstructions at 1088 bits on the same three images. The figure script ranks images by additive-minus-joint loss and selects ranks 5, 21 and 37. `runs/examples.csv` records the selection.

## How to read the measurements

- **Quality.** All policies use one 256 × 256 center crop per image and the same decoder noise seed. The selection loss is `0.35 × LPIPS + 0.20 × (1 − MS-SSIM) + 0.20 × mean(ΔE00) / 25 + 0.25 × (1 − CLIP cosine)`. Lower loss and higher RGB PSNR indicate better reconstruction. PSNR is evaluated separately from the selection objective.
- **Uncertainty.** The audit pairs policies on the same source image at each rate. The reported 95% intervals use 20,000 bootstrap resamples of the 41 images.
- **Timing.** `sender_s` runs from a decoded RGB image to a serialized packet and includes preprocessing, encoding, search and packing. `receiver_s` covers packet validation, unpacking and reconstruction. Compare `PrefixLocal9` with `calibration_prefix_sender_s` in the same row for a same-session timing comparison. The published table uses the first session for Joint8/Additive8 and the second for Prefix/PrefixLocal9. Hardware load can differ across sessions.

## Implementation and license

Start with the [main evaluator](evaluate_flextok.py) for the group-scoring loop, the [prefix-swap evaluator](evaluate_prefix_local9.py) for the nine-candidate policy, and the [packet codec](packet_format.py) for the byte layout. The [quality metrics](frozen_metrics.py) and [four-policy audit](audit_prefix_local9.py) define the endpoint scores and paired comparisons.

The source code in this repository is released under the [MIT License](LICENSE). Upstream code, model checkpoints and image collections have their own terms.
