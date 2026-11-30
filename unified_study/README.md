# Reproduce the unified FlexTok study

The scripts in this directory compare greedy quartet growth, local prefix refinement and an official prefix under common encoding, decoding and scoring settings on DIV2K and CLIC. They also test numerical precision, group size, objective choice and sender latency. For GPU reproduction, run the commands from the code repository root, with `unified_study/` beside `evaluate_flextok.py` and `runtime/`. For CPU re-analysis of the paper's supplement, go directly to section 4.

## 1. Prepare the runtime and inputs

Use Python 3.11, a BF16-capable CUDA GPU, the pinned FlexTok d12–d12 model, and the dependencies from the repository. The reference machine has an RTX 3060 with 12 GB of VRAM. In an activated virtual environment, the model setup from the repository root is:

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install matplotlib
git clone https://github.com/apple-aiml-research/ml-flextok.git runtime/ml-flextok
git -C runtime/ml-flextok checkout --detach 742f53d7135391069a94d65b897705fa1252c97c
python prepare_inputs.py models
python runtime/check_public_models.py
python unified_study/test_mask_packet.py
```

The model preparation command fetches the pinned FlexTok and CLIP checkpoints and the AlexNet backbone for LPIPS. If you have already prepared the repository runtime, reuse it. The last command tests the group-size packet codec on CPU.

Supply two flat directories containing the original lowercase `.png` files with their original stems. `--div` takes the **100 official DIV2K validation images** `0801.png` through `0900.png`. `--clic` takes the **41 CLIC 2020 Professional validation images**. Both arguments point directly to the directory containing the images. The unified run generates its own manifest. [DIV2K images](https://data.vision.ee.ethz.ch/cvl/DIV2K/) · [CLIC Professional validation archive](https://downloads.compression.cc/clic2020_professional_valid.zip)

## 2. Know which images, seeds and budgets are compared

The manifest orders each dataset by SHA-256 of the UTF-8 string `unified-flextok-v1|DATASET|IMAGE_STEM`, using the literal dataset name `DIV2K` or `CLIC`. Ranks are one-based. The overlap audit checks original bytes, decoded RGB and the actual evaluation crops across all 141 input images. The paper's earlier 80-image internal DIV2K test uses a separate partition of the training release.

| Stage | Cohort and task |
| --- | --- |
| `core` | Ranks 1–8 in each dataset. Run Joint8, Additive8 and Prefix at 896, 1088 and 1280 bits with seeds 17, 42 and 2026 in BF16. This is eight independent images per dataset with repeated seeds. The designated primary rate is 1088 bits. |
| `precision` | Ranks 1–4 in each dataset. Disable model autocast (FP32) for the same three policies at 1088 bits with seeds 17 and 42. Pair each record with the corresponding BF16 image, seed and policy from `core`. |
| `swap`, `swapfull` | CLIC, seed 17. The core eight images run Local9, SwapMatched and Swap99. The remaining 33 run SwapMatched and Swap99. Full-cohort Joint comparisons use the original 41-image CLIC trajectories and a check of their candidate rankings. |
| `size` | DIV2K validation ranks 9–16, eight images disjoint from the core. At seed 17 compare group sizes 1, 2, 4 and 8, all at 1088 bits and 96 search decodes. |
| `loss`, `mechanism` | Full trajectories optimizing RGB MSE use ranks 1–4 in each dataset, seed 17 and 1088 bits. Separately, at the first shared state on all 16 core images, evaluate eight common proposals under the composite score, RGB MSE and each of the four component losses. |
| `timing` | CLIC ranks 1–8, seed 17, 1088 bits. Each image runs all eight policies in one rotated order after warm-up, with independent sender and receiver clocks. |

Each seed sets the tokenizer posterior draw, initial flow noise and proposal generator together. Both datasets use the same short-side bicubic resize and 256 × 256 center crop, the same model and sparse decoder, batch size one, 20 flow steps and normalized guidance of 7.5. BF16 and FP32 identify FlexTok's autocast setting; the VAE follows the upstream precision policy. Both runs score floating-point reconstructions outside model autocast. CLIP uses a bicubic antialiased tensor resize. The primary objective is `0.35 × LPIPS + 0.20 × (1 − MS-SSIM) + 0.20 × mean(ΔE00) / 25 + 0.25 × (1 − CLIP cosine)`. Every endpoint also records MSE and RGB PSNR.

### What counts as a query or a bit

| Policy | Search decodes at 896 / 1088 / 1280 bits |
| --- | --- |
| Prefix | 0 / 0 / 0 |
| Local9 | 9 / 9 / 9 |
| Joint8 / SwapMatched | 64 / 88 / 112 each |
| Additive8 | 256 / 352 / 448 |
| Swap99 | 99 at 1088 bits |
| JointLegacy / AdditiveLegacy | 99 / 363 at 1088 bits, respectively, in the timing block |

A search decode evaluates one candidate or a charged current state. Final packet replay at the receiver has its own clock. Joint8 ranks eight full quartets per step; Additive8 evaluates four singleton additions for each of the same eight proposals at a shared state. Both omit the common current-state term. The legacy methods recompute it once per step. SwapMatched starts by scoring the nine original full packets, then explores up to eight distinct one- or two-quartet exchanges per round around the best sparse candidate, retaining the best full packet seen, including the native prefix.

The compact sparse format carries 40, 52 and 64 registers at the three rates, while the implicit prefix carries 44, 56 and 68. Length includes the header, descriptor, token payload and CRC. The size ablation uses a common 256-position bitmap: 40 two-byte register values, a 32-byte bitmap and 24 bytes of header plus CRC give 136 bytes (1088 bits) for every group size. Starting with eight known registers, sizes 1/2/4/8 take 32/16/8/4 steps with 3/6/12/24 candidates per step. This tests allocation of a fixed 96 queries across depth and breadth at the same packet length.

## 3. Run the GPU stages

Choose fresh output paths for a new configuration. The examples assume images have been extracted under `inputs/`; change the two input paths to your own locations. Run `environment.py` in the same environment used for the GPU stages. The queue waits for `core.exit`, so create its success marker only after the core process returns exit code zero.

**Bash or Zsh.** Run the block as a script with the virtual environment active. Pass the location of `nvidia-smi` if it is outside `PATH`.

```sh
set -e
div="inputs/DIV2K_valid_HR"
clic="inputs/clic-professional"
out="runs/unified"

python unified_study/audit_cohorts.py "$div" "$clic" "$out/cohort_overlap.json"
python unified_study/environment.py "$out/environment.json"
python -u unified_study/study.py --stage core --precision bf16 --div "$div" --clic "$clic" --output "$out"
printf '0\n' > "$out/core.exit"
python -u unified_study/queue_runs.py --div "$div" --clic "$clic" --output "$out" --smi nvidia-smi
```

**Windows PowerShell.** On systems where `nvidia-smi.exe` is outside `PATH`, set `$smi` to its actual executable path.

```powershell
$div = "inputs/DIV2K_valid_HR"
$clic = "inputs/clic-professional"
$out = "runs/unified"
$smi = (Get-Command nvidia-smi.exe -ErrorAction Stop).Source

python unified_study/audit_cohorts.py $div $clic "$out/cohort_overlap.json"
if ($LASTEXITCODE -ne 0) { throw "Image audit failed" }
python unified_study/environment.py "$out/environment.json"
if ($LASTEXITCODE -ne 0) { throw "Environment capture failed" }
python -u unified_study/study.py --stage core --precision bf16 --div $div --clic $clic --output $out
if ($LASTEXITCODE -ne 0) { throw "Core evaluation failed" }
Set-Content -Path "$out/core.exit" -Value "0" -Encoding ascii
python -u unified_study/queue_runs.py --div $div --clic $clic --output $out --smi $smi
```

The queue serializes `swap`, `size`, `precision`, `swapfull`, `loss`, `mechanism` and `timing`. It launches FP32 only for the precision stage. Run the timed block without another GPU experiment on the same device. The queue samples GPU load and compute PIDs during that block. A stage writes a log and exit status into the output root. To resume after an interruption, use the same inputs, output directory and settings. Completed policy files are reused and the queue skips completed stages. Keep the input manifest, source vectors and existing policy records together.

## 4. Audit and analyze on CPU

Each `results/DATASET/IMAGE/PRECISION/SEED/POLICY.json` contains the original-image and encoded-vector digests, proposal trace and one row per rate. Each row includes the packet as hexadecimal bytes, packet SHA-256, register positions, actual query count, endpoint metrics and clocks. `source_codes/` stores 256 big-endian uint16 codes per image/precision/seed. `timing/` contains independent, synchronized timing trials; `timing_telemetry.csv` identifies their GPU load. `mechanism/` stores the common-state comparisons, candidate reversals, regret and RGB-MSE decomposition.

To include the 41-image archived comparison when starting from code alone, first run the original four-policy evaluation on the same CLIC PNGs. Its first session creates `runs/base/` with source vectors, candidate traces and endpoint packets. Its second session creates `runs/local/` with the nine-candidate prefix packets. [Original four-policy reproduction instructions](https://github.com/c04s316/joint-four-token-scoring#4-run-and-audit-both-sessions)

```sh
python unified_study/audit_study.py runs/unified --legacy-clic runs/base --legacy-swaps runs/local --final --output runs/unified/verification.json
python unified_study/analyze.py runs/unified/results runs/unified_analysis --timing-file runs/unified/timing --archived-clic runs/base
python unified_study/exact_primary_bootstrap.py runs/unified --output runs/unified_analysis/exact_primary_bootstrap.json
python unified_study/render_tables.py runs/unified_analysis runs/unified_tables --require-complete
```

For a reviewer working from the unpacked supplement, these CPU commands use the supplied packet and metric records directly. Run them from the directory containing `run/`, `archived_clic/`, `archived_swaps/` and `support/`.

```sh
python -m pip install numpy matplotlib
python support/unified_study/audit_study.py run --legacy-clic archived_clic --legacy-swaps archived_swaps --final --output rechecked/verification.json
python support/unified_study/analyze.py run/results rechecked/analysis --timing-file run/timing --archived-clic archived_clic
python support/unified_study/exact_primary_bootstrap.py run --output rechecked/analysis/exact_primary_bootstrap.json
python support/unified_study/summarize_mechanism.py run/mechanism rechecked/analysis
python support/unified_study/summarize_timing_load.py run rechecked/analysis
python support/unified_study/render_tables.py rechecked/analysis rechecked/tables --require-complete
```

Give `analyze.py` the separate `results/` and `timing/` directories so independently timed repeats do not double-count quality endpoints. Its outputs include per-image/per-seed measurements, paired contrasts and intervals, a precision-by-policy contrast, the archive certificate, timing tables and `rate_quality_compute.pdf`. Positive paired effects favor the named reference policy. The default 95% intervals average the paired seed differences within each image and then resample images 20,000 times. The independent units for inference are images.

At the primary rate, `precision_quartet_changes.csv` counts selected quartets replaced between BF16 and FP32 for each policy on each matched image and seed. `primary_selection_stability` in `analysis.json` counts strict reversals of the lower-loss policy across seeds or precision modes. A tie alone does not count as a reversal.

The primary-rate interval check enumerates every eight-image resample, weighting each distinct count vector by its multinomial multiplicity. Compare `exact_primary_bootstrap.json` with the primary 1088-bit intervals in `analysis.json` to check sensitivity to Monte Carlo sampling.
