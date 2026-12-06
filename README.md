<div align="center">
  <h1>Look Before Acting:<br>Enhancing Vision Foundation Representations<br>for Vision-Language-Action Models</h1>
  <p><strong>DeepVision-VLA · ACM MM 2026</strong></p>
  <p>Peking University · The Chinese University of Hong Kong · Simplexity Robotics</p>
  <p>
    <a href="https://arxiv.org/abs/2603.15618"><img src="https://img.shields.io/badge/arXiv-2603.15618-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="Paper"></a>
    <a href="https://deepvision-vla.github.io/"><img src="https://img.shields.io/badge/Project-Website-2C7A7B?style=flat&amp;logo=githubpages&amp;logoColor=white" alt="Project website"></a>
    <a href="https://huggingface.co/lyl010221-pku/deepvision-vla-rlbench10"><img src="https://img.shields.io/badge/Checkpoint-RLBench--10-FFD21E?style=flat&amp;logo=huggingface&amp;logoColor=black" alt="RLBench-10 checkpoint"></a>
    <a href="https://doi.org/10.1145/3767308.3835774"><img src="https://img.shields.io/badge/ACM%20MM-2026-7E57C2?style=flat" alt="ACM MM 2026"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache_2.0-2563EB?style=flat" alt="Source code licence"></a>
  </p>
  <p><a href="#overview">Overview</a> · <a href="#quick-start">Quick start</a> · <a href="#checkpoint">Checkpoint</a> · <a href="#evaluation">Evaluation</a> · <a href="#bridgev2-diagnostics">BridgeV2 diagnostics</a> · <a href="#citation">Citation</a></p>
</div>

## 📰 News

- **2026.11.23** — Added [official Pi0 base curves and reproduction instructions](docs/diagnostics/install/PI0_BASE.md) for 150 BridgeV2 episodes.
- **2026.11.22** — Released the [BridgeV2 ROI dataset](https://huggingface.co/datasets/lyl010221-pku/deepvision-vla-bridgev2-roi), [QwenVLA-OFT H16 baseline](https://huggingface.co/lyl010221-pku/deepvision-vla-qwenvla-oft-h16), and [diagnostic code](docs/diagnostics/QUICKSTART.md). Find these assets and the RLBench-10 checkpoint in the [DeepVision-VLA collection](https://huggingface.co/collections/lyl010221-pku/deepvision-vla-6b030965d2acd95487d39617).
- **2026.11.11** — Initial release of the inference code, RLBench-10 evaluation pipeline, and [RLBench-10 fine-tuned checkpoint](https://huggingface.co/lyl010221-pku/deepvision-vla-rlbench10).

Training code and embodied-pretraining checkpoints will follow.

<a name="overview"></a>

## 🔍 Overview

**Why do VLAs understand the instruction but still miss the object?** Visual information enters early, yet task-relevant evidence can become underused in the deep layers that generate actions. DeepVision-VLA brings high-resolution visual evidence back into those layers.

<p align="center">
  <img src="assets/teaser.png" alt="DeepVision-VLA overview: deep visual grounding, action-guided selection, and paper-reported robot results" width="960">
</p>

- **Diagnose visual grounding.** Layer-wise ROI masking and visual contribution analysis reveal where task-relevant visual evidence weakens.
- **VL-MoT: refresh deep visual evidence.** Couple multi-level DINOv3 features with the VLA backbone through shared attention while retaining separate processing pathways.
- **AGVP: keep action-relevant tokens.** Use shallow action-to-vision attention to select the high-resolution visual tokens passed to deep layers.

<p align="center">
  <img src="assets/method.png" alt="DeepVision-VLA architecture, Action-Guided Visual Pruning, and vision-language shared attention" width="960">
</p>

The code supports **image inference, single-GPU RLBench-10 evaluation, and BridgeV2 visual diagnostics**. The figures above show results from the paper.

## 🧭 Start here

- **Set up the environment:** [Linux installation and simulator dependencies](docs/rlbench/INSTALL_LINUX.md)
- **Get the model:** [Checkpoint download and verification](docs/rlbench/CHECKPOINT_DELIVERY.md) · [Model card](docs/MODEL_CARD.md)
- **Predict an action:** [Image + instruction inference](docs/rlbench/IMAGE_INFERENCE.md)
- **Run the benchmark:** [RLBench tasks, protocol and result summaries](docs/rlbench/EVALUATION.md)
- **Reproduce the BridgeV2 drop curves:** [Diagnostic quick start](docs/diagnostics/QUICKSTART.md)
- **Explore the implementation:** [Source guide](docs/SOURCE_LAYOUT.md)

<a name="bridgev2-diagnostics"></a>

## 🔬 BridgeV2 visual diagnostics

<p align="center">
  <img src="assets/bridgev2-paper-figure2.png" alt="Paper Figure 2. Layer-wise ROI masking curves and contribution maps for OpenVLA, Pi0, and QwenVLA-OFT" width="880">
</p>

[Figure 2 from the paper](https://arxiv.org/html/2603.15618v1#S3.SS2) · [Full-resolution figure](assets/bridgev2-paper-figure2.png) · [Full diagnostic guide](docs/diagnostics/QUICKSTART.md)

The diagnostic suite covers **all three model families** — **OpenVLA-7B**, **π₀**, and **QwenVLA-OFT (H16)** — on the released 1,500-episode [BridgeV2 ROI dataset](https://huggingface.co/datasets/lyl010221-pku/deepvision-vla-bridgev2-roi), including layer-wise ROI masking curves, single-frame Grad-CAM contribution maps, and CPU verification and redrawing.

### Reproduced three-model masking curves

<p align="center">
  <img src="assets/bridgev2-reproduced-overview.png" alt="Reproduced layer-wise ROI masking curves for OpenVLA, Bridge Pi0, and QwenVLA-OFT across 1,500 BridgeData V2 episodes" width="880">
</p>

*Redrawn directly from the released 1,500-episode diagnostic archive (`plot verify` & `plot redraw --overview`). Across all three models, masking task-relevant ROI tokens strongly impacts shallow layers while deep layers show much weaker sensitivity.*

| Model | Public checkpoint | Layers | Metric & reproduction route | Setup guide |
| --- | --- | --- | --- | --- |
| **OpenVLA-7B** | [`openvla/openvla-7b`](https://huggingface.co/openvla/openvla-7b) | 0, 10, 20, 30 | First-step action GT MSE (16-image pilot or full 1,500 episodes) | [OpenVLA setup](docs/diagnostics/install/OPENVLA_ENVIRONMENT.md) |
| **π₀** | [`lerobot/pi0_base`](https://huggingface.co/lerobot/pi0_base) | 0, 6, 12, 16 | Archived 1,500-ep Bridge-adapted π₀ curves shown above; public GPU rerun uses official LeRobot π₀ base (16 or 150 episodes, prediction drift, [curve](examples/bridgev2-pi0-base/pi0-base-bridgev2.png)) so anyone can reproduce with official weights | [Official π₀ base setup](docs/diagnostics/install/PI0_BASE.md) |
| **QwenVLA-OFT (H16)** | [`deepvision-vla-qwenvla-oft-h16`](https://huggingface.co/lyl010221-pku/deepvision-vla-qwenvla-oft-h16) | 0, 12, 24, 34 | H16 prediction drift + supplemental H1 action MSE (16-image pilot or full 1,500 episodes) | [Qwen H16 setup](docs/diagnostics/install/QWEN_H16_ENVIRONMENT.md) |

### Reproduced three-model Grad-CAM contribution maps

<p align="center">
  <img src="examples/bridgev2-attribution/selected/attribution.png" alt="Reproduced three-model Grad-CAM contribution maps across layers for OpenVLA, Official Pi0 base, and QwenVLA-OFT" width="760">
</p>

### Quick reproduction (all three models)

#### 1. Verify and redraw the three-model curves and Grad-CAMs on CPU

No GPU or model weights are required (uses Python 3.12, `uv`, and the `hf` CLI):

```bash
export DV_CODE="$PWD" DV_WORK="$HOME/deepvision-bridgev2-v55"
export DV_DATASET="lyl010221-pku/deepvision-vla-bridgev2-roi"
export DV_REV="0f4641b190ee15fe896c6dd207c694231d9d3530"

uv venv --python 3.12 "$DV_WORK/report-env"
export DV_REPORT_PYTHON="$DV_WORK/report-env/bin/python"
uv pip install --python "$DV_REPORT_PYTHON" -r requirements/diagnostics-analysis.txt
uv pip install --python "$DV_REPORT_PYTHON" --no-deps -e .

# Verify and redraw the 1,500-episode three-model masking overview
hf download "$DV_DATASET" refs/source_index.json results/bridgev2-v55-results.tar.gz \
  --repo-type dataset --revision "$DV_REV" --local-dir "$DV_WORK/hf"
mkdir -p "$DV_WORK/saved-results"
tar -xzf "$DV_WORK/hf/results/bridgev2-v55-results.tar.gz" -C "$DV_WORK/saved-results"
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics plot verify \
  --report "$DV_WORK/saved-results/report.json" \
  --source-index "$DV_WORK/hf/refs/source_index.json" \
  --source-index-sha256 6d6224cafbeb9485fbdc21c6b83afab35d0495b4db76b9533b93ee1ecf5b9417
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics plot redraw \
  --report "$DV_WORK/saved-results/report.json" --overview --output "$DV_WORK/overview"

# Redraw the shared-frame three-model Grad-CAM figure from saved token scores
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics plot attribution \
  --image examples/bridgev2-attribution/selected/input/source.jpg \
  --result examples/bridgev2-attribution/selected/tokens/openvla.json \
  --result examples/bridgev2-attribution/selected/tokens/pi0-base.json \
  --result examples/bridgev2-attribution/selected/tokens/qwen-h16.json \
  --output "$DV_WORK/attribution-redraw"
```

#### 2. Download the 48 MB runtime panel and build the 16-image pilot plan

For live GPU inference, unpack the pre-packaged 1,500-frame runtime bundle (no full BridgeData V2 TFRecord download needed) and build the fast 16-image pilot plan:

```bash
hf download "$DV_DATASET" runtime/bridgev2-v55-runtime.tar.gz \
  --repo-type dataset --revision "$DV_REV" --local-dir "$DV_WORK/hf"
mkdir -p "$DV_WORK/runtime"
tar -xzf "$DV_WORK/hf/runtime/bridgev2-v55-runtime.tar.gz" -C "$DV_WORK/runtime"

export PANEL="$DV_WORK/runtime/panel" INPUTS="$DV_WORK/runtime/inputs" \
       NATIVE_METADATA="$DV_WORK/runtime/metadata" PLAN="$DV_WORK/pilot-plan"
INVENTORY_SHA=$(sha256sum "$PANEL/inventory.json" | cut -d' ' -f1)
ORDER_SHA=$("$DV_REPORT_PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["source_id_order_sha256"])' "$INPUTS/PROVENANCE.json")
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics prepare plan \
  --inventory "$PANEL/inventory.json" --annotations "$INPUTS/annotations.json" \
  --geometries "$INPUTS/geometries.jsonl" --profiles "$INPUTS/profiles.json" \
  --expected-inventory-sha256 "$INVENTORY_SHA" --expected-id-order-sha256 "$ORDER_SHA" \
  --inventory-revision bridge1500-v55 --bank-revision bridge1500-ai-reviewed-role-candidates-v55 \
  --include-interaction-in-primary \
  --pilot-source-ordinals configs/diagnostics/bridgev2-pilot-ordinals.json \
  --output "$PLAN"
```

#### 3. Run GPU ROI masking and plot curves for each model

Install each model's isolated environment and download its checkpoint using the [setup guides](docs/diagnostics/install/README.md), then run on an idle Linux GPU (each 16-episode pilot takes ~3–4 minutes on an H100):

- **OpenVLA-7B** ([setup](docs/diagnostics/install/OPENVLA_ENVIRONMENT.md)):

```bash
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics prepare launch \
  --model openvla --gpu 0 --panel "$PANEL" --inputs "$INPUTS" --metadata "$NATIVE_METADATA" --plan "$PLAN" \
  --model-python "$DV_WORK/openvla-env/bin/python" --checkpoint "$DV_WORK/checkpoints/openvla-7b" \
  --checkpoint-inventory docs/diagnostics/install/files/openvla-inventory.json \
  --asset-receipt "$DV_WORK/receipts/openvla-assets.json" \
  --output "$DV_WORK/runs/openvla-pilot" --node-local "$DV_WORK/runs/openvla-pilot-local"
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics run \
  --launch-plan "$DV_WORK/runs/openvla-pilot/launch.json" \
  --launch-plan-sha256 "$(sha256sum "$DV_WORK/runs/openvla-pilot/launch.json" | cut -d' ' -f1)" --execute
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics plot summarize \
  --run "$DV_WORK/runs/openvla-pilot" --output "$DV_WORK/runs/openvla-pilot-summary"
```

- **Official π₀ base** ([setup](docs/diagnostics/install/PI0_BASE.md)):

```bash
"$PI0_PYTHON" -m deepvision_vla.diagnostics.pi0_base fetch --root "$DV_WORK/pi0-base"
"$PI0_PYTHON" -m deepvision_vla.diagnostics.pi0_base prepare --root "$DV_WORK/pi0-base" --runtime "$DV_WORK/runtime"
"$PI0_PYTHON" -m deepvision_vla.diagnostics.pi0_base run --root "$DV_WORK/pi0-base" --gpu 0 --count 16
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics.pi0_base_plot \
  --run "$DV_WORK/pi0-base" --count 16 --output "$DV_WORK/runs/pi0-base-pilot-summary"
```

- **QwenVLA-OFT H16** ([setup](docs/diagnostics/install/QWEN_H16_ENVIRONMENT.md)):

```bash
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics prepare launch \
  --model qwen_h16 --gpu 0 --panel "$PANEL" --inputs "$INPUTS" --metadata "$NATIVE_METADATA" --plan "$PLAN" \
  --model-python "$DV_WORK/qwen-h16-env/bin/python" --checkpoint "$DV_WORK/checkpoints/qwenvla-oft-h16" \
  --checkpoint-inventory configs/diagnostics/qwen-h16-runtime-export-inventory.json \
  --asset-receipt "$DV_WORK/qwen-h16-asset-receipt.json" \
  --qwen-processor "$DV_WORK/checkpoints/qwenvla-oft-h16/processor" \
  --qwen-statistics "$DV_WORK/checkpoints/qwenvla-oft-h16/action_statistics.json" \
  --output "$DV_WORK/runs/qwen-h16-pilot" --node-local "$DV_WORK/runs/qwen-h16-pilot-local"
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics run \
  --launch-plan "$DV_WORK/runs/qwen-h16-pilot/launch.json" \
  --launch-plan-sha256 "$(sha256sum "$DV_WORK/runs/qwen-h16-pilot/launch.json" | cut -d' ' -f1)" --execute
"$DV_REPORT_PYTHON" -m deepvision_vla.diagnostics plot summarize \
  --run "$DV_WORK/runs/qwen-h16-pilot" --output "$DV_WORK/runs/qwen-h16-pilot-summary"
```

To recompute the shared-frame **Grad-CAM** maps on GPU from all three checkpoints, follow the [three-model attribution guide](docs/diagnostics/guides/ATTRIBUTION.md). For full 1,500-episode sweeps, semantic controls, and action-reference checks, see the [BridgeV2 diagnostic quick start](docs/diagnostics/QUICKSTART.md) and [Bridge action alignment audit](docs/diagnostics/reference/BRIDGE_ACTION_ALIGNMENT.md).

## 🚀 Quick start

### 1. Install the environment

```bash
git clone https://github.com/yulin-luo/deepvision-vla.git
cd deepvision-vla
```

Follow [Linux installation](docs/rlbench/INSTALL_LINUX.md) to create the environment and install the package. Simulator dependencies are needed only for RLBench evaluation. Activate the environment before continuing. The commands below use `DV_WORK` and `DV_ASSETS` from that guide.

The reference environment uses **Python 3.10.20, PyTorch 2.12.1 + CUDA 13.0, and Transformers 4.57.0**. Keep the source checkout: it includes the modified Transformers implementation used by the model.

```bash
python -m deepvision_vla --help
```

### 2. Download the RLBench-10 checkpoint

```bash
python -m deepvision_vla download \
  --output-root "$DV_ASSETS/rlbench10-model" \
  --cache "$DV_ASSETS/cache/huggingface"

export DV_CHECKPOINT="$DV_ASSETS/rlbench10-model/checkpoint-299-39300"
export DV_VERIFICATION="$DV_ASSETS/rlbench10-model/checkpoint_verification.json"
```

The command downloads and verifies the checkpoint. No Hugging Face login or separate base-model download is needed.

### 3. Configure image inference

For image inference alone, no PyRep, RLBench or CoppeliaSim directories are required:

```bash
python -m deepvision_vla configure \
  --checkpoint "$DV_CHECKPOINT" \
  --verification-receipt "$DV_VERIFICATION" \
  --env-prefix "$DV_WORK/env" --image-only \
  --output "$DV_WORK/image-config.json"
```

For existing weights, see [how to reuse a checkpoint](docs/rlbench/CHECKPOINT_DELIVERY.md#reuse-an-existing-checkpoint).

### 4. Run image inference

Create a request JSON beside an **uncropped 224 × 224 front-view RGB image**:

```json
{
  "schema_version": 1,
  "image": "input.png",
  "instruction": "close box"
}
```

Save the request as, for example, `$DV_WORK/request.json` and place `input.png` beside it. Select an available physical GPU:

```bash
python -m deepvision_vla image \
  --config "$DV_WORK/image-config.json" \
  --request "$DV_WORK/request.json" \
  --task close_box --gpu 0 \
  --output "$DV_WORK/runs/image-001"
```

The prediction is saved to `results/image_prediction/prediction.json` under the run directory. It contains **XYZ delta, absolute XYZ Euler rotation, and gripper**. See [image inference](docs/rlbench/IMAGE_INFERENCE.md) for the input and output formats.

Use a **new output directory** for every run.

<a name="checkpoint"></a>

## 🤗 Checkpoint

[**DeepVision-VLA RLBench-10**](https://huggingface.co/lyl010221-pku/deepvision-vla-rlbench10) is fine-tuned on RLBench-10 and ready for inference and evaluation.

[Download and setup](docs/rlbench/CHECKPOINT_DELIVERY.md) · [Model specifications](docs/MODEL_CARD.md#model-specifications)

<a name="evaluation"></a>

## 🧪 RLBench evaluation

The evaluator supports **10 tasks**: closing a box, fridge and laptop; placing a phone and wine bottle; sweeping; taking a frame and umbrella; watering plants; and lowering a toilet seat. Exact task identifiers and the pinned protocol are listed in [the evaluation guide](docs/rlbench/EVALUATION.md).

Before evaluating, complete the native-dependency section of [Linux installation](docs/rlbench/INSTALL_LINUX.md), then generate a full configuration and check its libraries:

```bash
python -m deepvision_vla configure \
  --checkpoint "$DV_CHECKPOINT" \
  --verification-receipt "$DV_VERIFICATION" \
  --env-prefix "$DV_WORK/env" --deps-root "$DV_WORK/deps" \
  --output "$DV_WORK/rlbench-config.json"

python -m deepvision_vla doctor --config "$DV_WORK/rlbench-config.json"
```

`doctor` checks simulator libraries before evaluation. Use the full configuration above for RLBench; image-only configurations do not include simulator dependencies.

### One task

```bash
python -m deepvision_vla eval \
  --config "$DV_WORK/rlbench-config.json" \
  --task close_box --episodes 50 --gpu 0 \
  --output "$DV_WORK/runs/close-box-001"
```

Use `--episodes 1` for a single-episode integration check. The protocol uses variation 0, front-view RGB, seed `42 + episode_id × 1009`, at most 10 policy steps, and one reset attempt per episode identity.

### Summarize saved results

```bash
python -m deepvision_vla audit-rollouts \
  --output-root "$DV_WORK/runs/close-box-001" \
  --task close_box --episodes 50 \
  --receipt "$DV_WORK/runs/close-box-001-summary.json"
```

The summary reports requested episodes, actual attempts, successes, failures, and missing outcomes from the saved run.

### All ten tasks

```bash
python -m deepvision_vla evaluate-all \
  --config "$DV_WORK/rlbench-config.json" --gpu 0 \
  --output "$DV_WORK/runs/rlbench10-001"
```

This runs 50 episodes per task, for 500 requests. Use a new output directory; partial results are marked incomplete.

## 🗂️ Repository structure

```text
deepvision-vla/
├── assets/                  # Paper overview and method figures
├── configs/                 # Configuration templates and model inventories
├── docs/                    # Installation, model and reproduction guides
├── examples/                # Example inputs, figures and numerical results
├── src/deepvision_vla/
│   ├── inference/           # Image requests and prediction adapter
│   ├── evaluation/          # Task runner and result summaries
│   ├── diagnostics/         # BridgeV2 masking, attribution and reporting
│   ├── runtime/             # Checkpoint loading, reset and headless display
│   ├── tools/               # Download, verification and setup
│   └── assets/              # Model inventory and runtime profiles
├── model_runtime/           # Model implementation and pinned dependencies
├── locks/                   # Exact Linux environment artifacts
├── licenses/                # Upstream licences
├── tests/                   # CPU regression tests
└── pyproject.toml
```

Browse the [documentation index](docs/README.md) and [source guide](docs/SOURCE_LAYOUT.md).

<a name="citation"></a>

## 📝 Citation

If you use DeepVision-VLA in your research, please cite the ACM MM 2026 paper:

```bibtex
@inproceedings{luo2026deepvision,
  title = {Look Before Acting: Enhancing Vision Foundation Representations for Vision-Language-Action Models},
  author = {Luo, Yulin and Chen, Hao and Wu, Zhuangzhe and Sui, Bowen and Liu, Jiaming and Gu, Chenyang and Liu, Zhuoyang and Jia, Peng and Heng, Pheng-Ann and Zhang, Shanghang},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year = {2026},
  doi = {10.1145/3767308.3835774}
}
```

## 📜 Licence and acknowledgements

The source code is distributed under [Apache 2.0](LICENSE), with the applicable upstream notices preserved. Qwen-derived weights, DINOv3-derived weights, RLBench and CoppeliaSim retain their respective terms; see [third-party notices](THIRD_PARTY_NOTICES.md).

We thank the authors of [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [DINOv3](https://github.com/facebookresearch/dinov3), [OpenVLA](https://github.com/openvla/openvla), [OpenVLA-OFT](https://github.com/moojink/openvla-oft), and [LIFT3D](https://github.com/PKU-HMI-Lab/LIFT3D) for their open-source contributions.
