# BridgeV2 model installation

Use a separate Linux environment for each model.

- [OpenVLA](OPENVLA_ENVIRONMENT.md) uses the pinned OpenVLA-7B snapshot (`docs/diagnostics/install/files/requirements-diagnostics-openvla.txt`, Python 3.10).
- [Official π₀ base](PI0_BASE.md) uses the pinned LeRobot checkpoint (`requirements/diagnostics-pi0-base.txt`, Python 3.12).
- [QwenVLA-OFT H16](QWEN_H16_ENVIRONMENT.md) uses the public Qwen runtime export (`requirements/diagnostics-qwen-h16.txt`, Python 3.10).
- Legacy Bridge-adapted π₀ reference pins (`PI0_ENVIRONMENT.md`, `files/pi0-bridge-inventory.json`, and `files/requirements-diagnostics-pi0.txt`) are retained only for verifying the archived 1,500-episode Bridge π₀ route; new reproductions should use [Official π₀ base](PI0_BASE.md).

Set the working paths in Bash before following the model guide.

```bash
export DV_CODE=/path/to/deepvision-vla
export DV_INSTALL="$DV_CODE/docs/diagnostics/install/files"
export DV_WORK=/path/to/bridge-diagnostics-work
mkdir -p "$DV_WORK"
(cd "$DV_INSTALL" && sha256sum -c SHA256SUMS)
```

See the [BridgeV2 quickstart](../QUICKSTART.md) for the runtime panel and [checkpoint verification](ASSETS.md) for the asset receipt.
