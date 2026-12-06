"""CPU regression tests for single-run summarization, CLI dispatch, and Pi0 base guards."""

import contextlib
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from deepvision_vla.diagnostics import pi0_base, run_summary
from deepvision_vla.paths import REPOSITORY_ROOT


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_synthetic_run(root, *, model="openvla", complete=True, tamper=False):
    result_dir = root / "result"
    result_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    seq = 0
    layers = (0, 10, 20, 30) if model == "openvla" else (0, 12, 24, 34)
    ratios = (0.0, 0.5, 1.0)
    for sid_idx, sid in enumerate(("sample_a", "sample_b")):
        base_val = 0.01 * (sid_idx + 1)
        rows.append({
            "sequence": seq,
            "event": "request_terminal",
            "request_id": f"{sid}:{model}:base",
            "sample_id": sid,
            "model": model,
            "region": "baseline",
            "layer": None,
            "keep_ratio": None,
            "status": "new_complete",
            "metrics": {
                "gt_mse": base_val if model == "openvla" else None,
                "native_prediction_drift": {"full_chunk_mse": 0.0, "first_step_mse": 0.0},
                "normalized_prediction_drift": {"full_chunk_mse": 0.0, "first_step_mse": 0.0},
            },
        })
        seq += 1
        for layer_idx, layer in enumerate(layers):
            for keep in ratios:
                val = (1.0 - keep) * (4 - layer_idx) * 0.01 * (sid_idx + 1)
                rows.append({
                    "sequence": seq,
                    "event": "request_terminal",
                    "request_id": f"{sid}:{model}:{layer}:{keep}",
                    "sample_id": sid,
                    "model": model,
                    "region": "primary_task_roi",
                    "layer": layer,
                    "keep_ratio": keep,
                    "status": "new_complete",
                    "metrics": {
                        "gt_mse": (base_val + val) if model == "openvla" else None,
                        "native_prediction_drift": {"full_chunk_mse": val * 0.5, "first_step_mse": val * 0.25},
                        "normalized_prediction_drift": {"full_chunk_mse": val, "first_step_mse": val * 0.5},
                    },
                })
                seq += 1
    payload = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    journal = result_dir / "results.jsonl"
    journal.write_bytes(payload)
    digest = sha256_bytes(payload)
    if tamper:
        digest = "0" * 64
    result_meta = {
        "schema": "formal1500_single_model_execution_v1",
        "status": "complete_requested_inventory" if complete else "incomplete",
        "model": model,
        "planned": {"requested": len(rows), "sources": 2},
        "terminal_records": len(rows),
        "evaluation_inventory_complete": complete,
        "missing_prediction_records": 0 if complete else 1,
        "terminal_files": ["results.jsonl"],
        "terminal_file_sha256": {"results.jsonl": digest},
    }
    (result_dir / "result.json").write_text(json.dumps(result_meta, indent=2), encoding="utf-8")
    return root


class RunSummaryAndCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_summarize_openvla_and_qwen_pilot_runs(self):
        has_mpl = importlib.util.find_spec("matplotlib") is not None
        for model, expected_metric in (("openvla", "gt_mse"), ("qwen_h16", "normalized_prediction_drift")):
            with self.subTest(model=model):
                run_dir = write_synthetic_run(self.root / f"run-{model}", model=model)
                out_dir = self.root / f"out-{model}"
                args = ["--run", str(run_dir), "--output", str(out_dir), "--resamples", "100"]
                if not has_mpl:
                    args.append("--no-plot")
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(run_summary.main(args), 0)
                summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["model"], model)
                self.assertEqual(summary["metric"], expected_metric)
                self.assertEqual(summary["paired_sources"], 2)
                self.assertEqual(summary["keep_ratios"], [0.0, 0.5, 1.0])
                self.assertGreater(summary["lowest_keep_layer_contrast"]["first_minus_last_mean"], 0.0)
                self.assertTrue((out_dir / "summary.csv").is_file())
                if has_mpl:
                    self.assertTrue((out_dir / "curve.png").is_file())
                    self.assertTrue((out_dir / "curve.pdf").is_file())
                with self.assertRaises(FileExistsError):
                    run_summary.main(args)

    def test_summarize_rejects_tampered_and_incomplete_runs(self):
        tampered = write_synthetic_run(self.root / "tampered", tamper=True)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            run_summary.summarize_run(tampered)

        incomplete = write_synthetic_run(self.root / "incomplete", complete=False)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            run_summary.summarize_run(incomplete)
        summary, _ = run_summary.summarize_run(incomplete, resamples=50, allow_partial=True)
        self.assertEqual(summary["paired_sources"], 2)

    def test_diagnostics_cli_exposes_run_probe_and_plot_summarize(self):
        env = {"PYTHONPATH": str(REPOSITORY_ROOT / "src")}
        for subcommand in (["run-probe", "--help"], ["plot", "summarize", "--help"]):
            with self.subTest(subcommand=subcommand):
                proc = subprocess.run(
                    [sys.executable, "-m", "deepvision_vla.diagnostics", *subcommand],
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("usage:", proc.stdout)

    def test_pi0_base_tf32_guard_and_gpu_index_flag(self):
        fake_torch = SimpleNamespace(
            backends=SimpleNamespace(
                cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
                cudnn=SimpleNamespace(allow_tf32=True),
            )
        )
        pi0_base.disable_tf32(fake_torch)
        self.assertFalse(fake_torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(fake_torch.backends.cudnn.allow_tf32)

        with mock.patch.object(pi0_base, "resolve_gpu_uuid", return_value="GPU-TEST-UUID") as resolve, \
                mock.patch.object(pi0_base, "run") as run_mock:
            pi0_base.main(["run", "--root", str(self.root), "--gpu", "4", "--count", "16"])
            resolve.assert_called_once_with(4)
            run_mock.assert_called_once_with(self.root, 0, 16, 4, "GPU-TEST-UUID", auto_cuda_visible=True)

        with mock.patch.object(pi0_base, "run") as run_mock:
            pi0_base.main(["run", "--root", str(self.root), "--gpu-uuid", "GPU-EXPLICIT"])
            run_mock.assert_called_once_with(self.root, 0, 16, 4, "GPU-EXPLICIT")

        with self.assertRaises(SystemExit):
            pi0_base.main(["run", "--root", str(self.root)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
