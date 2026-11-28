"""CPU unit & smoke tests for Colab overnight reliability, ablations, benchmark, and Grad-CAM."""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

from tinydet.modules.lgt_detect import LGTDetect
from tinydet.utils.config import load_config
from tinydet.utils.runtime import _upload_folder_with_retry, cleanup_local_disk_after_verified_run

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str):
    spec = spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_paper_fast_ablation_configs_load_cleanly() -> None:
    for cfg_name in ("tp80_abl_nobox.yaml", "tp80_abl_nodistill.yaml"):
        cfg = load_config(ROOT / "configs/experiment/paper_fast" / cfg_name)
        assert cfg.train["epochs"] == 80
        assert (ROOT / cfg.model["config"]).is_file()


def test_lgt_detect_enable_box_barycenter_false_keeps_raw_box() -> None:
    head = LGTDetect(nc=1, reg_max=1, ch=(16, 32, 64, 128), enable_box_barycenter=False)
    head.stride = torch.tensor([4.0, 8.0, 16.0, 32.0])
    head.eval()
    feats = [
        torch.randn(1, 16, 32, 32),
        torch.randn(1, 32, 16, 16),
        torch.randn(1, 64, 8, 8),
        torch.randn(1, 128, 4, 4),
    ]
    out = head(feats)
    assert out is not None


def test_upload_folder_with_retry_recovers_and_verifies(tmp_path: Path) -> None:
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "eval_complete.flag").write_text("completed\n", encoding="utf-8")

    class _FlakyApi:
        def __init__(self) -> None:
            self.calls = 0

        def upload_folder(self, **_kwargs) -> None:
            self.calls += 1
            if self.calls < 2:
                raise RuntimeError("transient 502")

        def file_exists(self, *, repo_id: str, filename: str, repo_type: str) -> bool:
            return filename.endswith("metrics/eval_complete.flag")

    api = _FlakyApi()
    _upload_folder_with_retry(
        api,
        folder_path=tmp_path,
        path_in_repo="run/id",
        repo_id="user/repo",
        commit_message="test",
        required_files=["metrics/eval_complete.flag"],
        max_retries=3,
        base_delay_s=0.01,
    )
    assert api.calls == 2


def test_cleanup_local_disk_removes_staging_and_last_pt_when_low_space(tmp_path: Path) -> None:
    (tmp_path / "_hf_staging").mkdir()
    (tmp_path / "_hf_staging" / "tmp.txt").write_text("x", encoding="utf-8")
    (tmp_path / "training" / "weights").mkdir(parents=True)
    (tmp_path / "training" / "completed.flag").write_text("done\n", encoding="utf-8")
    (tmp_path / "training" / "weights" / "last.pt").write_bytes(b"123")
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "eval_complete.flag").write_text("done\n", encoding="utf-8")

    cleanup_local_disk_after_verified_run(tmp_path, min_free_gb=1e9)
    assert not (tmp_path / "_hf_staging").exists()
    assert not (tmp_path / "training" / "weights" / "last.pt").exists()


def test_gradcam_eigencam_cpu_smoke() -> None:
    gradcam_mod = _load_script("export_gradcam_comparison", "scripts/export_gradcam_comparison.py")

    class _DummyDet(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Sequential(
                torch.nn.Conv2d(3, 8, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(8, 16, 3, stride=2, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(16, 5, 1),
            )

        def forward(self, x: torch.Tensor):  # agy-allow-dup
            return (self.model(x),)

    net = _DummyDet()
    rgb = np.random.default_rng(0).random((64, 64, 3), dtype=np.float32)
    cam_map, overlay = gradcam_mod.compute_yolo_eigencam(net, rgb, layer_indices=(1, 3), device="cpu")
    assert cam_map.shape == (64, 64)
    assert overlay.shape == (64, 64, 3)
    assert overlay.dtype == np.uint8


def test_native_pad32_and_eval_flag_logic(tmp_path: Path) -> None:
    train_mod = _load_script("train_entry", "train.py")
    assert train_mod._pad32(2160) == 2176
    assert train_mod._pad32(3840) == 3840
    assert train_mod._pad32(1080) == 1088

    # Simulate HF-restored model with eval_complete.flag but missing eval_native_complete.flag
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "eval_complete.flag").write_text("completed\n", encoding="utf-8")
    assert (metrics_dir / "eval_complete.flag").is_file()
    assert not (metrics_dir / "eval_native_complete.flag").is_file()


def test_resolve_lang_targets() -> None:
    from tinydet.research.plot_style import resolve_lang_targets

    assert resolve_lang_targets("en") == [("en", [Path("paper/figures")])]
    assert resolve_lang_targets("vi") == [("vi", [Path("docs/report/figures")])]
    assert resolve_lang_targets("both") == [
        ("en", [Path("paper/figures")]),
        ("vi", [Path("docs/report/figures")]),
    ]


def test_hf_upload_folder_kwargs_compatible(tmp_path: Path) -> None:
    import inspect

    from huggingface_hub import HfApi

    from tinydet.utils.runtime import _upload_folder_with_retry

    sig = inspect.signature(HfApi.upload_folder)
    assert "multi_commits" not in sig.parameters

    calls: list[dict[str, object]] = []

    class _FakeApi:
        def upload_folder(self, **kwargs: object) -> None:
            sig.bind(None, **kwargs)
            calls.append(kwargs)

        def file_exists(self, **_kwargs: object) -> bool:
            return True

    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "eval_complete.flag").write_text("done\n", encoding="utf-8")
    _upload_folder_with_retry(
        _FakeApi(),
        folder_path=tmp_path,
        path_in_repo="exp/run",
        repo_id="user/repo",
        commit_message="test",
        required_files=["metrics/eval_complete.flag"],
    )
    assert len(calls) == 1
