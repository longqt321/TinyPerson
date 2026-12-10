"""Export EigenCAM attention maps on P2/P3 feature layers comparing Base, +NWD, and +GauCon.

Uses the community-standard ``grad-cam`` library (``pytorch_grad_cam.EigenCAM``) so no custom
gradient/CAM hook logic is reinvented. Designed to run on Colab GPU after FAST training, and
tested on CPU with synthetic tensors.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.image import preprocess_image, show_cam_on_image

from tinydet.research.plot_style import (
    FIG_W_FULL,
    apply_publication_theme,
    resolve_lang_targets,
    save_dual,
)

apply_publication_theme()


class _TensorOnlyWrapper(torch.nn.Module):
    """Wrap Ultralytics DetectionModel so forward() returns a single Tensor for EigenCAM."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # agy-allow-dup
        out = self.inner(x)
        while isinstance(out, (tuple, list)):
            out = out[0]
        return out


def resolve_p2_p3_target_layers(inner_model: Any, layer_indices: tuple[int, ...] = (19, 22)) -> list[torch.nn.Module]:
    """Resolve target P2/P3 neck output modules right before the detection head."""
    seq = inner_model.model if hasattr(inner_model, "model") else inner_model
    layers: list[torch.nn.Module] = []
    for idx in layer_indices:
        if 0 <= idx < len(seq):
            layers.append(seq[idx])
    if not layers:
        layers.append(seq[-2])
    return layers


class _PersonScoreTarget:
    """Sum positive person class scores for gradient-based LayerCAM."""

    def __call__(self, model_output: torch.Tensor) -> torch.Tensor:
        scores = model_output[4:, :] if model_output.ndim == 2 and model_output.shape[0] < model_output.shape[1] else model_output
        return scores.clamp(min=0.0).sum()


def compute_yolo_layercam(
    inner_model: torch.nn.Module,
    rgb_img_float01: np.ndarray,
    *,
    layer_indices: tuple[int, ...] = (19, 22),
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute grayscale LayerCAM [H, W] and RGB overlay uint8 [H, W, 3] for a normalized image."""
    wrapped = _TensorOnlyWrapper(inner_model).to(device).eval()
    target_layers = resolve_p2_p3_target_layers(inner_model, layer_indices=layer_indices)
    input_tensor = preprocess_image(rgb_img_float01, mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]).to(device)
    input_tensor.requires_grad_(True)
    with LayerCAM(model=wrapped, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=[_PersonScoreTarget()], eigen_smooth=False)[0]
    overlay = show_cam_on_image(rgb_img_float01, grayscale_cam, use_rgb=True)
    return grayscale_cam, overlay


compute_yolo_eigencam = compute_yolo_layercam


def _load_rgb_letterbox(image_path: Path, imgsz: int = 640) -> np.ndarray:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    return resized.astype(np.float32) / 255.0


def export_gradcam_grid(
    checkpoints: list[tuple[str, Path]],
    image_paths: list[Path],
    out_dirs: list[Path],
    *,
    imgsz: int = 640,
    stem: str = "fig_gaucon_layercam",
    lang: str = "vi",
) -> None:
    from ultralytics import YOLO

    from tinydet.models.ultralytics import register_ultralytics_modules

    register_ultralytics_modules()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loaded = []
    for label, ckpt in checkpoints:
        yolo = YOLO(str(ckpt))
        loaded.append((label, yolo.model))

    input_title = "Ảnh đầu vào" if lang == "vi" else "Input Image"
    nrows = len(image_paths)
    ncols = 1 + len(loaded)
    fig, axes = plt.subplots(nrows, ncols, figsize=(FIG_W_FULL, 2.15 * nrows), squeeze=False)
    for r_idx, img_path in enumerate(image_paths):
        rgb_f = _load_rgb_letterbox(img_path, imgsz=imgsz)
        axes[r_idx, 0].imshow(rgb_f)
        if r_idx == 0:
            axes[r_idx, 0].set_title(input_title, fontsize=8.5, fontweight="bold")
        axes[r_idx, 0].axis("off")

        for c_idx, (label, inner) in enumerate(loaded, start=1):
            _, overlay = compute_yolo_layercam(inner, rgb_f, device=device)
            axes[r_idx, c_idx].imshow(overlay)
            if r_idx == 0:
                axes[r_idx, c_idx].set_title(label, fontsize=8.5, fontweight="bold")
            axes[r_idx, c_idx].axis("off")

    fig.tight_layout(pad=0.35)
    save_dual(fig, out_dirs, stem)
    plt.close(fig)
    print(f"[gradcam] Exported {stem}.{{pdf,png}} to {[str(d) for d in out_dirs]}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--images", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lang", choices=["en", "vi", "both"], default="both")
    args = parser.parse_args()

    candidates = [
        ("Base", args.runs_root / "tp80_yolo26n_base" / args.run_id / "training/weights/best.pt"),
        ("+NWD", args.runs_root / "tp80_yolo26n_nwd" / args.run_id / "training/weights/best.pt"),
        ("+GauCon", args.runs_root / "tp80_abl_nobox" / args.run_id / "training/weights/best.pt"),
    ]
    available = [(lbl, ckpt) for lbl, ckpt in candidates if ckpt.is_file()]
    if not available:
        print("[gradcam] No checkpoints found; skipping Grad-CAM export.", flush=True)
        return 0
    if args.out_dir is not None:
        export_gradcam_grid(available, args.images, [args.out_dir], imgsz=args.imgsz, lang="en" if args.lang == "en" else "vi")
    else:
        for lang_code, out_dirs in resolve_lang_targets(args.lang):
            export_gradcam_grid(available, args.images, out_dirs, imgsz=args.imgsz, lang=lang_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
