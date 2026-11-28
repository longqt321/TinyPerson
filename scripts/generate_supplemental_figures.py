"""Generate supplemental dataset, PR/F1 curve, and failure-case figures from HF artifacts.

Produces three publication-grade figures (`.pdf` + 300 DPI `.png`):
1. `fig_tinyperson_samples`: Real TinyPerson test scenes with `indicate_inset_zoom` insets.
2. `fig_gaucon_pr_f1`: Precision-Recall (IoU=0.50) and F1-Confidence curves on TinyPerson test.
3. `fig_gaucon_failure_cases`: Representative GauCon failure modes with zoomed-in error crops.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import orjson
import seaborn as sns
from PIL import Image
from scipy.spatial.distance import cdist

from tinydet.research.plot_style import (
    C_BASE,
    C_ERR,
    C_GT,
    C_IGN,
    C_NWD,
    C_OURS,
    FIG_W_FULL,
    apply_publication_theme,
    resolve_lang_targets,
    save_dual,
)
from tinydet.utils.geometry import greedy_assign_first_max, iod_matrix, iou_matrix

apply_publication_theme()


def _load_annotations(ann_path: Path) -> tuple[dict[int, dict[str, Any]], dict[str, int]]:
    raw = orjson.loads(ann_path.read_bytes())
    by_id: dict[int, dict[str, Any]] = {}
    name_to_id: dict[str, int] = {}
    for im in raw["images"]:
        iid = int(im["id"])
        name = Path(str(im["file_name"])).name
        by_id[iid] = {
            "file_name": str(im["file_name"]),
            "name": name,
            "width": int(im["width"]),
            "height": int(im["height"]),
            "pos": [],
            "ign": [],
        }
        name_to_id[name] = iid
    for ann in raw["annotations"]:
        iid = int(ann["image_id"])
        if iid not in by_id:
            continue
        x, y, w, h = ann["bbox"]
        box = [float(x), float(y), float(x + w), float(y + h)]
        if ann.get("ignore", 0) or ann.get("uncertain", 0):
            by_id[iid]["ign"].append(box)
        else:
            by_id[iid]["pos"].append(box)
    for rec in by_id.values():
        rec["pos_arr"] = np.asarray(rec["pos"], dtype=np.float64).reshape(-1, 4)
        rec["ign_arr"] = np.asarray(rec["ign"], dtype=np.float64).reshape(-1, 4)
    return by_id, name_to_id


def _load_predictions(pred_path: Path, name_to_id: dict[str, int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    raw = orjson.loads(pred_path.read_bytes())
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for row in raw.get("images", []):
        name = Path(str(row["path"])).name
        iid = name_to_id.get(name)
        if iid is None:
            continue
        boxes = np.asarray(row.get("boxes", []), dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(row.get("scores", []), dtype=np.float64).reshape(-1)
        out[iid] = (boxes, scores)
    return out


def _draw_boxes(
    ax: plt.Axes,
    boxes: np.ndarray,
    color: str,
    *,
    lw: float = 1.0,
    ls: str = "-",
) -> None:
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(
            mpatches.Rectangle(
                (x1, y1),
                max(x2 - x1, 1.0),
                max(y2 - y1, 1.0),
                linewidth=lw,
                linestyle=ls,
                edgecolor=color,
                facecolor="none",
            )
        )


def _best_cluster_window(boxes: np.ndarray, w: int, h: int, win: int = 180) -> tuple[int, int, int, int]:
    if len(boxes) == 0:
        return 0, 0, min(w, win), min(h, win)
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
    best = (0, 0, 0)
    for x, y in zip(cx, cy, strict=True):
        x0 = int(np.clip(x - win / 2, 0, max(0, w - win)))
        y0 = int(np.clip(y - win / 2, 0, max(0, h - win)))
        cnt = int(np.sum((cx >= x0) & (cx <= x0 + win) & (cy >= y0) & (cy <= y0 + win)))
        if cnt > best[0]:
            best = (cnt, x0, y0)
    _, x0, y0 = best
    return x0, y0, min(w, x0 + win), min(h, y0 + win)


def generate_tinyperson_samples(
    by_id: dict[int, dict[str, Any]],
    img_root: Path,
    out_dirs: list[Path],
    *,
    lang: str = "vi",
) -> None:
    """Create 3-panel dataset challenge figure with zoomed insets."""
    cand_tiny1, cand_crowd, cand_ignore = None, None, None
    best_t1, best_cr, best_ig = -1, -1, -1

    for rec in by_id.values():
        pos = rec["pos_arr"]
        ign = rec["ign_arr"]
        if len(pos) < 4:
            continue
        sizes = np.sqrt(np.maximum(pos[:, 2] - pos[:, 0], 0) * np.maximum(pos[:, 3] - pos[:, 1], 0))
        n_t1 = int(np.sum((sizes >= 2.0) & (sizes < 8.0)))
        centers = np.column_stack([0.5 * (pos[:, 0] + pos[:, 2]), 0.5 * (pos[:, 1] + pos[:, 3])])
        dmat = cdist(centers, centers)
        np.fill_diagonal(dmat, np.inf)
        n_crowd = int(np.sum(dmat.min(axis=1) < 10.0))

        if n_t1 > best_t1 and len(ign) <= 2:
            best_t1, cand_tiny1 = n_t1, rec
        if n_crowd > best_cr:
            best_cr, cand_crowd = n_crowd, rec
        if len(ign) >= 3 and len(pos) >= 8 and len(ign) + len(pos) > best_ig:
            best_ig, cand_ignore = len(ign) + len(pos), rec

    if lang == "en":
        panels = [
            (cand_tiny1, "(a) Tiny1 (2–8 px)\non sea-wave background"),
            (cand_crowd, "(b) Dense swimmer crowd\n(d_NN < 10 px)"),
            (cand_ignore, "(c) Crowded beach with\nignore / uncertain regions"),
        ]
        lbl_gt, lbl_ign = "Ground Truth (GT)", "Ignore / Uncertain Region"
    else:
        panels = [
            (cand_tiny1, "(a) Tiny1 (2–8 px)\ntrên nền sóng biển"),
            (cand_crowd, "(b) Cụm người sát nhau\n(d_NN < 10 px)"),
            (cand_ignore, "(c) Bãi biển đông kèm\nvùng ignore / uncertain"),
        ]
        lbl_gt, lbl_ign = "Nhãn người thật (GT)", "Vùng bỏ qua (Ignore / Uncertain)"

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W_FULL, 2.65))
    for ax, (rec, title) in zip(axes, panels, strict=True):
        assert rec is not None
        img = Image.open(img_root / rec["name"]).convert("RGB")
        w, h = img.size
        ax.imshow(img)
        _draw_boxes(ax, rec["ign_arr"], C_IGN, lw=0.8, ls="--")
        _draw_boxes(ax, rec["pos_arr"], C_GT, lw=0.9)

        x0, y0, x1, y1 = _best_cluster_window(rec["pos_arr"], w, h, win=min(200, w // 3, h // 2))
        axins = ax.inset_axes([0.48, 0.42, 0.50, 0.54])
        axins.imshow(img)
        _draw_boxes(axins, rec["ign_arr"], C_IGN, lw=1.0, ls="--")
        _draw_boxes(axins, rec["pos_arr"], C_GT, lw=1.2)
        axins.set_xlim(x0, x1)
        axins.set_ylim(y1, y0)
        axins.set_xticks([])
        axins.set_yticks([])
        for sp in axins.spines.values():
            sp.set_edgecolor("#111827")
            sp.set_linewidth(1.0)
        ax.indicate_inset_zoom(axins, edgecolor="#111827", linewidth=0.9)
        ax.set_title(title, fontsize=8.0, fontweight="bold", pad=4)
        ax.axis("off")

    handles = [
        mpatches.Patch(edgecolor=C_GT, facecolor="none", linewidth=1.2, label=lbl_gt),
        mpatches.Patch(edgecolor=C_IGN, facecolor="none", linewidth=1.2, linestyle="--", label=lbl_ign),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 1.0], w_pad=0.6)
    save_dual(fig, out_dirs, "fig_tinyperson_samples")


def _compute_pr_f1(
    by_id: dict[int, dict[str, Any]],
    preds: dict[int, tuple[np.ndarray, np.ndarray]],
    iou_thr: float = 0.50,
    iod_thr: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute global PR curve & F1-vs-confidence curve using vectorized TinyPerson matching."""
    total_gt = sum(len(rec["pos_arr"]) for rec in by_id.values())
    all_scores: list[np.ndarray] = []
    all_tp: list[np.ndarray] = []
    all_fp: list[np.ndarray] = []

    for iid, rec in by_id.items():
        boxes, scores = preds.get(iid, (np.zeros((0, 4)), np.zeros((0,))))
        if len(scores) == 0:
            continue
        order = np.argsort(-scores, kind="stable")
        boxes = boxes[order]
        scores = scores[order]

        pos = rec["pos_arr"]
        ign = rec["ign_arr"]
        assigned = greedy_assign_first_max(iou_matrix(boxes, pos), np.arange(len(boxes)), iou_thr)
        tp = (assigned >= 0).astype(np.int8)

        fp = np.zeros(len(boxes), dtype=np.int8)
        unmatched = tp == 0
        if np.any(unmatched):
            if len(ign) > 0:
                ign_iod = iod_matrix(boxes[unmatched], ign)
                is_ignored = ign_iod.max(axis=1) > iod_thr
                fp[unmatched] = (~is_ignored).astype(np.int8)
            else:
                fp[unmatched] = 1

        all_scores.append(scores)
        all_tp.append(tp)
        all_fp.append(fp)

    cat_scores = np.concatenate(all_scores)
    cat_tp = np.concatenate(all_tp)
    cat_fp = np.concatenate(all_fp)

    g_order = np.argsort(-cat_scores, kind="stable")
    cat_scores = cat_scores[g_order]
    tp_cum = np.cumsum(cat_tp[g_order], dtype=np.float64)
    fp_cum = np.cumsum(cat_fp[g_order], dtype=np.float64)

    recall = tp_cum / max(total_gt, 1)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1.0)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-9)

    conf_grid = np.linspace(0.02, 0.85, 60)
    idx_conf = np.searchsorted(-cat_scores, -conf_grid, side="right") - 1
    f1_conf = np.where(idx_conf >= 0, f1[np.clip(idx_conf, 0, len(f1) - 1)], 0.0)
    return recall, precision, conf_grid, f1_conf


def generate_pr_f1_curves(
    by_id: dict[int, dict[str, Any]],
    runs_root: Path,
    run_id: str,
    out_dirs: list[Path],
    *,
    lang: str = "vi",
) -> None:
    """Plot PR (IoU=0.50) and F1-Confidence curves for Tiled and Full-1280."""
    models = [
        ("YOLO26n-P2 Base", "tp80_yolo26n_base", C_BASE),
        ("+ NWD (C=12.8)", "tp80_yolo26n_nwd", C_NWD),
        ("+ GauCon (Đề xuất)" if lang == "vi" else "+ GauCon (Ours)", "tp80_yolo26n_lgt", C_OURS),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(FIG_W_FULL, 2.75))
    ax_pr, ax_f1 = axes

    for label, exp_name, color in models:
        tiled_p = _load_predictions(
            runs_root / exp_name / run_id / "metrics/test_predictions_tiled.json",
            {rec["name"]: iid for iid, rec in by_id.items()},
        )
        full_p = _load_predictions(
            runs_root / exp_name / run_id / "metrics/test_predictions.json",
            {rec["name"]: iid for iid, rec in by_id.items()},
        )

        rec_t, prec_t, conf_t, f1_t = _compute_pr_f1(by_id, tiled_p)
        rec_f, prec_f, conf_f, f1_f = _compute_pr_f1(by_id, full_p)

        step_t = max(1, len(rec_t) // 400)
        step_f = max(1, len(rec_f) // 400)
        ax_pr.plot(rec_t[::step_t], prec_t[::step_t], color=color, lw=1.6, linestyle="-", label=f"{label} (Tiled)")
        ax_pr.plot(rec_f[::step_f], prec_f[::step_f], color=color, lw=1.2, linestyle="--", alpha=0.85, label=f"{label} (Full)")

        best_idx = int(np.argmax(f1_t))
        ax_f1.plot(conf_t, f1_t, color=color, lw=1.6, linestyle="-", label=f"{label} (max F1={f1_t[best_idx]:.3f}@{conf_t[best_idx]:.2f})")
        ax_f1.plot(conf_f, f1_f, color=color, lw=1.2, linestyle="--", alpha=0.85)

    if lang == "en":
        ax_pr.set_title("(a) Precision–Recall Curve (IoU = 0.50)", fontsize=8.5, fontweight="bold")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_f1.set_title("(b) F1–Confidence Curve (Tiled: solid, Full: dashed)", fontsize=8.3, fontweight="bold")
        ax_f1.set_xlabel("Confidence Threshold")
        ax_f1.set_ylabel("F1 Score")
    else:
        ax_pr.set_title("(a) Đường cong Precision–Recall (IoU = 0,50)", fontsize=8.5, fontweight="bold")
        ax_pr.set_xlabel("Độ phủ (Recall)")
        ax_pr.set_ylabel("Độ chính xác (Precision)")
        ax_f1.set_title("(b) Đường cong F1–Confidence (Tiled: liền, Full: đứt)", fontsize=8.3, fontweight="bold")
        ax_f1.set_xlabel("Ngưỡng độ tin cậy (Confidence)")
        ax_f1.set_ylabel("Điểm F1")

    ax_pr.set_xlim(0.0, 0.78)
    ax_pr.set_ylim(0.0, 1.0)
    ax_pr.grid(True, linestyle=":", alpha=0.5)
    ax_pr.legend(fontsize=6.3, loc="upper right", frameon=True)

    ax_f1.set_xlim(0.0, 0.85)
    ax_f1.set_ylim(0.0, 0.78)
    ax_f1.grid(True, linestyle=":", alpha=0.5)
    ax_f1.legend(fontsize=6.5, loc="upper right", frameon=True)

    sns.despine(fig=fig)
    fig.tight_layout(w_pad=1.0)
    save_dual(fig, out_dirs, "fig_gaucon_pr_f1")


def generate_failure_cases(
    by_id: dict[int, dict[str, Any]],
    runs_root: Path,
    run_id: str,
    img_root: Path,
    out_dirs: list[Path],
    *,
    lang: str = "vi",
) -> None:
    """Generate 3-panel zoom-in figure of representative GauCon failure cases."""
    name_to_id = {rec["name"]: iid for iid, rec in by_id.items()}
    gau_tiled = _load_predictions(runs_root / "tp80_yolo26n_lgt" / run_id / "metrics/test_predictions_tiled.json", name_to_id)
    gau_full = _load_predictions(runs_root / "tp80_yolo26n_lgt" / run_id / "metrics/test_predictions.json", name_to_id)

    conf = 0.25
    miss_t1_rec, fp_bkg_rec, miss_full_rec = None, None, None
    best_m1, best_fp, best_mf = -1, -1, -1

    for iid, rec in by_id.items():
        pos, ign = rec["pos_arr"], rec["ign_arr"]
        if len(pos) < 3:
            continue
        tb, ts = gau_tiled.get(iid, (np.zeros((0, 4)), np.zeros((0,))))
        tb = tb[ts >= conf]
        fb, fs = gau_full.get(iid, (np.zeros((0, 4)), np.zeros((0,))))
        fb = fb[fs >= conf]

        sizes = np.sqrt(np.maximum(pos[:, 2] - pos[:, 0], 0) * np.maximum(pos[:, 3] - pos[:, 1], 0))
        t1_mask = (sizes >= 2.0) & (sizes < 8.0)
        if np.any(t1_mask):
            iou_t = iou_matrix(tb, pos)
            matched_gt = iou_t.max(axis=0) >= 0.50 if len(tb) > 0 else np.zeros(len(pos), dtype=bool)
            n_miss_t1 = int(np.sum(t1_mask & (~matched_gt)))
            if n_miss_t1 > best_m1:
                best_m1 = n_miss_t1
                miss_t1_rec = (rec, tb, pos[~matched_gt])

        if len(tb) > 0:
            iou_t = iou_matrix(tb, pos)
            unmatched = iou_t.max(axis=1) < 0.50
            if len(ign) > 0 and np.any(unmatched):
                unmatched[unmatched] = iod_matrix(tb[unmatched], ign).max(axis=1) <= 0.50
            n_fp = int(np.sum(unmatched))
            if n_fp > best_fp and len(pos) <= 25:
                best_fp = n_fp
                fp_bkg_rec = (rec, tb[unmatched], tb[~unmatched])

        iou_f = iou_matrix(fb, pos)
        matched_f = iou_f.max(axis=0) >= 0.50 if len(fb) > 0 else np.zeros(len(pos), dtype=bool)
        n_miss_f = int(np.sum(~matched_f))
        if (
            n_miss_f > best_mf
            and np.sum(matched_f) >= 4
            and len(pos) <= 35
            and (miss_t1_rec is None or rec["name"] != miss_t1_rec[0]["name"])
        ):
            best_mf = n_miss_f
            miss_full_rec = (rec, fb, pos[~matched_f])

    if lang == "en":
        panels = [
            (miss_t1_rec, "(a) Missed tiny1 target\non sea waves (Tiled)", "miss"),
            (fp_bkg_rec, "(b) Background FP on\nwaves / coastal rocks (Tiled)", "fp"),
            (miss_full_rec, "(c) Missed 2–4 px person\ndownscaled at 1280 (Full)", "miss"),
        ]
        lbl_gt, lbl_pred, lbl_err = "Ground Truth (GT)", "GauCon Prediction", "Missed GT (FN) / False Pos (FP)"
    else:
        panels = [
            (miss_t1_rec, "(a) Bỏ sót mục tiêu tiny1\ntrên sóng biển (Tiled)", "miss"),
            (fp_bkg_rec, "(b) Dương giả trên nền\nsóng / đá ven bờ (Tiled)", "fp"),
            (miss_full_rec, "(c) Bỏ sót người 2–4 px\nkhi co về 1280 (Full)", "miss"),
        ]
        lbl_gt, lbl_pred, lbl_err = "Nhãn thật (GT)", "Dự đoán GauCon", "Bỏ sót (FN) / Dương giả (FP)"

    fig, axes = plt.subplots(1, 3, figsize=(FIG_W_FULL, 2.65))
    for ax, (item, title, mode) in zip(axes, panels, strict=True):
        assert item is not None
        rec, box_a, box_b = item
        img = Image.open(img_root / rec["name"]).convert("RGB")
        w, h = img.size
        ax.imshow(img)
        if mode == "miss":
            _draw_boxes(ax, rec["pos_arr"], C_GT, lw=0.8)
            _draw_boxes(ax, box_b, C_ERR, lw=1.0, ls="--")
            _draw_boxes(ax, box_a, C_OURS, lw=0.8)
            focus = box_b if len(box_b) > 0 else rec["pos_arr"]
        else:
            _draw_boxes(ax, rec["pos_arr"], C_GT, lw=0.8)
            _draw_boxes(ax, box_a, C_ERR, lw=0.9)
            focus = box_a if len(box_a) > 0 else rec["pos_arr"]

        x0, y0, x1, y1 = _best_cluster_window(focus, w, h, win=min(220, w // 3, h // 2))
        axins = ax.inset_axes([0.48, 0.42, 0.50, 0.54])
        axins.imshow(img)
        if mode == "miss":
            _draw_boxes(axins, rec["pos_arr"], C_GT, lw=1.0)
            _draw_boxes(axins, box_b, C_ERR, lw=1.2, ls="--")
            _draw_boxes(axins, box_a, C_OURS, lw=1.0)
        else:
            _draw_boxes(axins, rec["pos_arr"], C_GT, lw=1.0)
            _draw_boxes(axins, box_a, C_ERR, lw=1.1)
        axins.set_xlim(x0, x1)
        axins.set_ylim(y1, y0)
        axins.set_xticks([])
        axins.set_yticks([])
        for sp in axins.spines.values():
            sp.set_edgecolor("#111827")
            sp.set_linewidth(1.0)
        ax.indicate_inset_zoom(axins, edgecolor="#111827", linewidth=0.9)
        ax.set_title(title, fontsize=7.9, fontweight="bold", pad=4)
        ax.axis("off")

    handles = [
        mpatches.Patch(edgecolor=C_GT, facecolor="none", linewidth=1.1, label=lbl_gt),
        mpatches.Patch(edgecolor=C_OURS, facecolor="none", linewidth=1.1, label=lbl_pred),
        mpatches.Patch(edgecolor=C_ERR, facecolor="none", linewidth=1.1, linestyle="--", label=lbl_err),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 1.0], w_pad=0.6)
    save_dual(fig, out_dirs, "fig_gaucon_failure_cases")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/tinyperson-yolo-v2"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--run-id", default="colab-seed42")
    parser.add_argument("--lang", choices=["en", "vi", "both"], default="both")
    args = parser.parse_args()

    by_id, _ = _load_annotations(args.data_dir / "annotations/tiny_set_test.json")
    img_root = args.data_dir / "images/test"

    for lang_code, out_dirs in resolve_lang_targets(args.lang):
        generate_tinyperson_samples(by_id, img_root, out_dirs, lang=lang_code)
        generate_pr_f1_curves(by_id, args.runs_root, args.run_id, out_dirs, lang=lang_code)
        generate_failure_cases(by_id, args.runs_root, args.run_id, img_root, out_dirs, lang=lang_code)
    print(f"[supplemental] Generated supplemental figures (lang={args.lang}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
