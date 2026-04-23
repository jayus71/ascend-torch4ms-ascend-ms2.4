#!/usr/bin/env python3
"""
YOLO smoke experiment based on Ultralytics official training API:
    from ultralytics import YOLO
    YOLO(...).train(...)

This script keeps existing project code untouched and provides:
1) Fake detection dataset generation (YOLO txt format)
2) torch / torch4ms training smoke runs
3) torch4ms op-hit and missing-core-op report
"""

import argparse
import csv
import hashlib
import json
import os
import random
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import numpy as np

import torch
from PIL import Image

import torch4ms
from torch4ms.tensor import OperatorNotFound, _name_of_func


UTILITY_TORCH_OPS = {
    "torch.__get__",
    "torch._set_grad_enabled",
    "torch.copy_",
    "torch.item",
    "torch.requires_grad_",
    "torch.size",
    "torch.to",
    "torch.zero_",
    "profiler._record_function_enter_new",
    "profiler._record_function_exit",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_op_name(op_name: Any) -> str:
    name = _name_of_func(op_name)
    if not isinstance(name, str):
        name = str(name)
    name = name.strip()
    if not name:
        return "unknown"
    if name.startswith(("aten.", "torch.", "torchvision.", "_c10d_functional.", "xla.")):
        return name
    if "." in name:
        return name
    return f"torch.{name}"


def collect_registered_ops(env) -> set[str]:
    registered = set()
    for k in list(getattr(env, "_ops", {}).keys()) + list(getattr(env, "_decomps", {}).keys()):
        registered.add(normalize_op_name(k))
    return registered


def make_fake_yolo_dataset(root: Path, num_train: int, num_val: int, img_size: int, num_classes: int) -> Path:
    images_train = root / "images" / "train"
    images_val = root / "images" / "val"
    labels_train = root / "labels" / "train"
    labels_val = root / "labels" / "val"
    for p in [images_train, images_val, labels_train, labels_val]:
        p.mkdir(parents=True, exist_ok=True)

    def write_split(images_dir: Path, labels_dir: Path, n: int, prefix: str):
        for i in range(n):
            arr = np.random.randint(0, 255, size=(img_size, img_size, 3), dtype=np.uint8)
            img = Image.fromarray(arr, mode="RGB")
            stem = f"{prefix}_{i:05d}"
            img_path = images_dir / f"{stem}.jpg"
            label_path = labels_dir / f"{stem}.txt"
            img.save(img_path)

            cls = np.random.randint(0, num_classes)
            cx = 0.5 + (np.random.rand() - 0.5) * 0.2
            cy = 0.5 + (np.random.rand() - 0.5) * 0.2
            w = 0.2 + np.random.rand() * 0.3
            h = 0.2 + np.random.rand() * 0.3
            cx = float(np.clip(cx, 0.05, 0.95))
            cy = float(np.clip(cy, 0.05, 0.95))
            w = float(np.clip(w, 0.05, 0.9))
            h = float(np.clip(h, 0.05, 0.9))

            with open(label_path, "w", encoding="utf-8") as f:
                f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    write_split(images_train, labels_train, num_train, "train")
    write_split(images_val, labels_val, num_val, "val")

    names = [f"class_{i}" for i in range(num_classes)]
    yaml_path = root / "data.yaml"
    yaml_text = (
        f"path: {root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {num_classes}\n"
        f"names: {names}\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)
    return yaml_path


def _read_ultralytics_metrics(project: str, run_name: str) -> dict:
    csv_path = Path(project).resolve() / run_name / "results.csv"
    if not csv_path.exists():
        return {}
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    last = rows[-1]
    keep_keys = [
        "epoch",
        "train/box_loss",
        "train/cls_loss",
        "train/dfl_loss",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]
    out = {}
    for k in keep_keys:
        if k in last and last[k] not in ("", None):
            try:
                out[k] = float(last[k])
            except Exception:
                out[k] = last[k]
    return out


def _patch_ultralytics_collate():
    import ultralytics.data.dataset as uds

    original = uds.YOLODataset.collate_fn

    def patched_collate_fn(batch):
        new_batch = {}
        batch = [dict(sorted(b.items())) for b in batch]
        keys = batch[0].keys()
        values = list(zip(*[list(b.values()) for b in batch]))
        for i, k in enumerate(keys):
            value = values[i]
            if k in {"img", "text_feats", "sem_masks"}:
                value = torch.stack(value, 0)
            elif k == "visuals":
                value = torch.nn.utils.rnn.pad_sequence(value, batch_first=True)
            if k in {"masks", "keypoints", "bboxes", "cls", "segments", "obb"}:
                value = torch.cat(value, 0)
            new_batch[k] = value

        batch_idx = list(new_batch["batch_idx"])
        fixed = []
        for i, bi in enumerate(batch_idx):
            if isinstance(bi, torch.Tensor):
                t = bi.reshape(-1).to(torch.int64)
            else:
                t = torch.as_tensor([bi], dtype=torch.int64)
            fixed.append(t + i)
        new_batch["batch_idx"] = torch.cat(fixed, 0)
        return new_batch

    uds.YOLODataset.collate_fn = staticmethod(patched_collate_fn)
    return uds, original


def _patch_ultralytics_validator_debug():
    import ultralytics.models.yolo.detect.val as detect_val

    original = detect_val.DetectionValidator.update_metrics

    def _to_numpy_safe(x):
        if isinstance(x, torch4ms.tensor.Tensor):
            try:
                return x._elem.asnumpy()
            except Exception:
                return np.array([])
        try:
            import mindspore as ms
            if isinstance(x, ms.Tensor):
                return x.asnumpy()
        except Exception:
            pass
        try:
            return x.detach().cpu().numpy()
        except Exception:
            try:
                return np.asarray(x)
            except Exception:
                return np.array([])

    def patched_update_metrics(self, preds, batch):
        batch_cls_np = _to_numpy_safe(batch["cls"])
        if batch_cls_np.size and (np.isnan(batch_cls_np).any() or (batch_cls_np < 0).any()):
            raise RuntimeError(
                "DEBUG_BAD_BATCH_CLS "
                f"shape={tuple(batch_cls_np.shape)} "
                f"min={np.nanmin(batch_cls_np)} "
                f"max={np.nanmax(batch_cls_np)} "
                f"sample={batch_cls_np[:20].reshape(-1).tolist()}"
            )

        for si, pred in enumerate(preds):
            idx = batch["batch_idx"] == si
            idx_np = _to_numpy_safe(idx)
            idx_true = int(np.nansum(idx_np.astype(np.int64))) if idx_np.size else -1
            cls_direct = batch["cls"][idx]
            cls_direct_np = _to_numpy_safe(cls_direct)
            if cls_direct_np.size and (np.isnan(cls_direct_np).any() or (cls_direct_np < 0).any()):
                expected_np = np.array([])
                try:
                    if batch_cls_np.size and idx_np.size:
                        expected_np = batch_cls_np[idx_np.astype(np.bool_)]
                except Exception:
                    expected_np = np.array([])
                raise RuntimeError(
                    "DEBUG_BAD_TARGET_CLS_DIRECT "
                    f"si={si} "
                    f"batch_cls_type={type(batch['cls'])} "
                    f"batch_cls_is_t4ms={isinstance(batch['cls'], torch4ms.tensor.Tensor)} "
                    f"batch_cls_shape={tuple(batch_cls_np.shape) if batch_cls_np.size else ()} "
                    f"batch_cls_sample={batch_cls_np[:20].reshape(-1).tolist() if batch_cls_np.size else []} "
                    f"idx_dtype={getattr(idx, 'dtype', type(idx))} "
                    f"idx_is_t4ms={isinstance(idx, torch4ms.tensor.Tensor)} "
                    f"idx_shape={tuple(getattr(idx, 'shape', ()))} "
                    f"idx_true={idx_true} "
                    f"idx_sample={idx_np[:20].reshape(-1).tolist() if idx_np.size else []} "
                    f"shape={tuple(cls_direct_np.shape)} "
                    f"min={np.nanmin(cls_direct_np)} "
                    f"max={np.nanmax(cls_direct_np)} "
                    f"sample={cls_direct_np[:20].reshape(-1).tolist()} "
                    f"expected_shape={tuple(expected_np.shape) if expected_np.size else ()} "
                    f"expected_sample={expected_np[:20].reshape(-1).tolist() if expected_np.size else []}"
                )
            pbatch = self._prepare_batch(si, batch)
            cls = pbatch["cls"]
            cls_np = _to_numpy_safe(cls)
            if idx_true > 0 and cls_np.size == 0:
                raise RuntimeError(
                    "DEBUG_EMPTY_TARGET_CLS "
                    f"si={si} "
                    f"batch_cls_shape={tuple(batch_cls_np.shape) if batch_cls_np.size else ()} "
                    f"idx_shape={tuple(getattr(idx, 'shape', ()))} "
                    f"idx_true={idx_true} "
                    f"direct_shape={tuple(cls_direct_np.shape) if cls_direct_np.size else ()} "
                    f"prepared_shape={tuple(getattr(cls, 'shape', ()))} "
                    f"prepared_dtype={getattr(cls, 'dtype', type(cls))}"
                )
            if cls_np.size and (np.isnan(cls_np).any() or (cls_np < 0).any()):
                raise RuntimeError(
                    "DEBUG_BAD_TARGET_CLS "
                    f"si={si} "
                    f"idx_dtype={getattr(idx, 'dtype', type(idx))} "
                    f"idx_shape={tuple(getattr(idx, 'shape', ()))} "
                    f"idx_true={idx_true} "
                    f"idx_sample={idx_np[:20].reshape(-1).tolist() if idx_np.size else []} "
                    f"shape={tuple(cls_np.shape)} "
                    f"min={np.nanmin(cls_np)} "
                    f"max={np.nanmax(cls_np)} "
                    f"sample={cls_np[:20].tolist()}"
                )
        return original(self, preds, batch)

    detect_val.DetectionValidator.update_metrics = patched_update_metrics
    return detect_val, original


def _patch_ultralytics_train_debug():
    import ultralytics.models.yolo.detect.train as detect_train

    original = detect_train.DetectionTrainer.preprocess_batch
    state = {"count": 0}

    def _to_numpy_safe(x):
        if isinstance(x, torch4ms.tensor.Tensor):
            try:
                return x._elem.asnumpy()
            except Exception:
                return np.array([])
        try:
            import mindspore as ms
            if isinstance(x, ms.Tensor):
                return x.asnumpy()
        except Exception:
            pass
        try:
            return x.detach().cpu().numpy()
        except Exception:
            try:
                return np.asarray(x)
            except Exception:
                return np.array([])

    def patched_preprocess_batch(self, batch):
        out = original(self, batch)
        if state["count"] < 3:
            cls_np = _to_numpy_safe(out.get("cls"))
            bidx_np = _to_numpy_safe(out.get("batch_idx"))
            bboxes_np = _to_numpy_safe(out.get("bboxes"))
            uniq_bidx = np.unique(bidx_np).tolist() if bidx_np.size else []
            bbox_min = float(np.min(bboxes_np)) if bboxes_np.size else None
            bbox_max = float(np.max(bboxes_np)) if bboxes_np.size else None
            print(
                "[DEBUG_TRAIN_BATCH]",
                f"i={state['count']}",
                f"cls_shape={tuple(cls_np.shape) if cls_np.size else ()}",
                f"cls_sample={cls_np[:10].reshape(-1).tolist() if cls_np.size else []}",
                f"bboxes_shape={tuple(bboxes_np.shape) if bboxes_np.size else ()}",
                f"bboxes_min={bbox_min}",
                f"bboxes_max={bbox_max}",
                f"bboxes_sample={bboxes_np[:4].reshape(-1).tolist() if bboxes_np.size else []}",
                f"batch_idx_shape={tuple(bidx_np.shape) if bidx_np.size else ()}",
                f"batch_idx_unique={uniq_bidx}",
            )
        state["count"] += 1
        return out

    detect_train.DetectionTrainer.preprocess_batch = patched_preprocess_batch
    return detect_train, original


def _patch_ultralytics_loss_debug():
    from ultralytics.utils import loss as ul_loss

    original = ul_loss.v8DetectionLoss.__call__
    state = {"count": 0}

    def _to_numpy_safe(x):
        try:
            import torch4ms
            if isinstance(x, torch4ms.tensor.Tensor):
                return x.numpy()
        except Exception:
            pass
        try:
            import mindspore as ms
            if isinstance(x, ms.Tensor):
                return x.asnumpy()
        except Exception:
            pass
        try:
            return x.detach().cpu().numpy()
        except Exception:
            try:
                return np.asarray(x)
            except Exception:
                return np.array([])

    def patched_call(self, preds, batch):
        out = original(self, preds, batch)
        if state["count"] < 3:
            def _stat_arr(x):
                if isinstance(x, dict):
                    return {"type": "dict", "keys": list(x.keys())[:8]}
                if isinstance(x, (list, tuple)) and len(x) > 0 and isinstance(x[0], dict):
                    return {"type": type(x).__name__, "len": len(x), "first_keys": list(x[0].keys())[:8]}
                a = _to_numpy_safe(x)
                if not hasattr(a, "size") or a.size == 0:
                    return {"shape": (), "min": None, "max": None, "mean": None}
                flat = a.reshape(-1)
                if getattr(flat, "dtype", None) is not None and flat.dtype == object:
                    return {"shape": tuple(a.shape), "dtype": "object"}
                return {
                    "shape": tuple(a.shape),
                    "min": float(np.min(flat)),
                    "max": float(np.max(flat)),
                    "mean": float(np.mean(flat)),
                }

            try:
                total, items = out
            except Exception:
                total, items = out, None
            total_np = _to_numpy_safe(total)
            items_np = _to_numpy_safe(items) if items is not None else np.array([])
            pred0 = preds[0] if isinstance(preds, (list, tuple)) and len(preds) > 0 else preds
            batch_cls = batch.get("cls", None) if isinstance(batch, dict) else None
            batch_bbox = batch.get("bboxes", None) if isinstance(batch, dict) else None
            print(
                "[DEBUG_LOSS]",
                f"i={state['count']}",
                f"total_shape={tuple(total_np.shape) if hasattr(total_np, 'shape') else ()}",
                f"total={total_np.reshape(-1).tolist() if hasattr(total_np, 'reshape') else total_np}",
                f"items_shape={tuple(items_np.shape) if hasattr(items_np, 'shape') else ()}",
                f"items={items_np.reshape(-1).tolist() if hasattr(items_np, 'reshape') and items_np.size else []}",
                f"pred0={_stat_arr(pred0)}",
                f"cls={_stat_arr(batch_cls)}",
                f"bbox={_stat_arr(batch_bbox)}",
            )
        state["count"] += 1
        return out

    ul_loss.v8DetectionLoss.__call__ = patched_call
    return ul_loss, original


def _patch_ultralytics_loss_core_debug():
    from ultralytics.utils import loss as ul_loss

    original = ul_loss.v8DetectionLoss.get_assigned_targets_and_loss
    state = {"count": 0}

    def _to_numpy_safe(x):
        try:
            import torch4ms
            if isinstance(x, torch4ms.tensor.Tensor):
                return x.numpy()
        except Exception:
            pass
        try:
            import mindspore as ms
            if isinstance(x, ms.Tensor):
                return x.asnumpy()
        except Exception:
            pass
        try:
            return x.detach().cpu().numpy()
        except Exception:
            try:
                return np.asarray(x)
            except Exception:
                return np.array([])

    def _num(x):
        a = _to_numpy_safe(x)
        if getattr(a, "size", 0) == 0:
            return None
        return float(a.reshape(-1)[0])

    def _safe_sum(x):
        a = _to_numpy_safe(x)
        if getattr(a, "size", 0) == 0:
            return 0.0
        return float(np.sum(a))

    def _safe_minmax(x):
        a = _to_numpy_safe(x)
        if getattr(a, "size", 0) == 0:
            return (None, None)
        flat = a.reshape(-1)
        return (float(np.min(flat)), float(np.max(flat)))

    def patched_get_assigned_targets_and_loss(self, preds, batch):
        out = original(self, preds, batch)
        if state["count"] < 3:
            try:
                (fg_mask, _, _, _, _), loss_vec, _ = out
                pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
                targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
                imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_scores.dtype) * self.stride[0]
                targets_p = self.preprocess(targets.to(self.device), pred_scores.shape[0], scale_tensor=imgsz[[1, 0, 1, 0]])
                gt_labels, gt_bboxes = targets_p.split((1, 4), 2)
                mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
                pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
                anchor_points, stride_tensor = ul_loss.make_anchors(preds["feats"], self.stride, 0.5)
                pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
                _, _, target_scores, fg_mask2, _ = self.assigner(
                    pred_scores.detach().sigmoid(),
                    (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
                    anchor_points * stride_tensor,
                    gt_labels,
                    gt_bboxes,
                    mask_gt,
                )
                target_scores_raw_sum = target_scores.sum()
                target_scores_sum = max(target_scores_raw_sum, 1)
                cls_raw = self.bce(pred_scores, target_scores.to(pred_scores.dtype)).sum()
                tmp_loss = torch.zeros(3, device=self.device)
                tmp_loss[1] = cls_raw / target_scores_sum
                bb_min, bb_max = _safe_minmax(batch["bboxes"])
                t_min, t_max = _safe_minmax(targets)
                tp_min, tp_max = _safe_minmax(targets_p)
                gtb_min, gtb_max = _safe_minmax(gt_bboxes)
                print(
                    "[DEBUG_LOSS_CORE]",
                    f"i={state['count']}",
                    f"batch_bbox_sum={_safe_sum(batch['bboxes'])}",
                    f"batch_bbox_min={bb_min}",
                    f"batch_bbox_max={bb_max}",
                    f"targets_sum={_safe_sum(targets)}",
                    f"targets_min={t_min}",
                    f"targets_max={t_max}",
                    f"targets_p_sum={_safe_sum(targets_p)}",
                    f"targets_p_min={tp_min}",
                    f"targets_p_max={tp_max}",
                    f"gt_bboxes_sum={_safe_sum(gt_bboxes)}",
                    f"gt_bboxes_min={gtb_min}",
                    f"gt_bboxes_max={gtb_max}",
                    f"fg_mask_sum={_safe_sum(fg_mask)}",
                    f"fg_mask2_sum={_safe_sum(fg_mask2)}",
                    f"target_scores_raw_sum={_num(target_scores_raw_sum)}",
                    f"target_scores_sum={_num(target_scores_sum)}",
                    f"cls_raw={_num(cls_raw)}",
                    f"tmp_loss={_to_numpy_safe(tmp_loss).reshape(-1).tolist() if getattr(_to_numpy_safe(tmp_loss), 'size', 0) else []}",
                    f"loss_vec={_to_numpy_safe(loss_vec).reshape(-1).tolist() if getattr(_to_numpy_safe(loss_vec), 'size', 0) else []}",
                )
            except Exception as e:
                print("[DEBUG_LOSS_CORE_ERR]", type(e).__name__, str(e))
        state["count"] += 1
        return out

    ul_loss.v8DetectionLoss.get_assigned_targets_and_loss = patched_get_assigned_targets_and_loss
    return ul_loss, original


def _patch_ultralytics_loss_preprocess_debug():
    from ultralytics.utils import loss as ul_loss

    original = ul_loss.v8DetectionLoss.preprocess

    def _to_numpy_safe(x):
        try:
            import torch4ms
            if isinstance(x, torch4ms.tensor.Tensor):
                return x.numpy()
        except Exception:
            pass
        try:
            import mindspore as ms
            if isinstance(x, ms.Tensor):
                return x.asnumpy()
        except Exception:
            pass
        try:
            return x.detach().cpu().numpy()
        except Exception:
            try:
                return np.asarray(x)
            except Exception:
                return np.array([])

    state = {"count": 0}

    def patched_preprocess(self, targets, batch_size, scale_tensor):
        try:
            out = original(self, targets, batch_size, scale_tensor)
            if state["count"] < 4:
                t_np = _to_numpy_safe(targets)
                s_np = _to_numpy_safe(scale_tensor)
                o_np = _to_numpy_safe(out)
                print(
                    "[DEBUG_PREPROCESS_OK]",
                    f"i={state['count']}",
                    f"batch_size={batch_size}",
                    f"targets_shape={tuple(t_np.shape) if hasattr(t_np, 'shape') else ()}",
                    f"targets_sum={float(np.sum(t_np)) if getattr(t_np, 'size', 0) else 0.0}",
                    f"scale_shape={tuple(s_np.shape) if hasattr(s_np, 'shape') else ()}",
                    f"out_shape={tuple(o_np.shape) if hasattr(o_np, 'shape') else ()}",
                    f"out_sum={float(np.sum(o_np)) if getattr(o_np, 'size', 0) else 0.0}",
                    f"out_bbox_sum={float(np.sum(o_np[..., 1:5])) if getattr(o_np, 'size', 0) and o_np.ndim >= 3 else 0.0}",
                )
                state["count"] += 1
            return out
        except Exception as e:
            try:
                t_np = _to_numpy_safe(targets)
                s_np = _to_numpy_safe(scale_tensor)
                msg = [
                    "[DEBUG_PREPROCESS_ERR]",
                    f"err_type={type(e).__name__}",
                    f"err={e}",
                    f"batch_size={batch_size}",
                    f"targets_shape={tuple(t_np.shape) if hasattr(t_np, 'shape') else ()}",
                    f"targets_sample={t_np[:8].tolist() if getattr(t_np, 'size', 0) else []}",
                    f"scale_shape={tuple(s_np.shape) if hasattr(s_np, 'shape') else ()}",
                    f"scale={s_np.reshape(-1).tolist() if getattr(s_np, 'size', 0) else []}",
                ]
                if getattr(t_np, "size", 0) and t_np.ndim >= 2 and t_np.shape[1] >= 1:
                    bidx = t_np[:, 0].astype(np.int64)
                    uniq, cnt = np.unique(bidx, return_counts=True)
                    msg.append(f"batch_idx_unique={uniq.tolist()}")
                    msg.append(f"batch_idx_counts={cnt.tolist()}")
                    offsets = np.zeros(batch_size + 1, dtype=np.int64)
                    add_idx = bidx + 1
                    valid = (add_idx >= 0) & (add_idx < offsets.shape[0])
                    np.add.at(offsets, add_idx[valid], 1)
                    offsets = np.cumsum(offsets)
                    within = np.arange(bidx.shape[0], dtype=np.int64) - offsets[bidx]
                    msg.append(f"within_min={int(within.min()) if within.size else 0}")
                    msg.append(f"within_max={int(within.max()) if within.size else 0}")
                print(" ".join(msg))
            except Exception as dbg_e:
                print("[DEBUG_PREPROCESS_ERR_LOG_FAIL]", type(dbg_e).__name__, str(dbg_e))
            raise

    ul_loss.v8DetectionLoss.preprocess = patched_preprocess
    return ul_loss, original


def _patch_ultralytics_loss_preprocess_compat():
    from ultralytics.utils import loss as ul_loss

    original = ul_loss.v8DetectionLoss.preprocess

    def _to_numpy_safe(x):
        try:
            import torch4ms
            if isinstance(x, torch4ms.tensor.Tensor):
                return x.numpy()
        except Exception:
            pass
        try:
            import mindspore as ms
            if isinstance(x, ms.Tensor):
                return x.asnumpy()
        except Exception:
            pass
        try:
            return x.detach().cpu().numpy()
        except Exception:
            return np.asarray(x)

    state = {"count": 0}

    def patched_preprocess(self, targets, batch_size, scale_tensor):
        # Compatibility-first fallback for torch4ms:
        # avoid advanced indexing/scatter path that is unstable in current stack.
        t_np = _to_numpy_safe(targets)
        s_np = _to_numpy_safe(scale_tensor)
        nl, ne = int(t_np.shape[0]), int(t_np.shape[1])
        if nl == 0:
            return torch.zeros(batch_size, 0, ne - 1, device=self.device)

        batch_idx_np = t_np[:, 0].astype(np.int64)
        valid = (batch_idx_np >= 0) & (batch_idx_np < int(batch_size))
        if not np.all(valid):
            batch_idx_np = np.where(valid, batch_idx_np, 0)
        counts = np.bincount(batch_idx_np, minlength=int(batch_size))
        max_count = int(counts.max()) if counts.size else 0
        out_np = np.zeros((int(batch_size), max_count, ne - 1), dtype=np.float32)

        for bi in range(int(batch_size)):
            rows = t_np[batch_idx_np == bi, 1:]
            if rows.size == 0:
                continue
            out_np[bi, : rows.shape[0], :] = rows.astype(np.float32)

        # xywh -> xyxy in NumPy to avoid torch4ms slice assignment instability.
        pre_bbox_np = out_np[..., 1:5].copy()
        if getattr(s_np, "size", 0):
            pre_bbox_np = pre_bbox_np * s_np.reshape(1, 1, 4).astype(np.float32)
        x = pre_bbox_np[..., 0]
        y = pre_bbox_np[..., 1]
        w = pre_bbox_np[..., 2]
        h = pre_bbox_np[..., 3]
        post_bbox_np = np.stack((x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0), axis=-1)
        out_np[..., 1:5] = post_bbox_np
        out = torch.as_tensor(out_np, device=self.device)

        if os.environ.get("TORCH4MS_DEBUG_PREPROCESS_COMPAT", "0") == "1" and state["count"] < 4:
            try:
                out_np = _to_numpy_safe(out)
                print(
                    "[DEBUG_PREPROCESS_COMPAT]",
                    f"i={state['count']}",
                    f"nl={nl}",
                    f"ne={ne}",
                    f"counts={counts.tolist()}",
                    f"targets_head={t_np[: min(4, t_np.shape[0]), :].tolist() if getattr(t_np, 'size', 0) else []}",
                    f"out_shape={tuple(out_np.shape) if hasattr(out_np, 'shape') else ()}",
                    f"out_sum={float(np.sum(out_np)) if getattr(out_np, 'size', 0) else 0.0}",
                    f"bbox_pre_sum={float(np.sum(pre_bbox_np)) if getattr(pre_bbox_np, 'size', 0) else 0.0}",
                    f"bbox_post_sum={float(np.sum(post_bbox_np)) if getattr(post_bbox_np, 'size', 0) else 0.0}",
                    f"out_row0={out_np[0, 0, :].tolist() if getattr(out_np, 'size', 0) and out_np.ndim == 3 else []}",
                    f"out_row1={out_np[0, 1, :].tolist() if getattr(out_np, 'size', 0) and out_np.ndim == 3 and out_np.shape[1] > 1 else []}",
                )
            except Exception as e:
                print("[DEBUG_PREPROCESS_COMPAT_ERR]", type(e).__name__, str(e))
        state["count"] += 1
        return out

    ul_loss.v8DetectionLoss.preprocess = patched_preprocess
    return ul_loss, original


def _patch_ultralytics_assigner_debug():
    from ultralytics.utils.tal import TaskAlignedAssigner

    original_get_pos_mask = TaskAlignedAssigner.get_pos_mask
    original_forward_inner = TaskAlignedAssigner._forward
    state = {"count": 0}

    def _to_numpy_safe(x):
        try:
            import torch4ms
            if isinstance(x, torch4ms.tensor.Tensor):
                return x.numpy()
        except Exception:
            pass
        try:
            import mindspore as ms
            if isinstance(x, ms.Tensor):
                return x.asnumpy()
        except Exception:
            pass
        try:
            return x.detach().cpu().numpy()
        except Exception:
            try:
                return np.asarray(x)
            except Exception:
                return np.array([])

    def _safe_sum(x):
        a = _to_numpy_safe(x)
        if getattr(a, "size", 0) == 0:
            return 0.0
        return float(np.sum(a))

    def _safe_minmax(x):
        a = _to_numpy_safe(x)
        if getattr(a, "size", 0) == 0:
            return (None, None)
        flat = a.reshape(-1)
        return (float(np.min(flat)), float(np.max(flat)))

    def patched_get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
        mask_pos, align_metric, overlaps = original_get_pos_mask(
            self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt
        )
        if state["count"] < 4:
            try:
                mask_in_gts = self.select_candidates_in_gts(anc_points, gt_bboxes, mask_gt)
                topk_mask = mask_gt.expand(-1, -1, self.topk).bool()
                mask_topk = self.select_topk_candidates(align_metric, topk_mask=topk_mask)
                amn, amx = _safe_minmax(align_metric)
                omn, omx = _safe_minmax(overlaps)
                print(
                    "[DEBUG_ASSIGNER_POS]",
                    f"i={state['count']}",
                    f"mask_gt_sum={_safe_sum(mask_gt)}",
                    f"mask_in_gts_sum={_safe_sum(mask_in_gts)}",
                    f"mask_topk_sum={_safe_sum(mask_topk)}",
                    f"mask_pos_sum={_safe_sum(mask_pos)}",
                    f"align_metric_min={amn}",
                    f"align_metric_max={amx}",
                    f"overlaps_min={omn}",
                    f"overlaps_max={omx}",
                )
            except Exception as e:
                print("[DEBUG_ASSIGNER_POS_ERR]", type(e).__name__, str(e))
        return mask_pos, align_metric, overlaps

    def patched_forward_inner(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        out = original_forward_inner(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)
        if state["count"] < 4:
            try:
                target_labels, target_bboxes, target_scores, fg_mask, target_gt_idx = out
                tsn, tsx = _safe_minmax(target_scores)
                print(
                    "[DEBUG_ASSIGNER_OUT]",
                    f"i={state['count']}",
                    f"fg_mask_sum={_safe_sum(fg_mask)}",
                    f"target_scores_sum={_safe_sum(target_scores)}",
                    f"target_scores_min={tsn}",
                    f"target_scores_max={tsx}",
                    f"target_gt_idx_sum={_safe_sum(target_gt_idx)}",
                    f"target_labels_sum={_safe_sum(target_labels)}",
                    f"target_bboxes_sum={_safe_sum(target_bboxes)}",
                )
            except Exception as e:
                print("[DEBUG_ASSIGNER_OUT_ERR]", type(e).__name__, str(e))
        state["count"] += 1
        return out

    TaskAlignedAssigner.get_pos_mask = patched_get_pos_mask
    TaskAlignedAssigner._forward = patched_forward_inner
    return TaskAlignedAssigner, original_get_pos_mask, original_forward_inner


def _patch_ultralytics_assigner_fp32_norm():
    from ultralytics.utils.tal import TaskAlignedAssigner

    original_forward_inner = TaskAlignedAssigner._forward
    state = {"count": 0}

    def patched_forward_inner(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        mask_pos, align_metric, overlaps = self.get_pos_mask(
            pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt
        )

        target_gt_idx, fg_mask, mask_pos = self.select_highest_overlaps(
            mask_pos, overlaps, self.n_max_boxes, align_metric
        )

        target_labels, target_bboxes, target_scores = self.get_targets(gt_labels, gt_bboxes, target_gt_idx, fg_mask)

        # Compatibility-first precision guard:
        # keep TAL normalization in fp32 to avoid tiny align metric underflow.
        align_metric_f = align_metric.to(torch.float32)
        overlaps_f = overlaps.to(torch.float32)
        mask_pos_f = mask_pos.to(torch.float32)
        target_scores_f = target_scores.to(torch.float32)
        eps = float(self.eps)

        align_metric_f = align_metric_f * mask_pos_f
        pos_align_metrics = align_metric_f.amax(dim=-1, keepdim=True)
        pos_overlaps = (overlaps_f * mask_pos_f).amax(dim=-1, keepdim=True)
        norm_align_metric = (align_metric_f * pos_overlaps / (pos_align_metrics + eps)).amax(-2).unsqueeze(-1)
        if state["count"] < 6:
            try:
                nam = norm_align_metric.detach().to("cpu")
                tsb = target_scores_f.detach().to("cpu")
                tsm = (target_scores_f * norm_align_metric).detach().to("cpu")
                print(
                    "[DEBUG_ASSIGNER_FP32N]",
                    f"i={state['count']}",
                    f"fg_mask_sum={float(fg_mask.detach().to('cpu').sum().item())}",
                    f"mask_pos_sum={float(mask_pos.detach().to('cpu').sum().item())}",
                    f"align_sum={float(align_metric_f.detach().to('cpu').sum().item())}",
                    f"overlap_sum={float(overlaps_f.detach().to('cpu').sum().item())}",
                    f"norm_sum={float(nam.sum().item())}",
                    f"norm_min={float(nam.min().item())}",
                    f"norm_max={float(nam.max().item())}",
                    f"target_scores_before_sum={float(tsb.sum().item())}",
                    f"target_scores_after_sum={float(tsm.sum().item())}",
                )
            except Exception as e:
                print("[DEBUG_ASSIGNER_FP32N_ERR]", type(e).__name__, str(e))
        target_scores_f = target_scores_f * norm_align_metric
        state["count"] += 1

        return target_labels, target_bboxes, target_scores_f, fg_mask.bool(), target_gt_idx

    TaskAlignedAssigner._forward = patched_forward_inner
    return TaskAlignedAssigner, original_forward_inner


def _patch_ultralytics_assigner_get_box_metrics_fp32_debug():
    from ultralytics.utils.tal import TaskAlignedAssigner

    original_get_box_metrics = TaskAlignedAssigner.get_box_metrics
    state = {"count": 0}

    def _safe_stats(x):
        try:
            xv = x.detach().to("cpu")
            return (
                float(xv.sum().item()),
                float(xv.min().item()),
                float(xv.max().item()),
                str(xv.dtype),
            )
        except Exception:
            return float("nan"), float("nan"), float("nan"), "n/a"

    def patched_get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt):
        # Compatibility-first precision guard:
        # run metric core in fp32 to avoid silent underflow in mixed dtype paths.
        pd_scores_f = pd_scores.to(torch.float32)
        pd_bboxes_f = pd_bboxes.to(torch.float32)
        gt_bboxes_f = gt_bboxes.to(torch.float32)

        align_metric, overlaps = original_get_box_metrics(
            self, pd_scores_f, pd_bboxes_f, gt_labels, gt_bboxes_f, mask_gt
        )

        if state["count"] < 6:
            try:
                ams, amn, amx, amd = _safe_stats(align_metric)
                ovs, ovn, ovx, ovd = _safe_stats(overlaps)
                print(
                    "[DEBUG_GBM_FP32]",
                    f"i={state['count']}",
                    f"align_sum={ams}",
                    f"align_min={amn}",
                    f"align_max={amx}",
                    f"align_dtype={amd}",
                    f"overlap_sum={ovs}",
                    f"overlap_min={ovn}",
                    f"overlap_max={ovx}",
                    f"overlap_dtype={ovd}",
                    f"pd_scores_dtype={pd_scores.dtype}",
                    f"pd_bboxes_dtype={pd_bboxes.dtype}",
                    f"gt_bboxes_dtype={gt_bboxes.dtype}",
                )
            except Exception as e:
                print("[DEBUG_GBM_FP32_ERR]", type(e).__name__, str(e))
        state["count"] += 1
        return align_metric, overlaps

    TaskAlignedAssigner.get_box_metrics = patched_get_box_metrics
    return TaskAlignedAssigner, original_get_box_metrics


def _patch_ultralytics_threadpool_serial():
    class _SerialThreadPool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def imap(self, func, iterable):
            return map(func, iterable)

    patched = []
    for mod_name in (
        "ultralytics.data.utils",
        "ultralytics.utils.checks",
        "ultralytics.data.base",
        "ultralytics.data.dataset",
    ):
        try:
            mod = __import__(mod_name, fromlist=["ThreadPool"])
            if hasattr(mod, "ThreadPool"):
                setattr(mod, "ThreadPool", _SerialThreadPool)
                patched.append(mod_name)
        except Exception:
            continue
    return patched


def _prepare_shared_init_weights(model_spec: str, out_path: Path, seed: int) -> Path:
    from ultralytics import YOLO

    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(seed))
    model = YOLO(model_spec)
    torch.save(model.model.state_dict(), out_path)
    return out_path


def _patch_ultralytics_loss_step_trace(mode: str, out_path: Path, max_steps: int):
    from ultralytics.utils import loss as ul_loss

    original = ul_loss.v8DetectionLoss.__call__
    state = {"count": 0}
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("")

    def _to_numpy_safe(x):
        try:
            if isinstance(x, torch4ms.tensor.Tensor):
                return x._elem.asnumpy()
        except Exception:
            pass
        try:
            import mindspore as ms

            if isinstance(x, ms.Tensor):
                return x.asnumpy()
        except Exception:
            pass
        try:
            return x.detach().cpu().numpy()
        except Exception:
            try:
                return np.asarray(x)
            except Exception:
                return np.array([])

    def _to_float(x):
        arr = _to_numpy_safe(x)
        if getattr(arr, "size", 0) == 0:
            return None
        return float(arr.reshape(-1)[0])

    def _hash_list(items):
        if not items:
            return None
        joined = "\n".join(str(i) for i in items)
        return hashlib.sha1(joined.encode("utf-8")).hexdigest()

    def _core_stats(self, preds, batch):
        if os.environ.get("TORCH4MS_TRACE_LOSS_CORE", "0") != "1":
            return {}
        try:
            pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
            targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
            imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=pred_scores.dtype) * self.stride[0]
            targets_p = self.preprocess(targets.to(self.device), pred_scores.shape[0], scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets_p.split((1, 4), 2)
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
            pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
            from ultralytics.utils import loss as ul_loss
            anchor_points, stride_tensor = ul_loss.make_anchors(preds["feats"], self.stride, 0.5)
            pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
            _, _, target_scores, fg_mask, _ = self.assigner(
                pred_scores.detach().sigmoid(),
                (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
                anchor_points * stride_tensor,
                gt_labels,
                gt_bboxes,
                mask_gt,
            )
            target_scores_raw_sum = target_scores.sum()
            target_scores_sum = max(target_scores_raw_sum, 1)
            cls_raw = self.bce(pred_scores, target_scores.to(pred_scores.dtype)).sum()
            return {
                "core_fg_mask_sum": _to_float(fg_mask.sum()),
                "core_target_scores_raw_sum": _to_float(target_scores_raw_sum),
                "core_target_scores_sum": _to_float(target_scores_sum),
                "core_cls_raw": _to_float(cls_raw),
            }
        except Exception as e:
            return {"core_error": f"{type(e).__name__}: {e}"}

    def patched_call(self, preds, batch):
        out = original(self, preds, batch)
        if state["count"] < int(max_steps):
            total = None
            items = None
            try:
                total, items = out
            except Exception:
                total = out
            items_np = _to_numpy_safe(items)
            cls_np = _to_numpy_safe(batch.get("cls")) if isinstance(batch, dict) else np.array([])
            bboxes_np = _to_numpy_safe(batch.get("bboxes")) if isinstance(batch, dict) else np.array([])
            bidx_np = _to_numpy_safe(batch.get("batch_idx")) if isinstance(batch, dict) else np.array([])
            img_np = _to_numpy_safe(batch.get("img")) if isinstance(batch, dict) else np.array([])
            im_files = batch.get("im_file") if isinstance(batch, dict) else None
            if isinstance(im_files, (tuple, list)):
                file_list = [str(x) for x in im_files]
            elif isinstance(im_files, str):
                file_list = [im_files]
            else:
                file_list = []
            row = {
                "mode": mode,
                "step": int(state["count"]),
                "loss_total": _to_float(total),
                "box_loss": float(items_np.reshape(-1)[0]) if getattr(items_np, "size", 0) >= 1 else None,
                "cls_loss": float(items_np.reshape(-1)[1]) if getattr(items_np, "size", 0) >= 2 else None,
                "dfl_loss": float(items_np.reshape(-1)[2]) if getattr(items_np, "size", 0) >= 3 else None,
                "num_targets": int(cls_np.size) if getattr(cls_np, "size", 0) else 0,
                "cls_sum": float(cls_np.sum()) if getattr(cls_np, "size", 0) else 0.0,
                "bbox_sum": float(bboxes_np.sum()) if getattr(bboxes_np, "size", 0) else 0.0,
                "batch_idx_sum": float(bidx_np.sum()) if getattr(bidx_np, "size", 0) else 0.0,
                "img_sum": float(img_np.sum()) if getattr(img_np, "size", 0) else 0.0,
                "img_mean": float(img_np.mean()) if getattr(img_np, "size", 0) else 0.0,
                "im_file_hash": _hash_list(file_list),
                "im_file_head": file_list[:2],
                "batch_keys": sorted(list(batch.keys())) if isinstance(batch, dict) else [],
            }
            row.update(_core_stats(self, preds, batch))
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        state["count"] += 1
        return out

    ul_loss.v8DetectionLoss.__call__ = patched_call
    return ul_loss, original, out_path


def run_train_once(mode: str, args, data_yaml: Path) -> dict:
    # Ensure each mode starts from identical RNG state for fair step-by-step comparison.
    set_seed(args.seed)
    try:
        from ultralytics import YOLO
    except Exception as e:  # pragma: no cover
        return {
            "mode": mode,
            "status": "failed",
            "error_type": type(e).__name__,
            "error": (
                f"ultralytics import failed: {e}. "
                "Please install in `mstorch` env, e.g. `pip install ultralytics`."
            ),
        }

    if os.environ.get("TORCH4MS_PATCH_SERIAL_THREADPOOL", "0") == "1":
        patched_tp = _patch_ultralytics_threadpool_serial()
        if patched_tp:
            print("[PATCH_THREADPOOL_SERIAL]", ",".join(patched_tp))

    model = YOLO(args.model)
    if getattr(args, "shared_init", ""):
        init_path = Path(args.shared_init).resolve()
        state = torch.load(init_path, map_location="cpu")
        model.model.load_state_dict(state, strict=True)

    train_kwargs = dict(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        amp=bool(args.amp),
        val=bool(args.val),
        device="cpu",
        workers=0,
        project=str(Path(args.project).resolve()),
        name=f"{args.run_name}_{mode}",
        exist_ok=True,
        pretrained=False,
        save=False,
        plots=False,
        verbose=args.verbose,
    )
    if bool(getattr(args, "det_compare", False)):
        train_kwargs.update(
            dict(
                mosaic=0.0,
                mixup=0.0,
                copy_paste=0.0,
                fliplr=0.0,
                flipud=0.0,
                hsv_h=0.0,
                hsv_s=0.0,
                hsv_v=0.0,
                translate=0.0,
                scale=0.0,
                shear=0.0,
                perspective=0.0,
                degrees=0.0,
                erasing=0.0,
                close_mosaic=0,
            )
        )

    if mode == "torch":
        patched_loss_trace_mod = None
        patched_loss_trace_original = None
        step_trace_path = None
        try:
            if int(getattr(args, "trace_steps", 0)) > 0:
                trace_dir = Path(getattr(args, "trace_dir", "artifacts/yolo_step_trace"))
                step_trace_path = (trace_dir / f"{args.run_name}_{mode}_seed{args.seed}.jsonl").resolve()
                (
                    patched_loss_trace_mod,
                    patched_loss_trace_original,
                    _,
                ) = _patch_ultralytics_loss_step_trace(mode, step_trace_path, int(args.trace_steps))
            _ = model.train(**train_kwargs)
            return {
                "mode": mode,
                "status": "ok",
                "metrics_last_epoch": _read_ultralytics_metrics(train_kwargs["project"], train_kwargs["name"]),
                "step_trace": str(step_trace_path) if step_trace_path is not None else None,
            }
        except Exception as e:
            return {
                "mode": mode,
                "status": "failed",
                "error_type": type(e).__name__,
                "error": str(e),
                "traceback_tail": traceback.format_exc().splitlines()[-12:],
                "step_trace": str(step_trace_path) if step_trace_path is not None else None,
            }
        finally:
            if patched_loss_trace_mod is not None and patched_loss_trace_original is not None:
                patched_loss_trace_mod.v8DetectionLoss.__call__ = patched_loss_trace_original

    env = torch4ms.default_env()
    registered = collect_registered_ops(env)
    hits: Counter[str] = Counter()
    unsupported: Counter[str] = Counter()
    last_op = "unknown"
    original_dispatch = env.dispatch

    def traced_dispatch(op_name, types=None, args=(), kwargs=None):
        nonlocal last_op
        norm = normalize_op_name(op_name)
        last_op = norm
        hits[norm] += 1
        try:
            return original_dispatch(op_name, types, args, kwargs)
        except OperatorNotFound:
            unsupported[norm] += 1
            raise

    env.dispatch = traced_dispatch
    prev_cat_scalar = os.environ.get("TORCH4MS_ALLOW_CAT_SCALAR")
    os.environ["TORCH4MS_ALLOW_CAT_SCALAR"] = "1"
    patched_mod = None
    patched_original = None
    patched_validator_mod = None
    patched_validator_original = None
    patched_train_mod = None
    patched_train_original = None
    patched_loss_mod = None
    patched_loss_original = None
    patched_loss_core_mod = None
    patched_loss_core_original = None
    patched_loss_pre_mod = None
    patched_loss_pre_original = None
    patched_loss_pre_compat_mod = None
    patched_loss_pre_compat_original = None
    patched_assigner_mod = None
    patched_assigner_get_pos_original = None
    patched_assigner_forward_original = None
    patched_assigner_fp32_mod = None
    patched_assigner_fp32_forward_original = None
    patched_gbm_mod = None
    patched_gbm_original = None
    patched_loss_trace_mod = None
    patched_loss_trace_original = None
    step_trace_path = None
    try:
        patched_mod, patched_original = _patch_ultralytics_collate()
        if os.environ.get("TORCH4MS_DEBUG_TARGET_CLS", "0") == "1":
            patched_validator_mod, patched_validator_original = _patch_ultralytics_validator_debug()
            patched_train_mod, patched_train_original = _patch_ultralytics_train_debug()
        if os.environ.get("TORCH4MS_DEBUG_LOSS", "0") == "1":
            patched_loss_mod, patched_loss_original = _patch_ultralytics_loss_debug()
        if os.environ.get("TORCH4MS_DEBUG_LOSS_CORE", "0") == "1":
            patched_loss_core_mod, patched_loss_core_original = _patch_ultralytics_loss_core_debug()
        if os.environ.get("TORCH4MS_DEBUG_PREPROCESS", "0") == "1":
            patched_loss_pre_mod, patched_loss_pre_original = _patch_ultralytics_loss_preprocess_debug()
        if os.environ.get("TORCH4MS_PATCH_PREPROCESS", "0") == "1":
            patched_loss_pre_compat_mod, patched_loss_pre_compat_original = _patch_ultralytics_loss_preprocess_compat()
        if os.environ.get("TORCH4MS_DEBUG_ASSIGNER", "0") == "1":
            (
                patched_assigner_mod,
                patched_assigner_get_pos_original,
                patched_assigner_forward_original,
            ) = _patch_ultralytics_assigner_debug()
        if os.environ.get("TORCH4MS_PATCH_ASSIGNER_FP32", "0") == "1":
            patched_assigner_fp32_mod, patched_assigner_fp32_forward_original = _patch_ultralytics_assigner_fp32_norm()
        if os.environ.get("TORCH4MS_PATCH_GBM_FP32_DEBUG", "0") == "1":
            patched_gbm_mod, patched_gbm_original = _patch_ultralytics_assigner_get_box_metrics_fp32_debug()
        if int(getattr(args, "trace_steps", 0)) > 0:
            trace_dir = Path(getattr(args, "trace_dir", "artifacts/yolo_step_trace"))
            step_trace_path = (trace_dir / f"{args.run_name}_{mode}_seed{args.seed}.jsonl").resolve()
            (
                patched_loss_trace_mod,
                patched_loss_trace_original,
                _,
            ) = _patch_ultralytics_loss_step_trace(mode, step_trace_path, int(args.trace_steps))
        with env:
            _ = model.train(**train_kwargs)
        all_hit_ops = sorted(hits.keys())
        missing_hit_ops = sorted([op for op in all_hit_ops if op not in registered])
        missing_core_ops = sorted(
            [
                op
                for op in missing_hit_ops
                if op.startswith(("aten.", "torchvision.")) or (op.startswith("torch.") and op not in UTILITY_TORCH_OPS)
            ]
        )
        return {
            "mode": mode,
            "status": "ok",
            "last_op": last_op,
            "unique_hit_ops_total": len(all_hit_ops),
            "missing_hit_ops_total": len(missing_hit_ops),
            "missing_core_ops_total": len(missing_core_ops),
            "missing_core_ops": missing_core_ops,
            "unsupported_ops_by_count": dict(unsupported.most_common()),
            "metrics_last_epoch": _read_ultralytics_metrics(train_kwargs["project"], train_kwargs["name"]),
            "step_trace": str(step_trace_path) if step_trace_path is not None else None,
        }
    except Exception as e:
        all_hit_ops = sorted(hits.keys())
        missing_hit_ops = sorted([op for op in all_hit_ops if op not in registered])
        missing_core_ops = sorted(
            [
                op
                for op in missing_hit_ops
                if op.startswith(("aten.", "torchvision.")) or (op.startswith("torch.") and op not in UTILITY_TORCH_OPS)
            ]
        )
        return {
            "mode": mode,
            "status": "failed",
            "error_type": type(e).__name__,
            "error": str(e),
            "last_op": last_op,
            "unique_hit_ops_before_fail": len(all_hit_ops),
            "missing_hit_ops_before_fail": len(missing_hit_ops),
            "missing_core_ops_before_fail": len(missing_core_ops),
            "first_20_missing_core_ops_before_fail": missing_core_ops[:20],
            "unsupported_ops_by_count": dict(unsupported.most_common()),
            "traceback_tail": traceback.format_exc().splitlines()[-12:],
            "step_trace": str(step_trace_path) if step_trace_path is not None else None,
        }
    finally:
        if patched_mod is not None and patched_original is not None:
            patched_mod.YOLODataset.collate_fn = patched_original
        if patched_validator_mod is not None and patched_validator_original is not None:
            patched_validator_mod.DetectionValidator.update_metrics = patched_validator_original
        if patched_train_mod is not None and patched_train_original is not None:
            patched_train_mod.DetectionTrainer.preprocess_batch = patched_train_original
        if patched_loss_mod is not None and patched_loss_original is not None:
            patched_loss_mod.v8DetectionLoss.__call__ = patched_loss_original
        if patched_loss_core_mod is not None and patched_loss_core_original is not None:
            patched_loss_core_mod.v8DetectionLoss.get_assigned_targets_and_loss = patched_loss_core_original
        if patched_loss_pre_mod is not None and patched_loss_pre_original is not None:
            patched_loss_pre_mod.v8DetectionLoss.preprocess = patched_loss_pre_original
        if patched_loss_pre_compat_mod is not None and patched_loss_pre_compat_original is not None:
            patched_loss_pre_compat_mod.v8DetectionLoss.preprocess = patched_loss_pre_compat_original
        if (
            patched_assigner_mod is not None
            and patched_assigner_get_pos_original is not None
            and patched_assigner_forward_original is not None
        ):
            patched_assigner_mod.get_pos_mask = patched_assigner_get_pos_original
            patched_assigner_mod._forward = patched_assigner_forward_original
        if patched_assigner_fp32_mod is not None and patched_assigner_fp32_forward_original is not None:
            patched_assigner_fp32_mod._forward = patched_assigner_fp32_forward_original
        if patched_gbm_mod is not None and patched_gbm_original is not None:
            patched_gbm_mod.get_box_metrics = patched_gbm_original
        if patched_loss_trace_mod is not None and patched_loss_trace_original is not None:
            patched_loss_trace_mod.v8DetectionLoss.__call__ = patched_loss_trace_original
        if prev_cat_scalar is None:
            os.environ.pop("TORCH4MS_ALLOW_CAT_SCALAR", None)
        else:
            os.environ["TORCH4MS_ALLOW_CAT_SCALAR"] = prev_cat_scalar
        env.dispatch = original_dispatch


def main():
    parser = argparse.ArgumentParser(description="YOLO smoke test via Ultralytics official train API")
    parser.add_argument("--mode", default="both", choices=["torch", "torch4ms", "both"])
    parser.add_argument("--model", default="yolov8n.yaml", help="Ultralytics model cfg/weights")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--num-train", type=int, default=64)
    parser.add_argument("--num-val", type=int, default=16)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Enable AMP in Ultralytics train().")
    parser.add_argument("--val", action="store_true", help="Run validation during/after training.")
    parser.add_argument("--dataset-root", default="artifacts/fakedata_yolo")
    parser.add_argument("--project", default="artifacts/yolo_runs")
    parser.add_argument("--run-name", default="yolo_smoke")
    parser.add_argument("--output", default="artifacts/yolo_ultralytics_smoke_report.json")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--shared-init", default="", help="Path to shared initial weights (.pt state_dict).")
    parser.add_argument("--trace-steps", type=int, default=0, help="Record first N step losses to JSONL.")
    parser.add_argument("--trace-dir", default="artifacts/yolo_step_trace")
    parser.add_argument("--det-compare", action="store_true", help="Disable random augments for step alignment.")
    args = parser.parse_args()

    set_seed(args.seed)
    dataset_root = Path(args.dataset_root).resolve()
    data_yaml = make_fake_yolo_dataset(
        root=dataset_root,
        num_train=args.num_train,
        num_val=args.num_val,
        img_size=args.imgsz,
        num_classes=args.num_classes,
    )

    report = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "mode": args.mode,
            "model": args.model,
            "epochs": args.epochs,
            "batch": args.batch,
            "imgsz": args.imgsz,
            "num_train": args.num_train,
            "num_val": args.num_val,
            "num_classes": args.num_classes,
            "seed": args.seed,
            "dataset_yaml": str(data_yaml),
            "shared_init": args.shared_init or None,
            "trace_steps": args.trace_steps,
            "det_compare": bool(args.det_compare),
        },
        "results": {},
    }

    if args.mode == "both" and not args.shared_init:
        shared_init_path = (
            Path("artifacts")
            / "yolo_shared_init"
            / f"{Path(args.model).name.replace('.', '_')}_seed{args.seed}.pt"
        )
        prepared = _prepare_shared_init_weights(args.model, shared_init_path, args.seed)
        args.shared_init = str(prepared)
        report["config"]["shared_init"] = str(prepared)

    modes = ["torch", "torch4ms"] if args.mode == "both" else [args.mode]
    for m in modes:
        print(f"[run] mode={m}")
        report["results"][m] = run_train_once(m, args, data_yaml)
        print(f"[result] mode={m}, status={report['results'][m].get('status')}")

    out_path = Path(args.output).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[done] report={out_path}")


if __name__ == "__main__":
    main()
