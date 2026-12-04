"""GPU worker process: `python -m pipeline.worker <work_dir>/worker_args.json`.

Writes progress.json while running and result.json at the end (ok/error), so
the backend can re-attach after a restart. Commands: train, eval, export, mine.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

WORK: Path = Path(".")


def progress(pct: float, stage: str, metrics: Optional[Dict[str, Any]] = None) -> None:
    data = {"pct": round(max(0.0, min(100.0, pct)), 1), "stage": stage, "atEpoch": time.time()}
    if metrics:
        data["metrics"] = metrics
    tmp = WORK / "progress.json.tmp"
    tmp.write_text(json.dumps(data, default=str))
    tmp.replace(WORK / "progress.json")


def finish(result: Dict[str, Any]) -> None:
    tmp = WORK / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=2, default=str))
    tmp.replace(WORK / "result.json")


# ---- helpers -------------------------------------------------------------------

def _f(x: Any) -> float:
    try:
        return round(float(x), 4)
    except Exception:
        return 0.0


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) xyxy → (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def read_gt(label_path: Path, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
    boxes, cls = [], []
    if label_path.exists():
        for ln in label_path.read_text().splitlines():
            parts = ln.split()
            if len(parts) < 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            cls.append(c)
    return np.array(boxes, dtype=float).reshape(-1, 4), np.array(cls, dtype=int)


def match(pred_b, pred_c, pred_s, gt_b, gt_c, conf, iou_thr=0.5):
    """Greedy match at a confidence threshold. Returns (tp_mask, fp_idx, fn_idx)."""
    keep = pred_s >= conf
    pb, pc, ps = pred_b[keep], pred_c[keep], pred_s[keep]
    order = np.argsort(-ps)
    pb, pc = pb[order], pc[order]
    ious = box_iou(pb, gt_b)
    matched_gt = set()
    tp = np.zeros(len(pb), dtype=bool)
    for i in range(len(pb)):
        best, best_j = iou_thr, -1
        for j in range(len(gt_b)):
            if j in matched_gt or gt_c[j] != pc[i]:
                continue
            if ious[i, j] >= best:
                best, best_j = ious[i, j], j
        if best_j >= 0:
            tp[i] = True
            matched_gt.add(best_j)
    fn = [j for j in range(len(gt_b)) if j not in matched_gt]
    return pb, pc, tp, fn


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


# ---- train -------------------------------------------------------------------------

TRAIN_KEYS = {
    "epochs", "imgsz", "batch", "lr0", "lrf", "optimizer", "freeze", "patience", "hsv_h",
    "hsv_s", "hsv_v", "degrees", "translate", "scale", "fliplr", "flipud", "mosaic",
    "mixup", "copy_paste", "close_mosaic", "cos_lr", "warmup_epochs", "workers", "seed",
}


def cmd_train(args: Dict[str, Any]) -> Dict[str, Any]:
    from ultralytics import YOLO

    run_dir = Path(args["runDir"])
    if args.get("resume"):
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            raise FileNotFoundError(f"No last.pt to resume in {run_dir}")
        model = YOLO(str(last))
        train_kwargs: Dict[str, Any] = {"resume": True}
    else:
        base = args["baseModel"]
        if not Path(base).exists() and "/" not in base:
            # bare names like yolov8s.pt live in (or download to) the weights folder
            from auto_annotate import config as aa_config

            base = str(aa_config.WEIGHTS_DIR / base)
        model = YOLO(base)
        overrides = {k: v for k, v in (args.get("hyper") or {}).items() if k in TRAIN_KEYS}
        train_kwargs = {
            "data": args["dataYaml"],
            "project": str(run_dir.parent),
            "name": run_dir.name,
            "exist_ok": True,
            "device": args.get("device", 0),
            "save_period": int(args.get("savePeriod", 10)),
            "plots": True,
            "verbose": False,
            **overrides,
        }
    epochs_total = int((args.get("hyper") or {}).get("epochs", 100))

    def on_epoch(trainer):
        m = {k.split("/")[-1].replace("(B)", ""): _f(v) for k, v in (trainer.metrics or {}).items()}
        ep = trainer.epoch + 1
        total = trainer.epochs or epochs_total
        progress(100 * ep / max(1, total), f"Epoch {ep}/{total}", {"epoch": ep, "epochs": total, **m})

    model.add_callback("on_fit_epoch_end", on_epoch)
    progress(1, "Loading data")
    model.train(**train_kwargs)
    best = run_dir / "weights" / "best.pt"
    results_csv = run_dir / "results.csv"
    last_row: Dict[str, Any] = {}
    if results_csv.exists():
        with results_csv.open() as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            last_row = {k.strip(): _f(v) for k, v in rows[-1].items()}
            best_row = max(rows, key=lambda r: _f(r.get("metrics/mAP50-95(B)", 0)))
            last_row["best_epoch"] = int(_f(best_row.get("epoch", 0)))
            last_row["best_mAP50-95"] = _f(best_row.get("metrics/mAP50-95(B)", 0))
            last_row["best_mAP50"] = _f(best_row.get("metrics/mAP50(B)", 0))
    return {"ok": best.exists(), "bestWeights": str(best), "metrics": last_row,
            "error": None if best.exists() else "Training produced no best.pt"}


# ---- eval ----------------------------------------------------------------------------

def _predict_dir(model, images: List[Path], imgsz: int, iou: float, low_conf: float):
    out = {}
    for i in range(0, len(images), 16):
        chunk = images[i:i + 16]
        res = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=low_conf, iou=iou, verbose=False)
        for p, r in zip(chunk, res):
            b = r.boxes
            out[p] = (
                b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4)),
                b.cls.cpu().numpy().astype(int) if len(b) else np.zeros(0, dtype=int),
                b.conf.cpu().numpy() if len(b) else np.zeros(0),
                r.orig_shape,
            )
    return out


def evaluate_weights(weights: str, args: Dict[str, Any], tag: str, pct0: float, pct1: float) -> Dict[str, Any]:
    from ultralytics import YOLO

    set_dir = Path(args["setDir"])
    split = args.get("split", "test")
    conf, iou, imgsz = float(args["conf"]), float(args["iou"]), int(args["imgsz"])
    classes = [c for c in (set_dir / "classes.txt").read_text().splitlines() if c.strip()]
    model = YOLO(weights)

    progress(pct0, f"{tag}: mAP on {split}")
    val = model.val(data=str(set_dir / "data.yaml"), split=split, imgsz=imgsz, iou=iou, conf=0.001,
                    plots=False, verbose=False, project=str(WORK), name=f"val_{tag}", exist_ok=True)
    per_class_map = {}
    try:
        for i, ci in enumerate(val.box.ap_class_index):
            per_class_map[classes[int(ci)]] = {"mAP50": _f(val.box.ap50[i]), "mAP50-95": _f(val.box.ap[i])}
    except Exception:
        pass
    overall = {"mAP50": _f(val.box.map50), "mAP50-95": _f(val.box.map)}

    per_source = {}
    for yml in sorted(set_dir.glob(f"{split}_*.yaml")):
        src = yml.stem[len(split) + 1:]
        try:
            v = model.val(data=str(yml), split="val", imgsz=imgsz, iou=iou, conf=0.001, plots=False,
                          verbose=False, project=str(WORK), name=f"val_{tag}_{src}", exist_ok=True)
            per_source[src] = {"mAP50": _f(v.box.map50), "mAP50-95": _f(v.box.map)}
        except Exception as exc:
            per_source[src] = {"error": str(exc)[:200]}

    progress(pct0 + (pct1 - pct0) * 0.5, f"{tag}: deployed-config matching")
    img_dir = set_dir / "images" / split
    images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    preds = _predict_dir(model, images, imgsz, iou, low_conf=0.05)
    index = {}
    idx_path = set_dir / "index.csv"
    if idx_path.exists():
        with idx_path.open() as fh:
            for row in csv.DictReader(fh):
                index[Path(row["file"]).name] = row

    sweep_counts = {round(t, 2): [0, 0, 0] for t in np.arange(0.1, 0.81, 0.05)}
    cls_counts = defaultdict(lambda: [0, 0, 0])
    clip_counts = defaultdict(lambda: [0, 0, 0])
    fp_buckets, fn_buckets = Counter(), Counter()
    errors: List[Tuple[str, Path, List[float], str]] = []
    for p in images:
        pb, pc, ps, (h, w) = preds[p]
        gt_b, gt_c = read_gt(set_dir / "labels" / split / f"{p.stem}.txt", w, h)
        for t in sweep_counts:
            mb, mc, tp, fn = match(pb, pc, ps, gt_b, gt_c, t)
            sweep_counts[t][0] += int(tp.sum())
            sweep_counts[t][1] += int((~tp).sum())
            sweep_counts[t][2] += len(fn)
        mb, mc, tp, fn = match(pb, pc, ps, gt_b, gt_c, conf)
        clip = (index.get(p.name) or {}).get("clip") or (index.get(p.name) or {}).get("group", "?")
        for i in range(len(mb)):
            cls_counts[int(mc[i])][0 if tp[i] else 1] += 1
            clip_counts[clip][0 if tp[i] else 1] += 1
            if not tp[i]:
                ious_gt = box_iou(mb[i:i + 1], gt_b)[0] if len(gt_b) else np.zeros(0)
                ious_tp = box_iou(mb[i:i + 1], mb[tp])[0] if tp.any() else np.zeros(0)
                if len(ious_tp) and ious_tp.max() > 0.3:
                    kind = "double box"
                elif len(ious_gt) and ious_gt.max() > 0.1:
                    kind = "near a label (bad fit / wrong class)"
                else:
                    kind = "no label nearby (possibly unlabelled object)"
                fp_buckets[kind] += 1
                errors.append(("FP", p, mb[i].tolist(), kind))
        for j in fn:
            cls_counts[int(gt_c[j])][2] += 1
            clip_counts[clip][2] += 1
            g = gt_b[j]
            area = (g[2] - g[0]) * (g[3] - g[1]) / max(1, w * h)
            others = np.delete(gt_b, j, axis=0)
            if len(others) and box_iou(g[None], others).max() > 0.3:
                kind = "crowd / overlap"
            elif g[0] <= 2 or g[1] <= 2 or g[2] >= w - 2 or g[3] >= h - 2:
                kind = "partial (frame edge)"
            elif area < 0.01:
                kind = "small"
            else:
                kind = "other"
            fn_buckets[kind] += 1
            errors.append(("FN", p, g.tolist(), kind))

    sweep = [{"conf": t, **prf(*c)} for t, c in sweep_counts.items()]
    best_f1 = max(sweep, key=lambda s: s["f1"]) if sweep else None
    deployed = prf(*[sum(c[i] for c in cls_counts.values()) for i in range(3)])
    per_class = {
        classes[k] if k < len(classes) else str(k): {**prf(*v), **per_class_map.get(classes[k] if k < len(classes) else "", {})}
        for k, v in cls_counts.items()
    }
    per_clip = {k: prf(*v) for k, v in sorted(clip_counts.items())}
    sheet = _error_sheet(errors, WORK / f"errors_{tag}.jpg")
    return {
        "weights": weights,
        "split": split,
        "images": len(images),
        "deployConf": conf,
        "deployIou": iou,
        "overall": {**overall, **deployed},
        "perClass": per_class,
        "perSource": per_source,
        "perClip": per_clip,
        "thresholdSweep": sweep,
        "bestF1Threshold": best_f1,
        "falsePositives": dict(fp_buckets),
        "falseNegatives": dict(fn_buckets),
        "errorSheet": str(sheet) if sheet else None,
    }


def _error_sheet(errors, out_path: Path, limit: int = 36) -> Optional[Path]:
    import cv2

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pipeline.imaging import contact_sheet

    if not errors:
        return None
    fps = [e for e in errors if e[0] == "FP"][: limit // 2]
    fns = [e for e in errors if e[0] == "FN"][: limit - len(fps)]
    tiles = []
    for kind, path, box, bucket in fps + fns:
        img = cv2.imread(str(path))
        if img is None:
            continue
        h, w = img.shape[:2]
        x1, y1, x2, y2 = box
        pad = max(x2 - x1, y2 - y1) * 0.8 + 20
        cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        cx2, cy2 = int(min(w, x2 + pad)), int(min(h, y2 + pad))
        color = (0, 0, 255) if kind == "FP" else (0, 200, 255)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        tiles.append((img[cy1:cy2, cx1:cx2], f"{kind}: {bucket}"))
    return contact_sheet(tiles, out_path)


def cmd_eval(args: Dict[str, Any]) -> Dict[str, Any]:
    has_base = bool(args.get("baselineWeights"))
    cand = evaluate_weights(args["weights"], args, "candidate", 2, 55 if has_base else 95)
    out: Dict[str, Any] = {"ok": True, "candidate": cand}
    if has_base:
        base = evaluate_weights(args["baselineWeights"], args, "baseline", 55, 95)
        out["baseline"] = base
        delta = {}
        for k in ("mAP50", "mAP50-95", "precision", "recall", "f1"):
            delta[k] = round(cand["overall"].get(k, 0) - base["overall"].get(k, 0), 4)
        regress = []
        for cname, cm in cand["perClass"].items():
            bm = base["perClass"].get(cname)
            if bm and cm.get("recall", 0) < bm.get("recall", 0) - 0.02:
                regress.append(f"class {cname}: recall {bm['recall']} → {cm['recall']}")
        for src, cm in cand["perSource"].items():
            bm = base["perSource"].get(src, {})
            if "mAP50" in cm and "mAP50" in bm and cm["mAP50"] < bm["mAP50"] - 0.02:
                regress.append(f"source {src}: mAP50 {bm['mAP50']} → {cm['mAP50']}")
        out["delta"] = delta
        out["regressions"] = regress
        out["beatsBaseline"] = delta["f1"] >= 0 and not regress
    progress(100, "Done")
    return out


# ---- export ----------------------------------------------------------------------

def cmd_export(args: Dict[str, Any]) -> Dict[str, Any]:
    from ultralytics import YOLO

    out_dir = Path(args["outDir"])
    imgsz = int(args["imgsz"])
    progress(5, "Exporting ONNX (opset 11, simplify, fixed size, batch 1)")
    model = YOLO(args["weights"])
    onnx_path = Path(model.export(format="onnx", opset=11, simplify=True, imgsz=imgsz, batch=1,
                                  dynamic=False, device=args.get("device", 0)))
    final = out_dir / args["onnxName"]
    shutil.copy2(onnx_path, final)
    names = model.names
    classes = [names[i] for i in sorted(names)]
    (out_dir / "classes.txt").write_text("\n".join(classes) + "\n")

    progress(50, "Checking ONNX vs .pt on held-out frames")
    images = [Path(p) for p in args.get("checkImages", [])][:60]
    conf, iou = float(args["conf"]), float(args["iou"])
    onnx_model = YOLO(str(final), task="detect")
    matched = total_pt = total_onnx = 0
    for p in images:
        a = model.predict(str(p), imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0].boxes
        b = onnx_model.predict(str(p), imgsz=imgsz, conf=conf, iou=iou, verbose=False, device="cpu")[0].boxes
        ab = a.xyxy.cpu().numpy() if len(a) else np.zeros((0, 4))
        bb = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
        total_pt += len(ab)
        total_onnx += len(bb)
        if len(ab) and len(bb):
            matched += int((box_iou(ab, bb).max(axis=1) >= 0.8).sum())
    agreement = matched / total_pt if total_pt else (1.0 if total_onnx == 0 else 0.0)
    progress(100, "Done")
    return {
        "ok": True,
        "onnx": str(final),
        "classes": classes,
        "imgsz": imgsz,
        "checkImages": len(images),
        "ptDetections": total_pt,
        "onnxDetections": total_onnx,
        "agreement": round(agreement, 4),
        "agreementOk": agreement >= 0.95,
    }


# ---- mine --------------------------------------------------------------------------

def cmd_mine(args: Dict[str, Any]) -> Dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(args["weights"])
    frames = args["frames"]  # [{path, frame, clipId, tMs}]
    conf, low, iou, imgsz = float(args["conf"]), float(args["lowConf"]), float(args["iou"]), int(args["imgsz"])
    per = []
    for i in range(0, len(frames), 16):
        chunk = frames[i:i + 16]
        progress(95 * i / max(1, len(frames)), f"Scanning frames {i}/{len(frames)}")
        res = model.predict([f["path"] for f in chunk], imgsz=imgsz, conf=low, iou=iou, verbose=False)
        for f, r in zip(chunk, res):
            s = r.boxes.conf.cpu().numpy() if len(r.boxes) else np.zeros(0)
            per.append({**f, "strong": int((s >= conf).sum()), "weak": int(((s >= low) & (s < conf)).sum()),
                        "maxConf": _f(s.max()) if len(s) else 0.0})
    by_clip = defaultdict(list)
    for p in per:
        by_clip[p["clipId"]].append(p)
    picked = []
    for clip, items in by_clip.items():
        items.sort(key=lambda x: x["tMs"])
        for k, it in enumerate(items):
            reasons = []
            if it["weak"]:
                reasons.append("weak")
            if 0 < k < len(items) - 1:
                prev, nxt = items[k - 1]["strong"], items[k + 1]["strong"]
                if it["strong"] == 0 and prev > 0 and nxt > 0:
                    reasons.append("gap")
                elif it["strong"] != prev and it["strong"] != nxt and prev == nxt:
                    reasons.append("flip")
            if reasons:
                picked.append({**it, "reasons": reasons})
    picked.sort(key=lambda x: (-len(x["reasons"]), x["clipId"], x["tMs"]))
    # spacing cap: at most one pick per clip per minSpacingMs
    spacing = int(args.get("minSpacingMs", 2000))
    last_t: Dict[str, int] = {}
    out = []
    for p in sorted(picked, key=lambda x: (x["clipId"], x["tMs"])):
        if p["tMs"] - last_t.get(p["clipId"], -10**12) >= spacing:
            out.append(p)
            last_t[p["clipId"]] = p["tMs"]
    out.sort(key=lambda x: (-len(x["reasons"]), x["clipId"], x["tMs"]))
    out = out[: int(args.get("maxFrames", 200))]
    Path(args["outFile"]).write_text(json.dumps(out, indent=1))
    progress(100, "Done")
    return {
        "ok": True,
        "scanned": len(per),
        "mined": len(out),
        "reasons": dict(Counter(r for p in out for r in p["reasons"])),
        "list": args["outFile"],
    }


COMMANDS = {"train": cmd_train, "eval": cmd_eval, "export": cmd_export, "mine": cmd_mine}


def main() -> None:
    global WORK
    args_path = Path(sys.argv[1])
    WORK = args_path.parent
    args = json.loads(args_path.read_text())
    try:
        result = COMMANDS[args["command"]](args)
    except Exception as exc:
        traceback.print_exc()
        result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finish(result)


if __name__ == "__main__":
    main()
