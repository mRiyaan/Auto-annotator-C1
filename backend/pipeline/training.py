"""Train (§7), evaluate (§8), export + calibration (§9), mining (§8.6)."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pipeline import config as pcfg
from pipeline import edge, imaging, intake, paths
from pipeline.tasks import TaskContext, pipeline_tasks


def _set_dir(project_id: str, set_name: Optional[str]) -> Path:
    sets = paths.root(project_id) / "sets"
    d = sets / set_name if set_name else paths.latest(sets, "set")
    if not d or not (d / "data.yaml").exists():
        raise ValueError("No dataset built yet (or unknown set). Build a set first.")
    return d


def _run_dir(project_id: str, run_name: Optional[str]) -> Path:
    runs = paths.root(project_id) / "runs"
    d = runs / run_name if run_name else paths.latest(runs, "run")
    if not d:
        raise ValueError("No training run yet. Train a model first.")
    return d


def _best(run_dir: Path) -> Path:
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise ValueError(f"{run_dir.name} has no best.pt (training not finished?).")
    return best


def current_best(project_id: str) -> Optional[Dict[str, Any]]:
    """The run marked as current best (the model in use / to beat)."""
    name = paths.meta(project_id).get("currentBestRun")
    if not name:
        return None
    d = paths.root(project_id) / "runs" / name
    return {"run": name, "weights": str(d / "weights" / "best.pt")} if (d / "weights" / "best.pt").exists() else None


# ---- train ---------------------------------------------------------------------------

def start_training(
    project_id: str,
    set_name: Optional[str] = None,
    base: str = "previous_best",
    epochs: int = 100,
    imgsz: Optional[int] = None,
    batch: int = 16,
    fine_tune: Optional[bool] = None,
    hyper: Optional[Dict[str, Any]] = None,
    resume_run: Optional[str] = None,
) -> Dict[str, Any]:
    proj = paths.root(project_id)
    meta = paths.meta(project_id)
    if resume_run:
        run_dir = _run_dir(project_id, resume_run)
        args = {"runDir": str(run_dir), "resume": True}
        params = {"resumeRun": resume_run}
        return pipeline_tasks.run_worker(project_id, "train", params, run_dir, args)

    set_dir = _set_dir(project_id, set_name)
    prev = current_best(project_id)
    if base == "previous_best" and prev:
        base_model, fine = prev["weights"], True if fine_tune is None else fine_tune
    elif base in ("previous_best", "coco", ""):
        base_model, fine = pcfg.DEFAULT_BASE_MODEL, False if fine_tune is None else fine_tune
    else:
        base_model, fine = base, bool(fine_tune)
    # KNOWLEDGE.md §7 defaults
    h: Dict[str, Any] = {"epochs": int(epochs), "imgsz": int(imgsz or meta["imgsz"]), "batch": int(batch),
                         "hsv_h": 0.3, "patience": 30}
    if fine:
        h.update({"optimizer": "AdamW", "lr0": 1e-4, "freeze": 10, "patience": 20})
    h.update(hyper or {})
    version = paths.next_version(proj / "runs", "run")
    run_dir = proj / "runs" / f"run_v{version}"
    args = {
        "runDir": str(run_dir),
        "dataYaml": str(set_dir / "data.yaml"),
        "baseModel": base_model,
        "hyper": h,
        "savePeriod": 10,
    }
    params = {"run": run_dir.name, "set": set_dir.name, "baseModel": base_model, "fineTune": fine, "hyper": h}
    paths.write_json(run_dir / "run.json", {**params, "createdAtIso": paths.now_iso()})
    paths.cleanup_log(project_id, f"train {run_dir.name} on {set_dir.name} from {Path(base_model).name} ({h})")
    return pipeline_tasks.run_worker(project_id, "train", params, run_dir, args)


# ---- evaluate ---------------------------------------------------------------------------

def start_eval(
    project_id: str,
    run_name: Optional[str] = None,
    set_name: Optional[str] = None,
    split: str = "test",
    baseline: str = "current_best",
) -> Dict[str, Any]:
    meta = paths.meta(project_id)
    run_dir = _run_dir(project_id, run_name)
    weights = _best(run_dir)
    if not set_name:
        set_name = (paths.read_json(run_dir / "run.json", {}) or {}).get("set")
    set_dir = _set_dir(project_id, set_name)
    base_w = None
    if baseline == "current_best":
        cb = current_best(project_id)
        if cb and cb["run"] != run_dir.name:
            base_w = cb["weights"]
    elif baseline and baseline != "none":
        base_w = str(_best(_run_dir(project_id, baseline)))
    work = run_dir / f"eval_{set_dir.name}_{split}"
    args = {
        "weights": str(weights), "setDir": str(set_dir), "split": split,
        "conf": meta["deployConf"], "iou": meta["deployIou"], "imgsz": meta["imgsz"],
        "baselineWeights": base_w,
    }
    params = {"run": run_dir.name, "set": set_dir.name, "split": split, "baseline": base_w,
              "conf": meta["deployConf"], "iou": meta["deployIou"]}
    return pipeline_tasks.run_worker(project_id, "eval", params, work, args)


def mark_best(project_id: str, run_name: str, reason: str) -> Dict[str, Any]:
    run_dir = _run_dir(project_id, run_name)
    _best(run_dir)
    paths.update_meta(project_id, currentBestRun=run_dir.name)
    paths.cleanup_log(project_id, f"current best model -> {run_dir.name}: {reason}")
    return {"currentBestRun": run_dir.name}


# ---- export + edge --------------------------------------------------------------------

def start_export(project_id: str, run_name: Optional[str] = None) -> Dict[str, Any]:
    meta = paths.meta(project_id)
    run_dir = _run_dir(project_id, run_name)
    weights = _best(run_dir)
    run_meta = paths.read_json(run_dir / "run.json", {})
    set_dir = _set_dir(project_id, run_meta.get("set"))
    version = run_dir.name.split("_v")[-1]
    out_dir = paths.root(project_id) / "exports" / f"model_v{version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    check = sorted((set_dir / "images" / "test").glob("*"))[:60] or sorted((set_dir / "images" / "val").glob("*"))[:60]
    args = {
        "weights": str(weights), "outDir": str(out_dir), "imgsz": meta["imgsz"],
        "onnxName": f"model_v{version}.onnx", "checkImages": [str(p) for p in check],
        "conf": meta["deployConf"], "iou": meta["deployIou"],
    }
    edge.write_edge_bundle(out_dir, f"model_v{version}", meta)
    params = {"run": run_dir.name, "export": out_dir.name}
    return pipeline_tasks.run_worker(project_id, "export", params, out_dir, args)


def build_calibration(ctx: TaskContext, project_id: str, run_name: Optional[str] = None,
                      count: int = 1024, pad_value: int = 0) -> Dict[str, Any]:
    """~1024 *training* images letterboxed like the device, uint8 RGB (.npy)."""
    import shutil

    meta = paths.meta(project_id)
    run_dir = _run_dir(project_id, run_name)
    set_dir = _set_dir(project_id, paths.read_json(run_dir / "run.json", {}).get("set"))
    version = run_dir.name.split("_v")[-1]
    out_dir = paths.root(project_id) / "exports" / f"model_v{version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    imgs = sorted((set_dir / "images" / "train").glob("*"))
    if not imgs:
        raise ValueError("The set has no training images.")
    random.Random(0).shuffle(imgs)
    imgs = imgs[:count]
    size = int(meta["imgsz"])
    need = len(imgs) * size * size * 3
    free = shutil.disk_usage(out_dir).free
    if free < need * 2:
        raise ValueError(f"Not enough disk for calibration ({need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free).")
    arr = np.lib.format.open_memmap(out_dir / f"calib_v{version}.npy", mode="w+", dtype=np.uint8,
                                    shape=(len(imgs), size, size, 3))
    sources = {}
    for i, p in enumerate(imgs):
        if i % 32 == 0:
            ctx.progress(100 * i / len(imgs), f"Letterboxing {i}/{len(imgs)}")
        img = cv2.imread(str(p))
        if img is None:
            continue
        arr[i] = cv2.cvtColor(imaging.letterbox(img, size, pad_value), cv2.COLOR_BGR2RGB)
        src = p.name.split("__")[0]
        sources[src] = sources.get(src, 0) + 1
    arr.flush()
    del arr
    paths.cleanup_log(project_id, f"calibration set calib_v{version}.npy: {len(imgs)} train images at {size} (pad {pad_value})")
    return {
        "file": str(out_dir / f"calib_v{version}.npy"),
        "images": len(imgs),
        "size": size,
        "padValue": pad_value,
        "sources": sources,
        "note": "Check that frames from the real site/camera are included (sources).",
    }


# ---- mining ----------------------------------------------------------------------------

def start_mining(project_id: str, run_name: Optional[str] = None, max_frames: int = 200,
                 only_unused: bool = True) -> Dict[str, Any]:
    meta = paths.meta(project_id)
    if run_name:
        weights = _best(_run_dir(project_id, run_name))
    else:
        cb = current_best(project_id)
        weights = Path(cb["weights"]) if cb else _best(_run_dir(project_id, None))
    proj = paths.root(project_id)
    used = paths.ledger_used(project_id)
    frames = [
        {"path": str(proj / f["frame"]), "frame": f["frame"], "clipId": f["clipId"], "tMs": f["tMs"]}
        for f in intake.read_frames_index(project_id)
        if not only_unused or f["frame"] not in used
    ]
    if not frames:
        raise ValueError("No frames to mine: extract frames from new clips first.")
    version = paths.next_version(proj / "mining", "mine")
    work = proj / "mining" / f"mine_v{version}"
    args = {
        "weights": str(weights), "frames": frames, "conf": meta["deployConf"],
        "lowConf": max(0.05, meta["deployConf"] / 2.5), "iou": meta["deployIou"],
        "imgsz": meta["imgsz"], "maxFrames": max_frames, "outFile": str(work / "mined.json"),
    }
    params = {"mine": work.name, "weights": str(weights), "frames": len(frames)}
    return pipeline_tasks.run_worker(project_id, "mine", params, work, args)


def mined_frames(project_id: str, mine_name: Optional[str] = None) -> List[Dict[str, Any]]:
    d = paths.root(project_id) / "mining"
    folder = d / mine_name if mine_name else paths.latest(d, "mine")
    if not folder:
        return []
    return paths.read_json(folder / "mined.json", [])
