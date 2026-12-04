"""Where a project is in the pipeline, and what to do next."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

from pipeline import datasets, intake, paths, training
from pipeline.tasks import pipeline_tasks

STAGES = [
    ("label_rule", "Label rule", "Write what gets a box before anyone annotates."),
    ("intake", "Video intake", "Inventory videos and mark clips keep / exclude."),
    ("frames", "Frames", "Extract frames, thin near-duplicates, skip dark ones."),
    ("prelabel", "Pre-label", "Run the best model on unused frames."),
    ("verify", "Verify & fix", "People accept / reject in Verify and fix in the editor."),
    ("dataset", "Dataset", "Build set_vN with a time/source split and leak check."),
    ("train", "Train", "Fine-tune YOLO on the set."),
    ("evaluate", "Evaluate", "Score at the deployed config vs the current model."),
    ("edge", "Edge export", "ONNX, calibration set, Hailo compile + deploy scripts."),
    ("mine", "Mine failures", "Find hard frames for the next round."),
]


def _verify_counts(project_id: str) -> Dict[str, int]:
    from auto_annotate import db as aa_db

    acc = rej = pend = total = 0
    jobs = []
    for jid in paths.project_job_ids(project_id):
        job = aa_db.get_job(jid)
        if not job:
            continue
        jobs.append(jid)
        acc += job.acceptedCount
        rej += job.rejectedCount
        pend += job.pendingCount
        total += job.totalImages
    return {"jobs": len(jobs), "accepted": acc, "rejected": rej, "pending": pend, "total": total,
            "jobIds": jobs[-10:]}


def list_runs(project_id: str) -> List[Dict[str, Any]]:
    out = []
    best = paths.meta(project_id).get("currentBestRun")
    for d in sorted((paths.root(project_id) / "runs").glob("run_v*"), key=lambda p: int(p.name.split("_v")[-1])):
        info = paths.read_json(d / "run.json", {})
        res = paths.read_json(d / "result.json", None)
        metrics = (res or {}).get("metrics") or {}
        if not metrics and (d / "results.csv").exists():
            with (d / "results.csv").open() as fh:
                rows = list(csv.DictReader(fh))
            if rows:
                metrics = {k.strip(): v for k, v in rows[-1].items()}
        evals = []
        for e in sorted(d.glob("eval_*/result.json")):
            r = paths.read_json(e, {})
            if r.get("ok"):
                c = r.get("candidate", {})
                evals.append({
                    "name": e.parent.name,
                    "overall": c.get("overall"),
                    "delta": r.get("delta"),
                    "beatsBaseline": r.get("beatsBaseline"),
                    "regressions": r.get("regressions"),
                    "bestF1Threshold": c.get("bestF1Threshold"),
                    "errorSheet": _rel(project_id, c.get("errorSheet")),
                })
        out.append({
            "name": d.name,
            "set": info.get("set"),
            "baseModel": Path(info.get("baseModel") or "").name,
            "fineTune": info.get("fineTune"),
            "hasBest": (d / "weights" / "best.pt").exists(),
            "isCurrentBest": d.name == best,
            "metrics": {k: metrics.get(k) for k in (
                "epoch", "metrics/mAP50(B)", "metrics/mAP50-95(B)", "metrics/precision(B)",
                "metrics/recall(B)", "best_epoch", "best_mAP50-95",
            ) if k in metrics},
            "evals": evals,
        })
    return out


def list_exports(project_id: str) -> List[Dict[str, Any]]:
    out = []
    for d in sorted((paths.root(project_id) / "exports").glob("model_v*")):
        res = paths.read_json(d / "result.json", {})
        out.append({
            "name": d.name,
            "onnx": _rel(project_id, res.get("onnx")) if res.get("ok") else None,
            "agreement": res.get("agreement"),
            "agreementOk": res.get("agreementOk"),
            "calibration": [_rel(project_id, str(p)) for p in d.glob("calib_v*.npy")],
            "files": sorted(p.name for p in d.iterdir() if p.is_file() and p.suffix in (".sh", ".alls", ".md", ".py", ".txt")),
            "hef": any(d.glob("*.hef")),
        })
    return out


def _rel(project_id: str, path: Any) -> Any:
    if not path:
        return None
    try:
        return str(Path(path).resolve().relative_to(paths.root(project_id).resolve()))
    except ValueError:
        return None


def summary(project_id: str) -> Dict[str, Any]:
    meta = paths.meta(project_id)
    clips = intake.list_clips(project_id)
    frames = intake.frame_stats(project_id)
    verify = _verify_counts(project_id)
    sets = datasets.list_sets(project_id)
    runs = list_runs(project_id)
    exports = list_exports(project_id)
    mined = training.mined_frames(project_id)
    tasks = pipeline_tasks.list(project_id, limit=15)
    active_kinds = {t["kind"] for t in tasks if t["status"] in ("queued", "running")}

    pending_clips = sum(1 for c in clips if c["decision"] == "pending")
    kept_clips = sum(1 for c in clips if c["decision"] == "keep")
    evals = [e for r in runs for e in r["evals"]]
    st: Dict[str, Dict[str, Any]] = {}
    st["label_rule"] = {"done": bool(meta["labelRule"].strip()),
                        "detail": (meta["labelRule"][:120] + "…") if len(meta["labelRule"]) > 120 else meta["labelRule"] or "Not written yet"}
    if not clips and verify["jobs"]:
        st["intake"] = {"done": True, "skipped": True, "detail": "Images come from Roboflow (no video intake)"}
    else:
        st["intake"] = {"done": bool(clips) and pending_clips == 0,
                        "detail": f"{len(clips)} videos, {kept_clips} kept, {pending_clips} to review" if clips else "No videos yet"}
    if st["intake"].get("skipped"):
        st["frames"] = {"done": True, "skipped": True, "detail": "Not needed"}
    else:
        st["frames"] = {"done": frames["total"] > 0,
                        "detail": f"{frames['total']} frames ({frames['unused']} not yet pre-labelled)" if frames["total"] else "None yet"}
    st["prelabel"] = {"done": verify["jobs"] > 0, "detail": f"{verify['jobs']} jobs, {verify['total']} frames"}
    st["verify"] = {
        "done": verify["accepted"] > 0 and verify["pending"] == 0 and verify["rejected"] == 0,
        "detail": f"{verify['accepted']} accepted, {verify['rejected']} to fix, {verify['pending']} to review",
    }
    st["dataset"] = {"done": bool(sets), "detail": (
        f"{sets[-1]['name']}: {sets[-1]['frames']}" if sets else "No set yet")}
    st["train"] = {"done": any(r["hasBest"] for r in runs),
                   "detail": f"{len(runs)} runs; current best: {meta.get('currentBestRun') or 'none'}" if runs else "No runs yet"}
    st["evaluate"] = {"done": bool(evals), "detail": (
        f"latest F1 {evals[-1]['overall'].get('f1')} at conf {meta['deployConf']}" if evals and evals[-1].get("overall") else "Not evaluated")}
    st["edge"] = {"done": any(e["onnx"] and e["calibration"] for e in exports),
                  "detail": f"{len(exports)} exports" if exports else "No export yet"}
    st["mine"] = {"done": bool(mined), "detail": f"{len(mined)} hard frames mined" if mined else "Not mined yet"}

    kind_for = {"intake": "inventory", "frames": "extract", "dataset": "build_set", "train": "train",
                "evaluate": "eval", "edge": "export", "mine": "mine"}
    stages = []
    next_key = None
    for key, label, help_text in STAGES:
        s = st[key]
        running = kind_for.get(key) in active_kinds
        if not s["done"] and next_key is None and not running:
            next_key = key
        stages.append({"key": key, "label": label, "help": help_text, "running": running, **s})
    for s in stages:
        s["state"] = "running" if s["running"] else "done" if s["done"] else "next" if s["key"] == next_key else "todo"
    return {
        "projectId": project_id,
        "dataDir": str(paths.root(project_id)),
        "meta": meta,
        "stages": stages,
        "next": next_key,
        "clips": clips,
        "frames": frames,
        "verify": verify,
        "sets": sets,
        "runs": runs,
        "exports": exports,
        "mined": len(mined),
        "tasks": tasks,
        "contactSheet": "inventory/contact_sheet.jpg" if (paths.root(project_id) / "inventory" / "contact_sheet.jpg").exists() else None,
    }
