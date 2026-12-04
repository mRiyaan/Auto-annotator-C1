---
name: vision-pipeline
description: The project's data → model → edge loop from knowledge/playbook.md. Use for any pipeline request ("next step", intake, frames, dataset, training, evaluation, export, mining) to decide which stage to run and how.
---

# Running the vision pipeline

Source of truth: `knowledge/playbook.md` (or `cv.read_playbook` when the
project folder is not open). Each loop is one model version
(`set_vN` → `run_vN` → `model_vN`).

1. **Start with `cv.pipeline_status`.** It returns each stage's state and the
   suggested `next` stage. Do that stage unless the user asked for another.
   Read memory (`what-worked.md`, `what-failed.md`) too.
2. **Stage order and the tool for each:**
   | Stage | Tools | Playbook |
   |---|---|---|
   | Label rule | `write-label-rule` skill → `set_label_rule` (approval) | §0 |
   | Video intake | `inventory_videos` → look at the contact sheet → `review_clips`, `set_holdout_clips` | §2.1–2.2 |
   | Frames | `extract_frames` (1–7 fps; dHash 10; skip dark) | §2.3–2.4 |
   | Pre-label | `choose-annotation-model` skill → `prelabel_frames` → `wait_for_job` → `review_flags` | §3 |
   | Verify & fix | `review-annotations` skill; `show_page` to Verify / editor | §4–5 |
   | Dataset | `build-dataset` skill → `build_dataset` | §6 |
   | Train | `train-and-evaluate` skill → `train_model` (approval) | §7 |
   | Evaluate | `evaluate_model` → `mark_best_model` (approval) only if it wins | §8 |
   | Edge export | `edge-export` skill → `export_model`, `build_calibration` (approval) | §9 |
   | Mine failures | `mine_hard_frames` → `prelabel_frames(fromMining=true)` | §8.6, §1 |
3. **Pipeline tasks run in the background.** Tools that start one return a
   `taskId`; call `wait_for_pipeline_task`. Training takes hours: wait once,
   report epoch/mAP progress, and tell the user to come back (the Agent page
   Pipeline panel shows live progress).
4. **Rules that are never skipped:**
   - No pre-labelling or dataset build before the label rule exists.
   - Only Verify-accepted frames go into a set; rejected frames are fixed in
     the editor first (send the user there with `show_page`).
   - Splits are by clip / time window / batch, never random frames.
   - Evaluate at the deployed config; a model ships only if it beats the
     current best per class and per source, not just on overall mAP.
   - Ask (approval tools) before training, promoting a model, big disk writes.
     Never deploy to a device: produce scripts and the checklist instead.
5. **Show, don't describe.** Use `show_file` for contact sheets, error sheets,
   `set.json`, `README_EDGE.md`; `show_page` for frames in Verify.
6. **Record** every stage with `cv.record_run` (type = the stage), including
   numbers (frames, splits, mAP/F1 deltas) and one-line lessons. Add durable
   lessons to `what-worked.md` / `what-failed.md`, using the failure table in
   playbook §13 to name causes.
