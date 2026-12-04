---
name: train-and-evaluate
description: Choose training settings, train YOLO, and decide whether the new model beats the current one at the deployed config (playbook §7–8, §13). Use for train / evaluate / compare / promote requests.
---

# Training

1. Pick the base (playbook §7):
   - `previous_best` (fine-tune: AdamW lr 1e-4, freeze 10, patience 20) for
     refinements on similar data;
   - `coco` (yolov8s from COCO) for the first model, or when the old model
     carries bad habits (memory / eval show systematic errors).
2. Augmentation against shortcuts: `hsv_h` 0.3–0.4 by default, but keep hue
   small (`hyper: {"hsv_h": 0.015}`) when colour IS the class cue. For top-down
   cameras add `degrees`/`flipud`. Never bake augmentation into the set.
3. Epochs 40–200 (fine-tune ~60, from COCO ~150); batch 16 at 640 fits 16 GB.
4. `cv.train_model` with a one-line `reason` (the user approves). Then
   `wait_for_pipeline_task` once and report epoch / mAP progress. If a run was
   interrupted, `train_model(resumeRun=...)`.

# Evaluating

1. `cv.evaluate_model` (test split, compared with the current best), wait.
2. Read it the playbook §8 way and report:
   - overall mAP plus P / R / F1 **at the deployed conf**;
   - per class and per source: name every regression (`regressions`), even if
     overall improves;
   - per clip: the worst clips;
   - `thresholdSweep` / `bestF1Threshold`: if a different conf fixes it,
     suggest `set_deploy_config` before retraining;
   - FP / FN buckets → causes using playbook §13 (many "no label nearby" FPs
     usually mean unlabelled real objects: fix labels, not the model).
3. `show_file` the error sheet (`errors_candidate.jpg`).
4. Promote with `cv.mark_best_model` only when `beatsBaseline` is true or the
   user accepts a named trade-off. Also ask the user to check a side-by-side
   video on unseen clips before shipping.
5. Record the run and evaluation (`record_run`, type training / evaluation)
   with the numbers and the lesson.
