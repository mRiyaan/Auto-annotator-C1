---
name: choose-annotation-model
description: Pick the auto-annotation model, prompt, output mode and confidence threshold for this project's classes. Use before every start_auto_annotate call and when asked to plan an annotation run.
---

# Choosing the annotation model

1. **Read memory first.** Check `memory/what-worked.md`, `memory/what-failed.md`
   and the last ~20 lines of `memory/runs.jsonl`. If a model + prompt already
   worked for these classes, reuse it unless the user asks otherwise; if it
   failed on a class, change something (model, prompt wording, threshold).
   Outside the project folder, `cv.read_memory` returns the same files.
2. **List what is available.** Call `cv.list_models` and only choose a model
   whose `available` is true.
3. **Match the model to the task.**
   | Situation | Prefer |
   |---|---|
   | Hands (the project's own classes include `hand`) | **YOLOv8 Hand** (`yolov8-hand-detect`, fine-tuned `best.pt`): fastest and most reliable for hands. Fixed class `hand`; add a SAM refiner for polygons |
   | Common, visually distinct objects (person, car, helmet) | YOLOE-26s-seg or OWLv2 (fast, good boxes) |
   | Rare or fine-grained classes, described in words | OWLv2 Large or a VLM (Qwen3-VL / Florence-2) |
   | Classes that depend on context or state ("person not wearing a vest") | a VLM |
   | Segmentation masks wanted | any detector + `samRefinerId` (SAM 2.1 S for quality, MobileSAM for speed), `outputMode` = polygon or both |
4. **Write the prompt.** Use the exact class names from the project. For
   open-vocabulary detectors, a short noun phrase per class works best
   ("hard hat", not "a person wearing a hard hat"). For VLMs, describe each
   class in one line and say what to ignore.
   Fixed-class models (non-empty `fixedClasses`, e.g. YOLOv8 Hand) ignore the
   prompt; set `classes` to their `fixedClasses` and only use them when those
   are the classes the project needs.
5. **Threshold.** Start at 0.25 for open-vocabulary detectors, 0.35 for
   YOLOE and 0.4 for YOLOv8 Hand. Raise it if memory records false detections; lower it if it records
   missed objects.
6. **Start small.** A first round on new data should use 50 images or fewer,
   so a bad choice is cheap to catch in review.
7. Pass a one-line `reason` to `start_auto_annotate`; it is saved in memory.
