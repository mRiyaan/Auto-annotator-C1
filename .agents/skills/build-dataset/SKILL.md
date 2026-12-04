---
name: build-dataset
description: Build a versioned training set (set_vN) from verified frames with a leak-free time/source split (playbook §6). Use when asked to build a dataset or before training.
---

# Building a dataset

1. `cv.pipeline_status`: check Verify counts. If frames are still **rejected**
   (need fixing) or **pending** (not reviewed), they will be skipped. Tell the
   user and give `show_page` buttons (editor with filter=rejected, Verify with
   filter=pending) unless they want to build anyway.
2. Check hold-out clips exist for video projects (`set_holdout_clips`): clips
   never trained on and never used to pick a checkpoint. Keep regression clips
   out of training.
3. `cv.build_dataset` (defaults 0.8 / 0.1 / 0.1, time window 10 min), then
   `wait_for_pipeline_task`.
4. Read the result and report: frames per split, boxes per class per split,
   background share, leaks removed, skipped counts and every warning.
   - An empty split means too few groups: extract frames from more clips (or
     a smaller time window) rather than splitting random frames.
   - > ~30% background frames: suggest capping them in the next round.
   - Unmapped labels: the class order or the prompt needs fixing.
5. Replay is automatic: the set is rebuilt from every reviewed job of the
   project, so old scenes stay covered. Check that the old sources still
   appear in `boxes` / per-source yamls.
6. `show_file` the new `sets/set_vN/set.json`; record the build with
   `cv.record_run` (type dataset_build).
