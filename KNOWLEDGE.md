# Vision Data → Model → Edge Playbook

A general workflow for turning raw camera video into a detection model that runs on an edge device (Raspberry Pi + Hailo or similar). It is distilled from several industrial safety and inspection projects and contains no project-specific data. Use it as a template for any new detection or segmentation project.

---

## 0. Core principles

1. **Write the label rule first.** Before anyone annotates, decide what gets a box and what doesn't (partial objects, occluded objects, objects in the wrong place). Write it down. Most later "model errors" turn out to be label inconsistencies.
2. **Decide the label rule from how the model's output is used.** If downstream logic uses foot points, track IDs or zones, label in the way that keeps that logic stable. For example, partial boxes break foot points and create new track IDs.
3. **People verify; models pre-label.** Never ask annotators to draw from scratch. Never ship model labels nobody looked at.
4. **Only send what needs fixing.** Frames a reviewer marks OK go straight to training. Only flagged frames go to the annotation tool.
5. **Split by time and source, never by random frames.** Consecutive frames are near-copies, so a random split leaks and gives optimistic scores.
6. **Evaluate the way you deploy:** the same thresholds, NMS, letterboxing and resolution as the device.
7. **Never delete; move.** Removed files go to `removed/<reason>/`, and every step goes in a log.
8. **Small batches plus a ledger.** Process data a few clips at a time, and record every clip or frame used so nothing is reused or leaked.
9. **Ask before irreversible or live actions:** uploads, deletes, deploying to a device in production, long builds with a costly workaround.

---

## 1. Pipeline overview

```
raw video ─► inventory ─► clip review ─► frame extraction + thinning ─► filtering
         ─► pre-label (current model) ─► VERIFY PAGE (humans flag)
               ├─ OK frames ───────────────────────────────► training pool
               └─ flagged frames ─► annotation tool ─► pull back ─► training pool
training pool ─► versioned dataset build (time/source split) ─► train
         ─► evaluate (deployed config, per slice, per clip, video side-by-side)
         ─► export ─► quantize/compile for edge ─► on-device check ─► deploy with rollback
         ─► collect field failures ─► mine hard frames ─► back to pre-label
```

Each loop through this pipeline is one **model version**. Name sets, runs and exported models with the same version (`set_vN`, `run_vN`, `model_vN.hef`).

---

## 2. Data intake

### 2.1 Inventory
For every video, record path, codec, resolution, fps, duration, size and hash.
- Find exact duplicates by size and hash, and re-encoded copies by frame similarity.
- Flag broken files: zero-byte files, a missing index (moov atom), truncated recordings, timestamp roll-over.
- Make **contact sheets** with one thumbnail per clip, so a human can judge a whole folder in a minute.

### 2.2 Clip review
Mark each clip `keep` / `exclude` / `pending` with a reason. Store this in a JSON file, which is the source of truth. Raw video is never moved or edited; "exclude" only means "no frames extracted".

Exclude:
- screen recordings with overlays burned in (keep them as eval references only),
- cameras that aren't in the deployment,
- clips that duplicate other clips.

### 2.3 Frame extraction
- Sample at a low rate: 1–7 fps for video, or one frame every 2–6 s for long recordings.
- **Thin by perceptual hash** (dHash, keep a frame if it is more than ~10 bits from the last kept frame). Static scenes collapse to a few frames; moving scenes keep more.
- Store frames on external or bulk storage, never on a nearly full system disk.

### 2.4 Filtering before anyone looks
- Skip dark or idle frames using brightness plus a motion or difference check.
- Keep a frame only if something relevant is there: a target detection, or a generic person detector with a box near the area of interest.
- Cap empty background frames to a small share. They are useful hard negatives, but labellers waste time on them.
- Scan first, then pick. Run detections over everything and store only the results (`dets.jsonl`). Extract images only for the frames you select.

---

## 3. Pre-labelling

- Use the current best model at the device's thresholds.
- Low-confidence detections become a **tag** (`weak_<class>`), not a filter. Reviewers then see where the model is unsure.
- Outputs per set:
  - `raw/`: clean images, the only ones ever uploaded.
  - `labels/`: YOLO txt pre-labels.
  - `preview/`: boxes drawn on, for humans only. **Never upload these.**
  - `dets.jsonl`: every detection with its score.
- For a brand-new class with no model yet:
  - **Open-vocabulary or example-based detectors:** OWL-ViT/OWLv2 with an image-embedding query, YOLOE visual prompts, SAM 3 with example boxes.
  - **Simple heuristics:** colour threshold plus shape, for synthetic or simulated footage.
  - Always review the output. Expect false boxes at frame edges, duplicate boxes and boxes in the wrong style.

---

## 4. Verification page (the key human step)

A web page where reviewers flip through pre-labelled frames and flag problems. It is much faster than opening every frame in an annotation tool.

**Layout**
- Frames are grouped by **recording · camera · time window** (for example 5–15 min).
- Thumbnails are packed into sprite sheets so the page loads quickly.
- Each frame can carry flags: `missed`, `false`, `shape` (bad box fit), `class` (wrong class), `double`.
- Each group has a "checked" button. **A frame is verified when its group is checked; it is OK when it is verified and unflagged.**

**Data model** (any small key-value database works)
```
verdicts/<frame>   {bad, issues[], by, at, batch}     # remove the doc to unflag
groups/<group_id>  {batch, done, by, at, n}
assign/<group_id>  {batch, to, by, at}                # only the owner can write
people/<user_id>   {at}                               # registered on first visit
```

**Workflow rules**
- Publish frames in **batches**. A frame never appears in two batches; keep a `used.txt`.
- Split each batch evenly between reviewers (by frame count, contiguous groups) automatically on every push. Only the owner can change assignments.
- When a model is swapped mid-review, keep the old verdicts in a separate collection. Don't silently mix verdicts from two models.
- Snapshot the final verdicts to disk before acting on them.

**Outputs**
- `verify-ok` frames go to training with their pre-labels as the final labels.
- `verify-bad` frames go to the annotation tool with pre-labels and issue tags.
- The flag statistics per issue, camera and scene are your **free model evaluation** on unlabelled field data.

---

## 5. Annotation tool round trip (Roboflow notes apply to similar tools)

**Upload**
- Upload raw images plus pre-labels.
- Tag each image with: clip, camera, batch, set, `issue-*`, `prelabel-<model>`, `verify-ok|bad`, split (`train` / `valid` / `test`). The tool's own split field is unreliable, so keep the real split in tags.
- Upload rework frames as **predictions**, not annotations. Images uploaded with annotations count as "done / in dataset" straight away, so you can no longer tell reviewed frames from untouched ones.
- Use a distinct batch name for each push.
- Do a 3-image test upload first and read it back to check the boxes are identical.

**Gotchas**
- **Pixel deduplication across the workspace.** Re-uploading an image that already exists in another project links to it, and its annotation is shared between projects. "Overwrite" then edits the other project as well.
  - Make images unique before upload: re-encode, plus light noise on about 1% of pixels.
  - Never use annotation overwrite on images that may be shared.
- **Classes are sorted alphabetically** in exports, which can reorder class indices. Map classes **by name** when pulling.
- **Exports can mix polygons and boxes** in one file. Training libraries then read the whole file as polygons, which garbles the boxes. Always convert polygons to boxes after a box export.
- **Empty label files upload as "unannotated"**, not as "null". Mark true negatives null explicitly.
- **Don't trust project counters right after an upload;** query with search instead.
- **Box coordinates can come back as strings,** and paging by offset can repeat items. Use the totals the API returns.
- **Never print API keys.** SDK errors can echo them; mask keys in every error handler, and keep them in `.env` with `chmod 600`.
- **Watch the project limit.** Before deleting a project, take a full backup (images, annotations, raw JSON, versions) to external storage.

**Pull back**
- Pull by job, or the whole project, with `--keep-empty` so null frames become empty label files.
- Only take images that are really reviewed: in the dataset *and* edited after the upload time. Ask about untouched ones.
- Apply the corrections to the local set and to any source sets that share those frames. Keep the before-copies in `removed/`.

---

## 6. Dataset build

- One script per version: `build_set_vN.py` reads the sources and writes `set_vN/` (hard links or symlinks, plus `index.csv` and `data.yaml`). Never edit a built set by hand.
- **Split** by session, recording, camera or time window. Cameras that film the same moment stay in the same split.
- **Hold-out test:** clips never trained on and never used to pick a checkpoint. If downstream logic has regression clips, keep those out of training.
- **Leak removal:** drop training frames within ~10 dHash bits of any valid or test frame.
- **Prefix images by source** (`src__name.jpg`) and write a `val_<src>.yaml` per source for per-source scores.
- **Fine-tune replay:** when fine-tuning on new data, mix in a sample of old training frames that obey the *current* label rule. Check that the replay still covers the old scenes, or the model forgets them.
- Delete `labels.cache` after editing labels in place.

---

## 7. Training recipe (Ultralytics YOLO)

| Item | Default |
|---|---|
| Model | YOLOv8s at 640 (n for tight compute, m if accuracy matters and the device can afford it) |
| Start | Fine-tune from the previous best for refinements; COCO weights from scratch when the old model carries bad habits |
| Fine-tune | AdamW lr 1e-4, freeze ~10 layers, 40–200 epochs, patience 15–40 |
| Augment against shortcuts | `hsv_h` 0.3–0.4 plus ~15% grayscale, **unless colour is the class cue** (then keep hue small) |
| Copy-paste | Only in the right context (for example, a hanging load pasted at the hook). Copy-paste in the wrong place teaches false positives |
| Rotations | rot90 copies for top-down cameras |
| Augmentation location | In the trainer, never baked into exported datasets |

**Operations**
- Run training detached with a pid file and a log, and check progress through `results.csv` and `nvidia-smi`.
  - `pkill -f` or `pgrep -f` with a pattern that is in your own command line kills or matches your own shell.
- Keep `save_period` set so a crash or power loss can be resumed with `resume`.
- Use a remote GPU for bigger runs. Copy only the built set there, never the raw data.
- Check that weights trained with a newer library version load in the version used for export.

---

## 8. Evaluation (decides which model ships)

1. **Use the deployed config:** the same confidence, NMS IoU (usually lower than library defaults, e.g. 0.45 vs 0.7) and letterbox. Default IoU hides double boxes.
2. **Per class, per source, per clip.** A combined mAP can hide a regression behind classes that score near-perfectly.
3. **Per slice:** appearance slices that matter, such as clothing colour, glove type, lighting, viewpoint or object size. Use CLIP zero-shot to bucket crops when there are no attributes.
4. **Error contact sheets:**
   - False positives, bucketed by type: near a key structure, no label nearby, double box.
   - False negatives, bucketed by type: crowd or overlap, partial, small.
   - Many "false positives" turn out to be unlabelled real objects, which means the labels need fixing.
5. **Video side-by-side** (model A | model B, coloured banners naming each model) at the deployed threshold on unseen clips. Encode for the browser (H.264 or VP9).
6. **Mining without ground truth:**
   - Track gaps where an object vanishes and reappears.
   - Boxes that CLIP says are not the class.
   - Boxes far from where the object can be (for example, a load box far from the hook).
   - These become the next rework set.
7. **Threshold sweep** on held-out data before retraining. Sometimes a different threshold is enough.
8. **Check your own eye counts** at fine time resolution (about 3 s) before calling the model or logic wrong. Report corrections plainly.

---

## 9. Edge deployment (Hailo-style quantize + compile)

1. **Export ONNX:** opset 11, simplify, fixed input size, batch 1. Note the class order next to the file.
2. **Calibration set:** ~1,024 *training* images in uint8 RGB at the model size, **preprocessed exactly like the device**. If the device letterboxes with black bars, do the same; don't stretch.
   - Include frames from the real site and camera.
   - Missing site data in calibration caused a large on-device recall loss that disappeared after recalibration.
3. **Model script:**
   - Use your proven `.alls`: calibration batch 1, finetune lr ~2.5e-5, optimization level 2, compiler optimization max, context switching.
   - For YOLOv8, **add sigmoid on the class conv outputs**. Wide logit ranges otherwise collapse recall to 0 during quantization-aware fine-tuning.
4. **GPU check:** the SDK silently falls back to CPU and optimization level 0 if another process holds the GPU. Pin the GPU, free it, and **grep the log for the optimization level**.
5. **Emulator gate:** before the 1–3 h compile, compare FP vs quantized output on held-out frames. They should match within a few percent.
6. **Compile in steps:** optimize to a HAR, then compile from the HAR. You can resume after an out-of-memory error or a stop.
   - Killing the parent process doesn't kill the compiler child; kill both.
   - Watch RAM.
7. **On-device check:** run HEF vs `.pt` on the same images and clips, comparing frames detected at the deployed threshold, per clip.
8. **Downstream mapping:** if the device app picks classes by index or COCO name, update the mapping for any class-order change.
9. **Deploy script** (run on the device):
   - Copy to `*.part` with resume.
   - Verify the md5.
   - Parse the HEF and check the class count.
   - Back up, swap, restart.
   - Health-check, and roll back automatically if the start isn't clean.
   - Never chain a live switch after an unverified copy over a weak link.
10. **Pull field data back:** recordings, detection logs and screen recordings from the device become the next round's mining source.

---

## 10. Folder layout (per project)

```
project/
  CLAUDE.md / README.md     # context, label rules, class order, decisions, gotchas, dated log
  CLEANUP_LOG.md            # every data operation, what moved where and why
  .env                      # keys (chmod 600, never printed, never committed)
  inventory/                # video CSVs, contact sheets, clip_review.json
  scripts/                  # one tool per step (list below)
  data/ -> external disk    # frames, scans, dets.jsonl
  sets/<set_vN>/            # built datasets (links + index.csv + data.yaml)
  rf_pull/<project>/        # pulled annotations (raw JSON + converted)
  review_online/<page>/     # verify-page source + set.json + sprites
  runs/<run_vN>/            # training, eval, video compares
  exports/hailo_calib_*/    # calibration sets
  ledger/                   # used clips / frames per batch, verdict CSVs
  removed/<reason>/         # nothing is deleted
```

## 11. Tool kit to build once and reuse

| Step | Script |
|---|---|
| Intake | `inventory_videos.py`, `clip_contact_sheet.py`, `clip_review_page.py` |
| Frames | `extract_frames.py` (fps + dHash), `scan_videos.py` (dets only, resumable), `scan_activity.py` (dark/idle) |
| Pick | `select_frames.py` (reason-based: miss / weak / gap / flip / overlap / none, spacing caps), `frame_review_page.py` |
| Pre-label | `prelabel.py`, `autolabel_openvocab.py` (OWL/YOLOE/SAM) |
| Verify | `build_verify_batch.py` (set.json + sprites + used.txt), `auto_assign.py`, `read_verdicts.py` |
| Annotation round trip | `upload_prelabels.py` (tags JSON, `--as-prediction`, `--unique`, `--split`, `--null-empty`, key masking), `pull_project.py`, `polygons_to_boxes.py`, `apply_corrections.py` (dry-run first) |
| Audit | `audit_dataset.py` (duplicates, baked augmentations, stacked or tiny boxes), `label_audit.py` (model flags doubtful / missing labels) |
| Build | `build_set_vN.py`, `make_split.py` (time/source groups, leak drop), `copy_paste_aug.py` |
| Eval | `eval_split.py` (deployed config), `fp_contact_sheet.py`, `slice_eval.py`, `video_compare.py`, `miss_scan.py` |
| Edge | `build_calib.py`, `compile.py` / `compile_from_har.py`, `emu_check.py`, `device_compare.py`, `deploy.sh` (md5 + rollback) |

Make every long script **resumable** (`done.txt`) and **dry-runnable**, and keep it quiet; redirect decoder spam, which can fill a disk.

---

## 12. Checklists

**Before annotating**
- [ ] Label rule written, with examples of edge cases
- [ ] Class list and **class order** fixed and written next to every model
- [ ] Test clips chosen and kept out of training and calibration

**Before uploading a set**
- [ ] Frames filtered (no empty, dark or duplicate frames) and shown to a person
- [ ] Raw images only, no previews
- [ ] Tags include batch, source, split, issue and pre-label model
- [ ] Uploaded as predictions; dedup handled; 3-image test read back
- [ ] Ledger updated

**Before training**
- [ ] Split by time and source; leaks dropped; per-source val files
- [ ] Polygons converted; label caches deleted
- [ ] Augmentation fits the class cues

**Before shipping**
- [ ] Beats the current model at the deployed config on the hold-out, per class and per slice
- [ ] Side-by-side video checked by a person
- [ ] Emulator FP ≈ quantized; on-device HEF ≈ `.pt`
- [ ] Class mapping in the device app updated
- [ ] Deploy with md5 check and rollback; backup on the device

---

## 13. Common failure patterns and fixes

| Symptom | Usual cause | Fix |
|---|---|---|
| Model fires on equipment of the target's colour | Colour shortcut | Hue jitter + grayscale, hard negatives of look-alikes |
| Detects the class only on one background | All examples from one scene | More scenes; copy-paste in the right context; rotations |
| Lots of "false positives" in eval | Unlabelled real objects | Fix labels; mark everything visible or mask the region |
| Double boxes on close objects | Loose ground truth, or a lower NMS IoU on the device | Tight labels, evaluate at the device IoU |
| Good mAP, bad on site | Different viewpoint, lighting or camera | Field rework loop; site frames in train and calibration |
| On-device recall much lower than `.pt` | Quantization: calibration doesn't match the site; wide logits | Site calibration frames, sigmoid on class outputs, emulator gate |
| Boxes shifted off objects | Labels don't match images (export resize/letterbox mismatch) | Inspect train batch images before training |
| Fine-tune forgot old scenes | Too little replay of old data | Replay frames from every old scene |
| Class confusion between similar objects | Too few varied examples of one class | Balance, duplicate the rare class, more recordings |
