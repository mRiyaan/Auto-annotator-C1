# 05 — ViT Reference Bank, YOLOv8 Hand & Find Objects with AI

Inside **`/annotate`**, the collapsible **Find Objects with AI** panel provides three tabs: **`ViT / YOLO`** (switching via the **AI Detector Model** dropdown between **OWL-ViT + SAM** visual exemplar grounding and **YOLOv8 Hand `best.pt`**), **`OWL Text`** (zero-shot text prompt), and **`YOLOE`** (open-vocab checkpoint).

---

## 1. AI Detector Model Selection (`ViT / YOLO` & `OWL Text`)

Choose the visual/text feature extractor or custom YOLOv8 hand detector directly inside the panel:

| Model Option | Model ID | Characteristics |
|---|---|---|
| **OWL-ViT + SAM — Base Patch16** *(Default)* | `google/owlv2-base-patch16-ensemble` | ~155M params (`~593 MB`), `768-d` patch embeddings, ~3–4x faster indexing & batch scan. |
| **OWL-ViT + SAM — Large Patch14** | `google/owlv2-large-patch14-ensemble` | ~430M params (`~1.6 GB`), `1024-d` finer 14x14 patches for small/dense objects, slower per-image ViT forward pass. |
| **YOLOv8 Hand (Custom `best.pt`)** | `yolov8-hand-detect` | Custom fine-tuned YOLOv8 hand detector (`21.5 MiB`, fixed class `hand`); runs zero-ref on **Same Image** or **Across Batch** (`POST /find-objects/batch`) with **Confidence** (`0.25`), **NMS IoU** (`0.55`), and optional **SAM 2.1 masks**. |

Switching OWLv2 checkpoints automatically re-indexes active pinned ViT references for the new embedding dimension. Once an image's feature map is extracted once, subsequent searches on that frame hit the in-memory LRU cache (`_owl_feat_cache`, up to 64 frames per model) in milliseconds.

---

## 2. Target Classes Filter (Single Class or Multiple Classes)

Right at the top of **`ViT / YOLO`** when an **OWL-ViT + SAM** model is active (and as quick-toggle pills above **`Prompt Classes`** in **`OWL Text`** / **`YOLOE`**), the **Target Classes** panel lets you scope indexing and searching cleanly:

- **Per-Class Checkboxes + Counts**: Every class displays its color dot, frame count (`Xf`), and box count (`Yb`), e.g. `hole (1f · 4b)`, `cylinder (32f · 32b)`.
- **1-Click `Only`**: Click **`Only`** next to any class (e.g. `hole`) to deselect all other classes in a single click.
- **Multi-Class Toggling**: Check/uncheck any subset (e.g. 2 out of 3 classes).
- **`All` / `None`**: Select all dataset classes or clear selection (when 0 classes are selected, indexing and detection buttons safely disable).
- **Performance Guarantee**:
  - Clicking **`Use Annotated (N)`** or **`Use Frame (+N)`** only counts and pins frames/boxes matching the selected classes.
  - On the backend (`build_visual_ref_bank`), frames containing **only excluded classes are skipped before OWLv2 ViT feature extraction runs** — dramatically cutting indexing latency when you only need 1 or 2 classes out of a multi-class batch.
  - Single-image and batch search score **only** the selected class buckets, preserving exact matched class labels and scoping `Replace Matched Classes` so existing boxes of unselected classes remain untouched.
  - Your class selection is remembered per job in `sessionStorage` (`c1_aa_vit_classes_v1:<jobId>`).

---

## 3. Building the ViT Reference Bank

You have two ways (combinable!) to supply visual grounding examples:

1. **Pin Existing Annotations**:
   - **`Use Frame (+N)`**: Pins matching boxes on the current frame.
   - **`Use Annotated (N)`**: Pins every annotated frame matching your selected Target Classes and immediately indexes their OWLv2 embeddings.
   - **Per-Box Bookmark Icon (Right Layers Panel)**: Pin/unpin individual boxes (automatically activates that box's class if disabled).
   - **Status Banner**: Shows amber `Selected · Not indexed yet` (`Index Now` button) when dirty, or green `Active & Indexed · X imgs · Y boxes` once ready. Expand **`View Selected Frames`** to jump to or unpin specific reference frames.
2. **Draw Ad-Hoc Canvas Exemplars & Hard Negatives**:
   - **`+ Pos Box` / `+ Pos Click`** & **`- Neg Box` / `- Neg Click`**: Drag boxes or click objects directly on the current image (`- Neg` opens a confirmation popup before persisting false-positive regions into the SQLite negative pool).
   - Includes **Undo** / **Redo** buttons specifically for drawn canvas exemplars.
3. **Persistent Pool & 1-Slot Checkpoint (PR #2)**:
   - Pinned positive frames/boxes and hard-negative regions persist in SQLite (`auto_annotate.db` via `/visual-embed/pool` and `/visual-embed/negatives`), surviving reloads and backend restarts.
   - **Load Previous / Unload** uses a 1-slot class-reference checkpoint (`/visual-embed/load-previous` & `/visual-embed/unload-previous`) to carry reference & negative embeddings across jobs.

### Tuning Parameters
- **OWL-ViT + SAM**:
  - **Similarity Threshold**: Cosine similarity threshold against reference box embeddings (`0.30`–`0.98`, default `0.65`).
  - **Min Objectness**: OWLv2 foreground objectness floor (`0.005`–`0.50`, default `0.01`).
- **YOLOv8 Hand (`best.pt`)**:
  - **Confidence**: Detection confidence threshold (`0.05`–`0.95`, default `0.25`).
  - **NMS IoU**: Non-maximum suppression IoU (`0.25`–`0.85`, default `0.55`) — suppresses double detections on the same hand while keeping legitimately overlapping hands.
- **Use SAM 2.1 Masks**: Converts matched boxes (from either OWL-ViT or YOLOv8 Hand) into SAM segmentation polygons automatically.

---

## 4. Safe Overlay Acceptance Workflow (Never Overwrites Blindly)

AI detections never overwrite your ground-truth annotations immediately:

1. **Single Image (`Detect on This Image` / `Detect Hands on This Image`)** or **Across Batch (`Find & Add Overlay`)**:
   - Scans `Current Batch`, `All Batches`, or `Filtered Queue` (streaming NDJSON from `/visual-embed/search-batch` for OWL-ViT + SAM, or `/find-objects/batch` for YOLOv8 Hand).
   - **Target-Class-Aware Skipping**: With **`Skip annotated & ref frames`** / **`Skip frames already having "hand"`** checked, frames are skipped only when they already contain annotations for the active target class(es) — so datasets pulled from Roboflow with other classes (e.g. `person`) are still scanned for `hand`.
   - Results appear purely as **staged green dashed overlays** on matching frames (`+N AI` green badges on the right filmstrip).
2. **Inspect & Decide Frame-by-Frame**:
   - Use **`Review Next Staged Overlay`** to step straight to frames with matches.
   - Press **`Enter`** (or click **`Accept N Overlay Matches`**) to commit them to the frame (automatically registering missing labels such as `hand` in the Classes list).
   - Press **`Esc`** (or click **`Reject Overlay`**) to permanently dismiss staged overlays on that frame without re-triggering on navigation.
   - Use **`When Accepting Overlay`**:
     - `Append (1-to-1 dedupe)` — uses overlap-safe **1-to-1 greedy bipartite matching** on symmetric IoU (`>= 0.50`, or `>= 0.40` only when center distance `<= 0.20 * max_diag` and area ratio `>= 0.50`, with **no** blind `IoMin` containment suppression) so duplicate boxes on the same hand are suppressed while legitimately overlapping second hands are preserved.
     - `Replace "hand"` / `Replace Matched Classes` — removes existing boxes of the matched/selected target class(es) cleanly and replaces them with the accepted matches (while leaving unrelated classes intact).
