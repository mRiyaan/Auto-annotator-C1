---
name: review-annotations
description: Decide which auto-annotated batches are clean enough to approve and which need human review, and record the lessons. Use after a job finishes and whenever asked to review a job.
---

# Reviewing an annotation job

1. Call `cv.get_job` for the per-batch counts, then `cv.review_flags`
   (default `minConfidence` 0.5) for the job.
2. **Interpret the flags.**
   - `inference_failed`: a model/runtime problem, not a labeling one. Report it;
     do not approve that batch.
   - `no_detections`: fine if the scene is empty, suspicious if most images in
     the batch have it (prompt or threshold is off).
   - `low_confidence`: the main thing humans should look at.
   - `off_target_label`: the model produced a class outside the project's
     classes. Usually means the prompt needs tightening.
3. **Approve only clean batches.** A batch is clean when under ~10% of its
   items are flagged and none failed. Call `cv.approve_batch` for each clean
   batch with a short `reason`; the user confirms every approval in the
   dashboard. Never approve a batch the user has not seen flagged items for.
4. **Tell the user what needs them.** List the batches with the most flags and
   the top reasons, and point them to the Verify page for those.
5. **Record it.** Call `cv.record_run` with type `review`, the flag counts per
   reason, and a one-line lesson. If a pattern is durable (for example "OWLv2
   misses small helmets below 0.3"), add it to `memory/what-failed.md`, or to
   `memory/what-worked.md` for something that worked (`cv.write_memory_note`
   does this when you cannot edit the project folder).
6. **Where reviewed frames go (playbook §4).** Accepted frames go into the next
   dataset build with their labels as final. Rejected frames are fixed in the
   editor (`show_page` page=edit, filter=rejected), then accepted. Flag
   statistics per reason and per batch/clip are free field evaluation of the
   current model: mention them when they point at a weak class or scene.
