---
name: write-label-rule
description: Draft the project's label rule and class order before any annotation (playbook §0 and §12 "Before annotating"). Use when the label rule is missing, when classes change, or when reviewers disagree about what gets a box.
---

# Writing the label rule

1. Read the project goal and classes (CLAUDE.md / AGENTS.md, or
   `cv.get_project_context`), memory (`cv.read_memory`), and playbook §0
   (`cv.read_playbook`).
2. Work out **how the model output is used downstream** (zones, foot points,
   tracking, counting, alarms). The rule must keep that logic stable; e.g.
   partial boxes break foot points and create new track IDs.
3. Draft one short rule per class covering:
   - what counts as the object, and the box extent (tight, whole visible part
     or full estimated extent);
   - partial / truncated at the frame edge;
   - occluded (how much visible before it gets a box);
   - objects in the wrong place / irrelevant context (reflections, posters,
     screens);
   - look-alikes that must NOT get the class (hard negatives);
   - tiny / far objects (minimum size).
4. Fix the **class order** (index → name). It must stay the same for every
   model version; it is written next to every model.
5. Call `cv.set_label_rule` with the rule and class order. The user approves
   it in the dashboard; if they decline with a note, revise and ask again.
6. If anything is genuinely the user's call (e.g. "box gloves separately from
   hands?"), ask in your summary instead of guessing.
