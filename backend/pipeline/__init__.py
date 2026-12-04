"""Vision data → model → edge pipeline (see KNOWLEDGE.md).

Steps: video intake, clip review, frame extraction, pre-label (auto-annotate
jobs from local frames), Verify & Edit, versioned dataset build, YOLO training,
evaluation at the deployed config, ONNX export + edge (Hailo) packaging, and
hard-frame mining that feeds the next round.
"""
