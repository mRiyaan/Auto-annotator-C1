---
name: edge-export
description: Prepare a model for an edge device (Raspberry Pi + Hailo): ONNX export, calibration set, Hailo compile and deploy scripts, and the shipping checklist (playbook §9, §12). Use for export / quantize / compile / deploy requests.
---

# Edge export

1. Only export the current best model (or one the user names) that passed
   evaluation at the deployed config.
2. `cv.export_model` → wait. Check `agreementOk` (ONNX vs .pt on held-out
   frames ≥ 95%); if not, report it and stop.
3. `cv.build_calibration` (approval; ~1.2 GB): 1024 **training** images
   letterboxed with black bars like the device. Check the result's `sources`
   include the real site / camera; missing site data caused a large on-device
   recall loss before.
4. Explain the generated bundle in `exports/model_vN/` (`show_file`
   README_EDGE.md):
   - `model_vN.alls`: proven settings; the user must fill in the class-branch
     conv names for the **sigmoid** lines (YOLOv8 recall collapses without it).
   - `compile.sh`: parse → optimize HAR → compile from HAR; resumable; checks
     the GPU first and greps the log for the optimization level actually used.
   - `emu_check.py`: FP vs quantized gate before the 1–3 h compile.
   - `deploy.sh`: copy `.part` → md5 → parse-hef → asks before the live
     swap → health check → automatic rollback.
5. The Hailo SDK is not on this machine and you never touch devices: hand the
   user the steps and the §12 "Before shipping" checklist, including updating
   the device app's class mapping if the class order changed.
6. Record the export with `cv.record_run` (type export).
