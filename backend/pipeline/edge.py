"""Edge bundle (KNOWLEDGE.md §9): Hailo model script, compile and deploy scripts.

The Hailo Dataflow Compiler is not installed on this machine, so these files
are generated for the person to run on the compile host / device. Nothing here
touches a device on its own.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

ALLS = """# Hailo model script for {name} (generated; review before compiling)
# Proven defaults from KNOWLEDGE.md §9. The device letterboxes with black bars,
# so the calibration set (calib_v*.npy) is letterboxed the same way.
normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])
model_optimization_config(calibration, batch_size=1, calibset_size={calib})
model_optimization_flavor(optimization_level=2, compression_level=0)
post_quantization_optimization(finetune, policy=enabled, learning_rate=0.000025)
performance_param(compiler_optimization_level=max)
context_switch_param(mode=enabled)

# YOLOv8: put sigmoid on the CLASS conv outputs, otherwise wide logit ranges
# collapse recall to 0 during quantization-aware fine-tuning. Fill in the
# class-branch conv names for your parsed graph (open the HAR / ONNX in Netron;
# for yolov8s they are usually conv42 / conv53 / conv63):
# change_output_activation(conv42, sigmoid)
# change_output_activation(conv53, sigmoid)
# change_output_activation(conv63, sigmoid)
"""

COMPILE_SH = r"""#!/usr/bin/env bash
# Compile {name}.onnx → {name}.hef in resumable steps (parse → optimize HAR →
# compile from HAR). Run on the Hailo DFC host.  Usage: ./compile.sh [hailo8|hailo8l]
set -euo pipefail
cd "$(dirname "$0")"
ARCH="${{1:-hailo8}}"
NAME="{name}"
CALIB="$(ls calib_v*.npy 2>/dev/null | head -1)"
[ -f "$NAME.onnx" ] || {{ echo "missing $NAME.onnx"; exit 1; }}
[ -n "$CALIB" ] || {{ echo "missing calibration set (build it from the Agent page)"; exit 1; }}

# 1) GPU check: the SDK silently falls back to CPU + optimization level 0 if
#    another process holds the GPU.
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  echo "^ make sure nothing else is using the GPU"; sleep 3
fi

# 2) parse (end nodes: the 6 conv outputs before the YOLOv8 head; edit if needed)
if [ ! -f "$NAME.har" ]; then
  hailo parser onnx "$NAME.onnx" --hw-arch "$ARCH" --har-path "$NAME.har" -y \
    ${{END_NODES:+--end-node-names $END_NODES}} 2>&1 | tee parse.log
fi

# 3) optimize → quantized HAR (resume point)
if [ ! -f "${{NAME}}_optimized.har" ]; then
  hailo optimize "$NAME.har" --hw-arch "$ARCH" --calib-set-path "$CALIB" \
    --model-script "$NAME.alls" --output-har-path "${{NAME}}_optimized.har" 2>&1 | tee optimize.log
  echo "--- optimization level actually used:"
  grep -iE "optimization.level|Using.*CPU|falling back" optimize.log || true
fi

# 4) compile from HAR (1-3 h). If it dies, rerun: steps 2-3 are skipped.
#    Killing this script does not kill the compiler child: pkill -f hailo_compiler too.
hailo compiler "${{NAME}}_optimized.har" --hw-arch "$ARCH" --output-dir . 2>&1 | tee compile.log
ls -la "$NAME.hef" && md5sum "$NAME.hef" > "$NAME.hef.md5"
"""

EMU_CHECK = '''"""Emulator gate (run on the DFC host before the long compile).

Compare FP vs quantized (emulated) outputs on held-out frames; they should agree
within a few percent. Usage: python emu_check.py <name>_optimized.har calib_v*.npy
"""
import sys
import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext

har, calib = sys.argv[1], sys.argv[2]
data = np.load(calib)[:64]
runner = ClientRunner(har=har)
with runner.infer_context(InferenceContext.SDK_FP_OPTIMIZED) as ctx:
    fp = runner.infer(ctx, data)
with runner.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
    q = runner.infer(ctx, data)
fp = fp if isinstance(fp, list) else [fp]
q = q if isinstance(q, list) else [q]
for i, (a, b) in enumerate(zip(fp, q)):
    rel = np.abs(a - b).mean() / (np.abs(a).mean() + 1e-9)
    print(f"output {i}: mean relative diff {rel:.3%}")
'''

DEPLOY_SH = r"""#!/usr/bin/env bash
# Deploy {name}.hef to a device with md5 check, backup, health check and
# automatic rollback.  Usage:
#   ./deploy.sh user@device /opt/app/models/model.hef app.service [health-cmd]
# Never chain a live switch after an unverified copy over a weak link.
set -euo pipefail
cd "$(dirname "$0")"
HOST="$1"; TARGET="$2"; SERVICE="$3"; HEALTH="${{4:-}}"
HEF="{name}.hef"; EXPECTED_CLASSES={num_classes}
[ -f "$HEF" ] || {{ echo "missing $HEF (run compile.sh first)"; exit 1; }}
LOCAL_MD5=$(md5sum "$HEF" | cut -d' ' -f1)

echo "1/6 copy to $TARGET.part (resumable)"
rsync --partial --progress "$HEF" "$HOST:$TARGET.part"

echo "2/6 verify md5"
REMOTE_MD5=$(ssh "$HOST" "md5sum '$TARGET.part' | cut -d' ' -f1")
[ "$LOCAL_MD5" = "$REMOTE_MD5" ] || {{ echo "md5 mismatch, aborting"; exit 1; }}

echo "3/6 parse HEF on device"
ssh "$HOST" "hailortcli parse-hef '$TARGET.part'" | tee /tmp/parse-hef.txt
echo "   expected classes: $EXPECTED_CLASSES (class order in classes.txt; update the device app's mapping if it changed)"

read -r -p "4/6 swap the live model and restart $SERVICE? [y/N] " ok
[ "$ok" = "y" ] || {{ echo "stopped before the live switch"; exit 0; }}
ssh "$HOST" "set -e; [ -f '$TARGET' ] && cp '$TARGET' '$TARGET.bak.$(date +%Y%m%d%H%M%S)'; mv '$TARGET.part' '$TARGET'; sudo systemctl restart '$SERVICE'"

echo "5/6 health check"
sleep 10
healthy=1
ssh "$HOST" "systemctl is-active --quiet '$SERVICE'" || healthy=0
if [ -n "$HEALTH" ] && [ "$healthy" = 1 ]; then ssh "$HOST" "$HEALTH" || healthy=0; fi

if [ "$healthy" = 1 ]; then
  echo "6/6 healthy: deployed $HEF ($LOCAL_MD5)"
else
  echo "6/6 UNHEALTHY: rolling back"
  ssh "$HOST" "set -e; B=\$(ls -t '$TARGET'.bak.* | head -1); cp \"\$B\" '$TARGET'; sudo systemctl restart '$SERVICE'"
  exit 1
fi
"""

README = """# Edge bundle: {name}

| File | What |
|---|---|
| `{name}.onnx` | opset 11, simplified, fixed {imgsz}x{imgsz}, batch 1 |
| `classes.txt` | class order (index → name); the device app must map by this |
| `calib_v*.npy` | calibration set: training images letterboxed like the device, uint8 RGB |
| `{name}.alls` | Hailo model script (add the sigmoid conv names first) |
| `compile.sh` | parse → optimize HAR → compile from HAR (resumable) |
| `emu_check.py` | FP vs quantized gate before the long compile |
| `deploy.sh` | copy .part → md5 → parse-hef → backup/swap/restart → health → rollback |

Deployed config: conf {conf}, NMS IoU {iou}, letterbox with black bars.

Checklist before shipping (KNOWLEDGE.md §12):
- [ ] Beats the current model at the deployed config on the hold-out, per class and per slice
- [ ] Side-by-side video checked by a person
- [ ] Emulator FP ≈ quantized; on-device HEF ≈ `.pt`
- [ ] Class mapping in the device app updated
- [ ] Deploy with md5 check and rollback; backup on the device
"""


def write_edge_bundle(out_dir: Path, name: str, meta: Dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = [c for c in meta.get("classOrder") or [] if c]
    (out_dir / f"{name}.alls").write_text(ALLS.format(name=name, calib=1024))
    for fname, text in (
        ("compile.sh", COMPILE_SH.format(name=name)),
        ("deploy.sh", DEPLOY_SH.format(name=name, num_classes=len(classes))),
    ):
        p = out_dir / fname
        p.write_text(text)
        os.chmod(p, 0o755)
    (out_dir / "emu_check.py").write_text(EMU_CHECK)
    (out_dir / "README_EDGE.md").write_text(README.format(
        name=name, imgsz=meta.get("imgsz"), conf=meta.get("deployConf"), iou=meta.get("deployIou"),
    ))
