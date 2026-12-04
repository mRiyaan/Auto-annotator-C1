"""Image helpers: dHash, letterbox, contact sheets."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


def dhash(img_bgr: np.ndarray) -> int:
    """64-bit difference hash."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def dhash_file(path: Path) -> Optional[int]:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return dhash(img)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def min_hamming_to(hashes: np.ndarray, others: np.ndarray) -> np.ndarray:
    """For each uint64 in hashes, the min Hamming distance to any in others."""
    if len(others) == 0:
        return np.full(len(hashes), 64, dtype=np.int32)
    out = np.empty(len(hashes), dtype=np.int32)
    for i in range(0, len(hashes), 512):
        x = np.bitwise_xor(hashes[i:i + 512, None], others[None, :])
        bits = np.unpackbits(x.view(np.uint8).reshape(x.shape + (8,)), axis=-1).sum(-1)
        out[i:i + 512] = bits.min(axis=1)
    return out


def letterbox(img_bgr: np.ndarray, size: int, pad_value: int = 0) -> np.ndarray:
    """Resize keeping aspect ratio, pad to size x size (black bars by default)."""
    h, w = img_bgr.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def contact_sheet(
    tiles: Sequence[Tuple[np.ndarray, str]],
    out_path: Path,
    tile_w: int = 256,
    cols: int = 6,
) -> Optional[Path]:
    """Grid of labelled thumbnails."""
    if not tiles:
        return None
    tile_h = int(tile_w * 9 / 16)
    rows = (len(tiles) + cols - 1) // cols
    label_h = 22
    sheet = np.full((rows * (tile_h + label_h), cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, (img, label) in enumerate(tiles):
        r, c = divmod(idx, cols)
        y, x = r * (tile_h + label_h), c * tile_w
        if img is not None:
            thumb = letterbox_rect(img, tile_w, tile_h)
            sheet[y:y + tile_h, x:x + tile_w] = thumb
        cv2.putText(
            sheet, label[:34], (x + 4, y + tile_h + 16), cv2.FONT_HERSHEY_SIMPLEX,
            0.42, (230, 230, 230), 1, cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out_path


def letterbox_rect(img: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    scale = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    top, left = (h - nh) // 2, (w - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def draw_boxes(img: np.ndarray, boxes: List[Tuple[List[float], str, Tuple[int, int, int]]]) -> np.ndarray:
    """boxes: ([x1,y1,x2,y2] in pixels, label, BGR colour)."""
    out = img.copy()
    for (x1, y1, x2, y2), label, color in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        if label:
            cv2.putText(out, label, (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 1, cv2.LINE_AA)
    return out
