"""Crop individual figures out of each source sheet.

Two-tier approach:
1. Manual overrides in `manual_crops.json` win when present. JSON shape:
   {"<source_filename>": [[x0, y0, x1, y1], ...]}
   Coordinates are absolute pixels in the source image. Source name without
   path. If a sheet has overrides, ONLY the overrides are used (no auto).
2. Otherwise: auto pipeline — threshold ink, dilate to merge strokes, find
   connected components, drop small ones, merge ones whose bboxes are close
   (kills stroke fragments), and crop each remaining bbox.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


SRC_DIR = Path("/Users/fgreenlee/Projects/drawing-practice/source_images")
OUT_DIR = Path("/Users/fgreenlee/Projects/drawing-practice/figures")
MANUAL_PATH = Path("/Users/fgreenlee/Projects/drawing-practice/manual_crops.json")


def detect_ink_mask(img: Image.Image) -> np.ndarray:
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg = int(np.median(border))
    threshold = max(bg - 40, 100)
    return gray < threshold


def _component_boxes(
    mask: np.ndarray, dilate_px: int
) -> list[tuple[int, int, int, int, int]]:
    """Return (x0, y0, x1, y1, area) for every connected component (after dilation)."""
    if dilate_px > 0:
        struct = np.ones((dilate_px, dilate_px), dtype=bool)
        dilated = ndimage.binary_dilation(mask, structure=struct)
    else:
        dilated = mask
    labels, n = ndimage.label(dilated)
    if n == 0:
        return []
    out = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        ys, xs = sl
        sub = mask[ys, xs] & (labels[ys, xs] == i)
        if not sub.any():
            continue
        ys2 = np.where(sub.any(axis=1))[0]
        xs2 = np.where(sub.any(axis=0))[0]
        x0 = xs.start + xs2[0]
        y0 = ys.start + ys2[0]
        x1 = xs.start + xs2[-1] + 1
        y1 = ys.start + ys2[-1] + 1
        area = int(sub.sum())
        out.append((x0, y0, x1, y1, area))
    return out


def _absorb_fragments(
    boxes: list[tuple[int, int, int, int, int]],
    fragment_max_area: float,
    pad: int,
) -> list[tuple[int, int, int, int, int]]:
    """Merge each "fragment" (small box) into the nearest big box if close enough.

    Big-into-big merges are NOT performed — adjacent figures must stay split.
    """
    bigs = [b for b in boxes if b[4] >= fragment_max_area]
    smalls = [b for b in boxes if b[4] < fragment_max_area]
    bigs = [list(b) for b in bigs]  # type: ignore[assignment]
    leftover_smalls: list[tuple[int, int, int, int, int]] = []
    for sx0, sy0, sx1, sy1, sa in smalls:
        absorbed = False
        for big in bigs:
            bx0, by0, bx1, by1, _ = big
            if (
                sx0 - pad < bx1
                and bx0 < sx1 + pad
                and sy0 - pad < by1
                and by0 < sy1 + pad
            ):
                big[0] = min(big[0], sx0)
                big[1] = min(big[1], sy0)
                big[2] = max(big[2], sx1)
                big[3] = max(big[3], sy1)
                big[4] += sa
                absorbed = True
                break
        if not absorbed:
            leftover_smalls.append((sx0, sy0, sx1, sy1, sa))
    return [tuple(b) for b in bigs] + leftover_smalls  # type: ignore[return-value]


def find_figure_boxes(
    mask: np.ndarray,
    dilate_px: int,
    min_area_frac: float,
    min_dim_frac: float,
    merge_pad_frac: float,
) -> list[tuple[int, int, int, int]]:
    h, w = mask.shape
    boxes = _component_boxes(mask, dilate_px)
    pad = int(min(h, w) * merge_pad_frac)
    # A "fragment" = small enough that we'd otherwise discard it. Pull these
    # into a neighboring big box when one is close, so detached strokes (a
    # foot, a flying hair-tip) rejoin their figure instead of becoming junk.
    fragment_max_area = min_area_frac * h * w
    boxes = _absorb_fragments(boxes, fragment_max_area, pad)
    min_area = fragment_max_area
    min_dim = min(h, w) * min_dim_frac
    kept: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1, area in boxes:
        bw, bh = x1 - x0, y1 - y0
        if area < min_area:
            continue
        if bh < min_dim and bw < min_dim:
            continue
        kept.append((x0, y0, x1, y1))
    kept.sort(key=lambda b: (b[1] // 50, b[0]))
    return kept


def crop_with_margin(
    img: Image.Image, box: tuple[int, int, int, int], margin_frac: float
) -> Image.Image:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    m = int(round(max(bw, bh) * margin_frac))
    W, H = img.size
    return img.crop(
        (max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m))
    )


def load_manual_crops() -> dict[str, list[tuple[int, int, int, int]]]:
    if not MANUAL_PATH.exists():
        return {}
    raw = json.loads(MANUAL_PATH.read_text())
    return {k: [tuple(b) for b in v] for k, v in raw.items()}


def process(
    src_path: Path,
    out_dir: Path,
    manual: dict[str, list[tuple[int, int, int, int]]],
    dilate_px: int = 5,
    min_area_frac: float = 0.005,
    min_dim_frac: float = 0.10,
    merge_pad_frac: float = 0.04,
    margin_frac: float = 0.03,
) -> int:
    img = Image.open(src_path).convert("RGB")
    if src_path.name in manual:
        boxes = manual[src_path.name]
    else:
        mask = detect_ink_mask(img)
        boxes = find_figure_boxes(
            mask, dilate_px, min_area_frac, min_dim_frac, merge_pad_frac
        )
    stem = src_path.stem
    for idx, box in enumerate(boxes):
        crop = crop_with_margin(img, box, margin_frac)
        out_path = out_dir / f"{stem}__fig{idx:02d}.jpg"
        crop.save(out_path, quality=92)
    return len(boxes)


def main(argv: list[str]) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manual = load_manual_crops()
    if len(argv) > 1:
        targets = [SRC_DIR / name for name in argv[1:]]
    else:
        targets = sorted(SRC_DIR.iterdir())
    for p in targets:
        if not p.is_file():
            continue
        n = process(p, OUT_DIR, manual)
        tag = " (manual)" if p.name in manual else ""
        print(f"{p.name}: {n} figures{tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
