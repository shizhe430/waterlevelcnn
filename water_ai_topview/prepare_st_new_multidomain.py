from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".jpg", ".jpeg"}
CLASS_IDS = range(5)
CLASS_NAMES = {
    0: "no_cup",
    1: "low",
    2: "half",
    3: "full",
    4: "abnormal",
}
TIMESTAMP_RE = re.compile(r"^(?P<date>\d{8})_(?P<time>\d{6})_(?P<msec>\d{3})_")
LIGHT_RE = re.compile(r"(?:^|_)light(?P<light>\d{4})(?:_|$)", re.IGNORECASE)


@dataclass(frozen=True)
class PreprocessContract:
    name: str
    source_width: int = 320
    source_height: int = 240
    model_size: int = 224
    pad_size: int = 320
    roi_offset_x: int = 50
    roi_offset_y: int = -1
    source_roi_center_x: int = 210
    source_roi_center_y: int = 119
    mask_center_x: int = 112
    mask_center_y: int = 112
    mask_radius: int = 100
    fill_value: int = 180
    clahe_grid_x: int = 8
    clahe_grid_y: int = 8
    clahe_clip_limit: int = 2
    input_scale: float = 1.0 / 255.0


NEW_ST_CONTRACT = PreprocessContract(
    name="st_new_roi_x50_y-1_fill180_clahe_r100_v2"
)


@dataclass
class Capture:
    path: Path
    class_id: int
    timestamp: datetime
    light: int
    source_tag: str = "base"
    segment_id: str = ""
    split: str = ""


def class_id_from_dir(path: Path) -> int:
    match = re.match(r"(?:label_)?([0-4])(?:_|$)", path.name.lower())
    if match is None:
        raise ValueError(f"Cannot parse class from directory: {path}")
    return int(match.group(1))


def parse_capture(path: Path, class_id: int) -> Capture:
    match = TIMESTAMP_RE.match(path.stem)
    if match is None:
        raise ValueError(f"Filename lacks timestamp contract: {path.name}")
    light_match = LIGHT_RE.search(path.stem)
    timestamp = datetime.strptime(
        match.group("date") + match.group("time") + match.group("msec"),
        "%Y%m%d%H%M%S%f",
    )
    light = int(light_match.group("light")) if light_match else -1
    return Capture(path=path, class_id=class_id, timestamp=timestamp, light=light)


def load_bgr(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to decode JPEG: {path}")
    if image.shape[:2] != (240, 320):
        raise RuntimeError(f"Expected 320x240 JPEG, got {image.shape[1]}x{image.shape[0]}: {path}")
    return image


def rgb_to_gray_st(rgb: np.ndarray) -> np.ndarray:
    rgb_u32 = rgb.astype(np.uint32)
    return (
        (77 * rgb_u32[:, :, 0] + 150 * rgb_u32[:, :, 1] + 29 * rgb_u32[:, :, 2] + 128) >> 8
    ).astype(np.uint8)


def shift_gray(gray: np.ndarray, contract: PreprocessContract) -> np.ndarray:
    output = np.full(
        (contract.source_height, contract.source_width),
        contract.fill_value,
        dtype=np.uint8,
    )
    for dst_y in range(contract.source_height):
        source_y = dst_y + contract.roi_offset_y
        if source_y < 0 or source_y >= contract.source_height:
            continue
        dst_x0 = max(0, -contract.roi_offset_x)
        dst_x1 = min(contract.source_width, contract.source_width - contract.roi_offset_x)
        if dst_x1 <= dst_x0:
            continue
        source_x0 = dst_x0 + contract.roi_offset_x
        source_x1 = dst_x1 + contract.roi_offset_x
        output[dst_y, dst_x0:dst_x1] = gray[source_y, source_x0:source_x1]
    return output


def build_clahe_luts(gray: np.ndarray, contract: PreprocessContract) -> np.ndarray:
    tile_w = contract.source_width // contract.clahe_grid_x
    tile_h = contract.source_height // contract.clahe_grid_y
    tile_pixels = tile_w * tile_h
    clip_limit = max(contract.clahe_clip_limit * tile_pixels // 256, 1)
    luts = np.zeros((contract.clahe_grid_y, contract.clahe_grid_x, 256), dtype=np.uint8)

    for tile_y in range(contract.clahe_grid_y):
        for tile_x in range(contract.clahe_grid_x):
            tile = gray[
                tile_y * tile_h : (tile_y + 1) * tile_h,
                tile_x * tile_w : (tile_x + 1) * tile_w,
            ]
            hist = np.bincount(tile.reshape(-1), minlength=256).astype(np.uint32)
            excess = int(np.maximum(hist.astype(np.int64) - clip_limit, 0).sum())
            hist = np.minimum(hist, clip_limit)
            if excess:
                hist += excess // 256
                residual = excess % 256
                if residual:
                    step = max(256 // residual, 1)
                    index = 0
                    while residual and index < 256:
                        hist[index] += 1
                        residual -= 1
                        index += step
            cdf = np.cumsum(hist, dtype=np.uint32)
            luts[tile_y, tile_x] = ((cdf * 255 + tile_pixels // 2) // tile_pixels).clip(0, 255)
    return luts


def clahe_apply_st(gray: np.ndarray, contract: PreprocessContract) -> np.ndarray:
    luts = build_clahe_luts(gray, contract)
    tile_w = contract.source_width // contract.clahe_grid_x
    tile_h = contract.source_height // contract.clahe_grid_y
    tile_pixels = tile_w * tile_h

    def interpolation_map(length: int, tile_size: int, grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p0 = np.zeros(length, dtype=np.intp)
        p1 = np.zeros(length, dtype=np.intp)
        fraction = np.zeros(length, dtype=np.uint32)
        for pos in range(length):
            if pos < tile_size // 2:
                continue
            shifted = pos - tile_size // 2
            tile = shifted // tile_size
            p0[pos] = tile
            p1[pos] = min(tile + 1, grid_size - 1)
            fraction[pos] = shifted % tile_size
        return p0, p1, fraction

    x0, x1, fx = interpolation_map(contract.source_width, tile_w, contract.clahe_grid_x)
    y0, y1, fy = interpolation_map(contract.source_height, tile_h, contract.clahe_grid_y)
    xx = np.arange(contract.source_width, dtype=np.intp)[None, :]
    yy = np.arange(contract.source_height, dtype=np.intp)[:, None]
    values = gray.astype(np.intp)
    fx2 = fx[None, :]
    fy2 = fy[:, None]
    top = (
        luts[y0[:, None], x0[None, :], values].astype(np.uint32) * (tile_w - fx2)
        + luts[y0[:, None], x1[None, :], values].astype(np.uint32) * fx2
    )
    bottom = (
        luts[y1[:, None], x0[None, :], values].astype(np.uint32) * (tile_w - fx2)
        + luts[y1[:, None], x1[None, :], values].astype(np.uint32) * fx2
    )
    del xx, yy
    output = (top * (tile_h - fy2) + bottom * fy2 + tile_pixels // 2) // tile_pixels
    return output.clip(0, 255).astype(np.uint8)


def crop_and_mask(enhanced: np.ndarray, contract: PreprocessContract) -> np.ndarray:
    pad_top = (contract.pad_size - contract.source_height) // 2
    square = np.zeros((contract.pad_size, contract.pad_size), dtype=np.uint8)
    square[pad_top : pad_top + contract.source_height, : contract.source_width] = enhanced
    crop_start = (contract.pad_size - contract.model_size) // 2
    cropped = square[
        crop_start : crop_start + contract.model_size,
        crop_start : crop_start + contract.model_size,
    ].copy()
    yy, xx = np.ogrid[: contract.model_size, : contract.model_size]
    outside = (
        (xx - contract.mask_center_x) ** 2 + (yy - contract.mask_center_y) ** 2
        > contract.mask_radius**2
    )
    cropped[outside] = 0
    return cropped


def preprocess_new_st(path: Path, include_stages: bool = False):
    bgr = load_bgr(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = rgb_to_gray_st(rgb)
    aligned = shift_gray(gray, NEW_ST_CONTRACT)
    enhanced = clahe_apply_st(aligned, NEW_ST_CONTRACT)
    final_u8 = crop_and_mask(enhanced, NEW_ST_CONTRACT)
    tensor = final_u8.astype(np.float32) / 255.0
    if include_stages:
        return tensor, {"bgr": bgr, "gray": gray, "aligned": aligned, "enhanced": enhanced, "final": final_u8}
    return tensor


def collect_new_captures(source: Path, source_tag: str) -> tuple[list[Capture], list[Capture]]:
    retained: list[Capture] = []
    rejected: list[Capture] = []
    for class_dir in sorted(path for path in source.iterdir() if path.is_dir()):
        class_id = class_id_from_dir(class_dir)
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                capture = parse_capture(path, class_id)
                capture.source_tag = source_tag
                (rejected if capture.light == 500 else retained).append(capture)
    if not retained:
        raise RuntimeError(f"No retained JPEGs found under {source}")
    return retained, rejected


def build_segments(captures: list[Capture], gap_seconds: float) -> list[list[Capture]]:
    groups: list[list[Capture]] = []
    by_class: dict[tuple[str, int], list[Capture]] = defaultdict(list)
    for capture in captures:
        by_class[(capture.source_tag, capture.class_id)].append(capture)
    for (source_tag, class_id), entries in sorted(by_class.items()):
        entries.sort(key=lambda item: item.timestamp)
        current: list[Capture] = []
        previous: Capture | None = None
        sequence = 0
        for capture in entries:
            boundary = previous is not None and (
                (capture.timestamp - previous.timestamp).total_seconds() > gap_seconds
                or capture.light != previous.light
            )
            if boundary and current:
                sequence += 1
                segment_id = f"{source_tag}_c{class_id}_g{sequence:03d}_l{current[0].light:03d}"
                for item in current:
                    item.segment_id = segment_id
                groups.append(current)
                current = []
            current.append(capture)
            previous = capture
        if current:
            sequence += 1
            segment_id = f"{source_tag}_c{class_id}_g{sequence:03d}_l{current[0].light:03d}"
            for item in current:
                item.segment_id = segment_id
            groups.append(current)
    return groups


def thin_segment(group: list[Capture], minimum_interval: float) -> list[Capture]:
    selected = [group[0]]
    for capture in group[1:]:
        if (capture.timestamp - selected[-1].timestamp).total_seconds() >= minimum_interval:
            selected.append(capture)
    if len(group) > 1 and selected[-1] is not group[-1]:
        if (group[-1].timestamp - selected[-1].timestamp).total_seconds() >= minimum_interval * 0.5:
            selected.append(group[-1])
    return selected


def assign_group_splits(
    groups: list[list[Capture]],
    seed: int,
    ratios: dict[str, float],
    minimum_interval: float,
) -> list[Capture]:
    rng = random.Random(seed)
    thinned = [(group, thin_segment(group, minimum_interval)) for group in groups]
    buckets: dict[int, list[tuple[list[Capture], list[Capture]]]] = defaultdict(list)
    for original, selected in thinned:
        buckets[original[0].class_id].append((original, selected))

    split_order = list(ratios)
    output: list[Capture] = []
    for class_id, class_groups in sorted(buckets.items()):
        if len(class_groups) == 1 and len(class_groups[0][1]) >= len(ratios):
            # A single uninterrupted capture cannot provide three independent sessions.
            # Keep contiguous blocks instead of randomly leaking adjacent frames.
            original, selected = class_groups[0]
            total = len(selected)
            boundaries = [0]
            for split in split_order[:-1]:
                boundaries.append(boundaries[-1] + max(1, int(round(total * ratios[split]))))
            boundaries.append(total)
            class_groups = []
            for index, split in enumerate(split_order):
                block = selected[boundaries[index] : boundaries[index + 1]]
                if not block:
                    continue
                block_id = f"{block[0].source_tag}_c{class_id}_singleblock_{split}"
                for item in block:
                    item.segment_id = block_id
                class_groups.append((block, block))
        rng.shuffle(class_groups)
        total = sum(len(selected) for _, selected in class_groups)
        targets = {split: total * ratio for split, ratio in ratios.items()}
        counts = Counter()
        for index, (_, selected) in enumerate(sorted(class_groups, key=lambda item: len(item[1]), reverse=True)):
            if index < len(split_order):
                split = split_order[index]
            else:
                split = max(split_order, key=lambda name: targets[name] - counts[name])
            for capture in selected:
                capture.split = split
                output.append(capture)
            counts[split] += len(selected)
        missing = [split for split in split_order if counts[split] == 0]
        if missing:
            raise RuntimeError(f"Class {class_id} has empty splits after group assignment: {missing}")
    return sorted(output, key=lambda item: (item.split, item.class_id, item.timestamp))


def assign_interleaved_block_splits(
    groups: list[list[Capture]],
    minimum_interval: float,
    block_size: int,
) -> list[Capture]:
    """Keep neighboring frames together while covering every cup session in each split."""
    if block_size < 2:
        raise ValueError("block_size must be at least 2")

    by_class: dict[int, list[Capture]] = defaultdict(list)
    for group in groups:
        by_class[group[0].class_id].extend(thin_segment(group, minimum_interval))

    # Eight train, two validation and three external blocks approximate 65/15/20.
    split_cycle = (
        "train", "train", "external_test", "train", "val", "train", "external_test",
        "train", "train", "val", "train", "external_test", "train",
    )
    output: list[Capture] = []
    for class_id, captures in sorted(by_class.items()):
        captures.sort(key=lambda item: item.timestamp)
        blocks = [captures[index : index + block_size] for index in range(0, len(captures), block_size)]
        if len(blocks) < 3:
            raise RuntimeError(f"Class {class_id} has too few temporal blocks: {len(blocks)}")
        for block_index, block in enumerate(blocks):
            split = split_cycle[block_index % len(split_cycle)]
            block_id = f"{block[0].source_tag}_c{class_id}_b{block_index + 1:03d}"
            for capture in block:
                capture.segment_id = block_id
                capture.split = split
                output.append(capture)

        present = {capture.split for capture in captures}
        missing = {"train", "val", "external_test"} - present
        if missing:
            raise RuntimeError(f"Class {class_id} has empty block splits: {sorted(missing)}")
    return sorted(output, key=lambda item: (item.split, item.class_id, item.timestamp))


def recreate(path: Path, allowed_parent: Path) -> None:
    resolved = path.resolve()
    if resolved.parent != allowed_parent.resolve():
        raise RuntimeError(f"Refusing to recreate unexpected path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True)


def link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize_new_domain(
    selected: list[Capture],
    rejected: list[Capture],
    domain_root: Path,
    processed_root: Path,
) -> list[dict[str, object]]:
    recreate(domain_root, domain_root.parent)
    recreate(processed_root, processed_root.parent)
    rows: list[dict[str, object]] = []
    for capture in selected:
        raw_destination = (
            domain_root / capture.source_tag / capture.split
            / f"label_{capture.class_id}_{CLASS_NAMES[capture.class_id]}" / capture.path.name
        )
        link_mode = link_or_copy(capture.path, raw_destination)
        processed_destination = (
            processed_root / capture.split / str(capture.class_id)
            / f"{capture.source_tag}__{capture.path.stem}.npy"
        )
        processed_destination.parent.mkdir(parents=True, exist_ok=True)
        tensor = preprocess_new_st(capture.path)
        if tensor.shape != (224, 224) or not np.isfinite(tensor).all():
            raise RuntimeError(f"Invalid processed tensor: {capture.path}")
        np.save(processed_destination, tensor.astype(np.float32))
        rows.append(
            {
                "split": capture.split,
                "class_id": capture.class_id,
                "class_name": CLASS_NAMES[capture.class_id],
                "light": capture.light,
                "segment_id": capture.segment_id,
                "timestamp": capture.timestamp.isoformat(timespec="milliseconds"),
                "source": str(capture.path.resolve()),
                "raw_materialized": str(raw_destination.resolve()),
                "processed": str(processed_destination.resolve()),
                "sha256": sha256_file(capture.path),
                "link_mode": link_mode,
            }
        )
    for capture in rejected:
        destination = (
            domain_root / "rejected" / "light500" / capture.source_tag
            / f"label_{capture.class_id}_{CLASS_NAMES[capture.class_id]}" / capture.path.name
        )
        link_or_copy(capture.path, destination)
    (domain_root / "preprocess_contract.json").write_text(
        json.dumps(asdict(NEW_ST_CONTRACT), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (domain_root / "split_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def iter_npy_by_class(root: Path):
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        class_id = class_id_from_dir(class_dir)
        for path in sorted(class_dir.glob("*.npy")):
            yield path, class_id


def build_combined_training(
    legacy_root: Path,
    p4_root: Path,
    new_root: Path,
    extension_root: Path,
    combined_root: Path,
    qat_root: Path,
    qat_total: int,
) -> dict[str, dict[str, int]]:
    recreate(combined_root, combined_root.parent)
    recreate(qat_root, qat_root.parent)
    sources = {"legacy": legacy_root, "p4": p4_root, "new": new_root, "extension": extension_root}
    samples: dict[str, dict[int, list[Path]]] = defaultdict(lambda: defaultdict(list))
    counts: dict[str, dict[str, int]] = {}
    for domain, root in sources.items():
        if not root.exists():
            raise FileNotFoundError(root)
        domain_counts = Counter()
        for source, class_id in iter_npy_by_class(root):
            samples[domain][class_id].append(source)
            destination = combined_root / str(class_id) / f"{domain}__{source.name}"
            link_or_copy(source, destination)
            domain_counts[class_id] += 1
        required_classes = CLASS_IDS if domain != "extension" else [1, 2, 3]
        if any(not samples[domain][class_id] for class_id in required_classes):
            raise RuntimeError(f"Domain {domain} is missing one or more classes: {domain_counts}")
        counts[domain] = {str(class_id): domain_counts[class_id] for class_id in CLASS_IDS}

    domain_ratios = {"new": 0.51, "extension": 0.09, "legacy": 0.25, "p4": 0.15}
    rng = random.Random(20260809)
    for domain, ratio in domain_ratios.items():
        available_classes = [class_id for class_id in CLASS_IDS if samples[domain][class_id]]
        per_class = int(round(qat_total * ratio / float(len(available_classes))))
        for class_id in available_classes:
            pool = list(samples[domain][class_id])
            rng.shuffle(pool)
            for index in range(per_class):
                source = pool[index % len(pool)]
                destination = qat_root / str(class_id) / f"{domain}__r{index // len(pool):02d}__{index:04d}__{source.name}"
                link_or_copy(source, destination)
    return counts


def load_final_u8(path: Path) -> np.ndarray:
    array = np.load(path)
    if array.shape != (224, 224):
        raise RuntimeError(f"Unexpected NPY shape {array.shape}: {path}")
    if np.issubdtype(array.dtype, np.floating):
        minimum = float(array.min())
        if minimum < -0.01:
            array = (array * 128.0 + 128.0).clip(0, 255)
        else:
            array = (array * 255.0).clip(0, 255)
    return array.astype(np.uint8)


def representative_paths(root: Path, class_id: int, count: int = 4) -> list[Path]:
    class_dir = root / str(class_id)
    paths = sorted(class_dir.glob("*.npy"))
    if not paths:
        class_dirs = [path for path in root.iterdir() if path.is_dir() and class_id_from_dir(path) == class_id]
        paths = sorted(class_dirs[0].glob("*.npy")) if class_dirs else []
    if not paths:
        raise RuntimeError(f"No class {class_id} NPY files under {root}")
    indices = np.linspace(0, len(paths) - 1, min(count, len(paths)), dtype=int)
    return [paths[int(index)] for index in indices]


def make_final_contact_sheet(domain_roots: dict[str, Path], destination: Path) -> None:
    classes = (1, 2, 3)
    samples_per_class = 4
    tile = 224
    label_h = 30
    domain_h = label_h + len(classes) * (tile + label_h)
    canvas = np.full((len(domain_roots) * domain_h, samples_per_class * tile, 3), 245, dtype=np.uint8)
    for domain_index, (domain, root) in enumerate(domain_roots.items()):
        base_y = domain_index * domain_h
        cv2.putText(canvas, domain, (8, base_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
        for class_index, class_id in enumerate(classes):
            row_y = base_y + label_h + class_index * (tile + label_h)
            cv2.putText(
                canvas,
                f"class {class_id}: {CLASS_NAMES[class_id]}",
                (8, row_y + 21),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (30, 30, 30),
                1,
            )
            for sample_index, path in enumerate(representative_paths(root, class_id, samples_per_class)):
                image = cv2.cvtColor(load_final_u8(path), cv2.COLOR_GRAY2BGR)
                cv2.circle(image, (112, 112), 100, (0, 220, 0), 1)
                x0 = sample_index * tile
                y0 = row_y + label_h
                canvas[y0 : y0 + tile, x0 : x0 + tile] = image
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), canvas)


def make_new_stage_sheet(rows: list[dict[str, object]], destination: Path) -> None:
    chosen: list[Path] = []
    for class_id in (1, 2, 3):
        candidates = [Path(str(row["source"])) for row in rows if row["split"] == "train" and row["class_id"] == class_id]
        chosen.append(candidates[len(candidates) // 2])
    tile_w, tile_h, title_h = 320, 240, 34
    canvas = np.full((3 * (tile_h + title_h), 3 * tile_w, 3), 245, dtype=np.uint8)
    for row, (class_id, path) in enumerate(zip((1, 2, 3), chosen)):
        _, stages = preprocess_new_st(path, include_stages=True)
        raw = stages["bgr"].copy()
        cv2.circle(
            raw,
            (NEW_ST_CONTRACT.source_roi_center_x, NEW_ST_CONTRACT.source_roi_center_y),
            NEW_ST_CONTRACT.mask_radius,
            (0, 255, 0),
            2,
        )
        aligned = cv2.cvtColor(stages["aligned"], cv2.COLOR_GRAY2BGR)
        cv2.circle(aligned, (160, 120), 100, (0, 255, 0), 2)
        final = cv2.cvtColor(stages["final"], cv2.COLOR_GRAY2BGR)
        cv2.circle(final, (112, 112), 100, (0, 255, 0), 1)
        final = cv2.copyMakeBorder(final, 8, 8, 48, 48, cv2.BORDER_CONSTANT, value=(245, 245, 245))
        panels = (("raw ROI", raw), ("aligned before CLAHE", aligned), ("final 224x224", final))
        y0 = row * (tile_h + title_h)
        cv2.putText(canvas, f"class {class_id}: {CLASS_NAMES[class_id]}", (8, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2)
        for column, (title, panel) in enumerate(panels):
            x0 = column * tile_w
            canvas[y0 + title_h : y0 + title_h + tile_h, x0 : x0 + tile_w] = panel
            cv2.putText(canvas, title, (x0 + 130, y0 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (50, 50, 50), 1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), canvas)


def summarize(rows: list[dict[str, object]], rejected: list[Capture], source_counts: dict[str, dict[str, int]]) -> dict[str, object]:
    split_counts: dict[str, dict[str, int]] = {}
    light_counts: dict[str, dict[str, int]] = {}
    segment_owners: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split = str(row["split"])
        split_counts.setdefault(split, {str(class_id): 0 for class_id in CLASS_IDS})
        light_counts.setdefault(split, {})
        split_counts[split][str(row["class_id"])] += 1
        light = str(row["light"])
        light_counts[split][light] = light_counts[split].get(light, 0) + 1
        segment_owners[str(row["segment_id"])].add(split)
    leaking = {segment: sorted(owners) for segment, owners in segment_owners.items() if len(owners) > 1}
    if leaking:
        raise RuntimeError(f"Capture segment leakage across splits: {leaking}")
    return {
        "contract": asdict(NEW_ST_CONTRACT),
        "selected_total": len(rows),
        "rejected_light500": len(rejected),
        "split_class_counts": split_counts,
        "split_light_counts": light_counts,
        "source_domain_train_counts": source_counts,
        "segment_leakage": leaking,
        "known_limitation": "Class 0 was captured in one short session; its holdout is segment-disjoint but not session-independent.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and audit the new ST multi-domain water-level dataset.")
    parser.add_argument("--new-source", type=Path, default=Path(r"C:\Users\heshizhe\Desktop\STM32\H7serial\imagennew"))
    parser.add_argument("--extension-source", type=Path, default=Path(r"C:\Users\heshizhe\Desktop\STM32\H7serial\新建文件夹"))
    parser.add_argument("--legacy-train", type=Path, default=ROOT / "processed_dataset_v3_selected_train_plus_newdata")
    parser.add_argument("--legacy-qa", type=Path, default=ROOT / "processed_dataset_v3_selected_train_plus_newdata")
    parser.add_argument("--p4-train", type=Path, default=ROOT / "processed" / "p4_fixed_roi_28_18" / "train")
    parser.add_argument("--p4-qa", type=Path, default=ROOT / "processed" / "p4_fixed_roi_28_18" / "train")
    parser.add_argument("--domain-root", type=Path, default=ROOT / "dataset_sources" / NEW_ST_CONTRACT.name)
    parser.add_argument("--extension-domain-root", type=Path, default=ROOT / "dataset_sources" / f"{NEW_ST_CONTRACT.name}_cup_extension")
    parser.add_argument("--processed-root", type=Path, default=ROOT / "processed" / NEW_ST_CONTRACT.name)
    parser.add_argument("--extension-processed-root", type=Path, default=ROOT / "processed" / f"{NEW_ST_CONTRACT.name}_cup_extension")
    parser.add_argument("--combined-root", type=Path, default=ROOT / "processed" / "st_multidomain_roi_x50_y-1_train")
    parser.add_argument("--qat-root", type=Path, default=ROOT / "processed" / "st_multidomain_roi_x50_y-1_qat_train")
    parser.add_argument("--report-root", type=Path, default=ROOT / "eval_reports" / "st_new_roi_x50_y-1")
    parser.add_argument("--gap-seconds", type=float, default=2.0)
    parser.add_argument("--minimum-interval", type=float, default=0.75)
    parser.add_argument("--extension-block-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--qat-total", type=int, default=5000)
    args = parser.parse_args()

    retained, rejected = collect_new_captures(args.new_source, "base")
    extension_retained, extension_rejected = collect_new_captures(args.extension_source, "extension")
    selected = assign_group_splits(
        build_segments(retained, args.gap_seconds),
        seed=args.seed,
        ratios={"train": 0.65, "val": 0.15, "external_test": 0.20},
        minimum_interval=args.minimum_interval,
    )
    extension_selected = assign_interleaved_block_splits(
        build_segments(extension_retained, args.gap_seconds),
        minimum_interval=args.minimum_interval,
        block_size=args.extension_block_size,
    )
    rows = materialize_new_domain(selected, rejected, args.domain_root, args.processed_root)
    extension_rows = materialize_new_domain(
        extension_selected,
        extension_rejected,
        args.extension_domain_root,
        args.extension_processed_root,
    )
    source_counts = build_combined_training(
        args.legacy_train,
        args.p4_train,
        args.processed_root / "train",
        args.extension_processed_root / "train",
        args.combined_root,
        args.qat_root,
        args.qat_total,
    )
    args.report_root.mkdir(parents=True, exist_ok=True)
    final_sheet = args.report_root / "preprocess_final_three_domains.png"
    stage_sheet = args.report_root / "preprocess_new_st_stages.png"
    make_final_contact_sheet(
        {
            "legacy ST final input (center ROI)": args.legacy_qa,
            "P4 final input (raw ROI x28 y18 + affine)": args.p4_qa,
            "new ST final input (raw ROI x50 y-1)": args.processed_root / "train",
            "new ST cup extension final input": args.extension_processed_root / "train",
        },
        final_sheet,
    )
    make_new_stage_sheet(rows, stage_sheet)
    report = summarize(rows + extension_rows, rejected + extension_rejected, source_counts)
    report["base_new_st"] = summarize(rows, rejected, {})
    report["cup_extension"] = summarize(extension_rows, extension_rejected, {})
    report["visual_gate"] = {
        "status": "pending_manual_inspection",
        "three_domain_contact_sheet": str(final_sheet.resolve()),
        "new_st_stage_sheet": str(stage_sheet.resolve()),
    }
    report_path = args.report_root / "dataset_preprocess_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
