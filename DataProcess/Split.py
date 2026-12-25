"""
文件名称：DataProcess/Split.py
文件作用：清洗来源清单并执行组级划分
主要输入：审核后的逐图来源清单和分组
主要输出：YOLO 图、标签、质量报告和划分清单
依赖模块：OpenCV、NumPy、DataProcess.Check
在整个项目中的位置：数据划分
"""
import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from DataProcess.Check import dataset_stats, read_image
from Project import ROOT, load_config


def image_signature(image):
    """使用低频 DCT 指纹找近似重复图。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    reduced = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(reduced)[:8, :8].ravel()[1:]
    signature = 0
    for bit in low > np.median(low):
        signature = (signature << 1) | int(bit)
    return signature


def normalized(box, width, height):
    """裁掉原图之外的标注边缘，并换算为相对中心坐标。"""
    cls, x, y, w, h = box
    if not np.isfinite(box).all() or cls not in range(5):
        raise ValueError(f"非法标注 {box}")
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if right <= left or bottom <= top:
        raise ValueError(f"无有效面积 {box}")
    return f"{int(cls)} {(left + right) / (2 * width):.8f} {(top + bottom) / (2 * height):.8f} {(right - left) / width:.8f} {(bottom - top) / height:.8f}"


def split_dataset(manifests, output):
    """保留原图，跳过明确重复，把排除原因写入质量报告。"""
    if any((output / "images").glob("*/*.jpg")) or any((output / "labels").glob("*/*.txt")):
        raise ValueError("输出已有数据，请用新的 --output 路径生成另一版")
    settings = load_config("Sources")
    groups = defaultdict(list)
    skipped = []
    pending = []
    hashes = set()
    signatures = []
    for manifest in manifests:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("review") not in {"verified", "coco_original"}:
                pending.append(row)
                continue
            if not row.get("license") or not row.get("group") or not row.get("source"):
                raise ValueError(f"缺少许可、地址或分组: {row}")
            source = (ROOT / row["image"]).resolve()
            try:
                image = read_image(source)
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                if row.get("sha256") and digest != row["sha256"]:
                    raise ValueError("文件变化，需复核标签")
                signature = image_signature(image)
                if digest in hashes or any(
                    (old ^ signature).bit_count() <= settings["near_duplicate_hamming"] for old in signatures
                ):
                    raise ValueError("重复或近似重复")
                lines = [normalized(box, image.shape[1], image.shape[0]) for box in row["boxes_xywh"]]
            except (OSError, ValueError) as error:
                skipped.append({"image": row["image"], "reason": str(error)})
                continue
            hashes.add(digest)
            signatures.append(signature)
            groups[row["group"]].append((source, digest, lines, row))
    if len(groups) < 3:
        raise ValueError("至少需要三组真实样本才能独立划分")
    rng = random.Random(settings["seed"])
    group_ids = list(groups)
    rng.shuffle(group_ids)
    group_ids.sort(key=lambda group: len(groups[group]), reverse=True)
    partitions = {"train": [], "val": [], "test": []}
    targets = {"train": 0.70 * len(hashes), "val": 0.15 * len(hashes), "test": 0.15 * len(hashes)}
    sizes = dict.fromkeys(partitions, 0)
    unassigned = []
    for group in group_ids:
        assigned = {row["split"] for _, _, _, row in groups[group] if row.get("split")}
        if not assigned:
            unassigned.append(group)
            continue
        if len(assigned) != 1 or not assigned.issubset(partitions):
            raise ValueError(f"来源组的指定划分冲突: {group} {assigned}")
        split = assigned.pop()
        partitions[split].append(group)
        sizes[split] += len(groups[group])
    for index, group in enumerate(unassigned):
        remaining = len(unassigned) - index
        empty = [split for split in partitions if not partitions[split]]
        choices = empty if remaining == len(empty) else partitions
        split = min(choices, key=lambda name: (sizes[name] + len(groups[group])) / targets[name])
        partitions[split].append(group)
        sizes[split] += len(groups[group])
    rows = []
    for split, group_list in partitions.items():
        for component in ("images", "labels"):
            (output / component / split).mkdir(parents=True, exist_ok=True)
        for group in group_list:
            for source, digest, lines, row in groups[group]:
                stem = f"{source.stem}_{digest[:12]}"
                image_path = output / "images" / split / f"{stem}.jpg"
                image = read_image(source)
                if source.suffix.lower() in {".jpg", ".jpeg"}:
                    shutil.copy2(source, image_path)
                else:
                    encoded, buffer = cv2.imencode(".jpg", image)
                    if not encoded:
                        raise ValueError(f"JPEG 编码失败: {source}")
                    image_path.write_bytes(buffer.tobytes())
                label_path = output / "labels" / split / f"{stem}.txt"
                label_path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
                rows.append({**row, "sha256": digest, "split": split, "dataset_file": image_path.relative_to(output).as_posix()})
    sources = output / "Sources"
    sources.mkdir(exist_ok=True)
    (sources / "split.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    report = {"statistics": dataset_stats(output), "excluded": skipped, "pending_review": pending}
    (sources / "quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report["statistics"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="分组划分审核标注")
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "Dataset")
    args = parser.parse_args()
    print(json.dumps(split_dataset(args.manifests, args.output), ensure_ascii=False))
