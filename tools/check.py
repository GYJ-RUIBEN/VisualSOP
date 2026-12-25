"""
文件名称：tools/check.py
文件作用：验证数据划分中图片及标签完整性
主要输入：Dataset 和 YOLO 标签
主要输出：每集合每类数目或明确的校验错误
依赖模块：OpenCV、NumPy、tools.project
在整个项目中的位置：数据质量
"""
import json
from collections import Counter

import cv2
import numpy as np

from tools.project import CLASSES, ROOT, load_config


def read_image(path):
    """使用字节解码兼容 Windows 中文路径。"""
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法解码图片 {path}")
    return image


def read_labels(path):
    """载入五列中心式 YOLO 标签，并检查边界。空标签表示经确认的负样本。"""
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls, x, y, width, height = map(float, line.split())
        if (
            not np.isfinite([cls, x, y, width, height]).all() or cls != int(cls)
            or not 0 <= cls < len(CLASSES) or min(width, height) <= 0
            or not -1e-6 <= x - width / 2 <= x + width / 2 <= 1 + 1e-6
            or not -1e-6 <= y - height / 2 <= y + height / 2 <= 1 + 1e-6
        ):
            raise ValueError(f"非法边界框 {path}: {line}")
        boxes.append((int(cls), x, y, width, height))
    return boxes


def dataset_stats(dataset):
    """检查图片和标签一一对应，同名数据不得跨集合。"""
    result = {}
    seen = set()
    split_files = set()
    for split in ("train", "val", "test"):
        images = sorted((dataset / "images" / split).glob("*.jpg"))
        labels = {path.stem for path in (dataset / "labels" / split).glob("*.txt")}
        stems = {path.stem for path in images}
        if seen & stems or labels != stems:
            raise ValueError(f"{split} 有重复图片或标签缺失")
        seen.update(stems)
        instances = Counter()
        class_images = Counter()
        for path in images:
            read_image(path)
            split_files.add(path.relative_to(dataset).as_posix())
            labels = read_labels(dataset / "labels" / split / f"{path.stem}.txt")
            names = [CLASSES[cls] for cls, *_ in labels]
            instances.update(names)
            # 一张图的同类实例无论多少，都只记一张。
            class_images.update(set(names))
        result[split] = {
            "images": len(images), "instances": {name: instances[name] for name in CLASSES},
            "class_images": {name: class_images[name] for name in CLASSES},
        }
    manifest = dataset / "Sources" / "split.jsonl"
    if manifest.is_file():
        verify_source_groups(manifest, split_files)
    return result


def verify_source_groups(manifest, split_files):
    """校验分组清单无遗漏。已知同组记录或原图哈希不能跨集合。"""
    groups = {}
    hashes = set()
    listed = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        asset = row["dataset_file"]
        split = row["split"]
        group = row["group"]
        if asset not in split_files or asset in listed or not asset.startswith(f"images/{split}/") or not group:
            raise ValueError(f"划分清单不一致: {asset}")
        if groups.setdefault(group, split) != split:
            raise ValueError(f"采集组跨集合: {group}")
        digest = row.get("sha256")
        if digest and digest in hashes:
            raise ValueError(f"原图重复入库: {asset}")
        if digest:
            hashes.add(digest)
        listed.add(asset)
    if listed != split_files:
        raise ValueError("划分清单遗漏图片")


def image_shortfalls(stats):
    """按独立图片数量报告正式训练、验证和测试的每类缺口。"""
    minimum = load_config("Sources")["minimum_images_per_class"]
    return {
        split: {name: minimum[split] - count for name, count in row["class_images"].items()
                if count < minimum[split]}
        for split, row in stats.items()
    }


if __name__ == "__main__":
    stats = dataset_stats(ROOT / "data" / "processed" / "Batch3")
    print(json.dumps({"statistics": stats, "image_shortfalls": image_shortfalls(stats)},
                     ensure_ascii=False, indent=2))
