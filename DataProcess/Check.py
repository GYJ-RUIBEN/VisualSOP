"""
文件名称：DataProcess/Check.py
文件作用：验证数据划分中图片及标签完整性
主要输入：Dataset 和 YOLO 标签
主要输出：每集合每类数目或明确的校验错误
依赖模块：OpenCV、NumPy、Project
在整个项目中的位置：数据质量
"""
import json
from collections import Counter

import cv2
import numpy as np

from Project import CLASSES, ROOT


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
    for split in ("train", "val", "test"):
        images = sorted((dataset / "images" / split).glob("*.jpg"))
        labels = {path.stem for path in (dataset / "labels" / split).glob("*.txt")}
        stems = {path.stem for path in images}
        if seen & stems or labels != stems:
            raise ValueError(f"{split} 有重复图片或标签缺失")
        seen.update(stems)
        count = Counter()
        for path in images:
            read_image(path)
            for cls, *_ in read_labels(dataset / "labels" / split / f"{path.stem}.txt"):
                count[CLASSES[cls]] += 1
        result[split] = {"images": len(images), "instances": {name: count[name] for name in CLASSES}}
    return result


if __name__ == "__main__":
    stats = dataset_stats(ROOT / "Dataset")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
