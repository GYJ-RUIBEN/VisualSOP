"""
文件名称：tools/augment.py
文件作用：展示训练组真实图片上的照明增强
主要输入：训练组图像、框和增强配置
主要输出：原图与预览增强图的并排比较
依赖模块：OpenCV、NumPy、tools.check
在整个项目中的位置：训练预览
"""
import argparse

import cv2
import numpy as np

from tools.check import read_image, read_labels
from tools.project import CLASSES, ROOT, load_config


def draw_labels(image, labels):
    """画归一化标注框用于人工审阅。"""
    shown = image.copy()
    height, width = image.shape[:2]
    for cls, x, y, w, h in labels:
        left, top = round((x - w / 2) * width), round((y - h / 2) * height)
        right, bottom = round((x + w / 2) * width), round((y + h / 2) * height)
        cv2.rectangle(shown, (left, top), (right, bottom), (10, 220, 245), 2)
        cv2.putText(shown, CLASSES[cls], (left, max(top - 4, 15)), cv2.FONT_HERSHEY_SIMPLEX, .5,
                    (10, 220, 245), 1, cv2.LINE_AA)
    return shown


def preview(limit):
    """保持目标几何形状和框内容，使用固定种子复现 HSV 预览。"""
    dataset = ROOT / "data" / "processed" / "Batch3"
    (dataset / "Preview").mkdir(exist_ok=True)
    config = load_config("Augmentation")
    rng = np.random.default_rng(42)
    paths = sorted((dataset / "images" / "train").glob("*.jpg"))
    for index in rng.choice(len(paths), min(limit, len(paths)), replace=False):
        path = paths[index]
        image = read_image(path)
        labels = read_labels(dataset / "labels" / "train" / f"{path.stem}.txt")
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-1, 1) * config["hsv_h"] * 180) % 180
        for channel, key in [(1, "hsv_s"), (2, "hsv_v")]:
            hsv[..., channel] = np.clip(hsv[..., channel] * (1 + rng.uniform(-1, 1) * config[key]), 0, 255)
        modified = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        pair = np.hstack((draw_labels(image, labels), draw_labels(modified, labels)))
        success, encoded = cv2.imencode(".jpg", pair)
        if not success:
            raise RuntimeError(f"预览编码失败 {path}")
        (dataset / "Preview" / f"{path.stem}.jpg").write_bytes(encoded.tobytes())
    print(f"预览 {min(limit, len(paths))} 张，左侧原图，右侧照明增强图")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=12)
    preview(parser.parse_args().limit)
