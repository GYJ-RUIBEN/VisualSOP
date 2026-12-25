"""
文件名称：tools/download.py
文件作用：下载真实 COCO 图片并记录许可
主要输入：类别、许可过滤器及 COCO 标注
主要输出：原图和逐图来源清单
依赖模块：urllib、OpenCV、NumPy
在整个项目中的位置：标注前数据获取
"""
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from tools.project import ROOT, configure_process, load_config

RAW = ROOT / "data" / "raw"
SOURCES = ROOT / "data" / "processed" / "Sources"


def download(url, target, timeout):
    """先写临时文件，完整下载后再提交。"""
    request = urllib.request.Request(url, headers={"User-Agent": "VisualSOP/1.0 dataset research"})
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, temporary.open("wb") as handle:
            while chunk := response.read(256 * 1024):
                handle.write(chunk)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def fetch_coco():
    """保留真实 COCO 框。每个原图只保存一次，缺失或损坏时可重试。"""
    settings = load_config("Sources")
    annotation = ROOT / ".cache" / "instances_val2017.json"
    if not annotation.is_file():
        download(settings["coco_annotations"], annotation, 35)
    with annotation.open(encoding="utf-8") as handle:
        coco = json.load(handle)
    mapping = {"laptop": 0, "mouse": 1}
    category = {row["id"]: mapping[row["name"]] for row in coco["categories"] if row["name"] in mapping}
    boxes = defaultdict(list)
    crowded = set()
    for row in coco["annotations"]:
        if row["category_id"] in category:
            if row.get("iscrowd"):
                crowded.add(row["image_id"])
            else:
                boxes[row["image_id"]].append([category[row["category_id"]], *row["bbox"]])
    images = [
        row for row in coco["images"]
        if row["license"] in settings["coco_licenses"] and row["id"] in boxes and row["id"] not in crowded
    ]
    random.Random(settings["seed"]).shuffle(images)
    licenses = {row["id"]: row for row in coco["licenses"]}
    counts = [0, 0]
    records = []
    for image in images:
        image_boxes = boxes[image["id"]]
        present = {box[0] for box in image_boxes}
        if not any(counts[k] < settings["coco_limit_per_class"] for k in present):
            continue
        # 放在主类别目录，同一图片的全部目标都保留。
        folder = RAW / ("Laptop" if 0 in present else "Mouse")
        folder.mkdir(parents=True, exist_ok=True)
        name = Path(image["file_name"]).name
        target = folder / f"coco_{name}"
        url = f"https://s3.amazonaws.com/images.cocodataset.org/val2017/{name}"
        try:
            if not target.is_file():
                download(url, target, settings["timeout_seconds"])
            payload = target.read_bytes()
            frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (image["height"], image["width"]):
                print(f"隔离无效图像 {name}", flush=True)
                continue
        except OSError as error:
            print(f"下载失败 {name}: {error}", flush=True)
            if not records and counts == [0, 0]:
                # 连续失败时由调用方检查网络，避免长时间空转。
                if images.index(image) >= 7:
                    break
            continue
        # Flickr 作者账户可从原始照片页核对；公开再分发前需逐张补齐署名。
        original_url = image["flickr_url"]
        flickr_id = Path(original_url).stem.split("_")[0]
        source = f"https://www.flickr.com/photo.gne?id={flickr_id}"
        records.append({
            "image": target.relative_to(ROOT).as_posix(), "url": url, "source": source,
            "license": licenses[image["license"]]["url"], "license_name": licenses[image["license"]]["name"],
            "annotation_license": "https://creativecommons.org/licenses/by/4.0/",
            "group": f"coco_still_{flickr_id}", "original_url": original_url,
            "group_basis": "Flickr photo ID and image similarity, uploader unavailable in COCO",
            "sha256": hashlib.sha256(payload).hexdigest(), "width": image["width"], "height": image["height"],
            "boxes_xywh": image_boxes, "review": "coco_original", "collection": "coco_val2017",
        })
        for label in present:
            counts[label] += 1
        if all(count >= settings["coco_limit_per_class"] for count in counts):
            break
    SOURCES.mkdir(parents=True, exist_ok=True)
    (SOURCES / "coco.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8"
    )
    print(f"有效原图 {len(records)}，含 laptop/mouse 图像数 {counts}", flush=True)
    if not records:
        raise SystemExit("没有下载到有效图片")


if __name__ == "__main__":
    configure_process()
    fetch_coco()
