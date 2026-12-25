"""
文件名称：tools/compare_preview.py
文件作用：按离线界面的显示阈值复核类别与定位，比较预训练候选。
主要输入：已冻结的数据划分与本地模型。
主要输出：按类别和图片的匹配数、误检漏检、框重叠及推理耗时。
依赖模块：Ultralytics、OpenCV、tools。
在整个项目中的位置：初版离线预览的回归评估。
"""
import argparse
import json
import time
from pathlib import Path

from tools.project import CLASSES, ROOT, configure_process

DATA = ROOT / "data" / "processed" / "PreviewV1"
OUTPUT = ROOT / "reports" / "preview_review"
BASELINE = ("preview_v1.pt", 416, CLASSES)


def predictions(net, image, names, size, device, conf=.25, iou=.7):
    """仅请求已选择语义的类别，保留模型返回的原图像素坐标。"""
    ids = [key for key, name in net.names.items() if name in names]
    if len(ids) != len(names):
        raise ValueError(f"权重不支持这些检测类别：{names}")
    result = net.predict(image, imgsz=size, conf=conf, iou=iou, classes=ids,
                         device=device, verbose=False)[0]
    return [{"class": net.names[int(cls)], "box": box, "confidence": conf_} for
            *box, conf_, cls in result.boxes.data.cpu().tolist()]


def reference_boxes(image_path):
    from tools.check import read_image, read_labels

    image = read_image(image_path)
    height, width = image.shape[:2]
    label = DATA / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
    targets = [{"class": CLASSES[cls], "box": [(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]}
               for cls, x, y, w, h in read_labels(label)]
    return image, targets


def compare_boxes(truth, found, classes):
    """按置信度匹配同类未使用标注。额外保留无类别约束的最佳重叠用于定位问题。"""
    from src.detector import overlap

    totals = {}
    details = []
    for label in classes:
        true = [item for item in truth if item["class"] == label]
        predictions = sorted((item for item in found if item["class"] == label),
                             key=lambda item: item["confidence"], reverse=True)
        used, matched = set(), []
        for result in predictions:
            score, index = max(((overlap(result["box"], expected["box"]), index)
                                for index, expected in enumerate(true) if index not in used), default=(0, -1))
            if score >= .5:
                used.add(index)
                matched.append(score)
                continue
            any_score, any_class = max(((overlap(result["box"], expected["box"]), expected["class"])
                                        for expected in truth), default=(0, ""))
            details.append({**result, "same_class_iou": score, "best_iou": any_score, "best_class": any_class,
                            "error": "class" if any_score >= .5 and any_class != label else
                            "localization" if score >= .1 else "extra"})
        totals[label] = {"tp": len(matched), "fp": len(predictions)-len(matched), "fn": len(true)-len(matched),
                         "sum_iou": sum(matched), "truth": len(true)}
    return totals, details


def run_variant(weights, size, classes, split, device):
    """同一模型逐张处理同一份划分。保留每张实际结果及错误的原图坐标。"""
    from ultralytics import YOLO

    net = YOLO(str(ROOT / "weights" / weights), task="detect")
    totals = {name: dict(tp=0, fp=0, fn=0, sum_iou=0, truth=0) for name in classes}
    rows, durations = [], []
    for image_path in sorted((DATA / "images" / split).glob("*.jpg")):
        image, targets = reference_boxes(image_path)
        start = time.perf_counter()
        found = predictions(net, image, classes, size, device)
        durations.append(time.perf_counter() - start)
        count, errors = compare_boxes(targets, found, classes)
        for cls, values in count.items():
            for metric, number in values.items():
                totals[cls][metric] += number
        rows.append({"image": image_path.name, "counts": count, "targets": targets,
                     "predictions": found, "errors": errors})
    for row in totals.values():
        tp, fp, fn = (row[x] for x in ("tp", "fp", "fn"))
        row.update(precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                   f1=2*tp / max(1, 2*tp + fp + fn),
                   matched_iou=row["sum_iou"] / tp if tp else None)
    return {"weights": weights, "imgsz": size, "split": split, "confidence": .25, "iou": .50,
            "timing_ms_after_first": 1000*sum(durations[1:])/max(1,len(durations)-1),
            "per_class": totals, "images": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="0")
    parser.add_argument("--selected", choices=("s", "m"))
    args = parser.parse_args()
    configure_process()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    common = ("laptop", "mouse")
    if args.split == "test" and args.selected is None:
        # 先复现旧版显示问题，候选模型只在验证集上比较。
        variants = {"baseline": BASELINE}
    elif args.selected:
        variants = {"baseline": BASELINE, "selected": (f"yolo26{args.selected}.pt", 640, common)}
    else:
        variants = {"baseline": BASELINE, "baseline_640": ("preview_v1.pt", 640, CLASSES),
                    "pretrained_s": ("yolo26s.pt", 640, common), "pretrained_m": ("yolo26m.pt", 640, common)}
    for name, variant in variants.items():
        result = run_variant(*variant, args.split, args.device)
        (OUTPUT / f"{args.split}_{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
        print(name, result["per_class"], flush=True)


if __name__ == "__main__":
    main()
