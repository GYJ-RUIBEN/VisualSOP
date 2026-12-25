"""
文件名称：Text/Evaluate.py
文件作用：评估冻结权重在锁定留出集的表现
主要输入：训练运行产生的数据 YAML 和实际权重
主要输出：逐类评估、曲线、误差图及验收模板
依赖模块：Ultralytics、OpenCV、Matplotlib
在整个项目中的位置：模型独立评估
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

from Project import CLASSES, ROOT, configure_process, load_config, project_path


def evaluate(weights, data, split="test", imgsz=None):
    configure_process()
    import cv2
    import yaml
    from Vision.Detector import active_weight, load_yolo26s
    from DataProcess.Augment import draw_labels
    from DataProcess.Check import dataset_stats, read_image, read_labels
    from Vision.Detector import overlap

    weights = active_weight(requested=weights)
    data = data or weights.parents[2] / "data.yaml"
    config = load_config("Camera")
    with data.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)
    root = (data.parent / settings["path"]).resolve()
    stats = dataset_stats(root)
    if split not in {"val", "test"} or not stats[split]["images"]:
        raise ValueError(f"评估集无效或为空: {split}")
    imgsz = imgsz or config["imgsz"]
    run = ROOT / "Results" / "Evaluate" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    resolved = run / "data.yaml"
    resolved.write_text(yaml.safe_dump({**settings, "path": root.as_posix()}, sort_keys=False),
                        encoding="utf-8")
    model = load_yolo26s(weights)
    metrics = model.val(data=str(resolved), split=split, imgsz=imgsz, batch=1, workers=0,
                        device=config["device"], project=str(run), name=split, plots=True, verbose=False)
    per_class = dict.fromkeys(CLASSES)
    for index, class_id in enumerate(metrics.box.ap_class_index):
        precision, recall, ap50, ap = map(float, metrics.box.class_result(index))
        per_class[CLASSES[class_id]] = {
            "precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-12),
            "map50": ap50, "map50_95": ap, "instances": stats[split]["instances"][CLASSES[class_id]],
        }
    result = {key: float(value) for key, value in metrics.results_dict.items()}
    result.update(split=split, imgsz=imgsz, classes=per_class, speed_ms=metrics.speed,
                  macro_f1=sum(row["f1"] for row in per_class.values() if row) /
                  max(1, sum(row is not None for row in per_class.values())),
                  weight=str(weights), dataset=str(root))
    (run / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if split == "test":
        (run / "qualification-candidate.json").write_text(json.dumps({
            "sha256": digest, "test_instances": stats[split]["instances"], "site_accepted": False,
            "evaluation": str(run / "metrics.json"), "site_report": ""
        }, indent=2), encoding="utf-8")
    source_results = weights.parent.parent / "results.csv"
    if source_results.is_file():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        with source_results.open(encoding="utf-8-sig") as handle:
            records = list(csv.DictReader(handle))
        epochs = [int(row["epoch"]) for row in records]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for axis, scope in zip(axes, ("train", "val")):
            for key in records[0]:
                if key.startswith(scope + "/") and key.endswith("loss"):
                    axis.plot(epochs, [float(row[key]) for row in records], marker="o", label=key.split("/")[1])
            axis.set(xlabel="Epoch", ylabel="Loss", title=scope)
            axis.legend()
        fig.savefig(run / "loss.png", dpi=140)
        plt.close(fig)

    cases = run / "cases"
    cases.mkdir()
    case_report = []
    usb_free_as_inserted = 0
    free_observed = 0
    for path in sorted((root / "images" / split).glob("*.jpg")):
        image = read_image(path)
        labels = read_labels(root / "labels" / split / f"{path.stem}.txt")
        height, width = image.shape[:2]
        prediction = model.predict(image, imgsz=imgsz, conf=.25, device=config["device"], verbose=False)[0]
        candidates = sorted(prediction.boxes.data[:, :6].cpu().tolist(), key=lambda row: row[4], reverse=True)
        truth = [(cls, ((x - w/2) * width, (y - h/2) * height, (x + w/2) * width, (y + h/2) * height))
                 for cls, x, y, w, h in labels]
        free_boxes = [box for cls, box in truth if cls == 2]
        free_observed += len(free_boxes)
        usb_free_as_inserted += sum(any(int(candidate[5]) == 4 and overlap(box, candidate[:4]) >= .5
                                        for candidate in candidates) for box in free_boxes)
        matched = set()
        false_positive = 0
        for *box, _, cls in candidates:
            available = [(overlap(box, target), i) for i, (category, target) in enumerate(truth)
                         if category == int(cls) and i not in matched]
            score, index = max(available, default=(0, -1))
            if score >= .5:
                matched.add(index)
            else:
                false_positive += 1
        false_negative = len(truth) - len(matched)
        if not (false_positive or false_negative):
            continue
        case_report.append({"image": path.name, "false_positive": false_positive, "false_negative": false_negative})
        if len(case_report) <= 24:
            shown = cv2.hconcat([draw_labels(image, labels), prediction.plot()])
            ok, encoded = cv2.imencode(".jpg", shown)
            if ok:
                (cases / path.name).write_bytes(encoded.tobytes())
    (cases / "errors.json").write_text(json.dumps({
        "matching_iou": .5, "confidence": .25, "cases": case_report,
        "availability": {"free_instances": free_observed, "free_as_inserted": usb_free_as_inserted if free_observed else None},
    }, indent=2), encoding="utf-8")
    print(f"EVALUATION={run}")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", help="可选，必须与 Camera.yaml 中的 best.pt 一致")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int)
    args = parser.parse_args()
    evaluate(args.weights, project_path(args.data) if args.data else None, args.split, args.imgsz)
