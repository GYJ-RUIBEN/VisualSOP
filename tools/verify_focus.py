"""
文件名称：tools/verify_focus.py
文件作用：离线比较五类候选与基线，检查已插序列和半插视频
主要输入：项目内 best.pt、来源清单和独立评估目录
主要输出：各类指标与逐帧命中清单
依赖模块：OpenCV、Ultralytics
在整个项目中的位置：专项验收，不改相机配置
"""
import argparse
import itertools
import json
from pathlib import Path

from tools.project import ROOT, CLASSES, configure_process, load_config


def longest(bits):
    """在单个连续片段内部统计最长异常，不跨片拼接。"""
    return max((sum(group) for flag, group in itertools.groupby(bits) if flag), default=0)


def check_sequences(detector, folder, sources):
    """逐帧按相机阈值检测。半插视频按全画面出现任何完全插入框计警报。"""
    import cv2
    from src.detector import overlap

    tracks = json.loads((sources / "positive_sequences.json").read_text())
    summary = {}
    with (folder / "frames.jsonl").open("w", encoding="utf8") as log:
        def check(key, frames, positive):
            errors = []
            for index, image, target in frames:
                boxes = [d for d in detector._infer(image) if d.label == "receiver_inserted"]
                # 正样本还要核对位置，避免将别处误检当作命中。
                hit = any(overlap(d.box, target) >= .5 for d in boxes) if positive else bool(boxes)
                errors.append(hit != positive)
                log.write(json.dumps(dict(clip=key, frame=index, target=target, hit=hit,
                                          predictions=[[d.confidence, *d.box] for d in boxes])) + "\n")
            if not errors:
                raise ValueError(f"空片段 {key}")
            summary[key] = dict(frames=len(errors), errors=sum(errors), longest=longest(errors))

        for key, group in itertools.groupby(tracks, lambda item: item["anchor"]):
            check(key, ((r["frame"], cv2.imread(str(ROOT / r["path"])), r["box"]) for r in group), True)
        for name in ("109d9e802d051f97f193e56d6fed532a", "5ae31214ff8121831a5c79e8053b8f01"):
            cap = cv2.VideoCapture(str(ROOT / "data/raw/Dec26" / (name + ".mp4")))
            try:
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                check(name, ((k, cap.read()[1], None) for k in range(count)), False)
            finally:
                cap.release()
    (folder / "sequence_metrics.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


def verify(weight, output, data):
    """按冻结配置验证同一份权重，避免运行中切换生产模型。"""
    configure_process()
    from src.detector import Detector
    import yaml
    import torch

    torch.set_num_threads(2)
    cfg = load_config("Camera")
    cfg["weight"] = str(weight.resolve())
    detector = Detector(cfg)
    output.mkdir(parents=True, exist_ok=False)
    root = Path(yaml.safe_load(data.read_text())["path"])
    check_sequences(detector, output, root / "Sources")
    # 排除与训练子集感知哈希距离不超过 4 的旧图，另保留原始测试口径。
    matches = json.loads((output.parent / "near.json").read_text())
    settings = yaml.safe_load(data.read_text())
    for split, pairs in matches.items():
        omit = {p[0] for p in pairs}
        images = sorted((root / "images" / split).glob("*.jpg"))
        listing = output / f"{split}.txt"
        listing.write_text("".join(p.as_posix() + "\n" for p in images if p.name not in omit))
        settings[split] = listing.resolve().as_posix()
    clean = output / "filtered.yaml"
    clean.write_text(yaml.safe_dump(settings))
    for name, source, split in [("val_filtered", clean, "val"), ("test_filtered", clean, "test"),
                                ("test_original", data, "test")]:
        metrics = detector.net.val(data=str(source.resolve()), split=split, imgsz=cfg["imgsz"],
                                   batch=8, workers=0, device=cfg["device"], project=str(output.resolve()),
                                   name=name, plots=name == "test_filtered", verbose=False)
        rows = {}
        for j, cls in enumerate(metrics.box.ap_class_index):
            p, r, ap50, ap = map(float, metrics.box.class_result(j))
            rows[CLASSES[cls]] = dict(P=p, R=r, F1=2*p*r/max(p+r, 1e-12), AP50=ap50, AP=ap)
        result = dict(weight=str(weight), metrics=metrics.results_dict, classes=rows)
        (output / f"{name}.json").write_text(json.dumps(result, indent=2, default=float))
        print(name, metrics.results_dict, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("weight", "output", "data"):
        parser.add_argument("--" + flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
