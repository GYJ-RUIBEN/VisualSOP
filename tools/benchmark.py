"""
文件名称：tools/benchmark.py
文件作用：采集热身后的端到端推理性能
主要输入：模型、单张图片及采样次数
主要输出：延迟、FPS 及 PyTorch 显存报告
依赖模块：Ultralytics、PyTorch、NumPy
在整个项目中的位置：性能测量
"""
import argparse
import json
import time
from datetime import datetime

from tools.project import ROOT, configure_process, load_config, project_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", help="可选，必须与 Camera.yaml 中的 best.pt 一致")
    parser.add_argument("--image", required=True)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.runs <= 200:
        parser.error("--runs 取值 1–200")
    configure_process()
    import numpy as np
    import torch
    from src.detector import active_weight, load_yolo26s
    from tools.check import read_image

    config = load_config("Camera")
    image = read_image(project_path(args.image))
    device = config["device"]
    gpu = device != "cpu" and torch.cuda.is_available()
    weight = active_weight(config, args.weights)
    model = load_yolo26s(weight)
    for _ in range(3):
        model.predict(image, imgsz=config["imgsz"], device=device, verbose=False)
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(args.runs):
        start = time.perf_counter()
        model.predict(image, imgsz=config["imgsz"], device=device, verbose=False)
        if gpu:
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)
    report = {
        "weights": str(weight), "image": args.image, "iterations": args.runs, "device": device,
        "input_shape": list(image.shape), "imgsz": config["imgsz"], "mean_ms": float(np.mean(times) * 1000),
        "p95_ms": float(np.percentile(times, 95) * 1000), "inference_fps": float(1 / np.mean(times)),
        "torch_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if gpu else None,
        "torch_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if gpu else None,
    }
    output = ROOT / "reports" / "benchmark" / f"{datetime.now():%Y%m%d_%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
