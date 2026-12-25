"""
文件名称：predict.py
文件作用：运行图片、视频或实时帧预测
主要输入：源图片或视频或相机编号及本地权重
主要输出：原始输入、叠加图和置信度日志
依赖模块：Ultralytics、OpenCV、tools.project
在整个项目中的位置：预测入口
"""
import argparse
import json
import shutil
import time
from datetime import datetime

from tools.project import ROOT, configure_process, load_config, project_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("image", "video", "camera"))
    parser.add_argument("--weights", help="可选，必须与 Camera.yaml 中的 best.pt 一致")
    parser.add_argument("--source", help="图片、目录、视频路径或摄像头编号")
    parser.add_argument("--frames", type=int, default=100, help="视频或摄像头最多保存帧数")
    args = parser.parse_args()
    kind = args.kind
    if kind != "camera" and not args.source:
        parser.error("图片和视频需要 --source")
    if not 1 <= args.frames <= 3000:
        parser.error("--frames 取值 1–3000")
    configure_process()
    import cv2
    from src.detector import Detector, active_weight
    from tools.check import read_image

    config = load_config("Camera")
    source = int(args.source or config["index"]) if kind == "camera" else project_path(args.source)
    weight = active_weight(config, args.weights)
    output = ROOT / "outputs" / "predict" / f"{kind}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    (output / "original").mkdir(parents=True)
    (output / "annotated").mkdir()
    model = Detector(config)
    if kind == "image":
        if source.is_dir():
            images = sorted(path for path in source.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        else:
            images = [source]
        if not images:
            raise ValueError("没有可预测的图像")
    else:
        capture = cv2.VideoCapture(source, cv2.CAP_DSHOW) if kind == "camera" else cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError("视频或摄像头无法打开")
        if kind == "video":
            shutil.copy2(source, output / "original" / source.name)
        else:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, config["width"])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config["height"])
    processed = 0
    try:
        with (output / "predictions.jsonl").open("w", encoding="utf-8") as log:
            for index in range(len(images) if kind == "image" else args.frames):
                if kind == "image":
                    image = read_image(images[index])
                    shutil.copy2(images[index], output / "original" / f"{index:05d}_{images[index].name}")
                else:
                    ok, image = capture.read()
                    if not ok:
                        break
                start = time.perf_counter()
                result = model.predict(image)
                elapsed = (time.perf_counter() - start) * 1000
                originals = [("original", image)] if kind == "camera" else []
                for folder, picture in [*originals, ("annotated", result.plot())]:
                    success, data = cv2.imencode(".jpg", picture)
                    if not success:
                        raise OSError("预测图像编码失败")
                    (output / folder / f"{index:05d}.jpg").write_bytes(data.tobytes())
                log.write(json.dumps({"frame": index, "weight": str(weight), "elapsed_ms": elapsed,
                                      "timings_ms": result.speed, "boxes": json.loads(result.to_json())},
                                     ensure_ascii=False) + "\n")
                processed += 1
    finally:
        if kind != "image":
            capture.release()
    if not processed:
        raise RuntimeError("没有获得任何可预测帧")
    print(f"PREDICTION={output} processed={processed}")


if __name__ == "__main__":
    main()
