"""
文件名称：train.py
文件作用：在当前硬件限制下训练 YOLO26s
主要输入：固定五类数据配置、权重和训练配置
主要输出：训练权重、参数、资源日志和留出清单
依赖模块：Ultralytics、PyTorch、psutil
在整个项目中的位置：模型训练
"""
import argparse
import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

from tools.project import CLASSES, ROOT, configure_process, load_config, project_path


def check_resources(config):
    """开始训练前检查显存、可用物理内存及磁盘。"""
    import psutil
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    vm = psutil.virtual_memory()
    gpu = int(subprocess.check_output(
        ["nvidia-smi", f"--id={config['device']}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip())
    disk = shutil.disk_usage(ROOT).free
    print(f"可用 GPU {gpu} MiB，内存 {vm.available // 2**20} MiB，磁盘 {disk // 2**30} GiB", flush=True)
    if gpu < config["minimum_free_vram_mib"] or vm.available < config["minimum_free_ram_mib"] \
            or disk < config["minimum_disk_gib"]:
        raise RuntimeError("资源低于安全门槛，训练暂缓")
    torch.set_num_threads(2)


def train(mode, data_file, model_file=None, batch=None):
    """冒烟与先导权重保存在各自目录。正式流程要求三组数据覆盖全部五类。"""
    configure_process()
    config = load_config("Train")
    # 仅显式选择专项微调时应用独立的训练参数，保留通用保护阈值。
    if mode == "focus":
        config.update(load_config("Focus"))
    if batch is not None:
        config["batch"] = batch
    pilot_minimum = config.pop("minimum_free_ram_pilot_mib")
    if mode == "pilot":
        config["minimum_free_ram_mib"] = pilot_minimum
    check_resources(config)

    from src.detector import load_yolo26s, active_weight
    from ultralytics.models.yolo.detect import DetectionTrainer
    from tools.check import dataset_stats, image_shortfalls
    augmentation = load_config("Augmentation")
    yaml_settings = load_config("Data")
    # Ultralytics 的 Dataset 根目录相对于项目文件的位置解析为绝对路径。
    import yaml
    with data_file.open(encoding="utf-8") as handle:
        dataset = yaml.safe_load(handle)
    names = dataset.get("names")
    if isinstance(names, dict):
        names = [names.get(i) for i in range(len(CLASSES))]
    if list(names or []) != list(CLASSES) or dataset.get("nc") != len(CLASSES):
        raise ValueError("数据配置的五类语义或顺序与项目不一致")
    root = (data_file.parent / dataset["path"]).resolve()
    stats = dataset_stats(root)
    print(json.dumps(stats, ensure_ascii=False), flush=True)
    if any(not row["images"] for row in stats.values()):
        raise RuntimeError("训练、验证和独立测试均需有实际样本")
    if mode in ("full", "focus"):
        shortfalls = image_shortfalls(stats)
        if any(shortfalls.values()) or not (root / "Sources" / "split.jsonl").is_file():
            raise RuntimeError(f"正式训练需要按组划分清单和各类别的独立图数，当前缺口 {shortfalls}")
    augment_geometry = augmentation.pop("enable_geometry")
    if not augment_geometry:
        for key in ("degrees", "translate", "scale", "shear", "perspective"):
            augmentation[key] = 0.0
    class SmallBatchTrainer(DetectionTrainer):
        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
            # Ultralytics 常规验证会增大批量，此处验证不超过训练批量。
            return super().get_dataloader(dataset_path, batch_size=min(batch_size, config["batch"]), rank=rank, mode=mode)

    max_temperature = config.pop('maximum_gpu_temperature_c')
    min_free_gpu = config.pop('minimum_running_vram_mib')
    min_resident_memory = config.pop('minimum_running_ram_mib')
    # 从当前五类最佳权重增量训练。显式指定官方初始化文件可从头迁移。
    initial = project_path(config.pop("model"))
    weight = project_path(model_file) if model_file else active_weight()
    if not weight.is_file():
        raise FileNotFoundError(weight)
    for key in ("minimum_free_vram_mib", "minimum_free_ram_mib", "minimum_disk_gib"):
        config.pop(key)
    if config["batch"] not in (1, 2, 4, 8) or config["workers"] != 0 or config["cache"]:
        raise ValueError("当前电脑按 batch=1/2/4/8、workers=0、cache=false 运行")
    smoke_size = config.pop("smoke_imgsz")
    smoke_epochs = config.pop("smoke_epochs")
    pilot_epochs = config.pop("pilot_epochs")
    pilot_size = config.pop("pilot_imgsz")
    if mode == "smoke":
        config.update(imgsz=smoke_size, epochs=smoke_epochs)
    if mode == "pilot":
        config.update(imgsz=pilot_size, epochs=pilot_epochs)
    run = ROOT / "runs" / f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run.mkdir(parents=True)
    data = run / "data.yaml"
    data.write_text(yaml.safe_dump({**yaml_settings, **dataset, "path": root.as_posix()}, sort_keys=False),
                    encoding="utf-8")
    (run / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"RUN_DIR={run}", flush=True)
    model = load_yolo26s(weight, pretrained=weight == initial)
    import psutil

    last_check = 0.0

    def guard(trainer):
        nonlocal last_check
        now = time.monotonic()
        if now - last_check < 12:
            return
        last_check = now
        temperature, reserved, free = subprocess.check_output(
            ["nvidia-smi", f"--id={config['device']}", "--query-gpu=temperature.gpu,memory.used,memory.free",
             "--format=csv,noheader,nounits"], text=True, timeout=5
        ).strip().split(",")
        ram = psutil.virtual_memory().available // 2**20
        print(f"资源 GPU {temperature.strip()} C / 已用 {reserved.strip()} MiB / 空闲 {free.strip()} MiB"
              f" / 可用内存 {ram} MiB", flush=True)
        if int(free) < min_free_gpu or int(temperature) >= max_temperature or ram < min_resident_memory:
            raise RuntimeError("资源保护触发，训练已终止")
        if (ROOT / ".cache" / "stop-training.flag").exists():
            raise RuntimeError("已收到停止训练请求")

    model.add_callback("on_train_batch_end", guard)
    model.train(trainer=SmallBatchTrainer, data=str(data), project=str(run), name="fit",
                exist_ok=False, **config, **augmentation)
    if not (run / "fit" / "weights" / "best.pt").is_file():
        raise RuntimeError("未生成最佳权重")
    print(f"BEST={run / 'fit' / 'weights' / 'best.pt'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "pilot", "full", "focus"), default="smoke")
    parser.add_argument("--data", type=Path, default=ROOT / "configs" / "DataBatch3.yaml")
    parser.add_argument("--model", help="项目内预训练权重或继续微调用的旧权重")
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    train(args.mode, args.data.resolve(), args.model, args.batch)
