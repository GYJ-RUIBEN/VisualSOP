"""
文件名称：tools/project.py
文件作用：解析项目位置与设置进程级缓存
主要输入：项目路径及 YAML 文件名
主要输出：项目内路径和参数映射
依赖模块：pathlib、PyYAML
在整个项目中的位置：共享基础配置
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("laptop", "mouse", "receiver_free", "usb_port", "receiver_inserted")


def configure_process():
    """限制缓存目录和本进程的线程数，避免写入原解释器目录。"""
    (ROOT / "runs" / "logs").mkdir(parents=True, exist_ok=True)
    for key, folder in {
        "TEMP": "temp",
        "TMP": "temp",
        "PIP_CACHE_DIR": "pip",
        "TORCH_HOME": "torch",
        "HF_HOME": "hf",
        "YOLO_CONFIG_DIR": "ultralytics",
        "MPLCONFIGDIR": "matplotlib",
    }.items():
        path = ROOT / ".cache" / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    sys.dont_write_bytecode = True
    local_packages = ROOT / ".cache" / "python"
    if local_packages.is_dir() and str(local_packages) not in sys.path:
        sys.path.append(str(local_packages))


def project_path(value):
    """从项目根解析相对路径。绝对路径可用于用户选择的输入。"""
    return (ROOT / value).resolve()


def load_config(name):
    """仅加载普通 YAML 数据，返回顶层映射。"""
    import yaml

    with (ROOT / "configs" / f"{name}.yaml").open(encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    if not isinstance(values, dict):
        raise ValueError(f"{name}.yaml 必须包含配置映射")
    return values
