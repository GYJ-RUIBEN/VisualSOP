# VisualSOP 测试报告

## 本机硬件与训练

| 项目 | 已观察结果 |
| --- | --- |
| CUDA | RTX 3070 Laptop GPU 8 GiB，CUDA 12.4，实际 CUDA 张量及官方 YOLO26s 权重推理通过 |
| 320 冒烟 | 1 epoch，41 张训练图及 8 张验证图，成功写出 best.pt |
| 640 先导 | 3 epochs，batch=1、workers=0、cache=false，成功写出 best.pt |
| 训练保护采样 | 640 先导日志采得 45–47 °C，整卡最高采样显存 1788 MiB，最低采样可用物理内存 4689 MiB。该组值是间隔采样 |
| 单图推理基准 | 25 次热身后采样，640，平均 21.39 ms，P95 32.39 ms，推理 46.75 FPS。PyTorch 峰值分配 99.84 MiB、保留 116 MiB |
| 实时工位 FPS | 尚未实测 |

## 视觉模型的留出集

57 张 COCO 图片中训练 41 张、验证 8 张、测试 8 张。测试 12 个实例，分别为 8 台笔记本、4 个鼠标。本测试是项目划分内的留出集，图像仅来自 COCO，不能衡量陌生工位或三类 USB 目标。

| 类别 | Precision | Recall | F1 | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 两类宏平均 | 0.239 | 0.375 | 0.252 | 0.315 | 0.200 |
| laptop | 0.341 | 0.250 | 0.289 | 0.267 | 0.112 |
| mouse | 0.137 | 0.500 | 0.215 | 0.362 | 0.289 |
| receiver_free | — | — | — | — | — |
| usb_port | — | — | — | — | — |
| receiver_inserted | — | — | — | — | — |

评估文件在 `Results/Evaluate/20261225_111456_810522`，含 metrics.json、混淆矩阵、PR 曲线、误检漏检前后对照、损失曲线和未签署的验收模板。先导权重在 `Results/Train/pilot_20261225_111418_331401/fit/weights/best.pt`，不用于放行。

## 软件、预测及工位

- 13 个自动化测试通过。测试覆盖蓝框、绿色指针、屏幕和桌面标定、800/1600 理论输入、边缘、丢帧、采点跳过、反向、错序、复检、统计、连续产品、重启、图片归档失败及 PASS 锁定。模拟用例与生产数据库隔离。
- Main.py 和 PointerTest.py 在 PyQt6 下离屏启动退出成功。PointerTest 的 800 × 800 是离屏后端分辨率。真实显示器上的指针与工位响应未核验。
- 先导模型已预测 4 张独立 Wikimedia 图，原图、标注图、置信度和耗时保存于 `Results/Predict/image_20261225_111510_997660`。
- 将陌生实拍静态图合并为短 AVI 后，验证了 8 帧的逐帧读写和预测保存。该文件只验证视频管线格式，没有真实运动或插接序列。
- 摄像头索引 0 经 DirectShow 与 Media Foundation 探测均无法打开。Windows 未枚举到 present 的 Camera 或 Image 设备。真实摄像头验证、工位标定精度、真实鼠标 DPI、现场 FPS、三类 USB 的漏检及误判率仍无结果。

## 证据位置

`Logs/train-smoke.log` · `Logs/train-pilot.log` · `Logs/evaluate-pilot.log` · `Logs/predict-pilot.log` · `Logs/benchmark-pilot.log` · `Logs/software-tests.log` · `Logs/qt-main-check.log` · `Logs/qt-pointer-check.log` · `Logs/camera-check.log`。

## 本地补充标注 V2 数据检查

113 / 15 / 16 的划分通过图片可解码、五类标准 YOLO 框、一图一标签、原图哈希与组级隔离检查。已有 val 和 test 的图片和标签与上一版逐字节相同。加工阶段没有运行 GPU 训练或模型评估。
