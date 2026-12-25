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

评估文件在 `reports/evaluate/20261225_111456_810522`，含 metrics.json、混淆矩阵、PR 曲线、误检漏检前后对照、损失曲线和未签署的验收模板。先导权重在 `runs/pilot_20261225_111418_331401/fit/weights/best.pt`，不用于放行。

## 软件、预测及工位

- 15 个自动化测试通过。新增两项检查检测入口的类别覆盖和 NMS IoU 阈值。测试覆盖蓝框、绿色指针、屏幕和桌面标定、800/1600 理论输入、边缘、丢帧、采点跳过、反向、错序、复检、统计、连续产品、重启、图片归档失败及 PASS 锁定。模拟用例与生产数据库隔离。
- app.py 和 pointer_test.py 在 PyQt6 下离屏启动退出成功。PointerTest 的 800 × 800 是离屏后端分辨率。真实显示器上的指针与工位响应未核验。
- 先导模型已预测 4 张独立 Wikimedia 图，原图、标注图、置信度和耗时保存于 `outputs/predict/image_20261225_111510_997660`。
- 将陌生实拍静态图合并为短 AVI 后，验证了 8 帧的逐帧读写和预测保存。该文件只验证视频管线格式，没有真实运动或插接序列。
- 摄像头索引 0 经 DirectShow 与 Media Foundation 探测均无法打开。Windows 未枚举到 present 的 Camera 或 Image 设备。真实摄像头验证、工位标定精度、真实鼠标 DPI、现场 FPS、三类 USB 的漏检及误判率仍无结果。

## 检测入口排查（2026-12-25 晚）

用户反馈检测不出任何目标。复现与取证结果如下。

| 检查项 | 实测结果 |
| --- | --- |
| 推理线程日志 | `runs/logs/station.log` 16:06 两次记录 `weights/yolo26s.pt` 不是可加载 checkpoint（UnpicklingError: invalid load key），线程在建模型阶段即退出 |
| 权重当前状态 | 三个权重 zip 校验无损坏条目；`yolo26s.pt` 与 `yolo26m.pt` 均为 COCO 八十类，`preview_v1.pt` 为项目五类 |
| 权重路径 | 16:15 前的 `weights/yolo26s.pt` 已损坏，现重新下载后可加载。`configs/Camera.yaml` 原指向不存在的 `weights/best.pt`，静默回退到 COCO 权重 |
| 类别配置 | 旧预览清单只启用 laptop 和 mouse，三类 USB 在界面上不可能出现 |
| 用户实拍 30 张 | 旧入口：接收器特写 15 张全部空白。新入口：笔记本和鼠标 10 张有框，三类 USB 最高 receiver_free 0.058，0 张命中 |
| 阈值影响 | `preview_v1.pt` 在用户实拍上把 conf 降到 0.01 仍只有 0.058 的 receiver_free，低于可用阈值，故不是阈值问题 |
| 独立测试图 16 张 | 新入口在 `cmdaltdel-logitech-vx-nano` 上给出 receiver_free 0.29 与 0.24，说明五类显示链路已通 |

工作台用假摄像头复跑三种权重配置：配置权重存在时正常出帧；权重缺失时回退五类预览权重并出帧；误配 COCO 权重时给出“权重不可用：类别不是项目五类”的明确提示。

补训受内存限制：`train.py --mode smoke --data configs/DataUserLabeledV2.yaml` 已启动并在首个批次后被资源保护终止，`minimum_running_ram_mib` 为 2560 MiB，而本机当前可用物理内存约 2.2–2.4 GiB（PyCharm 占约 2.5 GiB）。关闭占用后可用
`python -B train.py --mode pilot --data configs/DataUserLabeledV2.yaml` 继续。



## 证据位置

`runs/logs/train-smoke.log` · `runs/logs/train-pilot.log` · `runs/logs/evaluate-pilot.log` · `runs/logs/predict-pilot.log` · `runs/logs/benchmark-pilot.log` · `runs/logs/software-tests.log` · `runs/logs/qt-main-check.log` · `runs/logs/qt-pointer-check.log` · `runs/logs/camera-check.log` · `runs/logs/station.log`。

## 本地补充标注 V2 数据检查

113 / 15 / 16 的划分通过图片可解码、五类标准 YOLO 框、一图一标签、原图哈希与组级隔离检查。已有 val 和 test 的图片和标签与上一版逐字节相同。加工阶段没有运行 GPU 训练或模型评估。

## 第三批单模型回归与目录迁移

16 项自动化测试全部通过。app.py、app.py --preview 和 pointer_test.py 离屏自检通过。predict.py 成功处理单图及 3 帧格式测试视频。训练入口参数解析、数据完整性和三张增强预览检查通过。8 轮训练在迁移前完成，迁移后使用相同 SHA-256 前缀 04eacb2963e1 的 best.pt 复跑验证与测试。

| 集合 | 图片数 | mAP50 | mAP50–95 | 迁移后报告 |
| --- | ---: | ---: | ---: | --- |
| 验证 | 16 | 0.4974 | 0.3372 | [指标](evaluate/20261225_180035_528438/metrics.json) |
| 测试 | 17 | 0.1381 | 0.0800 | [指标](evaluate/20261225_180113_531662/metrics.json) |

实机集成摄像头返回 1280 × 720。工作台线程检查 12 个快照，第 6 和第 12 个各报告一个候选目标，未确认实物类别和框位置。用隔离库检查，未产生质检结论。正式库 integrity_check 通过，现有照片记录为 0。实际工位仍需重新验收。详见 runs/logs/layout-camera.log 和 runs/logs/layout-tests.log。

## 工位预览标定修复

先导预览运行 S00 标定和 S01 摆位检查。先清空蓝框，确保四边完整入镜，运行 pointer_test.py 并拍到四个品红标记。稳定后进入 S01，再放入鼠标并移开手，保持笔记本可见。预览不创建产品，S02 起显示未启用。停止摄像头后清空旧画面。

18 项自动化测试通过。用户截图画面区域缩放至 1280 × 720 后通过工作台线程和离屏窗口回放，蓝框与屏幕标记均未完整检出，S00 显示执行中并提示原因。停止后清除旧画面。模拟框测试排除了无电脑位置支持的衣物误框。回放未复现原始 0.33 分数，遮挡鼠标仍漏检。

屏幕标定增加局部亮度差检查，调整低亮度品红和绿色范围。S00 允许已明确离开蓝框的鼠标，触边仍阻止标定。覆盖同一屏幕的高重叠电脑框优先保留较紧者。 20 项软件测试通过。第二张工位截图分别以 960、1280、1678、1920 像素宽和 JPEG 85 压缩副本做 8 组静态回放，均通过 S00 并定位绿色指针。1280 宽静态帧经实际 YOLO26s 重复推理进入 S01，左侧鼠标漏检。截图带上版叠加框。新一轮摄像头读取 5 秒内未返回帧，未完成现场验证。
