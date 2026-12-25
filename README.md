# VisualSOP V1.0

无线鼠标视觉质检工作台。应用提供实时检测、双坐标系标定、S00–S08、位置触发、等效 DPI 和 SQLite 质量追溯。当前交付为预览及研发原型。五类正式权重及真实工位验收仍待补齐。

## 在 PyCharm 打开

1. 选择 **File → Open** 打开 `E:\VisualSOP`。Python Interpreter 选已有 `D:\develop\envs\CVENV\python.exe`。这个解释器来自 YOLOv5 环境，项目算法使用 YOLO26s。
2. 工作目录设为项目根。Main.py 与 PointerTest.py 可用 Script 运行配置。训练和预测用 **Module name**，例如 `Train.Train`。
3. 若在终端未激活解释器，命令里的 `python` 换成 `& 'D:\develop\envs\CVENV\python.exe'`。PyQt 已安装在 `Cache/python`，启动时由项目加载。无需覆盖安装 requirements.txt。

## 初版图片预览

运行 `python -B PreviewV1.py`。可以切换独立测试图片或打开本地图片，查看原图、检测框和置信度。界面读取 `Config/Preview.yaml`：默认用 `Weights/yolo26m.pt` 标笔记本和鼠标，再用五类权重 `Weights/preview_v1.pt` 尝试三类 USB，两者的置信度和 NMS IoU 分别配置。未检出时状态栏写明启用类别和阈值。复核对照与 USB 试验见 [离线检测复核](Docs/PreviewReview.md)。

## 训练、评估、预测

| 任务 | 从项目根运行 |
| --- | --- |
| 数据检查 | `python -B -m DataProcess.Check` |
| 增强预览 | `python -B -m DataProcess.Augment --limit 12` |
| 低负载冒烟 | `python -B -m Train.Train --mode smoke` |
| 640 先导训练 | `python -B -m Train.Train --mode pilot` |
| 正式五类训练 | `python -B -m Train.Train --mode full --data Config/Data.yaml` |
| 留出集评估 | `python -B -m Text.Evaluate --weights <best.pt> --data <本次训练的 data.yaml>` |
| 单图或文件夹 | `python -B -m Predict.PredictImage --weights <best.pt> --source <图片或目录>` |
| 视频 | `python -B -m Predict.PredictVideo --weights <best.pt> --source <视频> --frames 100` |
| 摄像头 | `python -B -m Predict.PredictCamera --weights <best.pt> --source 0 --frames 30` |
| 单图基准 | `python -B -m Text.Benchmark --weights <best.pt> --image <图片>` |

替换尖括号参数，带空格的路径加引号。训练和验证均为 batch=1、workers=0、cache=false。运行中可用 Ctrl+C 停止，或在 Cache 创建空文件 `stop-training.flag` 等待保护检查。下一轮前先核对停止标记。使用实际训练运行目录的 data.yaml 评估。先导权重仅供试验。自采数据及加载旧权重的方法见 [数据采集](Docs/数据采集.md)。

## 工位配置与使用

1. 在被测端运行 `python -B PointerTest.py`。记录显示器的物理分辨率。待机时按 R 重置系统指针，Space 锁定或结束测试，Esc 退出。测试前固定系统增益、关闭提高指针精确度、停用其他指针输入。
2. 检测端运行 `python -B Main.py`，点击 **启动摄像头**。在 **参数设置** 可修改设备号、分辨率、模型权重、置信度、NMS IoU 及配置文件。工作台只接受五类权重：若配置的权重不存在，会回退到 `Weights/preview_v2.pt` 或 `Weights/preview_v1.pt`；若权重类别不是五类（例如 COCO 八十类），界面会直接说明原因，而不是只画出笔记本和鼠标。当前 `Camera.yaml` 的 `weight` 指向五类预览权重，正式权重验收后改为 `Weights/best.pt`。有画面时核对蓝框和品红标记。
3. 实测蓝框内侧宽高并设置 Station.yaml 的 `roi_width_mm` 与 `roi_height_mm`，填写真实屏幕宽高及标记边距。变更后重启摄像头，点击 **重新标定** 并保持空工位。工位测量验收后才设置 `calibration_confirmed: true`。
4. Inspection.yaml 中独立修改 `travel_mm` 和 `capture_positions_mm`。至少三点，起点 0，末点等于行程。把 `target_dpi` 设为要测试的 800 或 1600，实物的 DPI 通过鼠标按键或厂商工具设置。调整物理尺寸或采集点后重新标定，无需重训。
5. 正式启用前，使用对应权重的评估与现场报告准备同名 `.qualification.json`。文件记录 SHA-256、五类 test_instances、site_accepted 和验收报告路径。在 Camera.yaml 填写验证的 weight 并设 workflow_enabled 为 true。现场验收前可先设 \`commissioning_mode: true\`，用已完成五类评估的权重试运行。该阶段写入 InspectionData/Commissioning，避免污染正式统计。完成验收后关闭试运行。当前数据只支持预览。
6. 按 S00–S08 提示操作。位置超越、图像缺失、异常滑动或指针到边缘时重新测试。S07 归档确认后拔出接收器并移除鼠标，保持接收器可见直至工位清场。
7. 在 **历史追溯** 输入产品编号，例如 MOUSE-000001，查看原图、标注图、工序、定位采样、异常及复检，或导出当前查询 CSV。

如果摄像头打不开，先连接外接摄像头并核对 Windows 设备，再确认其他软件是否占用设备。显存不足时先停止本轮并释放正在使用显存的任务，保持 batch=1。界面启动检查可运行 `python -B Main.py --self-check`。详见 [现场验收](Docs/现场验收.md) 和 [测试报告](TEST_REPORT.md)。

## 项目导航

`Config` 配置，`DataProcess` 数据处理，`Train` 训练，`Text` 评估，`Predict` 预测，`Vision` 传统视觉与 YOLO，`Algorithm` 测量，`SOP` 工序，`Database` 归档，`UI` 工作台，`Tests` 软件测试。
