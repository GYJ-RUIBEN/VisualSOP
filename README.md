# VisualSOP V1.0

无线鼠标视觉质检工作台。应用提供实时检测、双坐标系标定、S00–S08、位置触发、等效 DPI 和 SQLite 质量追溯。当前交付为预览及研发原型。五类正式权重及真实工位验收仍待补齐。

## 从这里读代码

1. [app.py](app.py) 启动窗口。[src/ui.py](src/ui.py) 的 Worker 串联相机、推理和界面刷新。
2. [src/detector.py](src/detector.py) 加载 YOLO26s 并返回五类检测框。[src/vision.py](src/vision.py) 的 gather 把画面、框和标定结果组成同一帧观测。
3. [src/inspection.py](src/inspection.py) 的 StateMachine.process 推进工序，触发采点与 DPI 拟合。[src/database.py](src/database.py) 的 Evidence.archive 负责图片和 SQLite 归档。

[架构与目录](docs/ARCHITECTURE.md) · [数据和训练记录](docs/Batch3.md) · [测试报告](reports/TEST_REPORT.md)

## 在 PyCharm 打开

1. 选择 **File → Open** 打开 `E:\VisualSOP`。Python Interpreter 选已有 `D:\develop\envs\CVENV\python.exe`。这个解释器来自 YOLOv5 环境，项目算法使用 YOLO26s。
2. 工作目录设为项目根。app.py 与 pointer_test.py 可用 Script 运行配置。训练和预测直接选择 `train.py` 和 `predict.py`，在 Script parameters 填写命令中的参数。
3. 若在终端未激活解释器，命令里的 `python` 换成 `& 'D:\develop\envs\CVENV\python.exe'`。PyQt 已安装在 `.cache/python`，启动时由项目加载。无需覆盖安装 requirements.txt。

## 五类图片预览

运行 `python -B app.py --preview`。界面与摄像头共用 `configs/Camera.yaml` 中的 YOLO26s 五类 best.pt、输入尺寸、置信度与 IoU。当前为 8 轮流程验证版。详见 [架构](docs/ARCHITECTURE.md) 和 [第三批数据](docs/Batch3.md)。

## 训练、评估、预测

| 任务 | 从项目根运行 |
| --- | --- |
| 数据检查 | `python -B -m tools.check` |
| 增强预览 | `python -B -m tools.augment --limit 12` |
| 低负载冒烟 | `python -B train.py --mode smoke` |
| 416 先导训练 | `python -B train.py --mode pilot` |
| 正式五类训练 | `python -B train.py --mode full --data configs/DataBatch3.yaml` |
| 留出集评估 | `python -B evaluate.py` |
| 单图或文件夹 | `python -B predict.py image --source <图片或目录>` |
| 视频 | `python -B predict.py video --source <视频> --frames 100` |
| 摄像头 | `python -B predict.py camera --source 0 --frames 30` |
| 单图基准 | `python -B -m tools.benchmark --image <图片>` |

默认从当前五类 best.pt 增量训练。首次迁移可传 `--model weights/yolo26s.pt`。新训练结果另存，评估前将 Camera.yaml 的 weight 指向选定运行的 fit/weights/best.pt。替换尖括号参数，带空格的路径加引号。训练和验证均为 batch=1、workers=0、cache=false。运行中可用 Ctrl+C 停止，或在 .cache 创建空文件 `stop-training.flag` 等待保护检查。下一轮前先核对停止标记。使用实际训练运行目录的 data.yaml 评估。先导权重仅供试验。自采数据及加载旧权重的方法见 [数据采集](docs/数据采集.md)。

## 工位配置与使用

先导预览运行 S00 标定和 S01 摆位检查。先清空蓝框，确保四边完整入镜，运行 pointer_test.py 并拍到四个品红标记。稳定后进入 S01，再放入鼠标并移开手，保持笔记本可见。预览不创建产品，S02 起显示未启用。停止摄像头后清空旧画面。

1. 在被测端运行 `python -B pointer_test.py`。记录显示器的物理分辨率。待机时按 R 重置系统指针，Space 锁定或结束测试，Esc 退出。测试前固定系统增益、关闭提高指针精确度、停用其他指针输入。
2. 检测端运行 `python -B app.py`，点击 **启动摄像头**。在 **参数设置** 可修改设备号、分辨率、模型权重、置信度、NMS IoU 及配置文件。权重统一由 Camera.yaml 的 weight 指定，缺失、结构或五类顺序不匹配时停止加载。有画面时核对蓝框和品红标记。
3. 实测蓝框内侧宽高并设置 Station.yaml 的 `roi_width_mm` 与 `roi_height_mm`，填写真实屏幕宽高及标记边距。变更后重启摄像头，点击 **重新标定** 并保持空工位。工位测量验收后才设置 `calibration_confirmed: true`。
4. Inspection.yaml 中独立修改 `travel_mm` 和 `capture_positions_mm`。至少三点，起点 0，末点等于行程。把 `target_dpi` 设为要测试的 800 或 1600，实物的 DPI 通过鼠标按键或厂商工具设置。调整物理尺寸或采集点后重新标定，无需重训。
5. 正式启用前，使用对应权重的评估与现场报告准备同名 `.qualification.json`。文件记录 SHA-256、五类 test_instances、site_accepted 和验收报告路径。在 Camera.yaml 填写验证的 weight 并设 workflow_enabled 为 true。现场验收前可先设 `commissioning_mode: true`，用已完成五类评估的权重试运行。该阶段写入 outputs/inspection/Commissioning，避免污染正式统计。完成验收后关闭试运行。当前数据只支持预览。
6. 按 S00–S08 提示操作。位置超越、图像缺失、异常滑动或指针到边缘时重新测试。S07 归档确认后拔出接收器并移除鼠标，保持接收器可见直至工位清场。
7. 在 **历史追溯** 输入产品编号，例如 MOUSE-000001，查看原图、标注图、工序、定位采样、异常及复检，或导出当前查询 CSV。

如果摄像头打不开，先连接外接摄像头并核对 Windows 设备，再确认其他软件是否占用设备。显存不足时先停止本轮并释放正在使用显存的任务，保持 batch=1。界面启动检查可运行 `python -B app.py --self-check`。详见 [现场验收](docs/现场验收.md) 和 [测试报告](reports/TEST_REPORT.md)。

## 12 月 26 日插接专项实验

在项目根目录用 CVENV 运行 `python -B train.py --mode focus --data configs/DataFocus.yaml --batch 8`。默认从相机配置中的五类 best.pt 微调，实验配置在 configs/Focus.yaml。batch 仅支持 1、2、4、8，资源紧张时逐级下调。训练和验证都限制批量，workers=0，关闭图片缓存，遇到保护停机先检查资源。勿把试验权重直接替换到工位。

离线复核用 `python -B -m tools.verify_focus --weight runs/运行编号/fit/weights/best.pt --data runs/运行编号/data.yaml --output reports/focus26/新的目录名`。依赖 Focus26/Sources 中的序列清单、原视频和 reports/focus26/near.json。该工具不写入生产数据库。详见 reports/focus26/REPORT.md。
