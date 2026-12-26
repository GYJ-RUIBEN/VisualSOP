# VisualSOP 单模型架构

所有相对路径从 E:/VisualSOP 解析。项目用 configs/Camera.yaml 的 weight 选定唯一的 YOLO26s 五类 best.pt。模型 ID 顺序固定为 laptop、mouse、receiver_free、usb_port、receiver_inserted。

| 位置 | 职责 |
| --- | --- |
| app.py、pointer_test.py | 质检窗口、图片预览及被测端指针程序 |
| train.py、evaluate.py、predict.py | 迁移或增量训练、验证及测试、图片视频和相机预测 |
| configs | 相机、标定、工序、训练、增强及数据配置 |
| data/raw、data/processed | 原始文件及分版本图像、标签和分组清单 |
| src | 五个核心模块 |
| tools | 项目路径与进程缓存、数据处理、单图窗口、基准及历史离线对照 |
| weights | 官方初始化文件、历史权重和后续通过验收的版本化权重 |
| runs | 按时间隔离各次训练及中断检查点，logs 保存日志 |
| reports | 验证与测试指标、误检图、曲线及基准报告 |
| outputs | predict 保存预测结果，inspection 保存 SQLite 和相对路径照片 |
| tests、docs | 软件测试和开发文档 |

## 一帧怎样完成检测

app.py 创建 src/ui.py 的 MainWindow。启动相机时 Worker 创建一个 Detector。src/vision.py 中 Camera 的单帧队列保留最新的原图及时间戳。每帧做一次全图推理。预览阶段直接显示检测框。启用工序和 ROI 后，只在插接相关步骤按间隔使用同一模型裁切原图并融合局部框。标定失败会暂停工序。

vision.gather 结合蓝框、屏幕标记和绿色指针生成观测。inspection.StateMachine 负责 S00 至 S08、稳定时长、横向采样和等效 DPI 拟合。database.Evidence 在归档失败时清理当次创建的图片并回滚事务。重启时按已有任务恢复。突然断电可能留下未登记图片。

## 权重与验收

src/detector.py 的 active_weight 和 load_yolo26s 统一校验文件、结构与类别。训练默认从当前五类权重增量学习，首次迁移可显式指定 weights/yolo26s.pt。每次写入全新 runs 目录。训练期间按当轮参数验证并择优，完成后用选定的 best.pt 独立评估和预测。已中断的训练记录单独保留。

当前选用 runs/pilot_20261225_174916_753877/fit/weights/best.pt，仅限流程验证。正式发布时将验收权重另存为 weights/版本号/best.pt，保留对应 data.yaml 和验收记录，更新唯一配置路径。外部发布路径评估需用 --data 指定该次训练的 data.yaml。正式工序仍需核对哈希、五类覆盖、现场验收、实测标定及启用开关。YOLO26m 仅供 tools/compare_preview.py 历史离线比较。

tools/project.py 设置本进程的 .cache 目录。原结构和迁移前的路径清单备份在 .cache/pre-layout-6764fc9。最初任务书保留历史命名，当前目录及入口以本文件为准。

## 工位预览标定修复

先导预览运行 S00 标定和 S01 摆位检查。先清空蓝框，确保四边完整入镜，运行 pointer_test.py 并拍到四个品红标记。稳定后进入 S01，再放入鼠标并移开手，保持笔记本可见。预览不创建产品，S02 起显示未启用。停止摄像头后清空旧画面。


## 12 月 26 日插接专项复测

Focus26 专项微调与逐帧复测完成，半插误报 485/1197，禁止部署。保留 full5 预览，正式工序未开启。新训练支持显式 batch 1/2/4/8。下一步采集同机同视角三种插接状态并按设备隔离。详见 reports/focus26/REPORT.md。
