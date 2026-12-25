# 当前开发进度

- 权限已由用户切到完全访问。E 盘可正常创建项目、运行终端。本项目不依赖改变 Windows 沙盒初始化设置。
- 正式任务书已从本对话保存至 PROJECT_SPEC.md。项目源码与文档、数据、环境缓存及结果位于 E:\VisualSOP。
- 原有 CVENV 以 Python 3.10.12、torch 2.6.0+cu124 和 Ultralytics 8.4.253 完成官方权重推理、冒烟和先导训练。PyQt6 6.12.2 安装到 Cache/python。
- 先导组已停止运行并生成权重。接下来要完成三种 USB 类的现场数据采集与独立验收。软件可离屏启动，现场摄像头没有可用设备。
- 至本记录时只执行本地 GPU 训练与文档开发，没有发起外部付费模型请求。

- 专项网图补采已归档三幅实拍及作者许可。新增一个未插接接收器、一个右侧 USB-A 口及一幅 IEEE 1394 对照图。完全插接实拍已找到网页线索，训练许可仍缺。按用户要求暂停摄像头验证。见 Docs/USB专项网图补采.md。

## TRAE 多平台采集

在 TRAE CN 添加本地 VisualSOP 项目，使用界面选中的 DeepSeek V4.1 Flash 1214 启动独立网页采集。每类按去重后的 train 80 张、val 18 张、test 18 张作为下限。本地 Train.Train 的 full 模式已接入这一检查，试验模式及既有 COCO 划分保留。

首轮 TRAE 应用任务确实执行了网页搜索和 Commons、Openverse 元数据采集。启动指令和原始候选快照保存在 Cache/TraeWeb。TRAE 的临时脚本和中间结果最初由应用写在 Windows 临时目录，已有快照备份到 E 盘。待 TRAE 写入 Dataset/Raw/TraeWeb 与 Dataset/Sources/TraeWeb 后，再审核其下载结果。

从该任务的 Openverse 候选中，复查 Flickr 原始页面许可并保存五张实拍。四张已框审，覆盖两个完全插接接收器、一个未插接接收器、三只鼠标及两台笔记本。第五张待确认配套关系。资料在 Dataset/Sources/trae_openverse_reviewed.jsonl 与 Dataset/Raw/TraeOpenverseReview。尚未并入三个独立集合。

## 检测入口修复

用户反馈检测不出任何目标。取证到三层原因：`Weights/yolo26s.pt` 曾损坏导致工作台推理线程 16:06 两次在建模型阶段退出；`Camera.yaml` 指向不存在的 `Weights/best.pt` 后静默回退到 COCO 八十类，只可能出笔记本和鼠标；离线预览清单只启用这两类，三类 USB 在界面上不可能出现。

修改：工作台只接受五类权重，权重缺失时回退 `Weights/preview_v2.pt` 或 `preview_v1.pt`，类别不符直接显示原因；`Config/Camera.yaml` 的权重改为实际存在的五类预览权重并增加 `iou`；`Vision/Detector.py` 与 `Vision/PreviewDetector.py` 支持可配置的置信度和 NMS IoU；离线预览改读 `Config/Preview.yaml`，同时挂笔记本鼠标检测器和三类 USB 检测器，未检出时写明类别与阈值。两项新测试守住五类覆盖与阈值校验。

仍缺：`preview_v1.pt` 在用户 30 张实拍上三类 USB 最高置信度 0.058，0 张命中，需用 `Dataset/UserLabeledV2` 补训。补训被内存保护拦下，当前可用物理内存约 2.2–2.4 GiB，门槛 2560 MiB，需先关闭占用内存的程序。

## 初版离线发布

本轮复核 TRAE 原图、SHA-256、来源及标签，纠正两个接口框并隔离两张需复审的图片。归并已有数据原分组后形成 67 张训练、15 张验证和 16 张独立测试。416 分辨率、batch=1、workers=0、cache=false 的 8 轮 YOLO26s 先导训练完成，验证和独立测试评估完成。验证 mAP50 为 0.208，测试 mAP50 为 0.199，测试中各一张的 USB 口与完全插入接收器未检出。预览权重、报告和入口已落盘，参见 Docs/PreviewV1.md。

## 离线检测复核版

逐张复跑同一份 16 图回归集，复现旧版的类别和框错误。在锁定测试回归前，先在验证集比较官方 YOLO26s、YOLO26m 与初版两种分辨率。离线版改用 YOLO26m 640 识别笔记本和鼠标，回归中这两类正确框从 5/19 提升至 17/19，误框从 7 个降至 6 个。训练期定向裁切和推理端分块均做了实测，三种 USB 目标仍不足以可靠自动显示。当前复核预览保留早期权重及各次数字、失败图和对照图。

## 本地补充标注 V2

已复核并导入 46 张用户提供的补充图。形成 113 / 15 / 16 的数据集，原有验证及测试图、标签逐字节核对一致。本轮按用户要求只标注，训练暂停。详细记录见 Docs/本地补充数据标注V2.md。
