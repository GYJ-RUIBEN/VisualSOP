# VisualSOP 任务状态

| 项目 | 当前状态 |
| --- | --- |
| 开发环境与 E 盘 | CVENV、CUDA、GPU、Ultralytics 和 PyQt 隔离安装已验证，现有环境未升级 |
| 数据获取、清洗、标注、划分、增强预览 | 统一数据集 `data/processed/Unified`：20769 张（train 15852 / val 2481 / test 2436），五类均有样本；receiver_free 由 SAM2.1-t 补标 1534 张，mouse 合并 Mouse 5212 + Roboflow 5747 去重入库 |
| GPU 训练 | 320 冒烟一轮，640 先导三轮；2026-12-26 完成 full4（四类重点 12 轮）与 full5（五类全量续训 4 轮，batch 8/workers 0/cache false） |
| 正式五类训练 | 五类样本均达 80/18/18 门槛，`split.jsonl` 分组与哈希校验通过；当前 best=`runs/full5_20261226_083917/fit/weights/best.pt`，val mAP50 0.616 / test 0.6185 |
| 独立评估、陌生预测 | 最新 test：laptop 0.578、mouse 0.918、receiver_free 1.000、usb_port 0.339、receiver_inserted 0.258（mAP50） |
| 视觉标定、配套 PointerTest、等效 DPI | 已实现，模拟和离屏验证通过。待真实工位校核 |
| 摄像头集成 | camera 0 可打开（640×480），新权重 640 输入约 36.6 FPS；实物类别测评由用户自行完成 |
| SOP、复检、质量追溯 | 已实现并测试状态转换、编号、归档失败及重启恢复 |
| 桌面工作台与历史导出 | 已实现，PyQt 离屏启动通过。检测入口已改为只接受五类权重，误配 COCO 权重会明确报错。未进行真人操作与现场验收 |
| ROI 局部精检 | 已实现为可选项，默认关闭，待有合格权重与实拍条件后调优 |
| 960、1280 和备用模型实测对比 | 待足量五类样本和基础性能验证 |
| 文档与本地 Git | 已生成启动与调试手册，源码本地归档 |

本地补充标注 V2 已完成，数据配置为 configs/DataUserLabeledV2.yaml。验证集中完全插接仍缺，独立评估数据覆盖尚未达门槛。

## 目录重构与第三批试验

当前使用五个根入口、五个 src 文件和统一 YOLO26s 五类权重。第三批 168/16/17 张，已完成 8 轮先导和迁移回归。USB 召回不足，正式验收待完成。见 docs/Batch3.md。

## 工位预览标定修复

先导预览运行 S00 标定和 S01 摆位检查。先清空蓝框，确保四边完整入镜，运行 pointer_test.py 并拍到四个品红标记。稳定后进入 S01，再放入鼠标并移开手，保持笔记本可见。预览不创建产品，S02 起显示未启用。停止摄像头后清空旧画面。

屏幕标定增加局部亮度差检查，调整低亮度品红和绿色范围。S00 允许已明确离开蓝框的鼠标，触边仍阻止标定。覆盖同一屏幕的高重叠电脑框优先保留较紧者。

## 五类统一与训练（2026-12-26）

- 统一数据集 `data/processed/Unified`（20769 张）：laptop 2000（class 0）、mouse 10383（class 1，Mouse 5212 + Roboflow Computer-Mouse 5747，合并去重并并入已有 COCO 图标签）、receiver_free 1534（class 2，SAM2.1-t 自动标注+QC+目检，源包 2148 张无标签）、usb_port 3000（class 3，标签 0→3）、receiver_inserted 3852（class 4，去 2 张重复帧）。`configs/DataUnified.yaml` / `configs/Data.yaml` 均指向 Unified，nc=5、五类顺序不变。
- 训练：full4（`runs/full4_20261226_022407`，四类重点，mouse 留空）→ full5（`runs/full5_20261226_083917`，五类全量续训 4 轮，imgsz 640、batch 8、workers 0、cache false）。`configs/Camera.yaml` 已切换到 full5 best，imgsz 640。
- 测评：val mAP50 0.616（laptop 0.529 / mouse 0.924 / receiver_free 0.722 / usb_port 0.405 / receiver_inserted 0.499）；test mAP50 0.6185（laptop 0.578 / mouse 0.918 / receiver_free 1.000 / usb_port 0.339 / receiver_inserted 0.258）。usb_port 与 receiver_inserted 跨场景泛化偏弱，receiver_inserted 在新场景易被判为 receiver_free。
- 待办：用户自行完成摄像头实物测评；后续可针对 usb_port、receiver_inserted 补多样本/继续训练。


## 12 月 26 日插接专项复测

Focus26 专项微调与逐帧复测完成，半插误报 485/1197，禁止部署。保留 full5 预览，正式工序未开启。新训练支持显式 batch 1/2/4/8。下一步采集同机同视角三种插接状态并按设备隔离。详见 reports/focus26/REPORT.md。
