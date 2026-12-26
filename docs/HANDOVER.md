# VisualSOP 开发交接

从 README.md 和 docs/ARCHITECTURE.md 开始。使用 D:/develop/envs/CVENV/python.exe，项目根 E:/VisualSOP。原任务书与历史对照资料保留于 docs。模型训练状态见 docs/Batch3.md。测试证据见 reports/TEST_REPORT.md。

第三批已完成 8 轮流程试验，当前工作台仅预览。继续补充独立实拍、检查框与类语义，再对照高分辨率训练、局部 ROI 和专项增强。保留 batch=1、workers=0、cache=false 和资源保护。保持模型单次加载与五类顺序，禁止用先导结果放行。

## 工位预览标定修复

先导预览运行 S00 标定和 S01 摆位检查。先清空蓝框，确保四边完整入镜，运行 pointer_test.py 并拍到四个品红标记。稳定后进入 S01，再放入鼠标并移开手，保持笔记本可见。预览不创建产品，S02 起显示未启用。停止摄像头后清空旧画面。

屏幕标定增加局部亮度差检查，调整低亮度品红和绿色范围。S00 允许已明确离开蓝框的鼠标，触边仍阻止标定。覆盖同一屏幕的高重叠电脑框优先保留较紧者。

## 五类统一与训练（2026-12-26）

当前五类统一数据集为 `data/processed/Unified`（20769 张，train 15852 / val 2481 / test 2436），配置 `configs/DataUnified.yaml`、`configs/Data.yaml`（nc=5，五类顺序不变），`Sources/split.jsonl` 已通过组隔离与哈希唯一校验。当前权重为 `runs/full5_20261226_083917/fit/weights/best.pt`（YOLO26s，imgsz 640），`configs/Camera.yaml` 与 `configs/Preview.yaml` 已指向该权重与 Unified 测试集。

本轮使用自定义训练脚本（batch=8、workers=0、cache=false、imgsz=640）以适配 8GB 显存与约 4GB 可用内存；训练进程在内存波动时会中断，用 last.pt 自动续训完成。若继续训练，建议先释放内存，或沿用续训循环。已知短板：usb_port（test mAP50 0.339）与 receiver_inserted（test 0.258，新场景易误判为 receiver_free）泛化弱，laptop 续训后 mAP50 由 0.759 降至 0.529。摄像头 camera 0 可用，实物测评由用户完成。


## 12 月 26 日插接专项复测

Focus26 专项微调与逐帧复测完成，半插误报 485/1197，禁止部署。保留 full5 预览，正式工序未开启。新训练支持显式 batch 1/2/4/8。下一步采集同机同视角三种插接状态并按设备隔离。详见 reports/focus26/REPORT.md。
