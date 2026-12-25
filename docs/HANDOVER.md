# VisualSOP 开发交接

从 README.md 和 docs/ARCHITECTURE.md 开始。使用 D:/develop/envs/CVENV/python.exe，项目根 E:/VisualSOP。原任务书与历史对照资料保留于 docs。模型训练状态见 docs/Batch3.md。测试证据见 reports/TEST_REPORT.md。

第三批已完成 8 轮流程试验，当前工作台仅预览。继续补充独立实拍、检查框与类语义，再对照高分辨率训练、局部 ROI 和专项增强。保留 batch=1、workers=0、cache=false 和资源保护。保持模型单次加载与五类顺序，禁止用先导结果放行。

## 工位预览标定修复

先导预览运行 S00 标定和 S01 摆位检查。先清空蓝框，确保四边完整入镜，运行 pointer_test.py 并拍到四个品红标记。稳定后进入 S01，再放入鼠标并移开手，保持笔记本可见。预览不创建产品，S02 起显示未启用。停止摄像头后清空旧画面。

屏幕标定增加局部亮度差检查，调整低亮度品红和绿色范围。S00 允许已明确离开蓝框的鼠标，触边仍阻止标定。覆盖同一屏幕的高重叠电脑框优先保留较紧者。
