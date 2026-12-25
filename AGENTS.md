# VisualSOP 开发规范

先读 README.md、docs/ARCHITECTURE.md、docs/HANDOVER.md、docs/TASKS.md、docs/PROGRESS.md 和 reports/TEST_REPORT.md。docs/PROJECT_SPEC.md 为原始任务书，后续单模型及精简结构要求优先。

保留五个 src 核心模块，使用中文说明和配置文件。所有路径从 tools/project.py 解析到 E:/VisualSOP。训练 batch=1、workers=0、cache=false。只用 YOLO26s 五类最佳权重，历史运行分别保留。部分插入和歧义图待复核。工序归档和验收门槛须保留。更新交接和测试报告，本地提交源码与文档，排除大文件和私人配置。
