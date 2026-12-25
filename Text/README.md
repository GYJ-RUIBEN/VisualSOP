# Text

按项目约定命名为 Text，目录用途为 Test/Evaluation。模型在数据划分中的 test 集合上评估，软件单元和集成测试在 Tests。

执行 `python -m Text.Evaluate --weights Results/Train/…/fit/weights/best.pt --data Results/Train/…/data.yaml`。
评估默认 batch=1 和 workers=0，保存框检测指标、混淆矩阵、PR 和定性误差样例。没有真实标注的类别其类指标为 null。
先导 COCO 子集仅用于流程验证。来源相同且被预训练或框架基准使用过的数据不能证明新工位泛化。
