# 作文批改工作台

界面及人工抽查交接见[2026-12-10交付](docs/member6/delivery-20261210/README.md)，追加标注改进以[三色v3说明](docs/member6/annotation-v3-20261210/README.md)为准。

- 单列显示输入、计时、六维评分、反馈、原文标注和纠正全文；不再展示样例选择或页面JSON联调入口。
- 输出来源为模型A/B/C。先配置实际权重，未配置模型直接报错，不替换成其他模型。
- 每维分数可展开1/3/5分的通俗标准，默认收起，无额外模型调用。
- 附加三色标注单独计时，可关闭。红色仅限拼写/明显语法错误，黄色为其他改进建议，绿色为亮点；蓝色是纠正后有变化的句子。
- 导出保留模型身份、实际回答、任务失败、分段结果和标注拒绝记录；不补造分数或纠正全文。

安装桌面依赖：`python -m pip install -r requirements-desktop.txt`。源码启动：`python run_desktop.py`；浏览器调试：`python web/app.py`。本机模型参数放在忽略提交的`configs/web_model.local.json`，相对路径配置模板见`configs/web_model.profiles.example.json`。使用实际路径替换后再运行。源码开发时worker_path应指向`scripts/model_worker.py`；EXE应指向安装目录`backend/scripts/model_worker.py`。

原三任务公共函数默认不执行附加标注；前端勾选时传`include_annotations=True`，模型选择传`model_group='A'/'B'/'C'`。旧团队模拟/JSON解析函数保留作代码测试使用。正式ABC评测与桌面附加任务分开记录，原有512输出协议不变。
