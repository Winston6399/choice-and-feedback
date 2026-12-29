# 谁先收到建议，最少要看几次回复？

每人可以拒绝一次改报建议。接受情况未知时，哪些建议必须先发出？为了保留备用席位，哪些人的回答必须先看到？

从[证明与算法](证明与算法.md)开始。下载 [逐步实验](逐步实验.html) 后在浏览器本地打开，试试五人例子的两轮安排。模型中的答复与需求来自假设，没有使用个人报名数据。

## 运行

在项目根目录使用 Python 3.11 或更新版本，不加 -O。脚本在 results 下写入计算结果。

~~~sh
python gate.py
python narrow.py
python solve.py
python weighted.py
~~~

这里选取合成实例与不依赖外部数据的算法。最少读取的快速路径有初始人数差和计划固定等前提，通用搜索仍可能需要指数时间。正文涉及的 PrefLib 对照属于另一次模拟，本仓库未分发源数据。

These are AI-assisted research materials. OpenAI Codex contributed to derivations, code, checks and writing. The results are working claims for independent review. No peer review or priority is claimed.
