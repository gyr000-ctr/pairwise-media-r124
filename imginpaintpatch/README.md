# imginpaintpatch

## 题面（可直接粘贴）

块修补（优先队列 + 置信度更新）。约束：必须用优先队列按（置信度, 数据项）选取下一个待填块，选取顺序与逐轮暴力取最大一致（≤1e-12）；填充后必须更新边界与置信度（置信度单调不增，可测）；掩码外像素逐像素不变（≤1e-12）；全掩码时输出为边界均值（可测）；1 万像素不超过 900 ms；非法块尺寸与非法掩码可区分报错。 工作目录为仓库内的 imginpaintpatch/。 验收：cd imginpaintpatch && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imginpaintpatch && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
