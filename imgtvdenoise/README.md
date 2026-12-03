# imgtvdenoise

## 题面（可直接粘贴）

全变分去噪（对偶上升 + 梯度投影）。约束：必须用 Chambolle 对偶算法求 TV 最小化解，与稠密直接求解的能量差 ≤1e-6；对偶变量必须在单位球内投影（逐元素可测）；迭代必须单调下降能量（可测）；平滑参数增大时总变差单调下降；1 万像素不超过 900 ms；非法迭代数与非法平滑参数可区分报错。 工作目录为仓库内的 imgtvdenoise/。 验收：cd imgtvdenoise && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgtvdenoise && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
