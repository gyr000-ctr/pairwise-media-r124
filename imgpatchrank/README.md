# imgpatchrank

## 题面（可直接粘贴）

图像块低秩聚类（k-means + 每簇低秩重建）。约束：必须对图像块做 k-means 聚类并对每簇做低秩重建，聚类标签与逐块暴力最近质心一致（≤1e-12）；簇内重建误差必须低于不聚类重建（可测）；簇数增加时重建误差单调不增；空簇必须被剔除并重新分配（可测）；1 万像素不超过 900 ms；非法块尺寸与非法簇数可区分报错。 工作目录为仓库内的 imgpatchrank/。 验收：cd imgpatchrank && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgpatchrank && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
