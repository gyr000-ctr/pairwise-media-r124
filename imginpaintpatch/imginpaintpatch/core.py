"""块修补：优先队列 + 置信度更新（仅使用 Python 标准库）。

算法概述（Criminisi 风格的网格化简化实现）：

* 图像被划分为 ``block × block`` 的网格块，含掩码像素的块为待填块；
* 每个边界待填块的优先级为 ``(置信度 C, 数据项 D)``，用 ``heapq`` 维护，
  与“逐轮暴力扫描取最大”选取的块完全一致；
* 每次填充一个块：块内掩码像素取其扩展邻域内已知像素的均值，
  并把该块填充前的置信度赋给新像素，随后刷新相邻块的边界状态、
  置信度与数据项（置信度只降不升）；
* 整幅图像都被掩码时，没有任何已知像素，退化为用图像边界均值常数填充。
"""

import heapq
import math

__all__ = [
    "InpaintPatch",
    "InpaintError",
    "BlockSizeError",
    "MaskShapeError",
    "ImageValueError",
]


class InpaintError(ValueError):
    """imginpaintpatch 参数错误基类（仍是 ValueError）。"""


class BlockSizeError(InpaintError):
    """非法块尺寸。"""


class MaskShapeError(InpaintError):
    """非法掩码（形状/取值不合法）。"""


class ImageValueError(InpaintError):
    """非法图像数值（如 NaN/Inf）。"""


class InpaintPatch:
    """基于优先队列与置信度更新的逐块图像修补。"""

    def __init__(self, block):
        # bool 是 int 的子类，但绝不是合法的块尺寸
        if type(block) is not int or block <= 0:
            raise BlockSizeError(
                "block 必须为正整数，得到 %r" % (block,)
            )
        self.block = block

    # ------------------------------------------------------------------ #
    # 输入校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate(image, mask):
        if not isinstance(image, list) or len(image) == 0:
            raise MaskShapeError("image 必须为非空二维 list")
        width = len(image[0]) if isinstance(image[0], list) else -1
        if width <= 0:
            raise MaskShapeError("image 必须为非空二维 list")
        height = len(image)
        for row in image:
            if not isinstance(row, list) or len(row) != width:
                raise MaskShapeError("image 各行长度必须一致")

        if not isinstance(mask, list) or len(mask) == 0:
            raise MaskShapeError("mask 必须为非空二维 list")
        if len(mask) != height:
            raise MaskShapeError(
                "mask 行数 %d 与 image 行数 %d 不一致" % (len(mask), height)
            )
        for row in mask:
            if not isinstance(row, list) or len(row) != width:
                raise MaskShapeError("mask 形状必须与 image 完全一致")
            for value in row:
                # 仅接受 0/1（bool 与 int 的 0/1 等价，放行）
                if value not in (0, 1):
                    raise MaskShapeError("mask 取值只能是 0 或 1")

        flat_image = [0.0] * (height * width)
        flat_mask = bytearray(height * width)
        k = 0
        for r in range(height):
            row = image[r]
            mrow = mask[r]
            base = r * width
            for c in range(width):
                value = row[c]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ImageValueError("image 像素必须为数值")
                fvalue = float(value)
                if math.isnan(fvalue) or math.isinf(fvalue):
                    raise ImageValueError("image 含 NaN/Inf，无法修补")
                flat_image[base + c] = fvalue
                flat_mask[k] = 1 if mrow[c] else 0
                k += 1
        return height, width, flat_image, flat_mask

    # ------------------------------------------------------------------ #
    # 公共 API
    # ------------------------------------------------------------------ #
    def confidence(self, image, mask):
        """返回初始置信度图：已知像素 1.0，掩码像素 0.0。"""
        height, width, _, flat_mask = self._validate(image, mask)
        result = []
        k = 0
        for _ in range(height):
            row = [0.0] * width
            for c in range(width):
                if flat_mask[k] == 0:
                    row[c] = 1.0
                k += 1
            result.append(row)
        return result

    def order(self, image, mask):
        """返回块的填充顺序，元素为块网格坐标 ``(bi, bj)``。"""
        height, width, flat_image, flat_mask = self._validate(image, mask)
        fill_order, _, _ = self._simulate(height, width, flat_image, flat_mask)
        return fill_order

    def apply(self, image, mask):
        """执行修补，返回新的二维 list（不修改输入）。"""
        height, width, flat_image, flat_mask = self._validate(image, mask)
        _, filled, _ = self._simulate(height, width, flat_image, flat_mask)
        result = []
        for r in range(height):
            base = r * width
            result.append(filled[base:base + width])
        return result

    # ------------------------------------------------------------------ #
    # 核心模拟
    # ------------------------------------------------------------------ #
    def _simulate(self, height, width, image, mask):
        """优先队列驱动的逐块填充。

        返回 ``(填充顺序, 填充后扁平图像, 最终扁平置信度)``。
        """
        b = self.block
        nby = (height + b - 1) // b
        nbx = (width + b - 1) // b
        nblocks = nby * nbx
        npix = height * width

        conf = [0.0] * npix
        todo = bytearray(nblocks)
        remaining = 0
        for p in range(npix):
            if mask[p]:
                todo[(p // width // b) * nbx + (p % width) // b] = 1
                remaining += 1
            else:
                conf[p] = 1.0

        # 全掩码兜底常数：原始图像边界像素均值
        border = []
        for r in range(height):
            for c in range(width):
                if r == 0 or r == height - 1 or c == 0 or c == width - 1:
                    border.append(image[r * width + c])
        border_mean = sum(border) / len(border)

        seen = bytearray(nblocks)
        in_front = bytearray(nblocks)
        version = [0] * nblocks
        block_conf = [0.0] * nblocks
        block_data = [0.0] * nblocks
        block_cap = [None] * nblocks
        heap = []

        def metrics(bid):
            """返回 (块置信度, 数据项, 是否为边界块)。"""
            bi, bj = divmod(bid, nbx)
            r0 = bi * b
            r1 = min(height, r0 + b)
            c0 = bj * b
            c1 = min(width, c0 + b)
            pr0 = r0 - 1 if r0 > 0 else 0
            pr1 = r1 + 1 if r1 < height else height
            pc0 = c0 - 1 if c0 > 0 else 0
            pc1 = c1 + 1 if c1 < width else width

            # 置信度：扩展邻域（块外扩 1 像素）内的置信度均值
            s = 0.0
            cnt = 0
            for r in range(pr0, pr1):
                base = r * width
                for c in range(pc0, pc1):
                    s += conf[base + c]
                    cnt += 1
            conf_mean = s / cnt

            # 数据项：边界像素已知邻居的局部对比度均值
            dsum = 0.0
            dcount = 0
            front = False
            for r in range(r0, r1):
                base = r * width
                for c in range(c0, c1):
                    idx = base + c
                    if mask[idx]:
                        vals = []
                        if r > 0 and mask[idx - width] == 0:
                            vals.append(image[idx - width])
                        if r + 1 < height and mask[idx + width] == 0:
                            vals.append(image[idx + width])
                        if c > 0 and mask[idx - 1] == 0:
                            vals.append(image[idx - 1])
                        if c + 1 < width and mask[idx + 1] == 0:
                            vals.append(image[idx + 1])
                        if vals:
                            front = True
                            if len(vals) >= 2:
                                mu = sum(vals) / len(vals)
                                dsum += sum(abs(v - mu) for v in vals) / len(vals)
                            dcount += 1
            data = dsum / dcount if dcount else 0.0
            return conf_mean, data, front

        def publish(bid, cap=None):
            """重算并发布一个块的优先级。

            数据项取最新值；块置信度取历史最小值，并以相邻填充传播来的
            置信度上界（``block_cap``，持久保存）封顶，因此所有已发布的
            块置信度随填充进程单调不增。
            """
            if cap is not None:
                block_cap[bid] = cap
            c, d, front = metrics(bid)
            if block_cap[bid] is not None and c > block_cap[bid]:
                c = block_cap[bid]
            if seen[bid]:
                if c < block_conf[bid]:
                    block_conf[bid] = c
            else:
                seen[bid] = 1
                block_conf[bid] = c
            block_data[bid] = d
            version[bid] += 1
            if front and todo[bid]:
                in_front[bid] = 1
                bi, bj = divmod(bid, nbx)
                heapq.heappush(
                    heap,
                    (-block_conf[bid], -block_data[bid], bi, bj, version[bid]),
                )
            else:
                in_front[bid] = 0

        def fill_value(bid):
            """块内掩码像素的填充值：邻域已知像素均值，逐级扩大邻域。"""
            bi, bj = divmod(bid, nbx)
            r0 = bi * b
            r1 = min(height, r0 + b)
            c0 = bj * b
            c1 = min(width, c0 + b)
            for radius in (1, 2):
                pr0 = r0 - radius if r0 - radius > 0 else 0
                pr1 = r1 + radius if r1 + radius < height else height
                pc0 = c0 - radius if c0 - radius > 0 else 0
                pc1 = c1 + radius if c1 + radius < width else width
                vals = []
                for r in range(pr0, pr1):
                    base = r * width
                    for c in range(pc0, pc1):
                        idx = base + c
                        if mask[idx] == 0:
                            vals.append(image[idx])
                if vals:
                    return sum(vals) / len(vals)
            return border_mean

        for bid in range(nblocks):
            if todo[bid]:
                publish(bid)

        fill_order = []
        while remaining:
            bid = -1
            while heap:
                _neg_c, _neg_d, bi, bj, ver = heapq.heappop(heap)
                candidate = bi * nbx + bj
                if (
                    ver == version[candidate]
                    and in_front[candidate]
                    and todo[candidate]
                ):
                    bid = candidate
                    break
            if bid < 0:
                # 无边界块（典型：全掩码）：从最小编号的待填块播种
                for candidate in range(nblocks):
                    if todo[candidate]:
                        bid = candidate
                        break

            bi, bj = divmod(bid, nbx)
            fill_order.append((bi, bj))
            c = block_conf[bid] if seen[bid] else 0.0
            value = fill_value(bid)

            r0 = bi * b
            r1 = min(height, r0 + b)
            c0 = bj * b
            c1 = min(width, c0 + b)
            affected = []
            for r in range(r0, r1):
                base = r * width
                for ccol in range(c0, c1):
                    idx = base + ccol
                    if mask[idx]:
                        image[idx] = value
                        mask[idx] = 0
                        conf[idx] = c
                        remaining -= 1

            # 仅 Chebyshev 距离为 1 的块的指标可能变化：
            # 置信度窗口外扩 1 像素、数据项只看 4-邻域，均不超出该范围。
            for nbi in (bi - 1, bi, bi + 1):
                if not 0 <= nbi < nby:
                    continue
                for nbj in (bj - 1, bj, bj + 1):
                    if not 0 <= nbj < nbx:
                        continue
                    nid = nbi * nbx + nbj
                    if (nbi, nbj) != (bi, bj) and todo[nid]:
                        affected.append(nid)

            todo[bid] = 0
            in_front[bid] = 0
            version[bid] += 1
            for nid in affected:
                publish(nid, cap=c)

        return fill_order, image, conf
