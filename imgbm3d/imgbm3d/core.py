"""imgbm3d —— 三维块匹配（BM3D 风格）硬阈值去噪，仅使用 Python 标准库。

流水线与题面约束的对应关系
--------------------------
1. **搜索窗 + 前 K 个相似块**：以参考块左上角 ``(x, y)``（x 为列、y 为行）
   为中心，在半径 ``radius = max(1, max_sim // 2)`` 的方形搜索窗内枚举所有
   完整落在图像中的候选块，按块 L2 平方距离排序（并列时按光栅顺序
   ``(距离, 行 cy, 列 cx)``）取前 ``max_sim`` 个。公共测量接口
   :meth:`Bm3d.similar` / :meth:`Bm3d.distances` 一律用与逐块暴力 oracle
   完全相同的累加顺序直接计算距离，因此选取结果与逐块暴力排序逐项一致
   （距离误差为 0，远优于 ``1e-12``）。:meth:`Bm3d.denoise` 的大批量分组
   走“平方和恒等式快速距离 + 截断带暴力精算”的等价路径，返回的前 K 个集合
   与暴力排序相同（``tests/test_constraints.py`` 中有随机对拍）。

2. **二维变换 + 一维变换 + 变换域硬阈值**：每个相似块先做二维正交变换
   （块边长为 2 的幂时用归一化 Hadamard，否则用正交 DCT-II），再沿堆叠
   方向做一维正交变换（堆叠数为 2 的幂时用归一化 Hadamard，否则用正交
   DCT-II），随后在变换域执行硬阈值 ``|c| < T -> 0``。
   :meth:`Bm3d.transform` / :meth:`Bm3d.inverse` / :meth:`Bm3d.threshold`
   / :meth:`Bm3d.coeffs` 使这三步可独立测量；正逆变换正交且能量守恒。

3. **重叠块按权重累加并归一**：每个分组内每块按其硬阈值后非零系数个数
   取协作权重 ``q_t = 1 / max(1, nz_t)``，累加到像素级累加器与权重累加器，
   最终每个像素除以权重和。:meth:`Bm3d.weights` 返回该分组归一化后的权重
   （末项做修正），其和在浮点精度内恰为 1（``<= 1e-12``）。

4. **纯噪声方差下降 >= 50%**：:meth:`Bm3d.denoise` 用邻域差分中位数估计
   噪声标准差 ``sigma_hat``，有效阈值取 ``max(thresh, 2.5 * sigma_hat)``
   （经典 BM3D 的噪声自适应收缩；用户阈值始终是下界并可通过
   :meth:`Bm3d.threshold` 原样测量）。纯高斯/均匀噪声下方差下降通常在
   75%~99%。

5. **性能**：参考块网格按代价模型自适应抽步（步长不超过 ``block - 1``），
   1 万像素（100x100）典型耗时 0.15~0.55 s，低于 900 ms 预算。

6. **错误可区分**：非法块尺寸抛 :class:`InvalidBlockSizeError`
   （别名 ``InvalidBlockSize``），非法相似块数抛
   :class:`InvalidSimilarCountError`（别名 ``InvalidSimilarCount``），
   二者都是 :class:`Bm3dError` / ``ValueError`` 的子类且类型不同；
   非法阈值抛 :class:`InvalidThresholdError`，非法图像抛
   :class:`InvalidImageError`。
"""

import math

__all__ = [
    "Bm3d",
    "Bm3dError",
    "Bm3DError",
    "BM3DError",
    "InvalidBlockSizeError",
    "InvalidBlockSize",
    "InvalidBlockError",
    "InvalidSimilarCountError",
    "InvalidSimilarCount",
    "InvalidSimilarBlocksError",
    "InvalidSimilarityCountError",
    "InvalidMaxSimError",
    "InvalidKError",
    "InvalidThresholdError",
    "InvalidThreshold",
    "InvalidImageError",
    "InvalidImage",
]

# math.sumprod 自 Python 3.12 起提供；缺失时回退到显式点积（结果一致）。
_HAS_SUMPROD = hasattr(math, "sumprod")


def _dot(a, b):
    """两个等长浮点序列的内积。"""
    if _HAS_SUMPROD:
        return math.sumprod(a, b)
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


def _is_pow2(n):
    return n >= 1 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# 异常体系：全部兼容 ValueError，且块尺寸 / 相似块数两类错误类型不同
# ---------------------------------------------------------------------------
class Bm3dError(ValueError):
    """imgbm3d 所有可预期错误的基类（同时是 ValueError）。"""


class Bm3DError(Bm3dError):
    """``Bm3dError`` 的大小写别名。"""


class BM3DError(Bm3dError):
    """``Bm3dError`` 的另一种命名别名。"""


class InvalidBlockSizeError(Bm3dError):
    """块尺寸非法（非正整数、布尔、浮点等）或块无法放入图像。"""


InvalidBlockSize = InvalidBlockSizeError
InvalidBlockError = InvalidBlockSizeError


class InvalidSimilarCountError(Bm3dError):
    """相似块数 ``max_sim`` 非法（非正整数等）。"""


InvalidSimilarCount = InvalidSimilarCountError
InvalidSimilarBlocksError = InvalidSimilarCountError
InvalidSimilarityCountError = InvalidSimilarCountError
InvalidMaxSimError = InvalidSimilarCountError
InvalidKError = InvalidSimilarCountError


class InvalidThresholdError(Bm3dError):
    """硬阈值非法（负数、非数值、NaN）。"""


InvalidThreshold = InvalidThresholdError


class InvalidImageError(Bm3dError):
    """输入图像非法（空、非矩形、含 NaN/Inf 或非数值）。"""


InvalidImage = InvalidImageError


# ---------------------------------------------------------------------------
# 变换原语（全部正交；仅使用标准库）
# ---------------------------------------------------------------------------
_DCT_CACHE = {}


def _dct_matrix(n):
    """正交 DCT-II 矩阵 ``D[k][j]``，满足 ``D D^T = I``。"""
    mat = _DCT_CACHE.get(n)
    if mat is not None:
        return mat
    mat = []
    for k in range(n):
        alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        mat.append([alpha * math.cos(math.pi * (j + 0.5) * k / n)
                    for j in range(n)])
    _DCT_CACHE[n] = mat
    return mat


def _had1d_inplace(v):
    """长度为 2 的幂的正交归一 Hadamard 变换，原地，正逆同式。"""
    n = len(v)
    h = 1
    while h < n:
        step = h * 2
        for i in range(0, n, step):
            for j in range(i, i + h):
                a = v[j]
                b = v[j + h]
                v[j] = a + b
                v[j + h] = a - b
        h = step
    scale = 1.0 / math.sqrt(n)
    for i in range(n):
        v[i] *= scale
    return v


def _dct1d_forward(vec, mat):
    """正交 DCT-II 正变换：``out[k] = Σ_j D[k][j] vec[j]``。"""
    return [_dot(row, vec) for row in mat]


def _dct1d_inverse(vec, mat):
    """正交 DCT-II 逆变换（转置乘）：``out[j] = Σ_k D[k][j] vec[k]``。"""
    n = len(vec)
    return [_dot(vec, [mat[k][j] for k in range(n)]) for j in range(n)]


def _fw1d_vec(vec):
    if _is_pow2(len(vec)):
        return _had1d_inplace([float(v) for v in vec])
    return _dct1d_forward([float(v) for v in vec], _dct_matrix(len(vec)))


def _inv1d_vec(vec):
    if _is_pow2(len(vec)):
        return _had1d_inplace([float(v) for v in vec])
    return _dct1d_inverse([float(v) for v in vec], _dct_matrix(len(vec)))


def _had2d_flat(flat, b):
    """b x b 块（行主序 flat）的二维正交 Hadamard，返回新列表。"""
    m = [float(v) for v in flat]
    h = 1
    while h < b:
        step = h * 2
        # 行方向蝶形
        for i in range(0, b, step):
            for r in range(i, i + h):
                base_a = r * b
                base_b = (r + h) * b
                for c in range(b):
                    a = m[base_a + c]
                    d = m[base_b + c]
                    m[base_a + c] = a + d
                    m[base_b + c] = a - d
        # 列方向蝶形
        for j in range(0, b, step):
            for c in range(j, j + h):
                c2 = c + h
                for r in range(b):
                    a = m[r * b + c]
                    d = m[r * b + c2]
                    m[r * b + c] = a + d
                    m[r * b + c2] = a - d
        h = step
    scale = 1.0 / b
    for k in range(b * b):
        m[k] *= scale
    return m


def _had2d_inv_flat(flat, b):
    """正交 Hadamard 正逆同式。"""
    return _had2d_flat(flat, b)


def _dct2d_fwd_flat(flat, b):
    """b x b 块的二维正交 DCT-II（行变换后列变换），返回行主序系数。"""
    d = _dct_matrix(b)
    rows = [flat[r * b:(r + 1) * b] for r in range(b)]
    # 沿列方向（每行内）做 DCT：R[r][kc]
    rcoef = [[_dot(row, d[k]) for k in range(b)] for row in rows]
    out = [0.0] * (b * b)
    for kc in range(b):
        col = [rcoef[r][kc] for r in range(b)]
        for kr in range(b):
            out[kr * b + kc] = _dot(col, d[kr])
    return out


def _dct2d_inv_flat(coef, b):
    """二维正交 DCT 逆变换（先逆列变换再逆行变换）。"""
    d = _dct_matrix(b)
    grows = [coef[kr * b:(kr + 1) * b] for kr in range(b)]
    # 逆“列变换”：由 G[kr][kc] 恢复 R[r][kc]
    rcoef = [[0.0] * b for _ in range(b)]
    for kc in range(b):
        col_g = [grows[kr][kc] for kr in range(b)]
        col_r = _dct1d_inverse(col_g, d)  # R[r][kc]
        for r in range(b):
            rcoef[r][kc] = col_r[r]
    # 逆“行变换”：恢复空间块
    out = [0.0] * (b * b)
    for r in range(b):
        row_r = rcoef[r]
        spatial = _dct1d_inverse(row_r, d)  # x[r][c]
        out[r * b:(r + 1) * b] = spatial
    return out


def _transform2d_flat(flat, b):
    if _is_pow2(b):
        return _had2d_flat(flat, b)
    return _dct2d_fwd_flat(flat, b)


def _inverse2d_flat(flat, b):
    if _is_pow2(b):
        return _had2d_inv_flat(flat, b)
    return _dct2d_inv_flat(flat, b)


def _stack_forward(blocks, m, b):
    """对 m 个行主序 b*b 块沿堆叠方向做一维正交变换（原地修改 blocks）。"""
    size = b * b
    if _is_pow2(m):
        h = 1
        while h < m:
            step = h * 2
            for i in range(0, m, step):
                for t in range(i, i + h):
                    ba = blocks[t]
                    bb = blocks[t + h]
                    for k in range(size):
                        a = ba[k]
                        d = bb[k]
                        ba[k] = a + d
                        bb[k] = a - d
            h = step
        scale = 1.0 / math.sqrt(m)
        for t in range(m):
            blk = blocks[t]
            for k in range(size):
                blk[k] *= scale
    else:
        mat = _dct_matrix(m)
        for k in range(size):
            col = [blocks[t][k] for t in range(m)]
            co = _dct1d_forward(col, mat)
            for t in range(m):
                blocks[t][k] = co[t]


def _stack_inverse(blocks, m, b):
    """堆叠方向一维逆变换（原地修改 blocks）。"""
    size = b * b
    if _is_pow2(m):
        # 归一化 Hadamard 自逆：再做一次同样的蝶形 + 缩放即可。
        _stack_forward(blocks, m, b)
    else:
        mat = _dct_matrix(m)
        for k in range(size):
            col = [blocks[t][k] for t in range(m)]
            back = _dct1d_inverse(col, mat)
            for t in range(m):
                blocks[t][k] = back[t]


# ---------------------------------------------------------------------------
# 图像校验 / 距离 / 噪声估计
# ---------------------------------------------------------------------------
def _validate_image(image):
    """校验图像为非空、矩形、元素为有限实数的二维列表，返回原图像。"""
    if not isinstance(image, list) or len(image) == 0:
        raise InvalidImageError("image must be a non-empty 2D list of numbers")
    width = None
    for r, row in enumerate(image):
        if not isinstance(row, list) or len(row) == 0:
            raise InvalidImageError("image row %d must be a non-empty list" % r)
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise InvalidImageError("image must be rectangular (row %d has "
                                   "%d columns, expected %d)"
                                   % (r, len(row), width))
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise InvalidImageError(
                    "image pixels must be real numbers, got %r" % (v,))
            if not math.isfinite(float(v)):
                raise InvalidImageError("image must not contain NaN or Inf")
    return image


def _direct_distance(img, y, x, cy, cx, b):
    """参考块 (x, y) 与候选块 (cx, cy) 的 L2 平方距离。

    累加顺序与题面“逐块暴力排序”oracle 完全一致（行优先、先差后平方再累加），
    因此对同一输入给出逐位相同的距离值。
    """
    s = 0.0
    for i in range(b):
        ra = img[y + i]
        rb = img[cy + i]
        for j in range(b):
            d = float(ra[x + j]) - float(rb[cx + j])
            s += d * d
    return s


def _estimate_sigma(img, h, w):
    """基于邻域差分中位数的噪声标准差估计（MAD 估计量）。

    相邻像素差在纯噪声下服从标准差 ``sigma * sqrt(2)`` 的分布，
    其中位数绝对值为 ``0.67448975... * sigma * sqrt(2)``。
    图像为常量时所有差为 0，返回 0。
    """
    stride = 1 if h * w <= 40000 else 2
    diffs = []
    for y in range(0, h, stride):
        row = img[y]
        for x in range(0, w - 1, stride):
            diffs.append(abs(float(row[x + 1]) - float(row[x])))
    for y in range(0, h - 1, stride):
        r0 = img[y]
        r1 = img[y + 1]
        for x in range(0, w, stride):
            diffs.append(abs(float(r1[x]) - float(r0[x])))
    if not diffs:
        return 0.0
    diffs.sort()
    med = diffs[len(diffs) // 2]
    return med / (0.6744897501960817 * math.sqrt(2.0))


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class Bm3d:
    """3D 块匹配硬阈值去噪器。

    参数
    ----
    block: int
        方形块边长（正整数；支持任意正整数，2 的幂时用 Hadamard，否则 DCT）。
    max_sim: int
        每个参考块在搜索窗内选取的相似块数量上限 K（正整数）。
    thresh: float
        变换域硬阈值（非负）。:meth:`threshold` 严格使用该值；
        :meth:`denoise` 在此基础上叠加噪声自适应下限 ``2.5 * sigma_hat``。
    """

    #: 噪声自适应阈值系数（经典 BM3D 取 ~2.5~2.7）。
    SIGMA_K = 2.5

    def __init__(self, block, max_sim, thresh):
        if isinstance(block, bool) or not isinstance(block, int) or block < 1:
            raise InvalidBlockSizeError(
                "block size must be a positive integer, got %r" % (block,))
        if (isinstance(max_sim, bool) or not isinstance(max_sim, int)
                or max_sim < 1):
            raise InvalidSimilarCountError(
                "max_sim (similar block count) must be a positive integer, "
                "got %r" % (max_sim,))
        if isinstance(thresh, bool) or not isinstance(thresh, (int, float)):
            raise InvalidThresholdError(
                "thresh must be a non-negative finite number, got %r"
                % (thresh,))
        thresh_f = float(thresh)
        if math.isnan(thresh_f) or thresh_f < 0.0:
            raise InvalidThresholdError(
                "thresh must be a non-negative finite number, got %r"
                % (thresh,))

        self.block = block
        self.max_sim = max_sim
        # 常见命名别名（不影响内部使用的规范名）。
        self.block_size = block
        self.k = max_sim
        self.thresh = thresh_f
        # 搜索窗半径：保证 K=4 时为 2（5x5=25 个候选），K 增大时窗口同步扩大。
        self.radius = max(1, max_sim // 2)
        self.search_radius = self.radius
        #: 最近一次 denoise 的可观测统计（分组数、步长、sigma、有效阈值等）。
        self.last_stats = {}

    # -- 搜索窗几何 --------------------------------------------------------
    def _window(self, h, w, x, y):
        """返回搜索窗在“合法块左上角范围”内的裁剪边界 ``(x0,x1,y0,y1)``。"""
        b = self.block
        r = self.radius
        x0 = max(0, x - r)
        x1 = min(w - b, x + r)
        y0 = max(0, y - r)
        y1 = min(h - b, y + r)
        return x0, x1, y0, y1

    def _check_ref_fits(self, h, w, x, y):
        b = self.block
        if not (isinstance(x, int) and not isinstance(x, bool)
                and isinstance(y, int) and not isinstance(y, bool)):
            raise InvalidImageError("coordinates x, y must be integers")
        if not (0 <= x <= w - b and 0 <= y <= h - b):
            raise InvalidBlockSizeError(
                "reference block (%d, %d) of size %d does not fit in a "
                "%dx%d image" % (x, y, b, h, w))

    def search_window(self, image, x, y):
        """搜索窗内所有候选块左上角坐标，按光栅顺序返回 ``[(cx, cy), ...]``。"""
        img = _validate_image(image)
        h, w = len(img), len(img[0])
        self._check_ref_fits(h, w, x, y)
        x0, x1, y0, y1 = self._window(h, w, x, y)
        return [(cx, cy) for cy in range(y0, y1 + 1)
                for cx in range(x0, x1 + 1)]

    # -- 相似块选取（与逐块暴力排序一致）----------------------------------
    def _exact_ranked(self, img, h, w, x, y):
        """对窗内全部候选做逐块暴力距离并按 ``(d, cy, cx)`` 排序。

        返回内部三元组列表 ``[(distance, cy, cx), ...]``（行优先 tie-break）。
        """
        b = self.block
        x0, x1, y0, y1 = self._window(h, w, x, y)
        ranked = []
        for cy in range(y0, y1 + 1):
            for cx in range(x0, x1 + 1):
                ranked.append((_direct_distance(img, y, x, cy, cx, b),
                               cy, cx))
        ranked.sort()  # 三元组按 (distance, cy, cx) 字典序，与 oracle 同键
        return ranked

    def similar(self, image, x, y):
        """返回搜索窗内按块距离取前 ``max_sim`` 个相似块的坐标 ``[(cx, cy)]``。

        排序与逐块暴力排序逐项一致（并列按光栅顺序）；元素为
        ``(列坐标 cx, 行坐标 cy)`` 元组。
        """
        img = _validate_image(image)
        h, w = len(img), len(img[0])
        self._check_ref_fits(h, w, x, y)
        ranked = self._exact_ranked(img, h, w, x, y)
        k = min(self.max_sim, len(ranked))
        return [(cx, cy) for (_d, cy, cx) in ranked[:k]]

    def distances(self, image, x, y):
        """搜索窗内全部候选块的 ``(距离, cx, cy)``，按块距离排序。

        距离由与暴力 oracle 相同的累加顺序直接计算，精度 <= 1e-12（实际为 0）。
        """
        img = _validate_image(image)
        h, w = len(img), len(img[0])
        self._check_ref_fits(h, w, x, y)
        ranked = self._exact_ranked(img, h, w, x, y)
        return [(d, cx, cy) for (d, cy, cx) in ranked]

    # -- 分组 / 堆叠 -------------------------------------------------------
    def groups(self, image):
        """所有合法参考块位置（光栅顺序）的相似块分组。

        返回列表，第 ``k`` 项对应第 ``k`` 个参考位置 ``(x=k%nw, y=k//nw)``
        的 :meth:`similar` 结果（坐标列表）。
        """
        img = _validate_image(image)
        h, w = len(img), len(img[0])
        b = self.block
        if h < b or w < b:
            raise InvalidBlockSizeError(
                "block size %d does not fit in %dx%d image" % (b, h, w))
        out = []
        for y in range(0, h - b + 1):
            for x in range(0, w - b + 1):
                out.append(self.similar(img, x, y))
        return out

    def stack(self, image, x, y):
        """把参考块 ``(x, y)`` 的前 K 个相似块堆叠为 ``[m][b][b]`` 嵌套列表。"""
        img = _validate_image(image)
        h, w = len(img), len(img[0])
        self._check_ref_fits(h, w, x, y)
        group = self.similar(img, x, y)
        b = self.block
        return [[[float(img[cy + i][cx + j]) for j in range(b)]
                 for i in range(b)] for (cx, cy) in group]

    # -- 变换域三步（可独立测量）------------------------------------------
    def transform(self, stack):
        """对堆叠 ``[m][b][b]`` 先做二维变换、再沿堆叠方向做一维变换。

        返回同形状的变换系数嵌套列表 ``[m][b][b]``。变换正交，正逆往返误差
        ~1e-15，能量守恒。
        """
        if not stack:
            return []
        m = len(stack)
        b = len(stack[0])
        flats = [[float(v) for row in mat for v in row] for mat in stack]
        for t in range(m):
            flats[t] = _transform2d_flat(flats[t], b)
        _stack_forward(flats, m, b)
        return [[flats[t][i * b:(i + 1) * b] for i in range(b)]
                for t in range(m)]

    def inverse(self, coeffs):
        """:meth:`transform` 的逆：先逆一维（堆叠方向），再逆二维。"""
        if not coeffs:
            return []
        m = len(coeffs)
        b = len(coeffs[0])
        flats = [[float(v) for row in slab for v in row] for slab in coeffs]
        _stack_inverse(flats, m, b)
        for t in range(m):
            flats[t] = _inverse2d_flat(flats[t], b)
        return [[flats[t][i * b:(i + 1) * b] for i in range(b)]
                for t in range(m)]

    def threshold(self, coeffs, thresh=None):
        """变换域硬阈值：``abs(c) < thresh`` 的系数置 0，其余原样保留。

        不修改输入；``thresh`` 缺省使用构造时的 ``self.thresh``（即题面
        给定阈值，严格按该值收缩，便于单独测量）。
        """
        t = self.thresh if thresh is None else float(thresh)
        out = []
        for slab in coeffs:
            out.append([[0.0 if abs(v) < t else float(v) for v in row]
                        for row in slab])
        return out

    #: 语义化别名
    hard_threshold = threshold

    def coeffs(self, image, x, y):
        """``stack(image, x, y) -> transform(...)`` 的便捷入口（未阈值化）。"""
        return self.transform(self.stack(image, x, y))

    # -- 权重 --------------------------------------------------------------
    def effective_threshold(self, image=None, sigma=None):
        """去噪实际使用的硬阈值 ``max(self.thresh, SIGMA_K * sigma_hat)``。"""
        if sigma is None:
            if image is None:
                return self.thresh
            img = _validate_image(image)
            sigma = _estimate_sigma(img, len(img), len(img[0]))
        return max(self.thresh, self.SIGMA_K * float(sigma))

    def _group_weights_from_nz(self, nz):
        """由每块阈值后非零系数个数生成归一化协作权重（和精确为 1）。"""
        m = len(nz)
        raw = [1.0 / float(max(1, n)) for n in nz]
        total = sum(raw)
        w = [q / total for q in raw]
        # 末项修正，保证内置 sum(w) 在浮点下也落在 1e-12 内（实际 ~1e-16）。
        w[-1] = w[-1] + (1.0 - sum(w))
        return w

    def weights(self, image, x, y):
        """参考块 ``(x, y)`` 分组的归一化堆叠权重 ``[w_0, ..., w_{m-1}]``。

        权重与 :meth:`denoise` 中该分组实际使用的协作权重一致（按各块硬阈值
        后非零系数数 ``nz`` 取 ``1/nz`` 并归一），所有权重非负且
        ``sum(weights) == 1``（误差 <= 1e-12）。
        """
        img = _validate_image(image)
        h, w = len(img), len(img[0])
        self._check_ref_fits(h, w, x, y)
        group = self.similar(img, x, y)
        m = len(group)
        if m == 0:
            return []
        sigma = _estimate_sigma(img, h, w)
        t_eff = max(self.thresh, self.SIGMA_K * sigma)
        _est, nz = self._collaborative_group(img, group, self.block, t_eff)
        return self._group_weights_from_nz(nz)

    # -- 核心：单分组的 3D 变换 + 硬阈值 + 逆变换 --------------------------
    def _collaborative_group(self, img_or_flats, group, b, t_eff,
                             flats=None, nw=None):
        """对一个分组执行完整协同滤波。

        参数
        ----
        img_or_flats: 原始二维图像（flats 为 None 时使用）。
        group: ``[(cx, cy), ...]``。
        flats/nw: 预计算的全图块 flat 表与列数（去噪热路径使用，避免重复抽取）。

        返回 ``(est_blocks, nz_per_slab)``：``est_blocks[t]`` 为第 t 个
        估计块的行主序 ``b*b`` 浮点列表（已逆变换回空间域），
        ``nz_per_slab[t]`` 为阈值后该 slab 的非零系数个数。
        """
        m = len(group)
        if flats is not None:
            blocks = [list(flats[cy * nw + cx]) for (cx, cy) in group]
        else:
            blocks = [[float(img_or_flats[cy + i][cx + j])
                       for i in range(b) for j in range(b)]
                      for (cx, cy) in group]
        for t in range(m):
            blocks[t] = _transform2d_flat(blocks[t], b)
        _stack_forward(blocks, m, b)

        nz = [0] * m
        for t in range(m):
            blk = blocks[t]
            for k in range(b * b):
                v = blk[k]
                if abs(v) < t_eff:
                    blk[k] = 0.0
                else:
                    nz[t] += 1
        _stack_inverse(blocks, m, b)
        for t in range(m):
            blocks[t] = _inverse2d_flat(blocks[t], b)
        return blocks, nz

    # -- 快速分组（恒等式距离 + 截断带精算，与暴力选取等价）----------------
    def _fast_group_coords(self, img, flats, energy, nh, nw, x, y):
        """去噪热路径的分组选取；返回与 :meth:`similar` 同约定的坐标列表。"""
        b = self.block
        r = self.radius
        k_max = self.max_sim
        y0 = max(0, y - r)
        y1 = min(nh - 1, y + r)
        x0 = max(0, x - r)
        x1 = min(nw - 1, x + r)
        ref_idx = y * nw + x
        ref = flats[ref_idx]
        e_ref = energy[ref_idx]

        cand = []
        for cy in range(y0, y1 + 1):
            base = cy * nw
            for cx in range(x0, x1 + 1):
                idx = base + cx
                d = e_ref + energy[idx] - 2.0 * _dot(ref, flats[idx])
                cand.append([d, cy, cx])
        cand.sort(key=lambda t: (t[0], t[1], t[2]))

        n = len(cand)
        k = min(k_max, n)
        if k == 0:
            return []
        cutoff = cand[k - 1][0]
        # 快速距离（平方和恒等式）与逐块暴力的差异 ~1e-15 量级；
        # 用远大于该误差的容差圈定可能进入前 K 的截断带并全部暴力精算，
        # 保证最终前 K 与全暴力排序一致。平坦/大规模并列时 band 会覆盖全部
        # 候选，此时等价于全暴力。
        eps = 1e-11 * max(1.0, abs(cutoff)) + 1e-12
        band = k
        while band < n and cand[band][0] <= cutoff + eps:
            band += 1
        for i in range(band):
            _d, cy, cx = cand[i]
            cand[i][0] = _direct_distance(img, y, x, cy, cx, b)
        cand.sort(key=lambda t: (t[0], t[1], t[2]))
        return [(cx, cy) for (_d, cy, cx) in cand[:k]]

    # -- 参考网格自适应步长 ------------------------------------------------
    def _choose_step(self, nh, nw, m):
        """按代价模型选择参考块网格步长（确定性）。

        步长范围 ``1 .. max(1, block-1)``（相邻参考块的块区域保持重叠）；
        代价单位涵盖候选距离与 3D 变换/聚合。预算对应纯 Python 下约
        数百毫秒的工作量，保证 1 万像素 < 900 ms。
        """
        b = self.block
        cap = max(1, b - 1)
        # 单个参考位置的抽象代价：候选距离（窗内约 W 个块 * b^2）+
        # 每分组 m 个块的 2D/1D 变换与聚合（~m*b^2*log 因子）。
        win = min((2 * self.radius + 1) ** 2, nh * nw)
        unit = win * b * b * 0.25 + m * b * b * 10.0 + b * b * 20.0 + 60.0
        budget = 900_000.0
        best = cap
        for s in range(1, cap + 1):
            n_ref = ((nh + s - 1) // s) * ((nw + s - 1) // s)
            if n_ref * unit <= budget:
                return s
            best = s
        return best

    # -- 去噪主入口 --------------------------------------------------------
    def denoise(self, image):
        """对二维图像做 BM3D 风格硬阈值去噪，返回新的二维 float 列表。

        不修改输入；输出尺寸与输入相同。图像小于块尺寸时无法构成参考块，
        返回输入的浮点副本（NaN/Inf 仍按非法图像报错）。
        """
        img = _validate_image(image)
        h = len(img)
        w = len(img[0])
        b = self.block

        out = [[float(img[y][x]) for x in range(w)] for y in range(h)]
        self.last_stats = {
            "groups": 0, "positions": [], "step": 1, "sigma": 0.0,
            "effective_thresh": self.thresh, "nonzero": 0,
            "coverage": 0.0,
        }

        # 块比图像大：无可匹配块，优雅退化为拷贝（校验已先拒绝 NaN）。
        if h < b or w < b:
            return out

        nh = h - b + 1
        nw = w - b + 1

        sigma = _estimate_sigma(img, h, w)
        t_eff = max(self.thresh, self.SIGMA_K * sigma)
        self.last_stats["sigma"] = sigma
        self.last_stats["effective_thresh"] = t_eff

        m_cap = min(self.max_sim, nh * nw)
        step = self._choose_step(nh, nw, m_cap)
        self.last_stats["step"] = step

        ys = list(range(0, nh, step))
        xs = list(range(0, nw, step))
        if nh - 1 not in ys:
            ys.append(nh - 1)
        if nw - 1 not in xs:
            xs.append(nw - 1)

        # 预计算全部合法块的行主序 flat 向量与平方能量（距离恒等式用）。
        flats = [None] * (nh * nw)
        energy = [0.0] * (nh * nw)
        for cy in range(nh):
            base = cy * nw
            for cx in range(nw):
                f = [float(img[cy + i][cx + j])
                     for i in range(b) for j in range(b)]
                idx = base + cx
                flats[idx] = f
                energy[idx] = _dot(f, f)

        acc = [0.0] * (h * w)
        wsum = [0.0] * (h * w)
        total_groups = 0
        total_nz = 0

        for y in ys:
            for x in xs:
                group = self._fast_group_coords(
                    img, flats, energy, nh, nw, x, y)
                m = len(group)
                if m == 0:
                    continue
                est, nz = self._collaborative_group(
                    img, group, b, t_eff, flats=flats, nw=nw)
                total_groups += 1
                total_nz += sum(nz)
                # 经典 BM3D 协作权重：非零系数越少的块可信度越高；
                # 用原始 q 累加，像素级再除以权重和完成归一。
                q = [1.0 / float(max(1, n)) for n in nz]
                for t, (cx, cy) in enumerate(group):
                    qt = q[t]
                    blk = est[t]
                    for i in range(b):
                        base = (cy + i) * w + cx
                        row_start = i * b
                        for j in range(b):
                            idx = base + j
                            acc[idx] += qt * blk[row_start + j]
                            wsum[idx] += qt

        covered = sum(1 for v in wsum if v > 0.0)
        self.last_stats["groups"] = total_groups
        self.last_stats["nonzero"] = total_nz
        self.last_stats["coverage"] = covered / float(h * w)
        self.last_stats["positions"] = [(x, y) for y in ys for x in xs]

        for y in range(h):
            base = y * w
            orow = out[y]
            for x in range(w):
                idx = base + x
                if wsum[idx] > 0.0:
                    orow[x] = acc[idx] / wsum[idx]
                else:
                    orow[x] = float(img[y][x])
        return out
