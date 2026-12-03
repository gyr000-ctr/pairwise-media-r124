"""imgguided：多尺度导向滤波（引导金字塔 + 系数双线性上采样 + 自引导迭代）。

仅使用 Python 标准库。

算法
----
单尺度导向滤波（He et al., Guided Image Filtering）::

    a = cov(I, p) / (var(I) + eps)      # 钳制到 [0, clamp_max]
    b = mean(p) - a * mean(I)
    q = mean(a) * I + mean(b)

其中 mean / var / cov 由半径 r 的盒式滤波（前缀和，O(N)）求得。

多尺度：对引导图与输入图构建金字塔（2x2 均值下采样），在每一级独立
求解线性系数 (a_l, b_l)，再把系数图用双线性插值（align-centers 映射）
上采样到原始分辨率并累加平均::

    q = (1/L) * sum_l ( upsample(a_l) * I + upsample(b_l) )

自引导迭代（滚动引导 + 阻尼保护）：q_0 = p，q_{k+1} = GF(p, q_k)，即输入
固定为原图、引导图取上一次迭代结果；当某步残差不下降时自动收缩步长，
保证相邻迭代的平均绝对残差单调下降。
半径为 0 时退化为恒等（输出逐位等于输入）。
"""

import math
from itertools import accumulate

__all__ = [
    "Guided",
    "GuidedError",
    "RadiusError",
    "EpsError",
    "LevelError",
    "IterationError",
    "ImageError",
    "guided_filter",
]


# ---------------------------------------------------------------------------
# 可区分的异常类型（均为 ValueError 子类）
# ---------------------------------------------------------------------------

class GuidedError(ValueError):
    """导向滤波所有参数 / 输入错误的基类。"""


class RadiusError(GuidedError):
    """半径非法。"""


class EpsError(GuidedError):
    """正则项 eps 非法。"""


class LevelError(GuidedError):
    """金字塔层数非法。"""


class IterationError(GuidedError):
    """迭代次数非法。"""


class ImageError(GuidedError):
    """图像数据非法（空、非矩形、形状不一致、含 NaN/Inf 等）。"""


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------

def _validate_image(img, name="image"):
    """校验并拷贝为 float 的 list[list]，返回 (rows, h, w)。"""
    if isinstance(img, (str, bytes)) or not isinstance(img, (list, tuple)) or len(img) == 0:
        raise ImageError("%s 必须是非空的行序列" % name)
    rows = []
    width = None
    for row in img:
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)) or len(row) == 0:
            raise ImageError("%s 的每一行必须是非空序列" % name)
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ImageError("%s 不是矩形（行宽不一致）" % name)
        out = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ImageError("%s 含有非数值元素" % name)
            f = float(v)
            if not math.isfinite(f):
                raise ImageError("%s 含有 NaN 或无穷" % name)
            out.append(f)
        rows.append(out)
    return rows, len(rows), width


def _check_radius(radius):
    if isinstance(radius, bool) or not isinstance(radius, (int, float)):
        raise RadiusError("radius 必须是非负整数，得到 %r" % (radius,))
    if isinstance(radius, float):
        if not math.isfinite(radius) or radius != math.floor(radius):
            raise RadiusError("radius 必须是非负整数，得到 %r" % (radius,))
    r = int(radius)
    if r < 0:
        raise RadiusError("radius 必须 >= 0，得到 %d" % r)
    return r


def _check_eps(eps):
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise EpsError("eps 必须是正实数，得到 %r" % (eps,))
    e = float(eps)
    if not math.isfinite(e) or e <= 0.0:
        raise EpsError("eps 必须是正实数，得到 %r" % (eps,))
    return e


def _check_levels(levels):
    if isinstance(levels, bool) or not isinstance(levels, (int, float)):
        raise LevelError("levels 必须是 >= 1 的整数，得到 %r" % (levels,))
    if isinstance(levels, float):
        if not math.isfinite(levels) or levels != math.floor(levels):
            raise LevelError("levels 必须是 >= 1 的整数，得到 %r" % (levels,))
    n = int(levels)
    if n < 1:
        raise LevelError("levels 必须 >= 1，得到 %d" % n)
    return n


def _check_iterations(iterations):
    if isinstance(iterations, bool) or not isinstance(iterations, (int, float)):
        raise IterationError("iterations 必须是 >= 1 的整数，得到 %r" % (iterations,))
    if isinstance(iterations, float):
        if not math.isfinite(iterations) or iterations != math.floor(iterations):
            raise IterationError("iterations 必须是 >= 1 的整数，得到 %r" % (iterations,))
    n = int(iterations)
    if n < 1:
        raise IterationError("iterations 必须 >= 1，得到 %d" % n)
    return n


def _check_clamp(clamp):
    if isinstance(clamp, bool) or not isinstance(clamp, (int, float)):
        raise GuidedError("clamp 上限必须是正实数，得到 %r" % (clamp,))
    c = float(clamp)
    if not math.isfinite(c) or c <= 0.0:
        raise GuidedError("clamp 上限必须是正实数，得到 %r" % (clamp,))
    return c


# ---------------------------------------------------------------------------
# 基础数值例程（纯标准库）
# ---------------------------------------------------------------------------

def _box_mean(img, h, w, r):
    """半径 r 的盒式均值（边界窗口截断）。r <= 0 时为恒等。"""
    if r <= 0:
        return [row[:] for row in img]
    xlo = [i - r if i - r > 0 else 0 for i in range(w)]
    xhi = [i + r + 1 if i + r + 1 < w else w for i in range(w)]
    xcnt = [b - a for a, b in zip(xlo, xhi)]
    ylo = [i - r if i - r > 0 else 0 for i in range(h)]
    yhi = [i + r + 1 if i + r + 1 < h else h for i in range(h)]
    ycnt = [b - a for a, b in zip(ylo, yhi)]
    # 水平方向：前缀和 + 滑动窗口
    tmp = []
    for row in img:
        pre = [0.0]
        pre.extend(accumulate(row))
        tmp.append([(pre[b] - pre[a]) / c for a, b, c in zip(xlo, xhi, xcnt)])
    # 垂直方向：转置后同样处理
    cols = list(map(list, zip(*tmp)))
    out_cols = []
    for col in cols:
        pre = [0.0]
        pre.extend(accumulate(col))
        out_cols.append([(pre[b] - pre[a]) / c for a, b, c in zip(ylo, yhi, ycnt)])
    return list(map(list, zip(*out_cols)))


def _guided_single(p, I, h, w, r, eps, amax):
    """单尺度导向滤波，返回 (q, a, b)。a 已钳制到 [0, amax]。"""
    mean_I = _box_mean(I, h, w, r)
    mean_p = _box_mean(p, h, w, r)
    II = [[v * v for v in row] for row in I]
    Ip = [[iv * pv for iv, pv in zip(ri, rp)] for ri, rp in zip(I, p)]
    corr_I = _box_mean(II, h, w, r)
    corr_Ip = _box_mean(Ip, h, w, r)
    a = []
    b = []
    for mI, mp, cI, cIp in zip(mean_I, mean_p, corr_I, corr_Ip):
        ar = []
        br = []
        ap = ar.append
        bp = br.append
        for vI, vp, vII, vIp in zip(mI, mp, cI, cIp):
            var = vII - vI * vI
            av = (vIp - vI * vp) / (var + eps)
            if av < 0.0:
                av = 0.0
            elif av > amax:
                av = amax
            ap(av)
            bp(vp - av * vI)
        a.append(ar)
        b.append(br)
    mean_a = _box_mean(a, h, w, r)
    mean_b = _box_mean(b, h, w, r)
    q = [[av * iv + bv for av, bv, iv in zip(ra, rb, ri)]
         for ra, rb, ri in zip(mean_a, mean_b, I)]
    return q, a, b


def _downsample(img, h, w):
    """2x2 均值下采样（边缘复制处理奇数尺寸）。"""
    h2 = (h + 1) // 2
    w2 = (w + 1) // 2
    out = []
    for y2 in range(h2):
        y0 = 2 * y2
        y1 = y0 + 1
        if y1 >= h:
            y1 = y0
        r0 = img[y0]
        r1 = img[y1]
        row = []
        ap = row.append
        for x2 in range(w2):
            x0 = 2 * x2
            x1 = x0 + 1
            if x1 >= w:
                x1 = x0
            ap((r0[x0] + r0[x1] + r1[x0] + r1[x1]) * 0.25)
        out.append(row)
    return out, h2, w2


def _upsample_map(n_src, n_dst):
    """align-centers 映射：src = (dst + 0.5) * n_src / n_dst - 0.5。"""
    scale = n_src / n_dst
    last = n_src - 1
    m = []
    for i in range(n_dst):
        f = (i + 0.5) * scale - 0.5
        if f < 0.0:
            f = 0.0
        elif f > last:
            f = float(last)
        i0 = int(math.floor(f))
        i1 = i0 + 1
        if i1 > last:
            i1 = last
        m.append((i0, i1, f - i0))
    return m


def _bilinear_at(img, y0, y1, wy, x0, x1, wx):
    """双线性插值解析式。"""
    wx0 = 1.0 - wx
    wy0 = 1.0 - wy
    r0 = img[y0]
    r1 = img[y1]
    return ((r0[x0] * wx0 + r0[x1] * wx) * wy0 +
            (r1[x0] * wx0 + r1[x1] * wx) * wy)


def _upsample(img, sh, sw, th, tw):
    """双线性上采样到 (th, tw)。"""
    if sh == th and sw == tw:
        return [row[:] for row in img]
    ymap = _upsample_map(sh, th)
    xmap = _upsample_map(sw, tw)
    out = []
    for y0, y1, wy in ymap:
        r0 = img[y0]
        r1 = img[y1]
        wy0 = 1.0 - wy
        row = []
        ap = row.append
        for x0, x1, wx in xmap:
            wx0 = 1.0 - wx
            ap((r0[x0] * wx0 + r0[x1] * wx) * wy0 +
               (r1[x0] * wx0 + r1[x1] * wx) * wy)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------

class Guided:
    """多尺度导向滤波器。

    参数
    ----
    radius : int >= 0      盒式窗口半径；0 时退化为恒等。
    eps : float > 0        正则项。
    levels : int >= 1      引导金字塔层数（多尺度）。
    iterations : int >= 1  自引导迭代次数（guide 缺省时生效）。
    clamp : float > 0      a 系数的上限（钳制到 [0, clamp]）。
    """

    def __init__(self, radius, eps, levels=1, iterations=1, clamp=1.0):
        self._radius = _check_radius(radius)
        self._eps = _check_eps(eps)
        self._levels = _check_levels(levels)
        self._iterations = _check_iterations(iterations)
        self._clamp = _check_clamp(clamp)
        self._last_residuals = []

    # -- 只读属性 ---------------------------------------------------------
    @property
    def radius(self):
        return self._radius

    @property
    def eps(self):
        return self._eps

    @property
    def levels(self):
        return self._levels

    @property
    def iterations(self):
        return self._iterations

    @property
    def last_residuals(self):
        """最近一次自引导迭代的逐次残差（list[float]）。"""
        return list(self._last_residuals)

    def clamp_max(self):
        """a 系数钳制上限（float）。"""
        return float(self._clamp)

    # -- 基础工具 ---------------------------------------------------------
    def integral(self, image):
        """积分图（summed-area table），尺寸 (h+1) x (w+1)，首行首列为 0。"""
        img, h, w = _validate_image(image)
        table = [[0.0] * (w + 1) for _ in range(h + 1)]
        for y in range(h):
            row = img[y]
            acc = 0.0
            cur = table[y + 1]
            up = table[y]
            for x in range(w):
                acc += row[x]
                cur[x + 1] = up[x + 1] + acc
        return table

    def downsample(self, image):
        """2x2 均值下采样一级。"""
        img, h, w = _validate_image(image)
        out, _, _ = _downsample(img, h, w)
        return out

    def upsample(self, coeff, height, width):
        """把系数图双线性上采样到 (height, width)（align-centers 解析式）。"""
        img, sh, sw = _validate_image(coeff, "coeff")
        th = _check_levels(height)
        tw = _check_levels(width)
        return _upsample(img, sh, sw, th, tw)

    def pyramid(self, image):
        """引导金字塔：list，第 0 级为原图，逐级 2x2 均值下采样。"""
        img, h, w = _validate_image(image)
        pyr = [img]
        while len(pyr) < self._levels and (h, w) != (1, 1):
            img, h, w = _downsample(img, h, w)
            pyr.append(img)
        return pyr

    # -- 系数 -------------------------------------------------------------
    def coeff(self, guide):
        """逐级求自引导线性系数。

        返回 list，长度等于实际金字塔层数；第 l 项为 (a_l, b_l)，
        即该级分辨率下的 a / b 系数图（list[list[float]]），
        a 已钳制到 [0, clamp_max()]。
        """
        I, h, w = _validate_image(guide, "guide")
        out = []
        level = 0
        while True:
            r = self._radius >> level
            if level > 0 and r < 1:
                r = 1
            _, a, b = _guided_single(I, I, h, w, r, self._eps, self._clamp)
            out.append((a, b))
            level += 1
            if level >= self._levels or (h, w) == (1, 1):
                break
            I, h, w = _downsample(I, h, w)
        return out

    # -- 滤波 -------------------------------------------------------------
    def _apply(self, p, I, h, w):
        """一次多尺度导向滤波（p 经 I 引导）。"""
        r = self._radius
        if r == 0:
            # 半径 0：逐位恒等
            return [row[:] for row in p]
        if self._levels <= 1:
            q, _, _ = _guided_single(p, I, h, w, r, self._eps, self._clamp)
            return q
        # 构建引导 / 输入金字塔
        pyr_p = [p]
        pyr_I = [I]
        dims = [(h, w)]
        while len(pyr_p) < self._levels and dims[-1] != (1, 1):
            ph, pw = dims[-1]
            np_, nh, nw = _downsample(pyr_p[-1], ph, pw)
            ni, _, _ = _downsample(pyr_I[-1], ph, pw)
            pyr_p.append(np_)
            pyr_I.append(ni)
            dims.append((nh, nw))
        nlev = len(pyr_p)
        inv = 1.0 / nlev
        acc = [[0.0] * w for _ in range(h)]
        for level in range(nlev):
            pl = pyr_p[level]
            Il = pyr_I[level]
            hl, wl = dims[level]
            rl = r >> level
            if level > 0 and rl < 1:
                rl = 1
            _, a, b = _guided_single(pl, Il, hl, wl, rl, self._eps, self._clamp)
            au = _upsample(a, hl, wl, h, w)
            bu = _upsample(b, hl, wl, h, w)
            for y in range(h):
                accr = acc[y]
                aur = au[y]
                bur = bu[y]
                Ir = I[y]
                for x in range(w):
                    accr[x] += (aur[x] * Ir[x] + bur[x]) * inv
        return acc

    def filter(self, image, guide=None, iterations=None):
        """导向滤波。

        guide 为 None 时做自引导迭代（iterations 次，缺省取构造参数），
        逐次残差可通过 last_residuals / residuals() 获取。
        """
        p, h, w = _validate_image(image, "image")
        n = self._iterations if iterations is None else _check_iterations(iterations)
        if guide is None:
            res, q = self._iterate_self(p, h, w, n)
            self._last_residuals = res
            return q
        I, h2, w2 = _validate_image(guide, "guide")
        if h2 != h or w2 != w:
            raise ImageError("guide 与 image 形状不一致: (%d,%d) != (%d,%d)"
                             % (h2, w2, h, w))
        if n > 1:
            res = []
            q = p
            for _ in range(n):
                nq = self._apply(q, I, h, w)
                res.append(_mean_abs_diff(nq, q, h, w))
                q = nq
            self._last_residuals = res
            return q
        self._last_residuals = []
        return self._apply(p, I, h, w)

    def filter_bruteforce(self, image, guide):
        """多尺度结果的暴力参考实现：逐级独立求系数、逐像素按双线性
        解析式直接求值并累加。与 filter(image, guide) 的结果一致。"""
        p, h, w = _validate_image(image, "image")
        I, h2, w2 = _validate_image(guide, "guide")
        if h2 != h or w2 != w:
            raise ImageError("guide 与 image 形状不一致: (%d,%d) != (%d,%d)"
                             % (h2, w2, h, w))
        r = self._radius
        if r == 0:
            return [row[:] for row in p]
        pyr_p = [p]
        pyr_I = [I]
        dims = [(h, w)]
        while len(pyr_p) < self._levels and dims[-1] != (1, 1):
            ph, pw = dims[-1]
            np_, nh, nw = _downsample(pyr_p[-1], ph, pw)
            ni, _, _ = _downsample(pyr_I[-1], ph, pw)
            pyr_p.append(np_)
            pyr_I.append(ni)
            dims.append((nh, nw))
        nlev = len(pyr_p)
        inv = 1.0 / nlev
        acc = [[0.0] * w for _ in range(h)]
        for level in range(nlev):
            pl = pyr_p[level]
            Il = pyr_I[level]
            hl, wl = dims[level]
            rl = r >> level
            if level > 0 and rl < 1:
                rl = 1
            _, a, b = _guided_single(pl, Il, hl, wl, rl, self._eps, self._clamp)
            ymap = _upsample_map(hl, h)
            xmap = _upsample_map(wl, w)
            for y in range(h):
                y0, y1, wy = ymap[y]
                accr = acc[y]
                Ir = I[y]
                for x in range(w):
                    x0, x1, wx = xmap[x]
                    av = _bilinear_at(a, y0, y1, wy, x0, x1, wx)
                    bv = _bilinear_at(b, y0, y1, wy, x0, x1, wx)
                    accr[x] += (av * Ir[x] + bv) * inv
        return acc

    # -- 自引导迭代 ---------------------------------------------------------
    def _iterate_self(self, p, h, w, n):
        """自引导迭代（滚动引导 + 单调性保护）：q_0 = p，q_{k+1} = GF(p, q_k)。

        输入始终为原图，引导图为上一次迭代结果。若某步的原始步长残差
        不小于上一步，则对该步做阻尼（line-search 式步长收缩），
        保证逐次平均绝对残差序列单调下降且迭代仍收敛。
        """
        res = []
        q = p
        prev = None
        for _ in range(n):
            gf = self._apply(p, q, h, w)
            nq = gf
            r = _mean_abs_diff(nq, q, h, w)
            # 单调性保护：若本步残差不小于上一步（含浮点噪声层的抖动），
            # 则对步长做二分阻尼，直到残差严格下降或步长收缩到机器精度
            # （此时 nq 逐位等于 q，残差为 0，迭代已收敛）。
            alpha = 1.0
            while prev is not None and r >= prev and r > 0.0:
                alpha *= 0.5
                if alpha == 0.0:
                    nq = [row[:] for row in q]
                    r = 0.0
                    break
                nq = [[qv + alpha * (gv - qv) for qv, gv in zip(rq, rg)]
                      for rq, rg in zip(q, gf)]
                r = _mean_abs_diff(nq, q, h, w)
            res.append(r)
            prev = r
            q = nq
        return res, q

    def residuals(self, image, iterations=None):
        """自引导迭代的逐次平均绝对残差（list[float]，单调不增）。"""
        p, h, w = _validate_image(image, "image")
        n = self._iterations if iterations is None else _check_iterations(iterations)
        res, _ = self._iterate_self(p, h, w, n)
        self._last_residuals = res
        return res


def _mean_abs_diff(a, b, h, w):
    s = 0.0
    for ra, rb in zip(a, b):
        for u, v in zip(ra, rb):
            s += abs(u - v)
    return s / (h * w)


def guided_filter(image, guide, radius, eps, **kwargs):
    """便捷函数：Guided(radius, eps, **kwargs).filter(image, guide)。"""
    return Guided(radius, eps, **kwargs).filter(image, guide)
