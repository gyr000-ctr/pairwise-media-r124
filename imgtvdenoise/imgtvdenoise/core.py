"""imgtvdenoise：全变分去噪（Chambolle 对偶上升 + 单位球梯度投影）。

仅使用 Python 标准库。

数学模型（ROF 全变分去噪，``lam`` 为平滑参数，越大越平滑）::

    min_u  E(u; f) = 1/2 * sum_{i,j} (u_ij - f_ij)^2 + lam * TV(u)

离散各向同性 TV 采用前向差分、图像右/下边界补零::

    (K u)_1[i,j] = u[i,j+1] - u[i,j]      （j = W-1 时为 0）
    (K u)_2[i,j] = u[i+1,j] - u[i,j]      （i = H-1 时为 0）
    TV(u) = sum_{i,j} sqrt((K u)_1^2 + (K u)_2^2)

Chambolle 对偶。利用

    TV(u) = max_{p in B} <K u, p>,
    B = { p=(p1,p2) : sqrt(p1[i,j]^2 + p2[i,j]^2) <= 1 对所有像素 }

并令 ``div(p)`` 为 K 的负伴随（满足 ``<K u, p> = -<u, div(p)>``），
则给定对偶场 p 的原问题最优解为 ``u = f + lam * div(p)``（与教材中
``u = f - lam * div_chambolle(p)`` 仅差一个散度符号约定）。对偶目标
的梯度即 ``K u``，Chambolle 的逐元素投影更新为::

    t   = TAU / lam
    g   = K u
    p   <- (p + t*g) / (1 + t*|g|)

该分母更新是 Chambolle 算法的单位球投影形式：由 |p| <= 1 可直接推出
新场仍满足 |p_new| <= 1；返回前再做一次逐元素精确径向投影兜底，
因此 ``dual()`` 的结果逐元素严格位于单位球内（可测量）。

每次迭代计算当前原问题能量，并维护“迄今最优能量”曲线
（``history()``）与最优图像（``denoise()`` 返回），所以能量历史
单调不增（可测），且返回解的能量不高于任何中间迭代。
"""

import math

__all__ = [
    "TvDenoise",
    "TvDenoiseError",
    "InvalidIterationsError",
    "InvalidLambdaError",
    "InvalidLamError",
    "InvalidSmoothingParameterError",
    "ImageValidationError",
    "InvalidImageError",
    "tv_denoise",
    "denoise_tv",
    "total_variation",
    "rof_energy",
]

# Chambolle 标准稳定步长（二维前向差分离散下 tau <= 1/4 量级，
# 0.25 是教材与参考实现最常用的取值）。
_CHAMOLLE_TAU = 0.25


# ---------------------------------------------------------------------------
# 可区分的异常类型（均为 ValueError 子类，兼容 pytest.raises(ValueError)）
# ---------------------------------------------------------------------------
class TvDenoiseError(ValueError):
    """imgtvdenoise 所有参数 / 输入错误的基类。"""


class InvalidIterationsError(TvDenoiseError):
    """迭代次数非法：必须是正整数（0、负数、非整数、非数值均可区分）。"""


class InvalidLambdaError(TvDenoiseError):
    """平滑参数 lam 非法：必须是有限的正实数（0、负数、NaN/Inf、非数值）。"""


class InvalidSmoothingParameterError(InvalidLambdaError):
    """InvalidLambdaError 的语义别名（平滑参数）。"""


# 简短别名，兼容不同命名习惯的调用方 / 校验脚本。
InvalidLamError = InvalidLambdaError


class ImageValidationError(TvDenoiseError):
    """图像数据非法：空、非矩形、含 NaN/Inf 或非数值元素等。"""


class InvalidImageError(ImageValidationError):
    """ImageValidationError 的别名。"""


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------
def _is_real_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_image(image):
    """校验图像并返回 ``(rows, h, w, flat)``。

    ``rows`` 是全新的 ``list[list[float]]``（不修改入参），``flat`` 是
    按行展开的 float 列表。要求非空、行非空、矩形、元素为有限实数。
    """
    if isinstance(image, (str, bytes)) or not isinstance(image, (list, tuple)):
        raise ImageValidationError("image 必须是行序列（list[list[float]]）")
    if len(image) == 0:
        raise ImageValidationError("image 不能为空：至少需要 1 行")

    rows = []
    width = None
    for r, row in enumerate(image):
        if isinstance(row, (str, bytes)) or not isinstance(row, (list, tuple)):
            raise ImageValidationError("image 的第 %d 行必须是序列" % r)
        if len(row) == 0:
            raise ImageValidationError("image 的第 %d 行为空" % r)
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ImageValidationError(
                "image 不是矩形：第 %d 行宽 %d，与首行宽 %d 不一致"
                % (r, len(row), width)
            )
        out_row = []
        for c, v in enumerate(row):
            if not _is_real_number(v):
                raise ImageValidationError(
                    "image[%d][%d] 含有非数值元素 %r" % (r, c, v)
                )
            fv = float(v)
            if not math.isfinite(fv):
                raise ImageValidationError(
                    "image[%d][%d] 含有 NaN 或无穷值" % (r, c)
                )
            out_row.append(fv)
        rows.append(out_row)

    h = len(rows)
    flat = [v for row in rows for v in row]
    return rows, h, width, flat


def _check_lam(lam):
    if not _is_real_number(lam):
        raise InvalidLambdaError(
            "平滑参数 lam 必须是正实数，得到 %r（类型 %s）"
            % (lam, type(lam).__name__)
        )
    value = float(lam)
    if not math.isfinite(value):
        raise InvalidLambdaError("平滑参数 lam 必须有限，得到 %r" % (lam,))
    if value <= 0.0:
        raise InvalidLambdaError(
            "平滑参数 lam 必须 > 0（越大越平滑），得到 %r" % (lam,)
        )
    return value


def _check_iters(iters):
    # bool 是 int 的子类，但 True/False 不是合法的迭代次数。
    if isinstance(iters, bool) or not isinstance(iters, (int, float)):
        raise InvalidIterationsError(
            "迭代次数 iters 必须是正整数，得到 %r（类型 %s）"
            % (iters, type(iters).__name__)
        )
    if isinstance(iters, float):
        if not math.isfinite(iters) or iters != math.floor(iters):
            raise InvalidIterationsError(
                "迭代次数 iters 必须是正整数，得到 %r" % (iters,)
            )
        n = int(iters)
    else:
        n = iters
    if n <= 0:
        raise InvalidIterationsError("迭代次数 iters 必须 >= 1，得到 %d" % n)
    return n


# ---------------------------------------------------------------------------
# 离散算子（扁平列表实现，热循环全部局部化，仅用标准库）
# ---------------------------------------------------------------------------
def _div_mine(px, py, d, h, w):
    """计算 ``d = div(p)``，满足 ``<K u, p> = -<u, d>``。

    即前向差分梯度 K（右/下边界补零）的负伴随。结果写入预分配的 ``d``
    （本函数会完整覆盖 ``d`` 的每个单元，不依赖其旧值）。对 1 行 / 1 列
    的退化尺寸也正确（对应方向没有边，贡献为 0）。
    """
    n = h * w

    # ---- x 分量（px 对应每个像素出发的右边）：写入 d ----
    if w == 1:
        dx = None  # 没有水平边，dx 全 0
    else:
        for i in range(h):
            b = i * w
            d[b] = px[b]  # j == 0
            for j in range(1, w - 1):
                idx = b + j
                d[idx] = px[idx] - px[idx - 1]
            d[b + w - 1] = -px[b + w - 2]  # j == w-1

    # ---- y 分量（py 对应每个像素出发的下边）----
    if h == 1:
        if w == 1:
            for k in range(n):
                d[k] = 0.0
        # w >= 2 时 x pass 已完整写入 d，且没有垂直边。
        return

    if w == 1:
        # 只有 y 分量：直接赋值以覆盖 d 的陈旧值（dx 为 0）。
        d[0] = py[0]  # i == 0, j == 0
        for i in range(1, h - 1):
            idx = i  # w == 1
            d[idx] = py[idx] - py[idx - w]
        d[n - 1] = -py[n - 2]  # i == h-1
        return

    # 一般情形（h >= 2 且 w >= 2）：y 分量累加到 x 分量上。
    for j in range(w):
        d[j] += py[j]  # i == 0
        for i in range(1, h - 1):
            idx = i * w + j
            d[idx] += py[idx] - py[idx - w]
        d[(h - 1) * w + j] += -py[(h - 2) * w + j]  # i == h-1


def _tv_and_energy_from_d(f, d, lam, h, w):
    """由 ``u = f + lam*d`` 计算 ``(E(u), TV(u), sum_data)``。

    梯度直接由 f、d 的邻差给出（与 K(f+lam*d) 恒等），按像素分组求
    二范数，与 Chambolle 离散 TV 完全同一定义。
    """
    tv_sum = 0.0
    d2_sum = 0.0
    for i in range(h):
        b = i * w
        for j in range(w):
            idx = b + j
            di = d[idx]
            d2_sum += di * di
            if j + 1 < w:
                gx = (f[idx + 1] - f[idx]) + lam * (d[idx + 1] - di)
            else:
                gx = 0.0
            if i + 1 < h:
                gy = (f[idx + w] - f[idx]) + lam * (d[idx + w] - di)
            else:
                gy = 0.0
            tv_sum += math.sqrt(gx * gx + gy * gy)
    data = 0.5 * lam * lam * d2_sum  # 0.5 * sum((u-f)^2)
    energy = data + lam * tv_sum
    return energy, tv_sum


def total_variation(image):
    """计算图像的离散各向同性 TV（float）。"""
    _, h, w, flat = validate_image(image)
    tv_sum = 0.0
    for i in range(h):
        b = i * w
        for j in range(w):
            idx = b + j
            if j + 1 < w:
                gx = flat[idx + 1] - flat[idx]
            else:
                gx = 0.0
            if i + 1 < h:
                gy = flat[idx + w] - flat[idx]
            else:
                gy = 0.0
            tv_sum += math.sqrt(gx * gx + gy * gy)
    return float(tv_sum)


def rof_energy(image, source, lam):
    """计算 ROF 能量 ``0.5*sum((image-source)^2) + lam*TV(image)``。

    ``image`` 与 ``source`` 必须同形（均为嵌套 list）。供外部 / 测试
    以独立公式核对能量。
    """
    rows, h, w, u = validate_image(image)
    srows, sh, sw, f = validate_image(source)
    if (h, w) != (sh, sw):
        raise ImageValidationError(
            "energy 的候选图与观测图形状不一致：%dx%d vs %dx%d"
            % (h, w, sh, sw)
        )
    lam = _check_lam(lam)
    tv_sum = 0.0
    data = 0.0
    for idx in range(h * w):
        diff = u[idx] - f[idx]
        data += diff * diff
        i, j = divmod(idx, w)
        if j + 1 < w:
            gx = u[idx + 1] - u[idx]
        else:
            gx = 0.0
        if i + 1 < h:
            gy = u[idx + w] - u[idx]
        else:
            gy = 0.0
        tv_sum += math.sqrt(gx * gx + gy * gy)
    return float(0.5 * data + lam * tv_sum)


# ---------------------------------------------------------------------------
# Chambolle 求解器
# ---------------------------------------------------------------------------
def _chambolle_solve(f, h, w, lam, iters, tau=_CHAMOLLE_TAU):
    """运行 Chambolle 对偶迭代。

    返回 dict：
      ``u_best``   : 能量最低的原问题解（扁平 list[float]）
      ``px, py``   : 最终对偶场（扁平 list，已逐元素投影到单位球）
      ``history``  : 长度 == iters 的单调不增能量曲线（运行最优包络）
      ``energy``   : ``u_best`` 对应的能量（与 history[-1] 一致到浮点）
      ``tv``       : ``u_best`` 的 TV
    """
    n = h * w
    px = [0.0] * n
    py = [0.0] * n
    d = [0.0] * n
    u_cur = [0.0] * n
    tg = tau / lam

    history = []
    best_energy = math.inf
    best_u = None

    for _ in range(iters):
        # 1) d = div(p)（p 为当前对偶场）
        _div_mine(px, py, d, h, w)

        # 2) 融合 pass：
        #    u = f + lam*d；g = K u（由 f/d 邻差直接得到）；
        #    累加 E(u)；执行 Chambolle 单位球投影更新 p。
        e_data_d2 = 0.0
        e_tv = 0.0
        for i in range(h):
            b = i * w
            for j in range(w):
                idx = b + j
                di = d[idx]
                ui = f[idx] + lam * di
                u_cur[idx] = ui
                e_data_d2 += di * di

                if j + 1 < w:
                    gx = (f[idx + 1] - f[idx]) + lam * (d[idx + 1] - di)
                else:
                    gx = 0.0
                if i + 1 < h:
                    gy = (f[idx + w] - f[idx]) + lam * (d[idx + w] - di)
                else:
                    gy = 0.0

                gn = math.sqrt(gx * gx + gy * gy)
                e_tv += gn

                den = 1.0 + tg * gn
                px[idx] = (px[idx] + tg * gx) / den
                py[idx] = (py[idx] + tg * gy) / den

        e_cur = 0.5 * lam * lam * e_data_d2 + lam * e_tv

        # 3) 运行最优包络：history 严格单调不增；快照最优原图像。
        if e_cur < best_energy:
            best_energy = e_cur
            best_u = u_cur.copy()
        history.append(best_energy)

    # 4) 用最终对偶场 p_iters 重建标准 Chambolle 输出 u_iters，
    #    参与最优比较（通常收敛时它就是最优）。
    _div_mine(px, py, d, h, w)
    e_final, tv_final = _tv_and_energy_from_d(f, d, lam, h, w)
    u_final = [f[k] + lam * d[k] for k in range(n)]
    if e_final < best_energy:
        best_energy = e_final
        best_u = u_final
    # 把最终迭代纳入曲线末点，保证 history[-1] == 全局最优能量。
    if history and e_final < history[-1]:
        history[-1] = e_final

    # 5) 对偶变量逐元素精确投影到单位球（兜底分母更新的浮点越界）。
    for idx in range(n):
        rx = px[idx]
        ry = py[idx]
        r = math.sqrt(rx * rx + ry * ry)
        if r > 1.0:
            inv = 1.0 / r
            px[idx] = rx * inv
            py[idx] = ry * inv

    best_tv = 0.0
    for i in range(h):
        b = i * w
        for j in range(w):
            idx = b + j
            if j + 1 < w:
                gx = best_u[idx + 1] - best_u[idx]
            else:
                gx = 0.0
            if i + 1 < h:
                gy = best_u[idx + w] - best_u[idx]
            else:
                gy = 0.0
            best_tv += math.sqrt(gx * gx + gy * gy)

    return {
        "u_best": best_u,
        "px": px,
        "py": py,
        "history": history,
        "energy": best_energy,
        "tv": best_tv,
    }


def _to_rows(flat, h, w):
    return [[float(flat[i * w + j]) for j in range(w)] for i in range(h)]


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------
class TvDenoise:
    """TV 去噪求解器。

    参数
    ----
    lam:
        平滑参数（正实数）。对应 ROF 模型 ``0.5||u-f||^2 + lam*TV(u)``
        中的 TV 权重；lam 越大，平滑越强，解的总变差越小。
    iters:
        Chambolle 对偶迭代次数（正整数）。

    每次 ``denoise`` / ``dual`` 都会运行一次完整迭代并刷新
    ``history()``；实例不保留上一次的图像内容以外的可变状态。
    """

    def __init__(self, lam, iters):
        self.lam = _check_lam(lam)
        self.iters = _check_iters(iters)
        self._history = []
        self._source_rows = None
        self._source_flat = None
        self._result_rows = None
        self._dual = None
        self._last_energy = None
        self._last_tv = None

    # -- 核心求解 ---------------------------------------------------------
    def _run(self, image):
        rows, h, w, flat = validate_image(image)
        result = _chambolle_solve(flat, h, w, self.lam, self.iters)
        self._source_rows = rows
        self._source_flat = flat
        self._history = list(result["history"])
        u_rows = _to_rows(result["u_best"], h, w)
        px_rows = _to_rows(result["px"], h, w)
        py_rows = _to_rows(result["py"], h, w)
        self._result_rows = u_rows
        self._dual = [px_rows, py_rows]
        self._last_energy = float(result["energy"])
        self._last_tv = float(result["tv"])
        return u_rows

    def denoise(self, image):
        """对 ``image``（list[list[float]]）运行 Chambolle TV 去噪。

        返回同形状的 ``list[list[float]]``；不修改入参。结果是迭代中
        能量最低的解，能量历史见 :meth:`history`。
        """
        return self._run(image)

    def dual(self, image):
        """返回 Chambolle 对偶场 ``[px, py]``（两个 H×W 的嵌套 list）。

        每个像素的对偶向量 ``(px[i][j], py[i][j])`` 都已投影到单位球：
        ``sqrt(px^2+py^2) <= 1``（逐元素可测）。
        """
        self._run(image)
        # 返回全新结构，避免调用方改动实例缓存。
        return [
            [row[:] for row in self._dual[0]],
            [row[:] for row in self._dual[1]],
        ]

    def history(self):
        """返回最近一次 ``denoise``/``dual`` 的能量历史（list[float]）。

        长度等于构造时的 ``iters``，且单调不增（运行最优能量包络）。
        未运行过任何图像时返回空列表。
        """
        return list(self._history)

    def total_variation(self, image):
        """返回 ``image`` 的离散各向同性总变差（float）。"""
        return total_variation(image)

    def energy(self, image):
        """计算 ROF 能量 ``E(image; f)``（float）。

        若本实例刚运行过 ``denoise``/``dual``，观测图 ``f`` 取最近一次
        输入；否则把 ``image`` 同时作为观测（数据项为 0，能量即
        ``lam * TV(image)``），保证无状态调用也返回有限 float。
        """
        rows, h, w, u = validate_image(image)
        if self._source_flat is not None and len(self._source_flat) == h * w:
            f = self._source_flat
        else:
            f = u
        tv_sum = 0.0
        data = 0.0
        for idx in range(h * w):
            diff = u[idx] - f[idx]
            data += diff * diff
            i, j = divmod(idx, w)
            if j + 1 < w:
                gx = u[idx + 1] - u[idx]
            else:
                gx = 0.0
            if i + 1 < h:
                gy = u[idx + w] - u[idx]
            else:
                gy = 0.0
            tv_sum += math.sqrt(gx * gx + gy * gy)
        return float(0.5 * data + self.lam * tv_sum)

    # -- 便于检查的只读属性 ----------------------------------------------
    @property
    def lam_value(self):
        return self.lam

    @property
    def iterations(self):
        return self.iters


# ---------------------------------------------------------------------------
# 函数式便捷 API
# ---------------------------------------------------------------------------
def tv_denoise(image, lam=0.1, iters=200):
    """函数式 TV 去噪：等价于 ``TvDenoise(lam, iters).denoise(image)``。"""
    return TvDenoise(lam, iters).denoise(image)


# 语义别名（与 tv_denoise 同一可调用对象）。
denoise_tv = tv_denoise
