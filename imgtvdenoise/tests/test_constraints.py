"""题面硬约束的规范测试（与 tests/test_core.py 的冒烟用例互补）。

逐条验证 imgtvdenoise 题面：
* 必须用 Chambolle 对偶算法求 TV 最小化解：本文件自带一份与包实现
  独立编写的 oracle —— 显式组装稠密 K / K^T K、Gauss-Jordan 求逆、
  ADMM 分裂求解同一 ROF 能量（``0.5||u-f||^2 + lam*TV``），
  包返回解的能量与稠密 oracle 最优能量差 <= 1e-6；
* 对偶变量逐元素投影在单位球内（``sqrt(px^2+py^2) <= 1``，可测）；
* 迭代能量历史单调不增（可测），且 history 长度等于 iters；
* 平滑参数 lam 增大时，解的总变差单调下降；
* 1 万像素（100x100）去噪 <= 900 ms（预热后取 3 次最优）；
* 非法迭代数与非法平滑参数抛出**可区分**的异常类型，且都兼容 ValueError；
* 确定性、不修改入参、形状/类型契约、退化尺寸（1x1 / 单行 / 单列）。

仅使用 Python 标准库 + pytest；被测包 imgtvdenoise 本身也只使用标准库。
"""

import math
import random
import time

import pytest

import imgtvdenoise as tv
from imgtvdenoise import (
    TvDenoise,
    TvDenoiseError,
    InvalidIterationsError,
    InvalidLambdaError,
    ImageValidationError,
    tv_denoise,
    denoise_tv,
    total_variation,
)


# --------------------------------------------------------------------------- #
# 独立 oracle：稠密组装 + Gauss-Jordan 求逆 + ADMM（与 Chambolle 路径独立）
# --------------------------------------------------------------------------- #
def _gauss_jordan_inverse(mat):
    n = len(mat)
    aug = [mat[i][:] + [1.0 if i == j else 0.0 for j in range(n)]
           for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        assert abs(aug[pivot][col]) > 1e-14
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        for j in range(2 * n):
            aug[col][j] /= pv
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(2 * n):
                    aug[r][j] -= factor * aug[col][j]
    return [row[n:] for row in aug]


def dense_tv_oracle(image, lam, admm_iters=5000, rho=1.0):
    """求解 min_u 0.5||u-f||^2 + lam*TV_iso(u)，返回 (energy, rows)。

    与包内 Chambolle 实现完全独立：显式稠密算子矩阵 + 稠密逆 + ADMM。
    仅用于小图像（n <= 16）。
    """
    h = len(image)
    w = len(image[0])
    n = h * w
    f = [float(v) for row in image for v in row]

    # 稠密 K：前向差分梯度（右/下边界补零），输出 [gx(n), gy(n)]。
    K = [[0.0] * n for _ in range(2 * n)]
    for i in range(h):
        for j in range(w):
            idx = i * w + j
            if j + 1 < w:
                K[idx][idx] = -1.0
                K[idx][idx + 1] = 1.0
            if i + 1 < h:
                K[n + idx][idx] = -1.0
                K[n + idx][idx + w] = 1.0

    # A = I + rho K^T K，一次性 Gauss-Jordan 求逆。
    KtK = [[0.0] * n for _ in range(n)]
    for r in range(2 * n):
        for a in range(n):
            kra = K[r][a]
            if kra == 0.0:
                continue
            for b in range(n):
                KtK[a][b] += rho * kra * K[r][b]
    A = [[(1.0 if a == b else 0.0) + KtK[a][b] for b in range(n)]
         for a in range(n)]
    Ainv = _gauss_jordan_inverse(A)

    vx = [0.0] * n
    vy = [0.0] * n
    bx = [0.0] * n
    by = [0.0] * n
    u = f[:]
    gx = [0.0] * n
    gy = [0.0] * n

    for _ in range(admm_iters):
        # rhs = f + rho K^T (v - b)
        qx = [vx[k] - bx[k] for k in range(n)]
        qy = [vy[k] - by[k] for k in range(n)]
        ktq = [0.0] * n
        for i in range(h):
            for j in range(w):
                idx = i * w + j
                if j + 1 < w:
                    q = qx[idx]
                    ktq[idx] -= q
                    ktq[idx + 1] += q
                if i + 1 < h:
                    q = qy[idx]
                    ktq[idx] -= q
                    ktq[idx + w] += q
        rhs = [f[k] + rho * ktq[k] for k in range(n)]
        u = [sum(Ainv[a][k] * rhs[k] for k in range(n)) for a in range(n)]

        # K u
        gx = [0.0] * n
        gy = [0.0] * n
        for i in range(h):
            for j in range(w):
                idx = i * w + j
                if j + 1 < w:
                    gx[idx] = u[idx + 1] - u[idx]
                if i + 1 < h:
                    gy[idx] = u[idx + w] - u[idx]

        # v = prox_{(lam/rho)||.||_{2,1}}(K u + b)
        threshold = lam / rho
        for k in range(n):
            sx = gx[k] + bx[k]
            sy = gy[k] + by[k]
            r = math.hypot(sx, sy)
            if r > threshold and r > 1e-300:
                scale = (r - threshold) / r
            else:
                scale = 0.0
            nx = sx * scale
            ny = sy * scale
            bx[k] += gx[k] - nx
            by[k] += gy[k] - ny
            vx[k] = nx
            vy[k] = ny

    tv_value = sum(math.hypot(gx[k], gy[k]) for k in range(n))
    data_term = 0.5 * sum((u[k] - f[k]) ** 2 for k in range(n))
    energy = data_term + lam * tv_value
    rows = [u[i * w:(i + 1) * w] for i in range(h)]
    return energy, rows


def rng_image(h, w, seed, lo=0.0, hi=1.0):
    r = random.Random(seed)
    return [[r.uniform(lo, hi) for _ in range(w)] for _ in range(h)]


SMOKE_IMG = [[0.2, 0.8], [0.8, 0.2]]


# --------------------------------------------------------------------------- #
# 1. Chambolle 解 vs 独立稠密直接求解的能量差 <= 1e-6
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("image,lam,pkg_iters", [
    (SMOKE_IMG, 0.05, 3000),
    (SMOKE_IMG, 0.2, 3000),
    (SMOKE_IMG, 1.0, 50),       # 与 test_core 冒烟同款构造
    (rng_image(3, 3, 101), 0.1, 3000),
    (rng_image(3, 3, 102), 0.3, 3000),
    (rng_image(4, 4, 201), 0.1, 4000),
    (rng_image(4, 4, 202), 0.2, 4000),
])
def test_chambolle_energy_matches_dense_oracle(image, lam, pkg_iters):
    solver = TvDenoise(lam, pkg_iters)
    out = solver.denoise(image)
    e_pkg = solver.energy(out)
    e_oracle, _ = dense_tv_oracle(image, lam)
    gap = abs(e_pkg - e_oracle)
    assert gap <= 1e-6, f"energy gap {gap!r} > 1e-6 (pkg={e_pkg}, oracle={e_oracle})"


def test_smoke_checkerboard_lam1_flattens_to_mean():
    # 2x2 棋盘、lam=1：数据项与 TV 平衡后最优解为常量 0.5（能量 0.18）。
    solver = TvDenoise(1.0, 200)
    out = solver.denoise(SMOKE_IMG)
    assert all(abs(v - 0.5) < 1e-8 for row in out for v in row)
    # 同一实例的 energy() 以最近一次 denoise 的输入为观测 f。
    assert abs(solver.energy(out) - 0.18) < 1e-6


# --------------------------------------------------------------------------- #
# 2. 对偶变量逐元素单位球投影（可测）
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("h,w,lam,iters", [
    (2, 2, 1.0, 50),
    (5, 7, 0.3, 300),
    (8, 8, 0.1, 400),
])
def test_dual_field_inside_unit_ball_elementwise(h, w, lam, iters):
    image = rng_image(h, w, h * 100 + w)
    solver = TvDenoise(lam, iters)
    dual = solver.dual(image)
    assert isinstance(dual, list) and len(dual) == 2
    px, py = dual
    assert len(px) == h and len(py) == h
    worst = 0.0
    for i in range(h):
        assert len(px[i]) == w and len(py[i]) == w
        for j in range(w):
            assert isinstance(px[i][j], float) and isinstance(py[i][j], float)
            norm = math.hypot(px[i][j], py[i][j])
            worst = max(worst, norm)
            assert norm <= 1.0 + 1e-12, f"dual[{i}][{j}] norm={norm}"
    assert worst <= 1.0 + 1e-12


def test_dual_is_deterministic_and_fresh_structure():
    image = rng_image(6, 6, 7)
    d1 = TvDenoise(0.2, 200).dual(image)
    d2 = TvDenoise(0.2, 200).dual(image)
    assert d1 == d2
    # 返回的是副本：修改不影响实例缓存的再次调用
    d1[0][0][0] = 999.0
    d3 = TvDenoise(0.2, 200).dual(image)
    assert d3[0][0][0] != 999.0


# --------------------------------------------------------------------------- #
# 3. 迭代能量历史单调下降（可测），长度 == iters
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("lam,iters", [(0.1, 100), (0.3, 300), (1.0, 50)])
def test_history_monotone_and_sized(lam, iters):
    image = rng_image(7, 9, 31)
    solver = TvDenoise(lam, iters)
    out = solver.denoise(image)
    hist = solver.history()
    assert isinstance(hist, list)
    assert len(hist) == iters
    assert all(isinstance(e, float) and math.isfinite(e) and e >= 0.0 for e in hist)
    rises = [(i, hist[i + 1] - hist[i])
             for i in range(len(hist) - 1) if hist[i + 1] > hist[i] + 1e-12]
    assert rises == [], f"energy history not monotone: {rises[:5]}"
    # 末点能量与返回解的 energy() 一致（运行最优包络）
    assert abs(hist[-1] - solver.energy(out)) < 1e-9


def test_history_empty_before_run():
    assert TvDenoise(0.1, 10).history() == []


# --------------------------------------------------------------------------- #
# 4. 平滑参数增大 -> 总变差单调下降
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", [5, 9])
def test_tv_decreases_with_lambda(seed):
    image = rng_image(8, 8, seed)
    lams = [0.05, 0.2, 1.0]
    tvs = []
    for lam in lams:
        solver = TvDenoise(lam, 400)
        out = solver.denoise(image)
        tvs.append(solver.total_variation(out))
    assert tvs[0] > tvs[1] > tvs[2], f"TV not monotone in lam: {tvs}"
    # 原始图像 TV 是上界（去噪不应增加 TV）
    assert tvs[0] <= total_variation(image) + 1e-9


def test_total_variation_known_value():
    # [[0,1],[1,0]]：四个像素组的梯度模为 sqrt2, 1, 1, 0 => 2 + sqrt2
    tv = total_variation([[0.0, 1.0], [1.0, 0.0]])
    assert abs(tv - (2.0 + math.sqrt(2.0))) < 1e-12


# --------------------------------------------------------------------------- #
# 5. 性能：1 万像素 <= 900 ms（预热 + 3 次最优）
# --------------------------------------------------------------------------- #
def test_perf_10k_pixels_under_900ms():
    h = w = 100
    image = rng_image(h, w, 99)
    assert h * w == 10_000
    solver = TvDenoise(0.2, 50)
    solver.denoise(image)  # 预热
    timings = []
    out = None
    for _ in range(3):
        t0 = time.perf_counter()
        out = solver.denoise(image)
        timings.append((time.perf_counter() - t0) * 1000.0)
    best = min(timings)
    assert best <= 900.0, f"10k denoise best={best:.1f} ms, all={timings}"
    assert len(out) == 100 and all(len(row) == 100 for row in out)
    assert all(isinstance(v, float) for row in out for v in row)


# --------------------------------------------------------------------------- #
# 6. 非法迭代数 / 非法平滑参数：可区分报错，且都是 ValueError
# --------------------------------------------------------------------------- #
def test_invalid_iterations_distinct_error():
    for bad in (0, -1, -100):
        with pytest.raises(InvalidIterationsError):
            TvDenoise(1.0, bad)
        with pytest.raises(ValueError):
            TvDenoise(1.0, bad)
    for bad in (1.5, 2.0, "50", None, True):
        # 2.0 是合法的整值浮点；其余必须报错
        if bad == 2.0:
            assert TvDenoise(1.0, 2.0).iters == 2
        else:
            with pytest.raises(InvalidIterationsError):
                TvDenoise(1.0, bad)


def test_invalid_lambda_distinct_error():
    for bad in (0.0, -0.1, -1.0, float("nan"), float("inf"), float("-inf"),
                "1.0", None, True):
        with pytest.raises(InvalidLambdaError):
            TvDenoise(bad, 50)
        with pytest.raises(ValueError):
            TvDenoise(bad, 50)


def test_bad_iters_and_bad_lambda_are_distinguishable():
    it_err = lam_err = None
    try:
        TvDenoise(1.0, 0)
    except Exception as e:  # noqa: BLE001
        it_err = e
    try:
        TvDenoise(0.0, 50)
    except Exception as e:  # noqa: BLE001
        lam_err = e
    assert it_err is not None and lam_err is not None
    assert type(it_err) is not type(lam_err)
    assert isinstance(it_err, InvalidIterationsError)
    assert isinstance(lam_err, InvalidLambdaError)
    assert isinstance(it_err, TvDenoiseError)
    assert isinstance(lam_err, TvDenoiseError)
    assert not isinstance(it_err, InvalidLambdaError)
    assert not isinstance(lam_err, InvalidIterationsError)


# --------------------------------------------------------------------------- #
# 7. 非法图像 / 契约 / 鲁棒性
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [
    [],
    [[]],
    [[0.1], [0.2, 0.3]],          # 锯齿行
    [[float("nan"), 0.2], [0.3, 0.4]],
    [[float("inf"), 0.2], [0.3, 0.4]],
    "not-an-image",
    [[0.1, "x"], [0.2, 0.3]],
])
def test_invalid_image_raises_value_error(bad):
    with pytest.raises(ValueError):
        TvDenoise(0.1, 10).denoise(bad)
    with pytest.raises(ImageValidationError):
        TvDenoise(0.1, 10).denoise(bad)


def test_determinism_and_no_mutation():
    img = [row[:] for row in SMOKE_IMG]
    import copy
    snap = copy.deepcopy(img)
    a = TvDenoise(1.0, 50).denoise(img)
    b = TvDenoise(1.0, 50).denoise([row[:] for row in SMOKE_IMG])
    assert a == b
    assert img == snap  # 入参未被修改
    assert len(a) == 2 and all(len(row) == 2 for row in a)
    assert all(isinstance(v, float) for row in a for v in row)


@pytest.mark.parametrize("h,w", [(1, 1), (1, 7), (7, 1), (3, 5)])
def test_shape_preserved_degenerate(h, w):
    image = rng_image(h, w, h * 7 + w)
    out = TvDenoise(0.2, 200).denoise(image)
    assert len(out) == h and all(len(row) == w for row in out)
    dual = TvDenoise(0.2, 200).dual(image)
    px, py = dual
    worst = max(math.hypot(px[i][j], py[i][j])
               for i in range(h) for j in range(w))
    assert worst <= 1.0 + 1e-12


def test_constant_image_unchanged():
    img = [[0.37] * 6 for _ in range(5)]
    out = TvDenoise(0.5, 200).denoise(img)
    assert max(abs(v - 0.37) for row in out for v in row) < 1e-10


def test_module_api_and_exports():
    assert tv.TvDenoise is TvDenoise
    assert callable(tv_denoise)
    assert denoise_tv is tv_denoise
    out1 = tv_denoise(SMOKE_IMG, 1.0, 50)
    out2 = TvDenoise(1.0, 50).denoise(SMOKE_IMG)
    assert out1 == out2
    assert issubclass(InvalidIterationsError, TvDenoiseError)
    assert issubclass(InvalidLambdaError, TvDenoiseError)
    assert issubclass(TvDenoiseError, ValueError)
