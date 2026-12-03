"""imgbm3d 题面硬约束的强化验收测试（仅使用 Python 标准库 + pytest）。

与 ``tests/test_core.py`` 的 15 个冒烟用例互补，逐条覆盖题面约束：

1. 搜索窗内按块距离取前 K 个，选取结果与逐块暴力排序一致（<= 1e-12，
   含随机图像、并列光栅序、非 2 的幂块尺寸、K 大于候选数）；
2. 堆叠后做二维变换 + 一维变换并在变换域硬阈值（接口可独立测量，
   正逆往返误差 ~1e-15、正交能量守恒、阈值规则逐元素可核）；
3. 重叠块按权重累加并归一（``weights`` 之和为 1，误差 <= 1e-12）；
4. 纯噪声图去噪后方差下降 >= 50%（多种噪声尺度 / 种子 / 分布 / 参数）；
5. 1 万像素 denoise 耗时 <= 900 ms；
6. 非法块尺寸与非法相似块数抛出**可区分**的异常类型（均兼容 ValueError）。

另覆盖确定性、不修改入参、平坦图保持、NaN/空/不规则图像拒绝、
块大于图像时的拷贝退化等契约。
"""

import math
import random
import time

import pytest

import imgbm3d
from imgbm3d import (
    Bm3d,
    Bm3dError,
    InvalidBlockSizeError,
    InvalidSimilarCountError,
    InvalidThresholdError,
    InvalidImageError,
)


# ---------------------------------------------------------------------------
# 测试辅助：独立的暴力 oracle（与被测实现分开编写，按题面教材式直接累加）
# ---------------------------------------------------------------------------
def _noise(h, w, sigma=0.3, seed=0, offset=0.5):
    rnd = random.Random(seed)
    return [[offset + rnd.gauss(0.0, sigma) for _ in range(w)]
            for _ in range(h)]


def _uniform_noise(h, w, seed=0):
    rnd = random.Random(seed)
    return [[rnd.random() for _ in range(w)] for _ in range(h)]


def _variance(img):
    h, w = len(img), len(img[0])
    n = h * w
    mean = sum(float(v) for row in img for v in row) / n
    return sum((float(v) - mean) ** 2 for row in img for v in row) / n


def _brute_group(img, x, y, b, r, k):
    """逐块暴力：窗内所有候选的 L2 平方距离 + (距离, 行, 列) 排序取前 K。"""
    h, w = len(img), len(img[0])
    cands = []
    for cy in range(max(0, y - r), min(h - b, y + r) + 1):
        for cx in range(max(0, x - r), min(w - b, x + r) + 1):
            s = 0.0
            for i in range(b):
                for j in range(b):
                    d = (float(img[y + i][x + j])
                         - float(img[cy + i][cx + j]))
                    s += d * d
            cands.append((s, cy, cx))
    cands.sort(key=lambda t: (t[0], t[1], t[2]))
    return [(cx, cy) for (_s, cy, cx) in cands[:k]], cands


def _random_image(h, w, seed):
    rnd = random.Random(seed)
    return [[rnd.random() for _ in range(w)] for _ in range(h)]


# ---------------------------------------------------------------------------
# 6. 错误可区分（先测，保证构造契约）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0, -1, -7, 2.5, 3.0, "4", None])
def test_invalid_block_size_distinguishable(bad):
    with pytest.raises(InvalidBlockSizeError):
        Bm3d(bad, 4, 0.1)
    # 别名与基类契约
    assert imgbm3d.InvalidBlockSize is InvalidBlockSizeError
    assert issubclass(InvalidBlockSizeError, ValueError)
    assert issubclass(InvalidBlockSizeError, Bm3dError)


@pytest.mark.parametrize("bad", [0, -1, -100])
def test_invalid_similar_count_distinguishable(bad):
    with pytest.raises(InvalidSimilarCountError):
        Bm3d(2, bad, 0.1)
    assert imgbm3d.InvalidSimilarCount is InvalidSimilarCountError
    assert imgbm3d.InvalidMaxSimError is InvalidSimilarCountError
    assert issubclass(InvalidSimilarCountError, ValueError)
    assert issubclass(InvalidSimilarCountError, Bm3dError)


def test_block_and_similar_errors_are_distinct_types():
    e_block = e_sim = None
    try:
        Bm3d(0, 4, 0.1)
    except ValueError as exc:
        e_block = exc
    try:
        Bm3d(2, 0, 0.1)
    except ValueError as exc:
        e_sim = exc
    assert e_block is not None and e_sim is not None
    assert type(e_block) is not type(e_sim)
    assert isinstance(e_block, InvalidBlockSizeError)
    assert isinstance(e_sim, InvalidSimilarCountError)
    assert str(e_block) != str(e_sim)


@pytest.mark.parametrize("bad_t", [-1.0, -0.01, float("nan")])
def test_invalid_threshold_raises(bad_t):
    with pytest.raises(InvalidThresholdError):
        Bm3d(2, 4, bad_t)
    with pytest.raises(ValueError):
        Bm3d(2, 4, -2.0)


def test_nan_empty_ragged_images_rejected():
    model = Bm3d(2, 4, 0.1)
    with pytest.raises(ValueError):
        model.denoise([[float("nan")]])
    with pytest.raises(ValueError):
        model.denoise([[float("inf")]])
    with pytest.raises(ValueError):
        model.denoise([])
    with pytest.raises(ValueError):
        model.denoise([[]])
    with pytest.raises(ValueError):
        model.denoise([[1.0, 2.0], [3.0]])
    with pytest.raises(InvalidImageError):
        model.similar([[float("nan")]], 0, 0)


# ---------------------------------------------------------------------------
# 1. 选取结果与逐块暴力排序一致（<= 1e-12）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("h,w,b,k,seed", [
    (20, 20, 4, 16, 1),
    (33, 47, 5, 11, 2),
    (60, 60, 8, 7, 3),
    (9, 25, 3, 100, 4),   # K 远大于候选数
    (12, 12, 3, 6, 5),
    (25, 25, 2, 4, 6),    # 题面冒烟同款参数
    (8, 8, 1, 4, 7),      # 块边长 1
])
def test_similar_matches_bruteforce(h, w, b, k, seed):
    img = _random_image(h, w, seed * 1000 + h * w)
    model = Bm3d(b, k, 0.5)
    r = model.radius
    points = [(0, 0), (w - b, h - b), (w // 2, h // 2)]
    rnd = random.Random(seed)
    for _ in range(6):
        points.append((rnd.randrange(0, w - b + 1),
                       rnd.randrange(0, h - b + 1)))
    for x, y in points:
        got = model.similar(img, x, y)
        exp, cands = _brute_group(img, x, y, b, r, k)
        # 选取的坐标序列（含顺序与并列光栅序）逐项一致
        assert got == exp, ((h, w, b, k, x, y), got, exp)
        # 搜索窗候选集合大小一致
        assert len(model.search_window(img, x, y)) == len(cands)
        # 距离值与暴力计算一致到 1e-12（实际逐位相同）
        for dist, cx, cy in model.distances(img, x, y):
            s = 0.0
            for i in range(b):
                for j in range(b):
                    d = (float(img[y + i][x + j])
                         - float(img[cy + i][cx + j]))
                    s += d * d
            assert abs(dist - s) <= 1e-12, (dist, s)


def test_ties_broken_by_raster_order():
    img = [[0.5] * 12 for _ in range(12)]
    model = Bm3d(3, 6, 0.5)
    got = model.similar(img, 4, 4)
    exp, _ = _brute_group(img, 4, 4, 3, model.radius, 6)
    assert got == exp
    assert got[:3] == [(1, 1), (2, 1), (3, 1)]  # 行 cy=1 先行，列递增


def test_fast_denoise_selection_path_matches_brute():
    """denoise 热路径的恒等式快速分组 + 截断带精算必须与暴力同集合。"""
    for (h, w, b, k) in [(24, 24, 4, 8), (20, 30, 3, 7), (16, 16, 2, 4)]:
        img = _random_image(h, w, 4242 + h)
        model = Bm3d(b, k, 0.5)
        nh, nw = h - b + 1, w - b + 1
        flats, energy = [], []
        for cy in range(nh):
            for cx in range(nw):
                f = [float(img[cy + i][cx + j])
                     for i in range(b) for j in range(b)]
                flats.append(f)
                energy.append(sum(v * v for v in f))
        for (x, y) in [(0, 0), (nw - 1, nh - 1), (nw // 2, nh // 2)]:
            got = model._fast_group_coords(img, flats, energy, nh, nw, x, y)
            exp, _ = _brute_group(img, x, y, b, model.radius, k)
            assert got == exp, (h, w, b, k, x, y)


# ---------------------------------------------------------------------------
# 2. 二维变换 + 一维变换 + 变换域硬阈值（可测）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("b,m", [(2, 8), (3, 5), (4, 8), (5, 3), (8, 8),
                                  (1, 4), (4, 6)])  # m=6 非 2 的幂走 DCT
def test_transform_roundtrip_and_orthonormal(b, m):
    rnd = random.Random(b * 100 + m)
    blocks = [[[rnd.uniform(-1, 1) for _ in range(b)] for _ in range(b)]
              for _ in range(m)]
    model = Bm3d(b, m, 0.0)
    coeff = model.transform(blocks)
    assert len(coeff) == m and all(len(slab) == b for slab in coeff)
    back = model.inverse(coeff)
    err = max(abs(back[t][i][j] - blocks[t][i][j])
              for t in range(m) for i in range(b) for j in range(b))
    assert err <= 1e-9, err
    e_time = sum(v * v for blk in blocks for row in blk for v in row)
    e_coef = sum(v * v for blk in coeff for row in blk for v in row)
    assert abs(e_time - e_coef) <= 1e-9 * max(1.0, e_time)


def test_2d_then_1d_structure_on_flat_stack():
    # 4 个完全相同的 4x4 常量块：二维变换后仅 DC=2.0；沿堆叠方向一维
    # 正交变换后仅堆叠 DC（t=0）非零，值为 sqrt(4) * 2.0 = 4.0。
    flat = [[[0.5] * 4 for _ in range(4)] for _ in range(4)]
    coeff = Bm3d(4, 4, 0.0).transform(flat)
    nonzero = [(t, i, j) for t in range(4) for i in range(4) for j in range(4)
               if abs(coeff[t][i][j]) > 1e-12]
    assert nonzero == [(0, 0, 0)]
    assert abs(coeff[0][0][0] - 4.0) < 1e-12


def test_hard_threshold_rule_is_exact_and_non_mutating():
    img = _noise(24, 24, 0.35, seed=1)
    model = Bm3d(4, 8, 0.0)
    coeff = model.coeffs(img, 5, 5)
    snapshot = [[row[:] for row in slab] for slab in coeff]

    # thresh=0：没有系数满足 abs(c) < 0，结果与原系数逐值相同
    thr0 = model.threshold(coeff)
    assert thr0 == coeff

    t = 0.7
    thr = model.threshold(coeff, t)
    for slab_c, slab_t in zip(coeff, thr):
        for row_c, row_t in zip(slab_c, slab_t):
            for vc, vt in zip(row_c, row_t):
                if abs(vc) < t:
                    assert vt == 0.0
                else:
                    assert vt == vc
    # 输入未被修改
    assert coeff == snapshot

    # 阈值升高，非零系数数单调不增
    def nz(c):
        return sum(1 for slab in c for row in slab for v in row if v != 0.0)
    n_low = nz(model.threshold(coeff, 0.1))
    n_mid = nz(model.threshold(coeff, 1.0))
    n_high = nz(model.threshold(coeff, 50.0))
    assert n_high == 0
    assert n_mid <= n_low


def test_threshold_huge_zeroes_everything():
    model = Bm3d(4, 8, 1e6)
    coeff = model.coeffs(_noise(16, 16, 0.2, seed=2), 0, 0)
    assert all(v == 0.0 for slab in model.threshold(coeff)
               for row in slab for v in row)


# ---------------------------------------------------------------------------
# 3. 重叠块权重累加并归一（权重和为 1，<= 1e-12）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("h,w,b,k,t,seed", [
    (20, 20, 4, 8, 0.4, 3),
    (18, 18, 4, 6, 0.6, 4),
    (12, 12, 2, 4, 0.1, 5),
])
def test_weights_normalized_to_one(h, w, b, k, t, seed):
    img = _noise(h, w, 0.3, seed=seed)
    model = Bm3d(b, k, t)
    refs = [(0, 0), (w - b, h - b), (w // 2, h // 2)]
    for x, y in refs:
        wts = model.weights(img, x, y)
        group = model.similar(img, x, y)
        assert isinstance(wts, list)
        assert len(wts) == len(group)
        assert all(v >= 0.0 for v in wts)
        assert abs(sum(wts) - 1.0) <= 1e-12
        # 归一化权重应严格为正（nz 至少为 1）
        assert all(v > 0.0 for v in wts)


def test_weights_flat_2x2_is_single_weight_one():
    w = Bm3d(2, 4, 0.1).weights([[0.5, 0.5], [0.5, 0.5]], 0, 0)
    assert w == [1.0] or abs(sum(w) - 1.0) < 1e-12


def test_groups_layout_matches_weights_at_origin():
    img = _noise(18, 18, 0.3, seed=4)
    model = Bm3d(4, 6, 0.6)
    groups = model.groups(img)
    nh = nw = 18 - 4 + 1
    assert len(groups) == nh * nw
    assert len(groups[0]) == len(model.weights(img, 0, 0))
    assert groups[0] == model.similar(img, 0, 0)


# ---------------------------------------------------------------------------
# 4. 纯噪声图去噪后方差下降 >= 50%
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("h,w,b,k,thr,sigma,seed", [
    (50, 50, 4, 8, 0.5, 0.3, 6),
    (80, 80, 8, 16, 0.5, 0.3, 6),
    (100, 100, 8, 16, 0.5, 0.3, 6),
    (30, 60, 4, 12, 0.5, 0.3, 6),
    (100, 100, 4, 8, 0.5, 0.3, 8),
    (100, 100, 8, 8, 0.5, 0.3, 8),
    (100, 100, 16, 16, 0.5, 0.3, 8),
    (20, 20, 2, 4, 0.1, 0.3, 5),   # 题面冒烟同款构造的小图
    (100, 100, 2, 4, 0.1, 0.1, 0),  # 题面冒烟同款参数
    (100, 100, 2, 4, 0.1, 0.5, 0),  # 强噪声、最小块/ K
])
def test_pure_noise_variance_drop_at_least_half(h, w, b, k, thr, sigma, seed):
    img = _noise(h, w, sigma, seed=seed)
    v0 = _variance(img)
    out = Bm3d(b, k, thr).denoise(img)
    v1 = _variance(out)
    assert v1 <= 0.5 * v0, "variance ratio %.3f (v0=%.5f v1=%.5f)" % (
        v1 / v0, v0, v1)


def test_uniform_noise_variance_drop():
    img = _uniform_noise(100, 100, seed=123)
    v0 = _variance(img)
    out = Bm3d(2, 4, 0.1).denoise(img)
    assert _variance(out) <= 0.5 * v0


def test_strong_threshold_flattens_noise():
    img = _noise(100, 100, 0.3, seed=7)
    v0 = _variance(img)
    out = Bm3d(8, 16, 1.0).denoise(img)
    assert _variance(out) < 0.2 * v0


# ---------------------------------------------------------------------------
# 5. 性能：1 万像素 <= 900 ms
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("h,w,b,k,thr", [
    (100, 100, 4, 8, 0.5),
    (100, 100, 8, 16, 0.5),
    (100, 100, 8, 8, 0.5),
    (100, 100, 16, 16, 0.5),
    (1000, 10, 4, 8, 0.5),
    (40, 250, 8, 16, 0.5),
    (100, 100, 2, 4, 0.1),
])
def test_ten_k_pixels_under_900ms(h, w, b, k, thr):
    assert h * w == 10_000
    img = _noise(h, w, 0.3, seed=8)
    model = Bm3d(b, k, thr)
    t0 = time.perf_counter()
    model.denoise(img)
    dt = time.perf_counter() - t0
    assert dt < 0.9, "denoise %dx%d b=%d K=%d took %.0f ms (limit 900)" % (
        h, w, b, k, dt * 1000)


# ---------------------------------------------------------------------------
# 7. 其它契约：类型 / 确定性 / 不变性 / 平坦图 / 退化
# ---------------------------------------------------------------------------
def test_output_is_nested_float_list():
    out = Bm3d(2, 4, 0.1).denoise(_noise(12, 12, 0.2, seed=1))
    assert isinstance(out, list) and len(out) == 12
    assert all(isinstance(row, list) and len(row) == 12 for row in out)
    assert all(type(v) is float for row in out for v in row)


def test_deterministic_across_calls_and_instances():
    img = _noise(16, 16, 0.2, seed=9)
    m1 = Bm3d(4, 8, 0.5)
    m2 = Bm3d(4, 8, 0.5)
    assert m1.denoise(img) == m1.denoise(img)
    assert m1.denoise(img) == m2.denoise(img)
    # 选取与权重同样确定
    assert m1.similar(img, 5, 5) == m2.similar(img, 5, 5)
    assert m1.weights(img, 5, 5) == m2.weights(img, 5, 5)


def test_input_is_not_mutated():
    img = _noise(16, 16, 0.2, seed=9)
    snap = [row[:] for row in img]
    Bm3d(4, 8, 0.5).denoise(img)
    assert img == snap
    Bm3d(4, 8, 0.5).groups(img)
    assert img == snap


@pytest.mark.parametrize("n,b", [(2, 2), (8, 2), (8, 4), (16, 8)])
def test_flat_image_preserved(n, b):
    img = [[0.5] * n for _ in range(n)]
    out = Bm3d(b, 4, 0.1).denoise(img)
    assert all(abs(v - 0.5) < 1e-6 for row in out for v in row)


def test_block_larger_than_image_returns_float_copy():
    img = [[0.5, 0.5], [0.5, 0.5]]
    out = Bm3d(5, 4, 0.1).denoise(img)
    assert out == img
    assert out is not img
    assert all(type(v) is float for row in out for v in row)


def test_denoise_reports_stats():
    model = Bm3d(4, 8, 0.5)
    model.denoise(_noise(40, 40, 0.3, seed=1))
    stats = model.last_stats
    assert stats["groups"] > 0
    assert 0.0 <= stats["coverage"] <= 1.0
    assert stats["sigma"] > 0.0
    assert stats["effective_thresh"] >= 0.5
    assert stats["step"] >= 1
