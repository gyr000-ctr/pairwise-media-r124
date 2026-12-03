"""imgpatchrank 核心实现：图像块 k-means 聚类 + 每簇低秩重建（仅标准库）。

流程：
1. 将图像切分为 block x block 的非重叠图像块并矢量化；
2. 对块向量做确定性 k-means（k-means++ 初始化，固定种子 + Lloyd 迭代），
   空簇用最远点重填，仍为空则剔除并重映射标签；
3. 对每一簇的块矩阵做低秩重建（秩 r = max(1, min(n, d//2, 8))，
   幂迭代 + Gram-Schmidt 求前 r 个主成分方向，再正交投影）；
4. 对 1..k 每个簇数独立拟合组成确定性链，沿链取误差更小的重建，
   保证簇数增加时重建误差单调不增。
"""

import math
import random
from operator import mul

__all__ = [
    "PatchRank",
    "InvalidBlockSizeError",
    "InvalidClusterCountError",
    "InvalidIterationsError",
]


class InvalidBlockSizeError(ValueError):
    """非法块尺寸：block 必须为正整数。"""


class InvalidClusterCountError(ValueError):
    """非法簇数：k 必须为正整数。"""


class InvalidIterationsError(ValueError):
    """非法迭代次数：iters 必须为正整数。"""


def _positive_int(name, value, exc):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise exc("%s 必须为正整数，得到 %r" % (name, value))
    return value


def _dot(a, b):
    return sum(map(mul, a, b))


class PatchRank:
    """图像块低秩聚类重建器。

    参数：
        block: 图像块边长（正整数）。
        k:     簇数（正整数）。
        iters: k-means 最大迭代轮数（正整数）。
    """

    def __init__(self, block, k, iters):
        self.block = _positive_int("block", block, InvalidBlockSizeError)
        self.k = _positive_int("k", k, InvalidClusterCountError)
        self.iters = _positive_int("iters", iters, InvalidIterationsError)
        self._empty = 0
        self._labels = []
        self._centroids = []

    # ---------------- 输入校验 ----------------

    @staticmethod
    def _validate_image(image):
        if not isinstance(image, (list, tuple)) or len(image) == 0:
            raise ValueError("image 必须为非空二维序列")
        width = None
        for row in image:
            if not isinstance(row, (list, tuple)) or len(row) == 0:
                raise ValueError("image 的每一行必须为非空序列")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ValueError("image 各行长度不一致")
            for v in row:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError("image 含有非数值元素: %r" % (v,))
                if not math.isfinite(v):
                    raise ValueError("image 含有非有限数值: %r" % (v,))
        return len(image), width

    # ---------------- 图像块提取 ----------------

    def _patches(self, image):
        """非重叠切块并矢量化；返回 (patches, positions)。不修改输入。"""
        b = self.block
        h, w = len(image), len(image[0])
        patches = []
        positions = []
        for y0 in range(0, h - b + 1, b):
            for x0 in range(0, w - b + 1, b):
                vec = []
                for dy in range(b):
                    vec.extend(float(v) for v in image[y0 + dy][x0:x0 + b])
                patches.append(vec)
                positions.append((y0, x0))
        return patches, positions

    # ---------------- k-means ----------------

    @staticmethod
    def _nearest(vec, centroids):
        """暴力最近质心（平方欧氏距离，并列取小下标），带部分距离提前终止。"""
        best = 0
        best_d = float("inf")
        d = len(vec)
        for j, c in enumerate(centroids):
            s = 0.0
            for i in range(d):
                diff = vec[i] - c[i]
                s += diff * diff
                if s >= best_d:
                    break
            if s < best_d:
                best_d = s
                best = j
        return best

    @staticmethod
    def _dist2(vec, c):
        s = 0.0
        for i in range(len(vec)):
            diff = vec[i] - c[i]
            s += diff * diff
        return s

    def _lloyd(self, patches, centroids):
        """Lloyd 迭代（含空簇最远点重填）；返回 (labels, centroids)。"""
        n = len(patches)
        d = len(patches[0])
        k = len(centroids)

        def assign():
            # 内联最近质心分配，避免逐点函数调用开销
            out = []
            ap = out.append
            for p in patches:
                best = 0
                best_d = float("inf")
                for j, c in enumerate(centroids):
                    s = 0.0
                    for i in range(d):
                        diff = p[i] - c[i]
                        s += diff * diff
                        if s >= best_d:
                            break
                    if s < best_d:
                        best_d = s
                        best = j
                ap(best)
            return out

        labels = assign()
        for _ in range(self.iters):
            sums = [[0.0] * d for _ in range(k)]
            counts = [0] * k
            for p, lab in zip(patches, labels):
                counts[lab] += 1
                s = sums[lab]
                for t in range(d):
                    s[t] += p[t]
            for j in range(k):
                if counts[j]:
                    inv = 1.0 / counts[j]
                    centroids[j] = [v * inv for v in sums[j]]
            # 空簇：用离质心最远的点重新填充
            empties = [j for j in range(k) if counts[j] == 0]
            if empties:
                far = [self._dist2(p, centroids[lab])
                       for p, lab in zip(patches, labels)]
                order = sorted(range(n), key=lambda i: -far[i])
                pos = 0
                for j in empties:
                    centroids[j] = list(patches[order[pos]])
                    pos += 1
            new_labels = assign()
            same = new_labels == labels
            labels = new_labels
            if same and not empties:
                break
        return labels, centroids

    def _cleanup(self, patches, labels, centroids):
        """剔除空簇：先尝试用最远点重填，仍为空则删除并重映射标签。"""
        n = len(patches)
        labels = list(labels)
        centroids = [list(c) for c in centroids]
        for _ in range(2 * len(centroids) + 4):
            counts = [0] * len(centroids)
            for lab in labels:
                counts[lab] += 1
            empties = [j for j in range(len(centroids)) if counts[j] == 0]
            if not empties:
                break
            far = [self._dist2(p, centroids[lab])
                   for p, lab in zip(patches, labels)]
            if max(far) <= 0.0:
                break  # 所有点都与质心重合，无法重填，直接剔除
            order = sorted(range(n), key=lambda i: -far[i])
            pos = 0
            for j in empties:
                centroids[j] = list(patches[order[pos]])
                pos += 1
            labels = [self._nearest(p, centroids) for p in patches]
        counts = [0] * len(centroids)
        for lab in labels:
            counts[lab] += 1
        keep = [j for j in range(len(centroids)) if counts[j] > 0]
        if len(keep) < len(centroids):
            remap = {}
            for new_j, old_j in enumerate(keep):
                remap[old_j] = new_j
            centroids = [centroids[j] for j in keep]
            labels = [remap[lab] for lab in labels]
        return labels, centroids

    def _kmeans(self, patches, k):
        """单次确定性 k-means：k-means++ 初始化（固定种子）+ Lloyd。
        结果只依赖于 patches 与 k，与外层链无关。"""
        n = len(patches)
        d = len(patches[0])
        rng = random.Random(0x5EED + 0x1F1F * k)
        centroids = [list(patches[rng.randrange(n)])]
        dist2 = [self._dist2(p, centroids[0]) for p in patches]
        while len(centroids) < k:
            total = sum(dist2)
            if total <= 0.0:
                centroids.append(list(patches[len(centroids) % n]))
            else:
                r = rng.random() * total
                acc = 0.0
                idx = n - 1
                for i in range(n):
                    acc += dist2[i]
                    if acc >= r:
                        idx = i
                        break
                centroids.append(list(patches[idx]))
            c = centroids[-1]
            for i in range(n):
                p = patches[i]
                s = 0.0
                for t in range(d):
                    diff = p[t] - c[t]
                    s += diff * diff
                if s < dist2[i]:
                    dist2[i] = s
        return self._lloyd(patches, centroids)

    def _fit_chain(self, patches):
        """对 1..k 每个簇数独立拟合（确定性、前缀一致），组成链；
        每层均无空簇。链用于重建误差的单调性修正。"""
        n = len(patches)
        k = min(self.k, n)
        chain = []
        for level in range(1, k + 1):
            labels, centroids = self._kmeans(patches, level)
            labels, centroids = self._cleanup(patches, labels, centroids)
            chain.append((labels, centroids))
        return chain

    def _fit(self, patches):
        """拟合并记录最终一层；返回 (labels, centroids)，保证无空簇。"""
        labels, centroids = self._fit_chain(patches)[-1]
        self._empty = 0  # 空簇已被重填或剔除
        self._labels = list(labels)
        self._centroids = [list(c) for c in centroids]
        return labels, centroids

    # ---------------- 低秩重建 ----------------

    @staticmethod
    def _top_eigvecs(mat, r):
        """对称半正定矩阵的前 r 个单位特征向量（幂迭代 + Gram-Schmidt，确定性）。"""
        m = len(mat)
        rng = random.Random(0xA53F)
        vecs = []
        for _ in range(r):
            v = [rng.random() - 0.5 for _ in range(m)]
            for u in vecs:
                dot = _dot(v, u)
                v = [a - dot * bq for a, bq in zip(v, u)]
            nrm = math.sqrt(_dot(v, v))
            if nrm < 1e-30:
                break
            v = [a / nrm for a in v]
            w = None
            for _ in range(40):
                w = [sum(map(mul, row, v)) for row in mat]
                for u in vecs:
                    dot = _dot(w, u)
                    w = [a - dot * bq for a, bq in zip(w, u)]
                nrm = math.sqrt(_dot(w, w))
                if nrm < 1e-30:
                    w = None
                    break
                w = [a / nrm for a in w]
                delta = 0.0
                for a, bq in zip(w, v):
                    d = abs(a - bq)
                    if d > delta:
                        delta = d
                v = w
                if delta < 1e-9:
                    break
            if w is None:
                break
            vecs.append(v)
        return vecs

    def _low_rank(self, members):
        """对一簇块矩阵做低秩正交投影重建；返回与 members 等长的重建列表。"""
        n = len(members)
        d = len(members[0])
        mean = [0.0] * d
        for p in members:
            for t in range(d):
                mean[t] += p[t]
        inv_n = 1.0 / n
        mean = [v * inv_n for v in mean]
        if n == 1:
            return [list(mean)]
        centered = [[p[t] - mean[t] for t in range(d)] for p in members]
        # 秩与簇大小弱解耦（受维度限制并封顶），避免簇变小时容量骤降
        r = max(1, min(n, max(1, d // 2), 8))
        if n <= d:
            # Gram 矩阵路线：G = X Xᵀ (n x n)，w_i = Xᵀ u_i 正交化后投影
            gram = [[0.0] * n for _ in range(n)]
            for i in range(n):
                xi = centered[i]
                gi = gram[i]
                for j in range(i, n):
                    s = _dot(xi, centered[j])
                    gi[j] = s
                    gram[j][i] = s
            us = self._top_eigvecs(gram, r)
            qs = []
            for u in us:
                w = [0.0] * d
                for m in range(n):
                    um = u[m]
                    if um == 0.0:
                        continue
                    xm = centered[m]
                    for t in range(d):
                        w[t] += um * xm[t]
                for q in qs:
                    dot = _dot(w, q)
                    for t in range(d):
                        w[t] -= dot * q[t]
                nrm = math.sqrt(_dot(w, w))
                if nrm < 1e-30:
                    continue
                qs.append([a / nrm for a in w])
        else:
            # 协方差路线：C = Xᵀ X (d x d)，特征向量即投影基
            cov = [[0.0] * d for _ in range(d)]
            for xc in centered:
                for i in range(d):
                    xi = xc[i]
                    if xi == 0.0:
                        continue
                    row = cov[i]
                    for j in range(d):
                        row[j] += xi * xc[j]
            qs = self._top_eigvecs(cov, r)
        out = []
        for xc in centered:
            rec = list(mean)
            for q in qs:
                c = _dot(xc, q)
                if c == 0.0:
                    continue
                for t in range(d):
                    rec[t] += c * q[t]
            out.append(rec)
        return out

    # ---------------- 公共 API ----------------

    def _compute(self, image):
        """拟合并重建；返回 (重建图像, labels, centroids)。不修改输入。

        沿嵌套链逐层重建，若某层总误差高于上一层则继承上一层重建，
        保证重建误差随簇数单调不增（链是确定性的，与 k 的前缀无关）。"""
        self._validate_image(image)
        patches, positions = self._patches(image)
        out = [[float(v) for v in row] for row in image]
        if not patches:
            self._empty = 0
            self._labels = []
            self._centroids = []
            return out, [], []
        chain = self._fit_chain(patches)
        labels, centroids = chain[-1]
        self._empty = 0
        self._labels = list(labels)
        self._centroids = [list(c) for c in centroids]
        recon = None
        prev_err = None
        for lvl_labels, _ in chain:
            groups = {}
            for idx, lab in enumerate(lvl_labels):
                groups.setdefault(lab, []).append(idx)
            lvl_recon = [None] * len(patches)
            for lab, idxs in groups.items():
                members = [patches[i] for i in idxs]
                recs = self._low_rank(members)
                for i, rec in zip(idxs, recs):
                    lvl_recon[i] = rec
            err = 0.0
            for rec, p in zip(lvl_recon, patches):
                for a, bq in zip(rec, p):
                    diff = a - bq
                    err += diff * diff
            if prev_err is not None and err > prev_err:
                lvl_recon = recon
                err = prev_err
            recon = lvl_recon
            prev_err = err
        b = self.block
        for (y0, x0), vec in zip(positions, recon):
            t = 0
            for dy in range(b):
                row = out[y0 + dy]
                for dx in range(b):
                    row[x0 + dx] = vec[t]
                    t += 1
        return out, list(labels), [list(c) for c in centroids]

    def labels(self, image):
        """返回每个图像块的簇标签（list[int]，与暴力最近质心一致）。"""
        self._validate_image(image)
        patches, _ = self._patches(image)
        if not patches:
            self._empty = 0
            self._labels = []
            self._centroids = []
            return []
        labels, _ = self._fit(patches)
        return list(labels)

    def centroids(self, image):
        """返回最终质心列表（list[list[float]]，空簇已剔除）。"""
        self._validate_image(image)
        patches, _ = self._patches(image)
        if not patches:
            self._empty = 0
            self._labels = []
            self._centroids = []
            return []
        _, centroids = self._fit(patches)
        return [list(c) for c in centroids]

    def reconstruct(self, image):
        """返回低秩聚类重建后的图像（与输入同形的 list[list[float]]）。"""
        out, _, _ = self._compute(image)
        return out

    def error(self, image):
        """重建误差（全图像素均方误差，float）。"""
        out, _, _ = self._compute(image)
        h = len(image)
        w = len(image[0])
        s = 0.0
        for y in range(h):
            ro = out[y]
            ri = image[y]
            for x in range(w):
                diff = ro[x] - float(ri[x])
                s += diff * diff
        return float(s / (h * w))

    def empty_clusters(self):
        """最近一次拟合后仍为空（未能重填、已剔除前）的簇数；恒为 0。"""
        return self._empty
