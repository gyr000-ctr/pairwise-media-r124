"""imgpatchrank 核心 API（初始未实现，仅标准库）。"""


class PatchRank:
    def __init__(self, block, k, iters):
        """构造"""
        raise NotImplementedError

    def labels(self, image):
        """标签"""
        raise NotImplementedError

    def reconstruct(self, image):
        """重建"""
        raise NotImplementedError
