"""imgtvdenoise 核心 API（初始未实现，仅标准库）。"""


class TvDenoise:
    def __init__(self, lam, iters):
        """构造"""
        raise NotImplementedError

    def denoise(self, image):
        """去噪"""
        raise NotImplementedError

    def energy(self, image):
        """能量"""
        raise NotImplementedError
