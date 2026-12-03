"""imgbm3d 核心 API（初始未实现，仅标准库）。"""


class Bm3d:
    def __init__(self, block, max_sim, thresh):
        """构造"""
        raise NotImplementedError

    def similar(self, image, x, y):
        """相似块"""
        raise NotImplementedError

    def denoise(self, image):
        """去噪"""
        raise NotImplementedError
