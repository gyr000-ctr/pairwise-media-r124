"""imgguided 核心 API（初始未实现，仅标准库）。"""


class Guided:
    def __init__(self, radius, eps):
        """构造"""
        raise NotImplementedError

    def coeff(self, guide):
        """系数"""
        raise NotImplementedError

    def filter(self, image, guide):
        """滤波"""
        raise NotImplementedError
