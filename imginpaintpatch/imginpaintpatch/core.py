"""imginpaintpatch 核心 API（初始未实现，仅标准库）。"""


class InpaintPatch:
    def __init__(self, block):
        """构造"""
        raise NotImplementedError

    def order(self, image, mask):
        """填充顺序"""
        raise NotImplementedError

    def apply(self, image, mask):
        """修补"""
        raise NotImplementedError
