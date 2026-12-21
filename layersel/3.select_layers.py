""" layers｜人工指定层。原 main.py:146–151，selection.py:95–96。
（刘老师手动指定的，代码本身不会自动判断哪些层更重要）

问题：只给定一组层号，重新训练能达到什么表现？
对每个可用投影，y = base(x) + 1[l∈S] · B_lj A_lj x。
指示函数 1[l∈S] 为 0 的块直接保留原投影，无需真的乘零。
即便指定的层号来自 SoRA，也不会继承 SoRA 的门、B 或优化器状态。

调用：from select_layers import run
      result = run(task, "9-11,17")     # 选 9、10、11、17 四个块
      result = run(task, [9, 10, 11, 17])
"""
from layer_core import fit


# spec 为层号字符串或整数序列。S 是选中的编号集合，长度由用户给定。
def parse_layers(spec):
    if not isinstance(spec, str):
        return sorted(set(spec))
    # out 是暂存层号的列表，part 是一个区间字符串。
    # 例：9-11 拆成 a='9'、分隔符和 b='11'。单值 17 的 b 为空，右端沿用 a。
    out = []
    for part in spec.replace("+", ",").split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))  # Python 的 range 不含右端点
    # 先用 set 去重，再升序排列。字符串里的先后顺序不代表重要性
    return sorted(set(out))


# task 为 layer_core.Task 对象。layers 是指定范围或列表。selected 为去重后的整数列表。
def run(task, layers):
    selected = parse_layers(layers)
    if not selected or not set(selected).issubset(task.layers):
        raise ValueError("请提供非空且在模型范围内的层号")
        """
    # 不额外应用 xmass 或 Top-k。只在 selected 对应的块新建零 B


    """
    return fit(task, selected)
