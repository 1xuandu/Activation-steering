"""原 selection.py:93–94 + training.py:226–274。




在块 l 的每个可用投影 j，y = base(x) + B_lj A_lj x。
A 固定，B 从零开始，门恒为 1。即使所有块都入选，原模型仍被冻结。
默认第 0 块 q、k、v 没有 A，所以实际是 32×7−3=221 个适配器。

调用：from select_all import run
      result = run(task)           # （task 的准备在 layer_core.py 顶部）
"""
from layer_core import fit


# task 是 layer_core.Task 实验对象，包含模型、目标、配对、A 和参考量。
# l 是块号，j 是投影名。x [b,T,I] 表示 b 条输入、T 个位置、每位置 I 个数。
# A [r,I] 先把每个位置压成 r=16 个特征，再用 B [O,r] 生成 O 个修正数。
# 与 base(x) 逐元素相加，y 仍为 [b,T,O]。全层表示所有块允许安装适配器。
def run(task):
    # 直接返回全层集合，不做异常层过滤，不算分，也不使用 k
    # layers 是整数列表，原例长度 32。0 号块虽然少三个投影，也保留在列表里
    layers = task.layers
    # 共享目标默认为 L = NLL − λ MMD²，task.loss="nll" 时只算 NLL。
    # fit 先装全零 B，再逐批计算损失。NLL 为回答词的平均负对数概率
    # MMD² 比较两组语音的末位表示，λ 是首批梯度范数比。两项合成一个标量再更新 B
    # result 是返回字典，state 中每个投影保存 A、B、秩和缩放
    return fit(task, layers)
