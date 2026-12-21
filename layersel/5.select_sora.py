"""sora 训练中搜索

取自 training.py:100–108、226–242、275–294、308–312


g的长度是32

解决的问题：让 B 和每块的一个有符号门 g_l 一起训练，哪些门最后幅度大？
    y_lj = base(x) + g_l B_lj A_lj x
    优化目标 = 任务损失 L + μ Σ_l |g_l|
    u = g −  ∇g L
    g ← clip(sign(u) max(|u|−ημ, 0), −3, 3)
    保留 Top-k(|g|)，门固定，B 接着训练。导出时 B_saved = g_l B_lj。
同块各投影共享 g_l。g_l 可为负，排名取绝对值，前向和保存保留符号。
调用：from select_sora import run
      result = run(task, k=14, search=0.45, mu=0.02, eta=1.0)
"""

"""
silu：
SoRA 的解决方式是在每个候选 Block 中增加一个可以学习的标量门。
假设有32个候选 Block：
g0-g31
每个门分别控制自己所在 Block 的适配器输出。
代码实现中实际建立一个长度为32的门向量，再按候选编号使用其中的元素。
初始时：
g=1
训练过程中，B 和门同时更新。
经过一段时间训练以后，根据门的绝对值选择最重要的14个 Block。
"""
import torch
from torch import nn

from layer_core import (Sampler, adapters, backward, candidates, detach, export,
                        layer_of, optimizer, top_k, update_B)


# task 为 layer_core.Task 对象。L 是块数，原例 32。每个块的每个投影都用
# x [b,T,I] → A [r,I] 提取 r=16 个特征 → B [O,r] 输出 [b,T,O] 修正量。
# b 是批大小，T 是位置数，I/O 是输入输出宽度。门只乘修正量，不缩放主干。
class Gates:
    def __init__(self, task):
        # self.p 是 [L] 可训练向量。第 l 项 g_l 是第 l 块所有适配器共用的标量。
        # frozen 是块号到冻结门值的字典，剪枝前为空。layer 是整数块号。
        self.p = nn.Parameter(torch.ones(len(task.layers), device=task.qa.device))
        self.frozen = {}

    def value(self, layer):
        return self.frozen[layer] if layer in self.frozen else self.p[layer]

    @torch.no_grad()
    # eta 是门步长 η，mu 是非负稀疏惩罚系数 μ。两者都是单个数。
    def step(self, eta, mu):
        # 原实现先 SGD 再手工软阈值。这里把无动量 SGD 直接展开成公式。
        # self.p.grad [L] 是损失对每个门的导数。u [L] 是走完梯度下降后的暂定值。
        # 若门为 0.60、梯度为 −0.10、η=1，则 u=0.60−1×(−0.10)=0.70。
        u = self.p - eta * self.p.grad
        # shrunk [L] 先取绝对值减 ημ，再将负的幅度截为 0，最后乘回原符号。
        # 阈值 0.02 时，0.70→0.68，−0.30→−0.28，0.015→0。随后逐项限制在 ±3。
        shrunk = u.sign() * (u.abs() - eta * mu).clamp(min=0)
        self.p.copy_(shrunk.clamp(-3.0, 3.0))
        self.p.grad = None
        # 第一步 B=0，门对任务损失的梯度是 0，但默认阈值仍使 1 变成 0.98。


# k 是最终保留数，search 是总步数中用来学习门的比例。allowed 是候选编号列表。
def run(task, k=14, search=0.45, mu=0.02, eta=1.0):
    allowed = candidates(task)
    if not (1 <= k <= len(allowed) and 0 < search <= 1):
        raise ValueError("检查候选层数量、k 和搜索比例")
    # smp 为取样器。cut 是剪枝步号，gates 为管理全体门的 Gates 实例。
    # mods 为路径到包装器的字典，opt 为更新 B 的 AdamW，sched 为学习率调度器。
    # lam 是两种损失之间的标量权重，step 从 1 开始计数。
    smp = Sampler(task.rows, task.pairs, task.seed)
    cut = max(1, round(search * smp.steps))  # 例：111 步中第 50 步结束后剪
    gates = Gates(task)
    with adapters(task, allowed, gates) as mods:
        opt, sched = optimizer(task, mods, smp.steps)
        lam = None
        for step in range(1, smp.steps + 1):
            # 同一次反传得到 B 和门的梯度。B 用 AdamW；门用上面单独的更新。
            # backward 给 B 和门同时求导。update_B 只更新 B，因此门梯度仍可使用。
            # 单位置的门梯度是上游梯度与 BAx 的内积，所有位置和同块投影相加。B=0 时为零。
            lam = backward(task, smp, mods, task.loss, lam)
            update_B(mods, opt, sched)
            if step <= cut:
                gates.step(eta, mu)

            if step == cut:
                # scores 为块号到门幅度的字典。keep 是保留的 k 个编号。
                # 例：门 0.60、−0.85、0.72 三选二，保留后两项。排序取绝对值，冻结保留符号。
                scores = {i: abs(float(gates.p[i].detach())) for i in allowed}
                keep = top_k(scores, k)
                # dropped 为落选投影的字典。n 为路径，m 为模块。先恢复原层，再移出活跃列表。
                dropped = {n: m for n, m in mods.items() if layer_of(n) not in keep}
                detach(task.qa, dropped)           # 仅卸下落选块的旁路，主干完整
                for name in dropped:
                    del mods[name]
                gates.frozen = {i: gates.p[i].detach().clone() for i in keep}
            # 剪层后沿用 B、AdamW 动量、λ 和调度进度，不重新调用 fit。

        # 返回字典。state 按投影保存 A 和 B_saved。若 B 中某数为 2、门为 −0.85，
        # 导出后该数为 −1.70。steps 已包含 search_steps，两者不要重复相加。
        return dict(layers=keep, state=export(mods, gates), scores=scores,
                    gates={i: float(g) for i, g in gates.frozen.items()},
                    steps=smp.steps, search_steps=cut, lam=lam)
