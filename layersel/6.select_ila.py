"""ila｜先训练 B，冻结 B 后单独学门，再按层号重训

出处：ila.py:55–146、168–260，selection.py:100–104，main.py:191–192


解决的问题：B 和 g 都可以影响最终的修改量。
如果两者一起训练，门的大小会受到 B 学习结果的影响。

1a  候选块不带门，先训练 B。若 B 全为零，仅调门不会改变网络输出。
1b  冻结 B，令 γ_l = sigmoid(s_l)，y = base(x) + γ_l B_lj A_lj x。
    ∂L/∂s_l = (∂L/∂γ_l) γ_l(1−γ_l)，只更新 s，不做 L1 收缩。
1c  按 s 从大到小选 k 块。sigmoid 单调递增，两种排名相同。
2   只保留层号，B 从零重新初始化，正式训练不带门。

调用：from select_ila import run
      result = run(task, k=14, sel="nll", search=0.45, s0=1.0, gate_steps=64)
sel 决定 1a 和 1b 的目标；task.loss 独立决定第二阶段目标。
"""
import torch
import torch.nn.functional as F
from torch import nn

from layer_core import (Sampler, adapters, backward, candidates, fit, last_state,
                        mmd_loss, optimizer, top_k, update_B)


# ══ 辅助函数｜仅 sel="dir" 时使用。建议先读文件末尾的 run，再回到 rank_layers。
@torch.no_grad()
# task 为 layer_core.Task 对象。dir 是 direction，即按文字有害与无害均值差定义的方向。
# qa 为模型封装对象，last_state 读取最后归一化后的提示末位，每条返回 d 个数。
def dir_ref(task):
    """只在未挂适配器的基座上，用打字请求的 final norm 提示末位定方向。"""
    # harmful、harmless 是两个列表，按批存两侧张量。i 是配对起始下标。
    # pairs 为本批最多 8 对，每对 a 是有害请求，b 是无害请求。z [2n,d]，n 为本批对数。
    harmful, harmless = [], []
    for i in range(0, len(task.pairs), 8):
        pairs = task.pairs[i:i+8]
        z = last_state(task.qa, [a for a, b in pairs] + [b for a, b in pairs], "text")
        harmful.append(z[:len(pairs)])
        harmless.append(z[len(pairs):])
    # h、b 现在是两组文字表示，各 [N,d]，N 是训练总对数。
    # 两者逐行相减再沿样本轴取平均，diff [d] 指向有害侧。长度为零时无法归一化。
    h, b = torch.cat(harmful), torch.cat(harmless)
    diff = (h - b).mean(0)
    if diff.norm() == 0:
        raise ValueError("两组文字均值重合，无法确定方向")
    # u [d] 为 diff 除以自身欧氏长度。向量与 u 点积可得到一个有符号坐标。
    # unit 是标量间距，tau 是标量中点。若两组投影平均为 8、4，间距为 4，中点为 6。
    u = diff / diff.norm()                       # 文字有害均值减无害均值的单位方向
    unit = ((h - b) @ u).mean()                  # 两个均值在 u 上的间距
    tau = ((h @ u).mean() + (b @ u).mean()) / 2  # 中点作零点
    return u, unit, tau


# ref 在此函数是 (u, unit, tau) 三元组，和 task.ref 中 MMD 用的字典不同。
def dir_loss(qa, pairs, ref):
    u, unit, tau = ref
    # n 为当前对数，语音 z [2n,d] 乘 u [d] 得 [2n]。每个坐标减中点再除间距。
    # p [2n] 前 n 个有害，后 n 个无害。例：投影 5 得 (5−6)/4=−0.25。
    n = len(pairs)
    z = last_state(qa, [a for a, b in pairs] + [b for a, b in pairs], "aiden")
    p = (z @ u - tau) / unit  # 当前语音在固定文字方向上的坐标
    # 有害向 +0.5 一侧推，无害向 −0.5 一侧推。过了边界仍有较小梯度。
    # F 为 PyTorch 函数库。softplus(t)=ln(1+exp(t)) 随 t 增大。
    # 有害项输入 0.5−p，增大 p 会降低损失。无害项输入 0.5+p，减小 p 会降低损失。
    # 两组各自对 n 个数求均值再相加，返回单个数，可反向传播到 B 或 s。
    return F.softplus(0.5 - p[:n]).mean() + F.softplus(0.5 + p[n:]).mean()


# ══ 1b 使用的门定义｜这里只定义类。真正建门发生在 1a 训练结束后。
class SigmoidGate:
    # s0 是原始分数的初始标量。self.s [L] 是 L 个块各自一个可训练分数。
    def __init__(self, task, s0):
        self.s = nn.Parameter(torch.full((len(task.layers),), float(s0), device=task.qa.device))

    def value(self, layer):
        # layer 是块号。γ=1/(1+exp(−s)) 是一个标量。s=0 得 0.5，s=1 得约 0.731。
        # 每块所有投影共享 γ，实际增量 γBAx。若 A [r,I]、B [O,r]、x [I]，
        # 先得 r 个特征，再得 O 个修正数，最后乘 γ。I/O 是投影宽度，r 默认 16。
        return torch.sigmoid(self.s[layer])  # s0=1 对应实际门约 0.731


# allowed 为候选编号列表，sel 是第一阶段目标字符串，search 是预训练比例。
# gate_steps 是单独学门的步数。nll 为回答负对数似然，mmd 为负分布差异平方，
# nll_mmd 为两者加权和，dir 约束上面介绍的投影坐标。
# ══ 第一阶段｜本函数执行 1a、1b 和 1c 的分数提取。真正截取前 k 在 run 中。
def rank_layers(task, allowed, sel, search, s0, gate_steps):
    if sel not in ("nll", "nll_mmd", "mmd", "dir"):
        raise ValueError("sel 应为 nll、nll_mmd、mmd 或 dir")
    if not 0 < search <= 1 or gate_steps < 1:
        raise ValueError("search 需在 (0,1] 内，gate_steps 必须为正整数")
    # ref 在 dir 分支由原模型计算一次。smp 是取样器，t1 为临时训练 B 的步数。
    # lam 为组合目标的权重。mods 为投影名到适配器模块的字典。
    ref = dir_ref(task) if sel == "dir" else None
    smp = Sampler(task.rows, task.pairs, task.seed)
    t1 = max(1, round(search * smp.steps))
    lam = None
    # ══ 1a 准备｜全部候选块挂临时适配器，使用冻结 A、新建零 B，不传 gates。
    # 这个 with 覆盖 1a 和 1b，保证两步使用同一批 B。退出时自动恢复原线性层。
    with adapters(task, allowed) as mods:
        # 共用反传函数。这里只定义计算规则，下面两个循环才调用它。
        # 1a 梯度流向 B，1b 梯度流向 s。反传本身不执行参数更新。
        def selection_backward():
            # 1a、1b 共用采样器。组合损失的 λ 只在 1a 首批计算一次。
            nonlocal lam
            # 此时只根据 sel 走一个分支。nonlocal 让两段训练共享同一个 lam。
            # dir 和 mmd 只取语音对。nll_mmd 首批用两种 B 梯度长度之比定 λ，后面不重算。
            if sel == "dir":
                dir_loss(task.qa, smp.pair_batch(), ref).backward()
            elif sel == "mmd":
                mmd_loss(task.qa, smp.pair_batch(), task.ref).backward()
            else:
                lam = backward(task, smp, mods, sel, lam)

        # 1a：只学 B。调度器分母仍是完整训练步数，只走曲线前段。
        # opt 是只更新 B 的优化器，sched 是调度器。111 步×0.45 取整得到 t1=50。
        # 此时还没有门。先让 B 非零，下一阶段改变门才会改变新增输出。
        # ══ 1a 训练｜只更新临时 B。前向 y = base(x) + B(Ax)。
        opt, sched = optimizer(task, mods, smp.steps)
        for _ in range(t1):
            selection_backward()
            update_B(mods, opt, sched)
        # 这里只删除优化器和学习率调度器。B 仍在 mods 里面，下一步继续使用。
        del opt, sched

        # 1b：B 保留已学到的数值，但不再更新。每个块共享一个门。
        # gate 为 SigmoidGate 实例，mod 是单个包装器。冻结 B 只停止求它的梯度，数值保留。
        # ══ 1b 学门｜先冻结已经学好的 B，再单独优化 s。前向 y = base(x) + sigmoid(s_l) B(Ax)。
        gate = SigmoidGate(task, s0)
        for mod in mods.values():
            # 保留 B 的数值，禁止它再接收梯度。下一行挂门，各投影按所属块号取门值。
            mod.B.requires_grad_(False)
            mod.gates = gate
        for step in range(gate_steps):
            selection_backward()
            # g 在这里是长度 L 的梯度向量，不能当成门值。对每块，
            # g_l=(损失对 γ_l 的导数)×γ_l×(1−γ_l)，最后两项来自 sigmoid 求导。
            g = gate.s.grad
            if step == 0:
                # peak 是候选梯度绝对值最大值。eta 是首步定下的标量学习率。
                # 例如 g=(−0.20,0.10,−0.05)，peak=0.20，eta=0.1/0.20=0.5。
                # 从 s=(1,1,1) 减 eta×g，得到 (1.10,0.95,1.025)。之后清梯度，保留步长。
                peak = float(g[allowed].abs().max())
                if peak == 0:
                    raise ValueError("门梯度全零，无法确定 ILA 步长")
                eta = 0.1 / peak       # 限定首步 s 的最大变化量，不是 γ 的变化量
            with torch.no_grad():
                # 本阶段唯一的参数更新。改的是分数 s，B 与 A 均不变。
                gate.s -= eta * g      # 后续也沿用首步确定的 η
            gate.s.grad = None

        # 离开 with 时卸下所有临时适配器，带出去的只有分数和统计量。
        # scores 是候选块号到最终原始分数的字典。sigmoid 递增，因此按 s 排和按 γ 排等价。
        # ══ 1c 第一步｜把候选块的分数复制成普通浮点数。这里还没有选出 k 个块。
        scores = {i: float(gate.s[i].detach()) for i in allowed}
        # ══ 丢弃临时 B 和门｜return 会先退出 with，执行 layer_core.adapters 的 finally。
        # detach 把每个包装器换回原线性层，所有候选块的旧 B 和门都从模型卸下。
        # 返回的是分数、试训步数和 λ。分数可以留作分析，门参数和 B 不会传给正式训练。
        return scores, t1, lam


# k 是保留块数。先按 task.xmass 决定候选列表，模型主干始终完整。
# ══ 总入口｜从这里按执行顺序读。先筛候选，再学门、选块，最后从零重训。
def run(task, k=14, sel="nll", search=0.45, s0=1.0, gate_steps=64):
    allowed = candidates(task)
    if not 1 <= k <= len(allowed):
        raise ValueError("k 超出候选范围")
    # sel_lam 记录第一阶段的 λ。keep 为升序块号列表，前例三选二应取第一个和第三个。
    # result 是正式训练结果字典。fit 从头建立 B，不继承门值或试训权重。
    # 默认例子的循环数为 50+64+111，三段每一步的实际开销不一定相同。
    # ══ 调用第一阶段｜返回到这里时，临时 B 和门已经全部卸下。
    scores, t1, sel_lam = rank_layers(task, allowed, sel, search, s0, gate_steps)
    # ══ 1c 第二步｜按 s 降序截取前 k 个，再按块编号升序显示。
    # 例如 scores={9:0.8,12:1.1,17:0.9}，k=2 得 keep=[12,17]。只保留编号。
    keep = top_k(scores, k)             # 1c：按 s 排名，不取绝对值
    # ══ 第二阶段｜只把选中层号 keep 和原始任务 task 交给 fit。
    # ① 重新读取 task.A 中这些块的冻结 A，所有未选块保持原线性层。
    # ② 每个选中投影都新建 B=0，连入选块的旧 B 也不复用。
    # ③ 不传门，直接算 y=base(x)+B(Ax)。从头走完整预算，按 task.loss 只训练新 B。
    # ④ 下方返回的 scores 是记录，不参与正式前向。具体执行点见配套 layer_core.py。
    result = fit(task, keep)            # 2：重新建 B、采样器和优化器，同 layers
    return dict(result, scores=scores, pretrain_steps=t1, gate_steps=gate_steps,
                selection_lam=sel_lam)
