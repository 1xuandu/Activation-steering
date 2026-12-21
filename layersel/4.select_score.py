"""score｜初始梯度打分
选了10层（k=10），sora选了14层，ila是根据超参数搜索结果确定



原 selection.py:55–87、105–109。

按梯度分数决定哪个block挂AB矩阵


单个位置 y = base(x) + B(Ax)。记 δ = ∂L/∂y，则 ∂L/∂B = δ(Ax)ᵀ。
B=0 使增量为零，但这个导数仍可能非零，因此不必先更新 B。

令 b 为批次，l 为块，j 为块内投影，P_l 为该块全部 B 的元素数。
    G_blj = ∇B_lj NLL_b + λ ∇B_lj (−MMD²_b)
    score_l = Σ_b Σ_j ‖G_blj‖²_F / (8 P_l)
先合并两个梯度，再逐元素平方。计算的是批梯度均方，区别于逐样本 Fisher。
调用：from select_score import run
      result = run(task, k=14)
"""

from layer_core import Sampler, adapters, backward, candidates, fit, layer_of, top_k

# GRAD_BATCHES 是测量次数，整数 8。每次换数据，不更新 B。
# NLL 是回复负对数似然，MMD² 衡量两类提示末位的分布差异，λ 是标量权重。
GRAD_BATCHES = 8


# task 是 layer_core.Task 实验对象。smp 是取样器，分别抽 8 条监督样本和 4 对语音。
def grad_scores(task):
    smp = Sampler(task.rows, task.pairs, task.seed)
    # i 是块号。total 存每块的梯度平方累计值，count 存每块 B 的元素总数。
    # 两者都是块号到数字的字典，原模型各 32 项。lam 表示 λ，None 表示首批尚未计算。
    total = {i: 0.0 for i in task.layers}
    count = {i: 0 for i in task.layers}
    lam = None

    # 原代码这里使用完整 A。即便某块最终被过滤 也参与打分阶段的 λ
    # mods 是路径 name 到包装器 mod 的字典。每个 B [O,r] 有 O×r 个参数。
    # 例如输出宽度 O=4096，秩 r=16，一个投影有 65536 个数。先按块累加作分母
    with adapters(task, task.layers) as mods:
        for name, mod in mods.items():
            count[layer_of(name)] += mod.B.numel()  # 统计标量数，不能只数投影

        for _ in range(GRAD_BATCHES):
            # 固定使用组合目标，即使 task.loss 为 nll。首批 λ = ‖g_N‖ / ‖g_M‖。
            # backward 在 layer_core.py。它把两种梯度各自展平后算长度，
            # 首批取 λ=‖∇NLL‖/‖∇(−MMD²)‖。后续 7 批沿用这个数。
            lam = backward(task, smp, mods, "nll_mmd", lam)
            for name, mod in mods.items():
                # G 与当前 B 同形。若某两项的梯度分别为 (3,1)、(−1,2)，λ=2，
                # 先加权相加得到 (1,5)，再平方求和得到 1²+5²=26，累计到同一块。
                G = mod.B.grad                      # 合并后的 [out,16] 梯度
                total[layer_of(name)] += float(G.square().sum())
                mod.B.grad = None                   # 下一批独立计分，不做 opt.step()

    # scores 为每块一个标量。假设该块只有 2 个参数，另七批各贡献 10，
    # 最终分数 (26+7×10)/(8×2)=6。除以参数数，避免只因矩阵大就有更大的和。
    scores = {i: total[i] / (GRAD_BATCHES * count[i]) for i in task.layers}
    return scores, lam


# k 是保留数量，allowed 是排除峰值突增块后的整数列表。
def run(task, k=14):
    allowed = candidates(task)
    # score_lam 为打分用的权重。selected 是按分数降序取前 k，再按块号升序排列的列表。
    scores, score_lam = grad_scores(task)
    selected = top_k({i: scores[i] for i in allowed}, k)
    # 只传层号。正式训练重新取样、重建 B，若用组合损失还要重新求 λ。
    # result 为正式训练字典。其 lam 由入选层重算，可能不同于 score_lam。
    result = fit(task, selected)
    return dict(result, scores=scores, candidates=allowed, score_lam=score_lam)
