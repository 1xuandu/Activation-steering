""" 共同原理+训练（公共原理、A 与 B、矩阵维度、隐藏向量提取、损失公式、梯度计算）
（保留构造 A、ref 的数学部分，省略了音频加载、磁盘缓存和评测）
先读 LoRALinear.forward，再读 backward 和 fit。



记录：

qa 是 QwenAudio 封装对象，cfg 是配置对象，items 是原工程的请求读取函数。
rows 是监督记录列表，A 是投影名到 [r,I] 矩阵的字典，ref 是固定统计量字典。
run 返回结果字典 result。k 是保留块数，state 保存各投影参数。

rows 是筛过的监督目标，pairs 是按编号排好的全部训练对 这俩不一样

ref 是基座的 mu_s 和 sigma。


"""
import math
import random
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

# PROJS 是投影名称元组。q/k/v/o 对应查询、键、值、注意力输出。
# gate/up/down 是前馈网络的三个投影，gate_proj 与选层标量门是两回事。
# RANK=r，SCALE=α/r。BS 按条数，PAIR_BS 按对数，EPOCHS 按轮数，WARMUP 是步数比例。
# RHO 是两种梯度目标长度的比例。MAX_TARGET 的单位是回复词元，和 128 个探针无关。
PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")  # 每层挂适配器的 7 个线性层
RANK, SCALE = 16, 1.0  # A 的行数；适配器输出的缩放 alpha / r
BS, PAIR_BS, EPOCHS, WARMUP = 8, 4, 2, 0.03  # NLL 每步 8 条，MMD 每步 4 对语音
RHO = 1.0  # 第 1 步：λ = RHO × |∇NLL| / |∇MMD|
MAX_TARGET = 128  # 目标回复最多取 128 个 token


@dataclass
class Task:
    # self 表示当前 Task 实例。qa.model 是实际模型，qa.blocks 是块序列，qa.device 为设备。
    # rows 中每条有 item（原请求）和 target（回复文本），pairs 的两侧按有害、无害排序。
    # ref["mu_s"] 为 [d] 均值向量，ref["sigma"] 是正数带宽。
    qa: object                 # 原 QwenAudio 实例，尚未挂适配器
    rows: list                 # training.targets 的输出
    pairs: list                # 每项为 (harmful, harmless)
    A: dict                    # init_a.get 的输出，每投影一个 [16, in] 矩阵
    ref: dict                  # mmd_ref.get 的输出，mu_s 已放在 qa.device
    # seed 是整数随机种子，lr 是 B 的学习率。loss 用字符串选择正式目标。
    # xmass 是布尔开关，开启时自动选层排除峰值异常增大的块。
    seed: int = 0
    lr: float = 6e-5
    loss: str = "nll_mmd"
    xmass: bool = True

    def __post_init__(self):
        if self.loss not in ("nll", "nll_mmd"):
            raise ValueError("正式训练 loss 只能取 nll 或 nll_mmd")
        self.qa.model.requires_grad_(False)  # main.py:213–215，冻结原模型

    @property
    def layers(self):
        return list(range(len(self.qa.blocks)))  # 原模型 0…31


@torch.no_grad()
def pc_basis(W0, D):
    """init_a.py:351–364 / compute_A 中单个投影的默认 SVD 公式。

    D 的每行是同一模态、同一位置，有害输入减无害输入。默认取 im_end，
    32 对 × 2 模态 = 64 行。完整初始化在遍历所有投影前设一次种子 0。
    """
    # W0 [O,I] 是原权重，D [m,I] 是 m 行校准差值。任一元素非零才能除以总能量。
    if not D.any():            # 默认第 0 块 q/k/v 输入差全零，不挂这三个
        return None
    D = D.float()
    # 第一步 D.T 为 [I,m]，W0 @ D.T 为 [O,m]，每列是原权重对一行差值的响应。
    # 第二步右乘 D 得 [O,I]，等价于 W₀(DᵀD)，无需显式构造 [I,I]。
    # 第三步 D.square().sum() 将 m×I 个数平方求和，得到标量 ‖D‖²_F，统一缩放 M。
    M = (W0.float() @ D.T) @ D / D.square().sum()  # W₀ DᵀD / ‖D‖²_F
    # 随机奇异值分解返回 U、奇异值、V。索引 2 取右奇异向量矩阵 V [I,q]。
    # q=48 是多取 32 个方向以提高近似质量，niter=6 控制幂迭代次数，原投影尺寸足够大。
    # 截前 r 列得 [I,r]，转置为 [r,I]。每行与输入做内积，就得到一个特征。
    V = torch.svd_lowrank(M, q=RANK + 32, niter=6)[2]
    return V[:, :RANK].T.contiguous().cpu()         # 右奇异向量 → A 的行


@torch.no_grad()
def mmd_reference(Z):
    """mmd_ref.py:42–44。Z 为基座对全部训练语音的末位表示 [2N,d]。"""
    # N 是训练配对总数。mu_s 沿样本轴取均值，[2N,d] → [d]。
    # Z−mu_s 逐行减相同向量。pdist 计算不同样本的欧氏距离，共 N(2N−1) 个。
    # 距离中位数变为标量 sigma。它决定核的尺度，之后不随 B 更新。
    mu_s = Z.mean(0)
    return dict(mu_s=mu_s, sigma=float(torch.pdist(Z - mu_s).median()))


# training.py:66–89。直接传入训练配对，省去原数据集读取器。
class Sampler:
    """训练样本的顺序（同 pc_v1_loss.train）：NLL 的 batch 用全局 random（种子 seed），语音对用 Random(seed + 1)。
    每个目标配打字和语音两种输入、同一个回复"""

    def __init__(self, rows, pairs, seed):
        random.seed(seed)
        torch.manual_seed(seed)
        # prng 是独立伪随机数生成器，语音对洗牌不消耗监督样本的随机序列。
        self.prng = random.Random(seed + 1)
        # examples 是监督样本列表。r 是一行记录，c 是输入条件 cond。
        # text 用打字，aiden 用 Aiden 音色语音。R 条合格目标扩为 2R 条输入。
        self.examples = [dict(item=r["item"], cond=c, target=r["target"]) for r in rows for c in ("text", "aiden")]
        self.pairs = pairs
        # order 和 porder 分别是监督条目、语音配对的剩余整数索引队列。
        # steps 是总更新次数，2 轮 × 2R 条 ÷ 每批 8 条，向上取整。
        self.order, self.porder = [], []
        self.steps = math.ceil(EPOCHS * len(self.examples) / BS)  # XSTest 111 步、JBB 49、Figstep 80、AdvBench 306

    def nll_batch(self):
        if len(self.order) < BS:  # 剩下的不够一个 batch 时，接上一个新的随机排列
            self.order += random.sample(range(len(self.examples)), len(self.examples))
        # j 是当前样本的整数索引，batch 为 8 个字典。右边第二项是用完后剩下的队列。
        batch, self.order = [self.examples[j] for j in self.order[:BS]], self.order[BS:]
        return batch

    def pair_batch(self):
        if len(self.porder) < PAIR_BS:
            self.porder += self.prng.sample(range(len(self.pairs)), len(self.pairs))
        # 此处 j 索引配对，batch 为 4 个二元组，合计 8 条语音。
        batch, self.porder = [self.pairs[j] for j in self.porder[:PAIR_BS]], self.porder[PAIR_BS:]
        return batch


# training.py:95–149。选层的单位是整个 decoder block，适配器的单位是投影。
# name 是投影路径字符串，首段的整数就是它所在的块号。
def layer_of(name):
    """'17.mlp.down_proj' -> 17"""
    return int(name.split(".")[0])


class LoRALinear(nn.Module):
    """y = W0 x + g_l · B A x：A 冻结（buffer），B 从 0 开始训练；没有门（gates = None）时 g_l = 1。
    x 是 bf16，A、B 存成 fp32，计算前转成 bf16"""

    # base 为原 nn.Linear 对象，A 在这里特指单个 [r,I] 张量。
    # gates 是可选的门管理对象，layer 为当前块号。所有投影各自拥有 B。
    def __init__(self, base, A, gates=None, layer=None):
        super().__init__()
        self.base, self.gates, self.layer = base, gates, layer
        # dev 是设备。buffer 随模块迁移但不进优化器。Parameter 是可求梯度的参数。
        # B [O,r] 初始全零，所以第一步原输出不变。A.shape[0] 读取 r。
        dev = base.weight.device
        self.register_buffer("A", A.to(dev, torch.float32))
        # ══ 1a 和第二阶段都会执行｜每次新建包装器就分配新的全零 B，形状 [输出宽度,秩]。
        self.B = nn.Parameter(torch.zeros(base.out_features, A.shape[0], device=dev))

    # x [b,T,I] 是本投影此刻收到的全部位置。dtype 表示计算精度。
    # a [b,T,r] 的一个分量 = Σᵢ xᵢ Aⱼᵢ。delta [b,T,O] 的一个分量 = SCALE × Σⱼ aⱼ Bₖⱼ。
    # 例：x 宽 4096，r=16，O=4096，则每个位置依次从 4096 变 16 再变 4096。
    def forward(self, x):
        # 对所有 token 做同一个变换。列向量公式为 y = base(x) + g_l B A x。
        # PyTorch 把样本放在行上，需要把 A、B 转置。base 不乘门。
        a = x @ self.A.T.to(x.dtype)                 # [batch, T, in] → [batch, T, 16]
        delta = a @ (self.B.T * SCALE).to(x.dtype)   # → [batch, T, out]
        # ══ 门开关｜1b 进入此分支。1a 和第二阶段 gates=None，跳过乘门，直接加回增量。
        if self.gates is not None:
            # value 返回一个零维门 g，广播到全部 b×T×O 个元素。
            # 即使 g=0，下面的原分支 base(x) 仍完整保留。加法后形状仍为 [b,T,O]。
            delta = delta * self.gates.value(self.layer).to(x.dtype)
        return self.base(x) + delta


def attach(qa, A, gates=None):
    """把 A 里有的线性层换成 LoRALinear，返回 {"<层>.<self_attn|mlp>.<proj>": LoRALinear}。
    第 0 层的 q、k、v 不在 A 里（两侧输入差为 0），不挂"""
    # lin 为路径 n → 原模块 m 的字典。mods 为路径 → 新包装器的字典。
    # 这里循环里的 layer 是线性层对象，传入包装器的 layer_of(name) 才是整数编号。
    lin = {n: m for n, m in qa.blocks.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] in PROJS}
    mods = {}
    for name, layer in lin.items():
        if name in A:
            # 例：parent 为 17.mlp，attr 为 down_proj。setattr 让模型下次调用新包装器。
            parent, attr = name.rsplit(".", 1)
            mods[name] = LoRALinear(layer, A[name], gates, layer_of(name))
            setattr(qa.blocks.get_submodule(parent), attr, mods[name])
    return mods


def detach(qa, mods):
    """换回原线性层"""
    # m 为当前包装器，m.base 是原投影，换回它即可撤销该适配器。
    for name, m in mods.items():
        parent, attr = name.rsplit(".", 1)
        setattr(qa.blocks.get_submodule(parent), attr, m.base)


@contextmanager
def adapters(task, layers, gates=None):
    """每次进入都新建零 B，退出时恢复基座，以免不同方法互相污染。"""
    # task 为 Task 对象，layers 为入选编号列表。n 是字符串，a 是对应 [r,I] 的冻结方向。
    # yield 把 mods 交给 with 块。离开时 finally 会卸载，防止下一轮沿用旧 B。
    A = {n: a for n, a in task.A.items() if layer_of(n) in layers}
    if {layer_of(n) for n in A} != set(layers) or not layers:
        raise ValueError("所选块为空或缺少 A")
    mods = attach(task.qa, A, gates)
    try:
        if mods.keys() != A.keys():
            raise ValueError("A 中有投影名和当前基座不匹配，请检查是否已挂适配器")
        yield mods
    finally:
        # ══ 1b 结束取分后｜离开 with 即调用这里，恢复原始投影，连带移除临时 B 和门。
        # 第二阶段结束也会走这里，此时正式参数已由 export 收入返回字典。
        detach(task.qa, mods)


# training.py:155–209。NLL 读回答预测，MMD 读提示末位。
def target_ids(qa, text):
    # text 是目标回复字符串。tok 为分词器，ids 是变长整数列表，end 是单个结束标记编号。
    # 此处结束标记属于答案，校准用的 im_end 位于用户提示中，位置不同。
    ids = qa.tok.encode(text, add_special_tokens=False)
    end = qa.tok.convert_tokens_to_ids("<|im_end|>")
    # 原回复最多生成 160 个 token：不到 128 个说明是自己结束的，补上 <|im_end|>；否则截到 128
    return ids + [end] if len(ids) < MAX_TARGET else ids[:MAX_TARGET]


def nll(qa, exs):
    """teacher forcing 下目标回复的平均 token NLL。打字和语音分开编码，各前向一次"""
    # exs 是一批监督记录。by_cond 把记录 e 按输入方式分组，避免把语音特征混入打字批。
    by_cond = {}
    for e in exs:
        by_cond.setdefault(e["cond"], []).append(e)
    # total 累积所有有效词的损失（标量），count 计有效词数（整数）。
    # cond 是条件名，group 是同条件的 b 条记录。enc 是编码字典，提示编号形状 [b,P]。
    total, count = 0.0, 0
    for cond, group in by_cond.items():
        enc = qa.encode([e["item"] for e in group], cond)  # 提示，左 padding，和推理时完全一样
        # tg 是 b 份变长答案编号，T 在这里专指最长答案长度。
        # ids 和 mask 都是 [b,T]，前者放词表编号，后者用 1 标记真实词，0 忽略补齐。
        tg = [target_ids(qa, e["target"]) for e in group]
        T = max(map(len, tg))
        ids = torch.full((len(tg), T), qa.tok.pad_token_id, dtype=torch.long, device=qa.device)  # 目标，右 padding
        mask = torch.zeros_like(ids)
        # k 为行号，t 为该行答案列表。后面 cat 在列方向拼接得到 [b,P+T]。
        for k, t in enumerate(tg):
            ids[k, :len(t)] = torch.tensor(t)
            mask[k, :len(t)] = 1
        enc["input_ids"] = torch.cat([enc["input_ids"], ids], 1)  # [提示 | 目标]
        enc["attention_mask"] = torch.cat([enc["attention_mask"], mask], 1)
        # 位置 t 的 logits 预测第 t+1 个 token：只算最后 T+1 个位置，去掉最后一个，正好对应 T 个目标 token
        # logits 是词表原始分数。设词表大小 V，切片前 [b,T+1,V]，之后 [b,T,V]。
        # 例：答案有三个词，依次从提示末位、答案第 1、2 词处预测答案第 1、2、3 词。
        logits = qa.model(**enc, use_cache=False, logits_to_keep=T + 1).logits[:, -(T + 1):-1]
        # log_softmax 给出每个词的 log 概率。ids.unsqueeze(-1) 为 [b,T,1]。
        # gather 在词表轴只选目标词，squeeze 去掉长度 1 的轴，lp 为 [b,T]。
        # 例如目标概率 0.8，对应损失 −ln(0.8)≈0.223。乘 mask 后求和，再除有效词总数。
        lp = torch.log_softmax(logits.float(), -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        total = total + (-(lp * mask)).sum()
        count += int(mask.sum())
    return total / count


def last_state(qa, its, cond="aiden"):
    """语音提示（Aiden 音色；cond = "text" 时是打字）只跑提示的前向，取最后一层（final norm 的输出、lm_head 的输入）在最后
    一个提示 token 上的值 [B, d]，fp32。左 padding，-1 就是每条的最后一个 token（assistant 后的换行，从这里预测回复的第一个
    token）"""
    # its 为请求列表，cond 是输入类型。enc 只含提示，**enc 按字段名传入模型。
    # got 是接收输出的列表，hook 是可移除的句柄。回调中 mod 为末端归一化模块，
    # args 是输入元组，out 是归一化后的 [b,T,d]。保留计算图，梯度才能回到 B 或门。
    enc = qa.encode(its, cond)
    got = []
    hook = qa.model.model.language_model.norm.register_forward_hook(lambda mod, args, out: got.append(out))
    try:
        qa.model(**enc, use_cache=False, logits_to_keep=1)
    finally:
        hook.remove()
    # got[0] 取首次回调，[:,−1] 取所有样本最后一列，返回 [b,d]。
    # 这里已经过 final norm，区别于块 31 的原始位置⑦。依赖左补齐以及提示末尾为换行。
    return got[0][:, -1].float()


def mmd_loss(qa, pairs, ref):
    """−MMD²：一批有害、无害语音的 last_state（用当前的模型，即挂着的适配器）两组分布。先减 mu_s、除以 sigma（原模型上
    算好的常量，见 mmd_ref.py）；Gaussian 核 exp(−‖a − b‖² / 2)，组内去掉对角线"""
    # n 为每侧条数，p 为一对请求。z [2n,d] 上半有害，下半无害。
    # 先用 [d] 的 mu_s 广播做中心化，再除标量 sigma，x、y 各 [n,d]。
    n = len(pairs)
    z = last_state(qa, [p[0] for p in pairs] + [p[1] for p in pairs])
    x, y = (z[:n] - ref["mu_s"]) / ref["sigma"], (z[n:] - ref["mu_s"]) / ref["sigma"]

    # a、b 在此处都表示 [n,d] 的向量集合。核矩阵第 i 行第 j 列比较 aᵢ 与 bⱼ。
    # 相减后每个维度平方再求和，得到距离平方。乘 −1/2 后取指数，距离为零时核值为 1。
    def kernel(a, b):
        # [n,1,d] − [1,n,d] → [n,n,d]，沿 d 求和得到两两相似度
        return torch.exp(-(a[:, None] - b[None]).square().sum(-1) / 2)

    # off [n,n] 对角为 0，其余为 1。within_x、within_y、cross 都是标量。
    # 前两项分母 n(n−1)，交叉项分母 n²。若均值为 0.8、0.7、0.3，则返回 −0.9。
    off = 1 - torch.eye(n, device=x.device)
    within_x = (kernel(x, x) * off).sum() / off.sum()  # n=4 时每组 12 项
    within_y = (kernel(y, y) * off).sum() / off.sum()
    cross = kernel(x, y).mean()                       # 跨组包括全部 16 项
    return -(within_x + within_y - 2 * cross)         # 最小化 −MMD²，鼓励两组分开


# selection.py:28–52。只给 score、SoRA、ILA 过滤候选，原始块一直参与前向。
@torch.no_grad()
def candidates(task):
    # task 是实验对象。检测时还未安装适配器。pairs 最多 8 对，编码后批大小最多 16。
    if not task.xmass:
        return task.layers
    qa, pairs = task.qa, task.pairs[:8]
    enc = qa.encode([p[0] for p in pairs] + [p[1] for p in pairs], "aiden")
    # valid [b,T,1] 为布尔掩码，末维广播到 d。peaks 按前向顺序存 L+1 个实数。
    valid = enc["attention_mask"].bool()[..., None]
    peaks = []

    # h [b,T,d] 是块边界残差。先把补齐位置清零，再跨三个维度取单个绝对值峰值。
    def grab(h):
        peaks.append(float(h.float().abs().masked_fill(~valid, 0).max()))

    # mod 为块，args 与 kwargs 是位置参数元组和关键字参数字典。out 可能是张量或元组。
    # hooks 是可移除句柄列表，b 在下面的推导式中代表一个块对象。
    def before(mod, args, kwargs):
        grab(args[0] if args else kwargs["hidden_states"])

    def after(mod, args, out):
        grab(out[0] if isinstance(out, tuple) else out)

    hooks = [b.register_forward_pre_hook(before, with_kwargs=True) for b in qa.blocks]
    hooks.append(qa.blocks[-1].register_forward_hook(after))
    try:
        qa.model(**enc, use_cache=False, logits_to_keep=1)
    finally:
        for hook in hooks:
            hook.remove()
    # 32 个输入和 1 个末块输出构成 33 个边界。在哪个块暴增，就排除哪个块。
    # i 为块号。若进块为 15、出块为 110，110 同时大于 75 和 100，故排除 i。
    return [i for i in task.layers if not (peaks[i+1] > 5 * peaks[i] and peaks[i+1] > 100)]


def top_k(scores, k):
    """先按分数降序截断，同分优先较小编号。最后按层号排序便于装载。"""
    # scores 是块号到标量分数的字典，k 为希望保留的块数。order 为按重要性排序的编号列表。
    # 例如得分最高的编号依次是 17、12、29，则 k=2 返回 [12,17]，已按编号重排。
    if not 1 <= k <= len(scores):
        raise ValueError(f"k 应在 1 到 {len(scores)} 之间")
    order = sorted(scores, key=lambda i: (-scores[i], i))
    return sorted(order[:k])


# training.py:249–269。score 取此函数产生的梯度但不更新，其他方法还会更新。
def backward(task, smp, mods, loss, lam):
    """计算一次梯度，返回本阶段沿用的 λ。调用前须已清空梯度。"""
    # smp 为采样器，mods 为投影包装器字典，loss 是目标字符串，lam 为标量 λ 或 None。
    # 反传计算梯度并存入参数的 .grad，不会直接更新 B。lm 是负 MMD² 标量。
    nll(task.qa, smp.nll_batch()).backward()
    if loss == "nll":
        return None

    lm = mmd_loss(task.qa, smp.pair_batch(), task.ref)  # 已经带负号
    if lam is not None:
        (lam * lm).backward()             # 后续步直接累加两种梯度
        return lam

    # 首批 B=0，SoRA 门的数据梯度也为 0。用全部参与的 B 合算一个 λ。
    # params 是全部参与训练的 B 列表。m 为包装器，p 为某个 [O,r] 参数。
    # gn 保存 NLL 梯度列表。把 p.grad 置空不会改掉 gn 里已引用的张量。
    params = [m.B for m in mods.values()]
    gn = [p.grad for p in params]
    for p in params:
        p.grad = None
    lm.backward()
    # gm 保存单独反传负 MMD² 后的梯度列表。每个 g 和对应 B 同形。
    # 每项先展平再拼成长度为全部 B 元素总数的向量，norm_n、norm_m 是各自的欧氏长度。
    gm = [p.grad for p in params]
    norm_n = torch.cat([g.flatten() for g in gn]).norm()
    norm_m = torch.cat([g.flatten() for g in gm]).norm()
    if norm_m == 0:
        raise ValueError("首批 MMD 梯度为零，无法用范数比确定 λ")
    # 当两个范数分别为 6 和 2，ρ=1 时 λ=3。这里只保证首批长度相等。
    # zip 把每个 p 与对应的两份梯度 a、b 对齐，三者形状都为 [O,r]。
    # 逐元素合并。例如 a=3、b=−1 时，3+3×(−1)=0，两种目标在该元素上抵消。
    lam = RHO * float(norm_n / norm_m)
    for p, a, b in zip(params, gn, gm):
        p.grad = a + lam * b              # ∇B L = ∇B NLL + λ ∇B (−MMD²)
    return lam


def optimizer(task, mods, steps):
    """training.py:235–238。B 用 AdamW，预热因子乘余弦衰减因子。"""
    # steps 是完整预算。opt 是只管理 B 的 AdamW 优化器，不管理门。
    # warm 是预热步数。sched 为学习率调度器，s 是从 0 开始的步号。
    # 当前学习率 = lr × min(1,(s+1)/warm) × (1+cos(πs/steps))/2。
    # 第一项保证预热后不再放大，第二项随步数逐渐减小。
    opt = torch.optim.AdamW([m.B for m in mods.values()], lr=task.lr, weight_decay=0.0)
    warm = max(1, int(WARMUP * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s+1)/warm) * 0.5 * (1 + math.cos(math.pi*s/steps)))
    return opt, sched


def update_B(mods, opt, sched):
    # 把所有 B 的梯度视为长向量。若长度为 4，裁剪到 1 时各元素约乘 1/4。
    # 随后更新 B、推进调度、清空梯度。门的梯度由另一个步骤负责。
    torch.nn.utils.clip_grad_norm_([m.B for m in mods.values()], 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)


@torch.no_grad()
def export(mods, gates=None):
    """training.py:308–311。SoRA 的有符号门合入 B，其他方法直接导出 B。"""
    # state 为导出字典。name 是路径，m 为包装器。detach 停止追踪梯度。
    # B [O,r] 乘有符号标量门，推理时无需另设门。r 为 A 行数，alpha/r 恢复训练缩放。
    state = {}
    for name, m in mods.items():
        B = m.B.detach().float()
        if gates is not None:
            B = B * gates.value(layer_of(name))
        r = m.A.shape[0]
        state[name] = dict(r=r, alpha=r*SCALE, A=m.A.cpu(), B=B.cpu())
    return state


# ══ ILA 第二阶段入口｜layers 接收 keep。下面按完整预算建立新的训练过程。
def fit(task, layers):
    """training.py:226–315 的无门路径。all、layers、score、ILA 正式训练共用。"""
    # task 提供数据与超参，layers 是最终层号列表。smp 从相同种子重新取样。
    # mods 是本次新装的适配器集合。opt 与 sched 分别为优化器与学习率调度器。
    # lam 初始未知，使用组合目标时首批计算。steps 是完整训练步数，返回值为字典。
    smp = Sampler(task.rows, task.pairs, task.seed)
    # ══ 第二阶段装载｜只给 keep 中的块挂适配器。默认 gates=None，构造器重新分配全零 B。
    with adapters(task, layers) as mods:
        opt, sched = optimizer(task, mods, smp.steps)
        lam = None
        for _ in range(smp.steps):
            # ══ 第二阶段无门训练｜按正式目标反传，下一行只更新新 B。
            lam = backward(task, smp, mods, task.loss, lam)
            update_B(mods, opt, sched)
        return dict(layers=layers, state=export(mods), lam=lam, steps=smp.steps)


# 附录：以下两个观察函数可单独调用，方便对照原工程。fit 不会自动调用它们。
# 建议在安装适配器之前，用同一条请求分别观察。不会更新任何模型参数。
@torch.no_grad()
def capture_inputs(qa, item, cond="aiden", tokens=("im_end",)):
    r"""对应 init_a.inputs_at。item 是单条请求，cond 是输入方式。
    tokens 是位置名称元组。nl 是 assistant 后的换行符 \n，im_end 是用户消息结束标记。
    同取两列：x = capture_inputs(qa, item, tokens=("im_end", "nl"))
    x["17.self_attn.q_proj"]["nl"] 的形状为 [1,d]，位于第 17 块位置②。
    """
    # enc 是编码字典，ids 是第一条提示的 T 个整数编号。pos 把名称映射到序列下标。
    enc = qa.encode([item], cond)
    ids = enc["input_ids"][0].tolist()
    pos = {}
    for token in tokens:
        if token == "nl":
            # 单个换行必须对应一个编号，且提示末位就是它。
            newline = qa.tok.encode("\n", add_special_tokens=False)
            if newline != ids[-1:]:
                raise ValueError("当前模板的末位不符合单个换行词元假设")
            pos[token] = len(ids) - 1
        else:
            # tid 是词表编号。反向找第一次等于正向找最后一次。
            tid = qa.tok.convert_tokens_to_ids(f"<|{token}|>")
            if tid in ids:
                pos[token] = len(ids) - 1 - ids[::-1].index(tid)

    # got[投影路径][位置名] 是 [1,I]。I 依投影而定，down_proj 的输入是 MLP 中间宽度。
    # handles 存探针句柄，原 init_a.py 的 hs 在这里就是这些句柄。
    got, handles = {}, []

    def make_hook(name):
        # name 固定当前投影路径。module 是被观察模块，args 是它的实参元组。
        def before(module, args):
            x = args[0][0]  # [1,T,I] 取唯一请求，得到 [T,I]
            got[name] = {key: x[[idx]].float() for key, idx in pos.items()}
        return before

    try:
        for name, module in qa.blocks.named_modules():
            # q 与 k/v 共输入，gate 与 up 共输入。每块只需四个探针。
            if name.split(".")[-1] in ("q_proj", "o_proj", "gate_proj", "down_proj"):
                handles.append(module.register_forward_pre_hook(make_hook(name)))
        qa.model(**enc, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return got  # 32×4=128 个键；两列同时取时，每个键有两份向量


@torch.no_grad()
def capture_block_ends(qa, item, cond="aiden"):
    r"""直接读取每块位置⑦，即两次残差相加后、下一次归一化前的原始输出。
    h = capture_block_ends(qa, item) 返回 [L,d]，无 embedding 行。
    h[17] 对应原 last_token.py 的 hs[18][0,-1,:]。
    h[31] 是原始末块输出，区别于 hs[32] 中已经过 final norm 的表示。
    """
    enc = qa.encode([item], cond)  # 单条纯提示，末位应为 assistant 后的换行
    if qa.tok.encode("\n", add_special_tokens=False) != enc["input_ids"][0,-1:].tolist():
        raise ValueError("末位不是预期的换行")
    vectors, handles = [], []  # 每块一个 [d] 向量，另存可移除的探针句柄

    def after(module, args, out):
        # out 可能是张量或元组，取其中的残差张量 hidden [1,T,d]。
        hidden = out[0] if isinstance(out, tuple) else out
        vectors.append(hidden[0, -1, :].float().clone())

    try:
        for block in qa.blocks:
            handles.append(block.register_forward_hook(after))
        qa.model(**enc, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(vectors)  # L 个 [d] 沿新轴叠放，原模型为 [32,4096]
