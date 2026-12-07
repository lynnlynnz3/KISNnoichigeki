"""R768: DeepSeek-V4.1-Flash-1017 の DSpark（GGUF arch `dflash`、DSV4 版）を自動微分できる PyTorch で書き起こす。

参照：llama.cpp の src/models/dflash.cpp（graph_dsv4）と deepseek4.cpp（hc・attention）、llama-graph.cpp（MoE）、
TensorFold の dspark.py（draft の窓：文脈は最新 128 位置＋block の全行、block 内は mask なし）。

DSpark の 1 回の draft：
  文脈：本体の層 38・39・40 の入力（hc 平均）を連結した 15360 次元 → fc → RMSNorm(enc.output_norm) = inp_g。
        各層の K=V は RMSNorm(wkv(inp_g)) の末尾 64 次元に RoPE。位置は n-128 .. n-1。
  block：[anchor（確定済みの最後の token）, MASK ×4]、位置 n .. n+4。本体の token_embd を引き、hc 4 本に複製。
        3 層（hyper-connection・MLA 風の attention（K=V、1 head）・MoE 128 選 3＋共有 1）。
        V4.1 の hc：各 sublayer は次の sublayer が使う pre を作る（層 0 は one-hot、最後の FFN の pre で 4 本を畳む）。
  出力：畳んだ hidden → RMSNorm(output_norm) → 本体の output（lm_head）＝ logits。
        Markov：slot i の logits に markov_w2 · markov_w1[prev_i]（prev_0 = anchor、以降は前の slot の token）。
        slot i は位置 n+1+i の token を予測する（sample_from_anchor）。
"""
import math
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

GGUF_PY = Path(os.environ.get('KISN_GGUF_PY', './llama.cpp/gguf-py'))
if GGUF_PY.exists():
    sys.path.insert(0, str(GGUF_PY))
from gguf import GGUFReader, quants  # noqa: E402

N_HC = 4                     # hyper-connection の本数（dflash.hyper_connection.count）
N_TARGET_TAPS = 3            # 本体の層 38・39・40
ROPE_DIM = 64                # dflash.rope.dimension_count（head の末尾 64 次元だけ回す）
BLOCK = 5                    # dflash.block_size
WINDOW = 128                 # dflash.attention.sliding_window（文脈の位置の数）
SUM_CLAMP_MIN = 6.103515625e-5   # MoE の重みの和の下限（llama-graph.cpp と同じ、fp16 の最小正規数）
MASK_TOKEN_FIELD = 'tokenizer.ggml.mask_token_id'
DEFAULT_MAX_CACHED_EXPERTS = 400   # 展開した expert 行列（各 約 23.6 MB）を GPU に置く上限。常駐サーバーと同居できる量


@dataclass
class Config:
    dim: int
    n_head: int
    head_dim: int
    q_rank: int
    o_groups: int
    o_rank: int
    n_expert: int
    n_expert_used: int
    ff_exp: int
    expert_scale: float
    swiglu_limit_exp: float
    swiglu_limit_shexp: float
    norm_eps: float
    hc_eps: float
    hc_iters: int
    rope_base: float
    n_layer: int
    mask_token: int


def read_config(reader):
    def get(key):
        return reader.fields[key].contents()
    return Config(
        dim=get('dflash.embedding_length'), n_head=get('dflash.attention.head_count'),
        head_dim=get('dflash.attention.key_length'), q_rank=get('dflash.attention.q_lora_rank'),
        o_groups=get('dflash.attention.output_group_count'), o_rank=get('dflash.attention.output_lora_rank'),
        n_expert=get('dflash.expert_count'), n_expert_used=get('dflash.expert_used_count'),
        ff_exp=get('dflash.expert_feed_forward_length'), expert_scale=get('dflash.expert_weights_scale'),
        swiglu_limit_exp=get('dflash.swiglu_clamp_exp')[0], swiglu_limit_shexp=get('dflash.swiglu_clamp_shexp')[0],
        norm_eps=get('dflash.attention.layer_norm_rms_epsilon'), hc_eps=get('dflash.hyper_connection.epsilon'),
        hc_iters=get('dflash.hyper_connection.sinkhorn_iterations'), rope_base=get('dflash.rope.freq_base'),
        n_layer=get('dflash.block_count'), mask_token=get(MASK_TOKEN_FIELD))


def dequant(tensor):
    """GGUF の tensor を float32 の numpy（torch の [out, in] の並び）に戻す。"""
    return quants.dequantize(tensor.data, tensor.tensor_type)


def rms_norm(x, weight, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return y * weight if weight is not None else y


def rope_tail(x, pos, base, inverse=False):
    """末尾 ROPE_DIM 次元に RoPE（ggml の NORM 型＝隣り合う 2 つを組にする）。x: [B, T, (H,) D]、pos: [B, T]。"""
    head = x[..., :-ROPE_DIM]
    tail = x[..., -ROPE_DIM:].float()
    half = ROPE_DIM // 2
    freq = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) * 2 / ROPE_DIM)
    ang = pos.float()[..., None] * freq                                  # [B, T, half]
    if tail.dim() == 4:                                                   # head の軸
        ang = ang.unsqueeze(-2)
    cos, sin = torch.cos(ang), torch.sin(ang)
    if inverse:
        sin = -sin
    x0, x1 = tail[..., 0::2], tail[..., 1::2]
    out = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], -1).flatten(-2)
    return torch.cat([head, out.to(x.dtype)], -1)


def swiglu_clamp(gate, up, limit):
    """ggml の swiglu_clamp：gate は上だけ、up は上下を limit で切る。"""
    return F.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)


class ExpertStore:
    """MXFP4 の expert を GGUF のまま持ち、使う expert だけ展開して GPU に置く（凍結。学習しない）。
    preload=True なら全 expert を最初に bf16 で GPU に載せる（約 27 GB）。そうでなければ max_cached 個まで（古い順に捨てる）。"""

    def __init__(self, tensors, n_layer, device, preload, max_cached):
        self.raw = {(il, kind): tensors[f'blk.{il}.ffn_{kind}_exps.weight']
                    for il in range(n_layer) for kind in ('gate', 'up', 'down')}
        self.device = device
        self.cache = OrderedDict()
        self.max_cached = None if preload else max_cached
        if preload:
            for (il, kind), t in self.raw.items():
                for e in range(t.data.shape[0]):
                    self.get(il, kind, e)

    def get(self, il, kind, e):
        key = (il, kind, e)
        w = self.cache.get(key)
        if w is None:
            t = self.raw[(il, kind)]
            w = torch.from_numpy(quants.dequantize(t.data[e:e + 1], t.tensor_type)[0]).to(self.device, torch.bfloat16)
            self.cache[key] = w
            if self.max_cached is not None and len(self.cache) > self.max_cached:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        return w


class DSpark(torch.nn.Module):
    def __init__(self, gguf_path, head_dir, device, preload_experts=False, max_cached_experts=DEFAULT_MAX_CACHED_EXPERTS):
        super().__init__()
        reader = GGUFReader(str(gguf_path))
        self.cfg = cfg = read_config(reader)
        t = {x.name: x for x in reader.tensors}
        self.device = device

        def param(name, shape=None, dtype=torch.float32):
            a = torch.from_numpy(dequant(t[name]).copy())
            if shape is not None:
                a = a.reshape(shape)
            return torch.nn.Parameter(a.to(device, dtype))

        # 文脈の encoder
        self.fc = param('fc.weight')                                     # [dim, 3*dim]
        self.enc_norm = param('enc.output_norm.weight')
        self.out_norm = param('output_norm.weight')
        self.markov_w1 = param('markov_w1.weight')                       # [V, rank]
        self.markov_w2 = param('markov_w2.weight')                       # [V, rank]
        self.conf_proj = param('conf_proj.weight')                       # [1, dim + rank]
        self.layers = torch.nn.ModuleList()
        for il in range(cfg.n_layer):
            p = lambda n, shape=None: param(f'blk.{il}.{n}', shape)      # noqa: E731
            m = torch.nn.Module()
            m.attn_norm, m.ffn_norm = p('attn_norm.weight'), p('ffn_norm.weight')
            m.sinks = p('attn_sinks.weight')
            m.wq_a, m.q_norm, m.wq_b = p('attn_q_a.weight'), p('attn_q_a_norm.weight'), p('attn_q_b.weight')
            m.wkv, m.kv_norm = p('attn_kv.weight'), p('attn_kv_a_norm.weight')
            m.wo_a = p('attn_output_a.weight', (cfg.o_groups, cfg.o_rank, -1))   # [groups, rank, heads_per_group*head_dim]
            m.wo_b = p('attn_output_b.weight')                                   # [dim, groups*rank]
            m.hc_attn = torch.nn.ParameterList([p('hc_attn_fn.weight'), p('hc_attn_scale.weight'), p('hc_attn_base.weight')])
            m.hc_ffn = torch.nn.ParameterList([p('hc_ffn_fn.weight'), p('hc_ffn_scale.weight'), p('hc_ffn_base.weight')])
            m.gate_inp, m.exp_bias = p('ffn_gate_inp.weight'), p('exp_probs_b.bias')
            m.sh_gate, m.sh_up, m.sh_down = p('ffn_gate_shexp.weight'), p('ffn_up_shexp.weight'), p('ffn_down_shexp.weight')
            self.layers.append(m)
        self.experts = ExpertStore(t, cfg.n_layer, device, preload_experts, max_cached_experts)

        # 本体の embedding と lm_head（凍結）
        meta = __import__('json').loads((Path(head_dir) / 'meta.json').read_text())

        def target(name):
            info = meta[name]
            raw = np.fromfile(Path(head_dir) / f'{name}.raw', np.uint8)
            from gguf import GGMLQuantizationType
            qt = GGMLQuantizationType[info['type']]
            rows = info['shape'][1] if len(info['shape']) > 1 else 1
            arr = quants.dequantize(raw.reshape(rows, -1), qt)
            return torch.from_numpy(arr).to(device, torch.bfloat16)
        self.tok_embd = target('token_embd.weight')                       # [V, dim]
        self.lm_head = target('output.weight')                            # [V, dim]

    # ---- hyper-connection（deepseek4.cpp の build_hc_mixes / build_hc_pre / build_hc_post）----
    def hc_mixes(self, h, hc):
        fn, scale, base = hc
        cfg = self.cfg
        n = h.shape[0]
        flat = rms_norm(h.reshape(n, -1), None, cfg.norm_eps)
        mix = flat @ fn.t()                                               # [n, (2+hc)*hc]
        pre = torch.sigmoid(mix[:, :N_HC] * scale[0] + base[:N_HC]) + cfg.hc_eps
        post = 2.0 * torch.sigmoid(mix[:, N_HC:2 * N_HC] * scale[1] + base[N_HC:2 * N_HC])
        comb = (mix[:, 2 * N_HC:] * scale[2] + base[2 * N_HC:]).view(n, N_HC, N_HC)   # [n, src, dst]
        comb = torch.softmax(comb, -1) + cfg.hc_eps                       # dst について softmax
        comb = comb / (comb.sum(-2, keepdim=True) + cfg.hc_eps)           # 列（src の和）
        for _ in range(1, cfg.hc_iters):
            comb = comb / (comb.sum(-1, keepdim=True) + cfg.hc_eps)       # 行（dst の和）
            comb = comb / (comb.sum(-2, keepdim=True) + cfg.hc_eps)
        return pre, post, comb

    @staticmethod
    def hc_pre(h, pre):
        return (h * pre[:, :, None]).sum(1)                               # [n, dim]

    @staticmethod
    def hc_post(x, residual, post, comb):
        # out[dst] = x*post[dst] + Σ_src residual[src]*comb[src, dst]
        return x[:, None, :] * post[:, :, None] + torch.einsum('nsd,nse->ned', residual, comb)

    # ---- attention ----
    def context_kv(self, feats, pos):
        """feats: [B, C, 3*dim]（bf16）、pos: [B, C] → 層ごとの K=V [B, C, head_dim]。"""
        g = rms_norm(feats.float() @ self.fc.t(), self.enc_norm, self.cfg.norm_eps)
        out = []
        for m in self.layers:
            kv = rms_norm(g @ m.wkv.t(), m.kv_norm, self.cfg.norm_eps)
            out.append(rope_tail(kv, pos, self.cfg.rope_base))
        return out

    def attention(self, m, x, pos, ctx_kv, ctx_valid):
        """x: [B, S, dim]（block）、ctx_kv: [B, C, head_dim]、ctx_valid: [B, C]（文脈が 128 に満たない列は False）。
        block の各行は有効な文脈の全位置と block の全行を見る。"""
        cfg = self.cfg
        B, S, _ = x.shape
        q = (rms_norm(x @ m.wq_a.t(), m.q_norm, cfg.norm_eps) @ m.wq_b.t()).view(B, S, cfg.n_head, cfg.head_dim)
        q = rope_tail(q, pos, cfg.rope_base)
        kv = rope_tail(rms_norm(x @ m.wkv.t(), m.kv_norm, cfg.norm_eps), pos, cfg.rope_base)   # [B, S, head_dim]
        k = torch.cat([ctx_kv, kv], 1)                                    # [B, C+S, head_dim]（K = V）
        score = torch.einsum('bshd,bkd->bhsk', q, k) / math.sqrt(cfg.head_dim)
        valid = torch.cat([ctx_valid, torch.ones(B, S, dtype=torch.bool, device=x.device)], 1)
        score = score.masked_fill(~valid[:, None, None, :], float('-inf'))
        sink = m.sinks.view(1, -1, 1, 1).expand(B, -1, S, 1)
        prob = torch.softmax(torch.cat([score, sink], -1), -1)[..., :-1]
        o = torch.einsum('bhsk,bkd->bshd', prob, k)
        o = rope_tail(o, pos, cfg.rope_base, inverse=True)                # 出力の RoPE を戻す
        o = o.reshape(B, S, cfg.o_groups, -1)                             # 連続する head を group に
        oa = torch.einsum('bsgi,gri->bsgr', o, m.wo_a).reshape(B, S, -1)
        return oa @ m.wo_b.t()

    # ---- MoE ----
    def moe(self, il, m, x):
        cfg = self.cfg
        logits = x @ m.gate_inp.t()
        probs = torch.sqrt(F.softplus(logits))
        sel = torch.topk(probs + m.exp_bias, cfg.n_expert_used, -1).indices      # [n, k]
        w = probs.gather(-1, sel)
        w = w / w.sum(-1, keepdim=True).clamp(min=SUM_CLAMP_MIN) * cfg.expert_scale
        out = torch.zeros_like(x)
        xb = x.to(torch.bfloat16)
        for e in sel.unique().tolist():
            rows, slot = (sel == e).nonzero(as_tuple=True)
            xe = xb[rows]
            h = swiglu_clamp(xe @ self.experts.get(il, 'gate', e).t(), xe @ self.experts.get(il, 'up', e).t(),
                             cfg.swiglu_limit_exp)
            y = (h @ self.experts.get(il, 'down', e).t()).float()
            out = out.index_add(0, rows, y * w[rows, slot, None])
        sh = swiglu_clamp(x @ m.sh_gate.t(), x @ m.sh_up.t(), cfg.swiglu_limit_shexp) @ m.sh_down.t()
        return out + sh

    # ---- draft 全体 ----
    def markov(self, base, xc, prev_tokens):
        """base [B, S, V] に Markov の bias を足す。prev_tokens [B, S]（slot i の前の token）。conf は sigmoid 前。"""
        e = self.markov_w1[prev_tokens]                                   # [B, S, rank]
        logits = base + e @ self.markov_w2.t()
        conf = torch.cat([xc, e], -1) @ self.conf_proj.t()
        return logits, conf[..., 0]

    @torch.no_grad()
    def greedy_chain(self, base, xc, anchor):
        """推論と同じ：prev_0 = anchor、以降は前の slot の argmax。返り値 tokens [B, S]、conf [B, S]。"""
        B, S, _ = base.shape
        prev = anchor.clone()
        toks, confs = [], []
        for i in range(S):
            logits, conf = self.markov(base[:, i:i + 1], xc[:, i:i + 1], prev[:, None])
            prev = logits[:, 0].argmax(-1)
            toks.append(prev)
            confs.append(conf[:, 0])
        return torch.stack(toks, 1), torch.stack(confs, 1)

    def forward(self, ctx_feats, ctx_pos, ctx_valid, anchor, block_pos):
        """ctx_feats [B, C, 3*dim]、ctx_pos [B, C]、ctx_valid [B, C]、anchor [B]、block_pos [B, S]。
        返り値：Markov 前の logits [B, S, V] と畳んだ hidden xc [B, S, dim]（markov() / greedy_chain() に渡す）。"""
        cfg = self.cfg
        B = anchor.shape[0]
        S = block_pos.shape[1]
        ids = torch.full((B, S), cfg.mask_token, dtype=torch.long, device=anchor.device)
        ids[:, 0] = anchor
        h = self.tok_embd[ids].float().reshape(B * S, 1, -1).expand(-1, N_HC, -1).contiguous()
        pre_mix = torch.zeros(B * S, N_HC, device=h.device)
        pre_mix[:, 0] = 1.0
        ctx_kv = self.context_kv(ctx_feats, ctx_pos)
        for il, m in enumerate(self.layers):
            residual = h
            attn_pre, post, comb = self.hc_mixes(h, m.hc_attn)
            x = rms_norm(self.hc_pre(h, pre_mix), m.attn_norm, cfg.norm_eps)
            a = self.attention(m, x.view(B, S, -1), block_pos, ctx_kv[il], ctx_valid).reshape(B * S, -1)
            h = self.hc_post(a, residual, post, comb)
            residual = h
            pre_mix, post, comb = self.hc_mixes(h, m.hc_ffn)
            x = rms_norm(self.hc_pre(h, attn_pre), m.ffn_norm, cfg.norm_eps)
            f = self.moe(il, m, x)
            h = self.hc_post(f, residual, post, comb)
        xc = self.hc_pre(h, pre_mix)                                      # 畳んだ hidden（norm 前、confidence の入力）
        logits = rms_norm(xc, self.out_norm, cfg.norm_eps).to(torch.bfloat16) @ self.lm_head.t()
        return logits.float().view(B, S, -1), xc.view(B, S, -1)
