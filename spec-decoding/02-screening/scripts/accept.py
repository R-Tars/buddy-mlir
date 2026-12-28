"""Tokens per step of the MTP and DFlash2 drafts of Qwen4-35B-A3B, greedy,
from the files of targets.py. On the CPU, without the target model.

Usage: accept.py MODEL DFLASH2_DIR HIDDEN_DIR OUT.json
MTP follows Qwen4ExpMultiTokenPredictor of vLLM, DFlash2 follows
DFlash2DraftModel of SGLang. A draft is accepted while it equals the greedy
output of the target. An empty HIDDEN_DIR only checks that the weights load
and both drafts run.
"""

import glob
import json
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

torch.set_grad_enabled(False)


class Checkpoint:
    def __init__(self, path):
        self.files = {}
        for name in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
            f = safe_open(name, "pt")
            self.files.update(dict.fromkeys(f.keys(), f))

    def __call__(self, suffix):
        keys = [
            k for k in self.files if k == suffix or k.endswith("." + suffix)
        ]
        near = [
            k
            for k in self.files
            if k.endswith(suffix.rsplit(".", 2)[-2] + ".weight")
        ]
        assert len(keys) == 1, (suffix, keys, near[:20])
        return self.files[keys[0]].get_tensor(keys[0]).float()


def rope(x, positions, inv_freq):
    """x [batch, heads, rows, dim], positions [batch, rows]"""
    f = positions[:, None, :, None].float() * inv_freq
    cos, sin = torch.cat((f, f), -1).cos(), torch.cat((f, f), -1).sin()
    d = cos.shape[-1]
    r, rest = x[..., :d], x[..., d:]
    turned = torch.cat((-r[..., d // 2 :], r[..., : d // 2]), -1)
    return torch.cat((r * cos + turned * sin, rest), -1)


def attend(q, k, v, mask, groups):
    k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
    return (
        F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        .transpose(1, 2)
        .flatten(2)
    )


def top(hidden, head, k):
    """The k largest logits of every row: ids, values"""
    parts = [(h @ head.T).topk(k, -1) for h in hidden.split(256)]
    return torch.cat([p.indices for p in parts]), torch.cat(
        [p.values for p in parts]
    )


class Mtp:
    def __init__(self, config, load):
        self.config = config
        index = config.layer_types.index("indexed_attention")
        assert index + 1 not in config.ple_layer_ids
        layer = qwen4.Qwen4MoeTextDecoderLayer(config, index).float().eval()
        layer.load_state_dict(
            {k: load("mtp.layers.0." + k) for k in layer.state_dict()}
        )
        self.layer, self.attn = layer, layer.self_attn
        self.mixer = qwen4.Qwen4MoeTextGatedResidual(
            config, use_combine=False
        ).float()
        self.mixer.load_state_dict(
            {
                k: load("mtp.hyper_connection_mixer." + k)
                for k in self.mixer.state_dict()
            }
        )
        self.norms, self.fcs = {}, {}
        for name, size in (
            ("embedding", config.hidden_size),
            ("hidden", config.hidden_size * config.hc_count),
        ):
            self.norms[name] = qwen4.Qwen4MoeTextRMSNorm(
                size, eps=config.rms_norm_eps
            )
            self.norms[name].load_state_dict(
                {"weight": load(f"mtp.pre_fc_norm_{name}.weight")}
            )
            self.fcs[name] = load(f"mtp.fc_{name}.weight")
        self.inv_freq = qwen4.Qwen4MoeTextRotaryEmbedding(config).inv_freq

    def step(self, streams, embeds, positions, past, visible):
        """One draft step of n rows. streams [n, 4 h], embeds [n, h]. past:
        [(keys, values)] of earlier steps; the first is shared by the rows,
        which see visible [n, tokens] of it. Without past, the rows are one
        sequence. Returns the streams, the mixed hidden and the own keys."""
        c, attn = self.config, self.attn
        n, h = embeds.shape
        x = F.linear(
            self.norms["hidden"](streams).view(n, c.hc_count, h),
            self.fcs["hidden"],
        )
        x = (
            x
            + F.linear(self.norms["embedding"](embeds), self.fcs["embedding"])[
                :, None
            ]
        ).view(1, n, -1)
        mixed, x, inject = self.layer.attn_hyper_connection(x)
        rows = mixed.view(n, 1, h)
        q, gate = (
            attn.q_proj(rows).view(n, 1, -1, 2 * attn.head_dim).chunk(2, -1)
        )
        k = attn.k_proj(rows).view(n, 1, -1, attn.head_dim)
        v = attn.v_proj(rows).view(n, 1, -1, attn.head_dim).transpose(1, 2)
        q = rope(
            attn.q_norm(q).transpose(1, 2), positions[:, None], self.inv_freq
        )
        k = rope(
            attn.k_norm(k).transpose(1, 2), positions[:, None], self.inv_freq
        )
        if not past:
            # [1, heads, n, dim], as one sequence
            own = (k.transpose(0, 2), v.transpose(0, 2))
            q = q.transpose(0, 2)
            y = attend(q, *own, visible, attn.num_key_value_groups).view(
                n, 1, -1
            )
        else:
            (k0, v0), *later = past
            keys = torch.cat(
                [k0.expand(n, -1, -1, -1), *(a for a, _ in later), k], 2
            )
            values = torch.cat(
                [v0.expand(n, -1, -1, -1), *(b for _, b in later), v], 2
            )
            mask = F.pad(visible, (0, len(later) + 1), value=True)[
                :, None, None
            ]
            y = attend(q, keys, values, mask, attn.num_key_value_groups)
            own = (k, v)
        y = attn.o_proj(y * torch.sigmoid(gate.reshape(n, 1, -1))).view(1, n, h)
        x = x + (y.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
        mixed, x, inject = self.layer.mlp_hyper_connection(x)
        x = x + (
            self.layer.mlp(mixed).unsqueeze(-2) * inject.unsqueeze(-1)
        ).flatten(-2)
        return x[0], self.mixer(x)[0], own

    def drafts(self, ids, streams, embed, head, steps=3):
        """[n, steps]: row i drafts the tokens after ids[i + 1]."""
        n = len(ids) - 1
        assert n + steps <= self.config.indexer_budget  # the indexer keeps all
        positions = torch.arange(n)
        visible = torch.ones(n, n, dtype=torch.bool).tril()
        x, hidden, own = self.step(
            streams[:n].float(), embed[ids[1:]], positions, [], visible
        )
        past, out = [own], [top(hidden, head, 1)[0][:, 0]]
        for s in range(1, steps):
            x, hidden, own = self.step(
                x, embed[out[-1]], positions + s, past, visible
            )
            past.append(own)
            out.append(top(hidden, head, 1)[0][:, 0])
        return torch.stack(out, 1)


class DFlash2:
    def __init__(self, config, load):
        self.config, self.w = config, {}
        d = config["dflash_config"]
        assert (
            config["is_causal"]
            and d["output_multiplier"] == 1
            and not d["final_logit_softcapping"]
        )
        self.block, self.mask_id = d["block_size"], d["mask_token_id"]
        self.taps, self.group, self.k = (
            d["conv_kernel_size"],
            d["conv_group_size"],
            d["selector_top_k"],
        )
        self.heads, self.kv = (
            config["num_attention_heads"],
            config["num_key_value_heads"],
        )
        self.dim, self.load = config["head_dim"], load
        self.inv_freq = 1.0 / config["rope_theta"] ** (
            torch.arange(0, self.dim, 2).float() / self.dim
        )

    def __getitem__(self, name):
        if name not in self.w:
            self.w[name] = self.load(name)
        return self.w[name]

    def norm(self, x, name):
        return (
            x
            * torch.rsqrt(
                x.pow(2).mean(-1, keepdim=True) + self.config["rms_norm_eps"]
            )
            * self[name + ".weight"]
        )

    def conv(self, x, delta, base):
        """x [n, block, h], delta [n, block, taps, groups], base [taps, h]"""
        c = base.view(self.taps, -1, self.group) + delta.unsqueeze(-1)
        x = x.unflatten(-1, (-1, self.group))
        y = c[:, :, 0] * x
        for t in range(1, self.taps):
            y = y + c[:, :, t] * F.pad(x[:, :-t], (0, 0, 0, 0, t, 0))
        return y.flatten(-2)

    def around(self, name, x, f):
        delta = F.linear(x, self[name + ".kernel_projection.weight"]).unflatten(
            -1, (2, self.taps, -1)
        )
        base = self[name + ".base_kernel"]
        return self.conv(
            f(self.conv(x, delta[:, :, 0], base[0])), delta[:, :, 1], base[1]
        )

    def heads_of(self, x, name, norm=None, positions=None):
        y = F.linear(x, self[name + ".weight"]).unflatten(-1, (-1, self.dim))
        if norm is None:
            return y.transpose(1, 2)
        return rope(
            self.norm(y, norm).transpose(1, 2), positions, self.inv_freq
        )

    def drafts(self, ids, taps, embed, head, anchors):
        """[anchors, block - 1]: the tokens after ids[anchor], from the
        hidden states of the tokens before it."""
        ctx = self.norm(
            F.linear(taps.float(), self["fc.weight"]), "hidden_norm"
        )[None]
        spot = torch.arange(ctx.shape[1])
        n, b = len(anchors), self.block
        block = torch.full((n, b), self.mask_id)
        block[:, 0] = ids[anchors]
        where = anchors[:, None] + torch.arange(b)
        seen = (spot < anchors[:, None])[:, None, None].expand(-1, 1, b, -1)
        mask = torch.cat(
            (
                seen,
                torch.ones(b, b, dtype=torch.bool).tril().expand(n, 1, b, b),
            ),
            -1,
        )
        x = embed[block]
        for i in range(self.config["num_hidden_layers"]):
            p = f"layers.{i}."

            def attention(y, prefix=p):
                a = prefix + "self_attn."
                q = self.heads_of(y, a + "q_proj", a + "q_norm", where)
                k = torch.cat(
                    (
                        self.heads_of(
                            ctx, a + "k_proj", a + "k_norm", spot[None]
                        ).expand(n, -1, -1, -1),
                        self.heads_of(y, a + "k_proj", a + "k_norm", where),
                    ),
                    2,
                )
                v = torch.cat(
                    (
                        self.heads_of(ctx, a + "v_proj").expand(n, -1, -1, -1),
                        self.heads_of(y, a + "v_proj"),
                    ),
                    2,
                )
                return F.linear(
                    attend(q, k, v, mask, self.heads // self.kv),
                    self[a + "o_proj.weight"],
                )

            def mlp(y, prefix=p):
                m = prefix + "mlp."
                gate = F.silu(F.linear(y, self[m + "gate_proj.weight"]))
                return F.linear(
                    gate * F.linear(y, self[m + "up_proj.weight"]),
                    self[m + "down_proj.weight"],
                )

            x = x + self.around(
                p + "attention_conv",
                self.norm(x, p + "input_layernorm"),
                attention,
            )
            x = x + self.around(
                p + "mlp_conv",
                self.norm(x, p + "post_attention_layernorm"),
                mlp,
            )
        x = self.norm(x, "norm")[:, 1:]  # row 0 is the anchor
        cand, unary = (
            t.view(n, b - 1, self.k) for t in top(x.flatten(0, 1), head, self.k)
        )
        hidden = F.linear(
            x, self["candidate_selector.hidden_projection.weight"]
        )
        after = self["candidate_selector.successor_codebook"][cand]
        before = self["candidate_selector.predecessor_codebook"]
        token, out = block[:, 0], []
        for s in range(b - 1):
            edge = torch.einsum(
                "nr,nkr->nk", before[token] * hidden[:, s], after[:, s]
            )
            token = cand[:, s].gather(
                1, (unary[:, s] + edge).argmax(-1, keepdim=True)
            )[:, 0]
            out.append(token)
        return torch.stack(out, 1)


def tokens_per_step(drafts, ids, first, k):
    """The steps of a generation: [accepted + 1]. drafts[a] are the tokens
    drafted after ids[a]; the first verified token is ids[first]."""
    steps, a = [], first
    while a + k < len(ids):
        hit = (
            (drafts[a][:k] == ids[a + 1 : a + 1 + k])
            .long()
            .cumprod(0)
            .sum()
            .item()
        )
        steps.append(hit + 1)
        a += hit + 1
    return steps


def main():
    model_dir, draft_dir, hidden_dir, out_path = sys.argv[1:5]
    config = AutoConfig.from_pretrained(model_dir).get_text_config()
    load = Checkpoint(model_dir)
    embed, head = load("embed_tokens.weight"), load("lm_head.weight")
    mtp = Mtp(config, load)
    with open(os.path.join(draft_dir, "config.json"), encoding="utf-8") as f:
        draft_config = json.load(f)
    dflash = DFlash2(draft_config, Checkpoint(draft_dir))
    acc, raw = {}, []
    paths = sorted(glob.glob(os.path.join(hidden_dir, "*.pt")))
    if not paths:
        ids, h = torch.arange(1000, 1020), config.hidden_size
        print(
            mtp.drafts(ids, torch.randn(20, h * config.hc_count), embed, head)[
                :2
            ].tolist()
        )
        print(
            dflash.drafts(
                ids, torch.randn(20, h * 5), embed, head, torch.tensor([8, 12])
            ).tolist()
        )
        print("weights and drafts OK")
        return
    for path in paths:
        effort = os.path.basename(path).split("-")[0]
        s = torch.load(path)
        ids, first = torch.tensor(s["ids"]), s["prompt_len"]
        drafts = {}
        # Row i of the MTP drafts follows ids[i + 1]
        drafts["mtp"] = F.pad(
            mtp.drafts(ids, s["streams"], embed, head), (0, 0, 1, 0), value=-1
        )
        anchors = torch.arange(first, len(ids) - 1)
        parts = [
            dflash.drafts(ids, s["taps"], embed, head, a)
            for a in anchors.split(32)
        ]
        drafts["dflash2"] = F.pad(torch.cat(parts), (0, 0, first, 0), value=-1)
        row = {
            "file": os.path.basename(path),
            "class": s["class"],
            "output": len(ids) - first,
            "same": s["same"],
        }
        for method, ks in (("mtp", (1, 2, 3)), ("dflash2", (3, 7))):
            hit = drafts[method][anchors, 0] == ids[anchors + 1]
            row[f"{method}_first_draft"] = round(hit.float().mean().item(), 3)
            for k in ks:
                steps = tokens_per_step(drafts[method], ids, first, k)
                row[f"{method}_{k}"] = round(sum(steps) / max(len(steps), 1), 3)
                for c in (s["class"], "all"):
                    acc.setdefault(effort, {}).setdefault(
                        method, {}
                    ).setdefault(c, {}).setdefault(str(k), []).extend(steps)
        raw.append(row)
        print(row, flush=True)
    res = {
        e: {
            m: {
                c: {k: round(sum(v) / len(v), 3) for k, v in ks.items()}
                for c, ks in cs.items()
            }
            for m, cs in ms.items()
        }
        for e, ms in acc.items()
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"tokens_per_step": res, "raw": raw}, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
