#!/usr/bin/env python3
"""Compare a short plain-Qwen4 NumPy forward with Zinfer's dump-logits CLI.

By default reproduce the bundle's quantization from the original HF tensors;
--hf-precision instead measures end-to-end quantization drift from BF16 HF.
Only routed experts actually selected by these tokens are read/dequantized.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from export_zinfer_bundle import (Checkpoint, architecture, engram_names,
                                  source_tensor, tensor_specs, to_f32, weight_kind)


def sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))


def silu(x):
    return x*sigmoid(x)


def rms(x, w, eps, off=1):
    return x/np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+eps)*(w+off)


def softmax(x, axis=-1):
    e = np.exp(x-np.max(x, axis=axis, keepdims=True))
    return e/np.sum(e, axis=axis, keepdims=True)


def conv(x, w, dilation=1):
    out = np.zeros_like(x)
    for j in range(w.shape[1]):
        lag = (w.shape[1]-1-j)*dilation
        if lag < len(x):
            out[lag:] += x[:len(x)-lag]*w[:, j]
    return silu(out)


def fake_quant(x, qmax, group):
    g = x.reshape(*x.shape[:-1], -1, group)
    s = np.max(np.abs(g), axis=-1, keepdims=True)/qmax
    q = np.rint(g/np.where(s == 0, 1, s)).clip(-qmax-1, qmax)
    return (q*s.astype(np.float16).astype(np.float32)).reshape(x.shape)


class Reference:
    def __init__(self, ckpt, recipe):
        self.ckpt = ckpt
        self.a = architecture(ckpt)
        self.recipe = recipe
        self.specs = {name: (names, mode) for name, names, mode in tensor_specs(self.a)}
        self.eps = self.a["rms_eps"]
        self.d = self.a["hidden_size"]
        self.hc = self.a["hc_count"]
        self.rank = self.a["hc_low_rank"]

    def w(self, name, expert=None):
        names, mode = self.specs[name]
        data, dtype = source_tensor(self.ckpt, names, mode)
        if expert is not None:
            data = data[expert]
        x = to_f32(data, dtype)
        if self.recipe and mode == "linear":
            kind = weight_kind(name, x.shape, self.recipe)
            if kind in ("U8", "U32"):
                x = fake_quant(x, 7 if kind == "U8" else 3, 128)
        return x

    def mix(self, x, name, inject=True):
        xn = rms(x, self.w(name+".norm.weight").reshape(self.hc, self.d), self.eps)
        flat = xn.reshape(len(x), -1)
        raw = flat @ self.w(name+(".down_inject" if inject else ".down")).T / self.hc
        g = sigmoid(silu(raw[:, :self.rank]) @ self.w(name+".up").T)
        mixed = (xn*g.reshape(xn.shape)).mean(axis=1)
        return (mixed, 2*sigmoid(raw[:, self.rank:])) if inject else mixed

    def moe(self, x, name):
        logits = x @ self.w(name+".router").T
        ids = np.argsort(-logits, axis=-1, kind="stable")[:, :self.a["experts_per_tok"]]
        probs = softmax(np.take_along_axis(logits, ids, axis=-1))
        out = np.zeros_like(x)
        for expert in np.unique(ids):
            tok, j = np.where(ids == expert)
            g, u = np.split(x[tok] @ self.w(name+".experts.gate_up", expert).T, 2, axis=-1)
            out[tok] += (silu(g)*u @ self.w(name+".experts.down", expert).T)*probs[tok, j, None]
        g, u = np.split(x @ self.w(name+".shared.gate_up").T, 2, axis=-1)
        shared = (silu(g)*u) @ self.w(name+".shared.down").T
        return out+shared*sigmoid(x @ self.w(name+".shared_gate").T)

    def gdn(self, x, name):
        a = self.a
        hk, hv, dk, dv = (a[k] for k in ("linear_k_heads", "linear_v_heads", "linear_k_dim", "linear_v_dim"))
        kd, vd = hk*dk, hv*dv
        qkvz = x @ self.w(name+".in_qkvz").T
        qkv = conv(qkvz[:, :2*kd+vd], self.w(name+".conv1d.weight"))
        z = qkvz[:, 2*kd+vd:].reshape(-1, hv, dv)
        q, k, v = np.split(qkv, [kd, 2*kd], axis=-1)
        q, k, v = q.reshape(-1, hk, dk), k.reshape(-1, hk, dk), v.reshape(-1, hv, dv)
        q = q/np.sqrt(np.sum(q*q, axis=-1, keepdims=True)+1e-6)/np.sqrt(np.float32(dk))
        k = k/np.sqrt(np.sum(k*k, axis=-1, keepdims=True)+1e-6)
        q = np.repeat(q, hv//hk, axis=1)
        k = np.repeat(k, hv//hk, axis=1)
        b, alpha = np.split(x @ self.w(name+".in_ba").T, 2, axis=-1)
        beta = sigmoid(b)
        g = -np.exp(self.w(name+".A_log.weight"))*np.logaddexp(0, alpha+self.w(name+".dt_bias.weight"))
        state = np.zeros((hv, dk, dv), np.float32)
        out = np.empty_like(v)
        for t in range(len(x)):
            state *= np.exp(g[t])[:, None, None]
            pred = np.einsum("hij,hi->hj", state, k[t])
            state += k[t, :, :, None]*(beta[t, :, None]*(v[t]-pred))[:, None, :]
            out[t] = np.einsum("hij,hi->hj", state, q[t])
        out = rms(out, self.w(name+".norm.weight"), self.eps, 0)*sigmoid(z)
        return out.reshape(len(x), -1) @ self.w(name+".out_proj").T

    def rope(self, x):
        r = self.a["rotary_dim"]
        h = r//2
        angle = np.arange(len(x), dtype=np.float32)[:, None, None] * self.a["rope_theta"]**(-np.arange(h, dtype=np.float32)*2/r)
        c, s = np.cos(angle), np.sin(angle)
        y = x.copy()
        y[..., :h] = x[..., :h]*c-x[..., h:r]*s
        y[..., h:r] = x[..., h:r]*c+x[..., :h]*s
        return y

    def attention(self, x, name):
        a = self.a
        hq, hk, hd = (a[k] for k in ("num_q_heads", "num_kv_heads", "head_dim"))
        q, gate = np.split((x @ self.w(name+".q_proj").T).reshape(-1, hq, 2*hd), 2, axis=-1)
        k, v = np.split(x @ self.w(name+".kv_proj").T, 2, axis=-1)
        q = self.rope(rms(q, self.w(name+".q_norm.weight"), self.eps))
        k = self.rope(rms(k.reshape(-1, hk, hd), self.w(name+".k_norm.weight"), self.eps))
        v = v.reshape(-1, hk, hd)
        if self.recipe:
            k, v = (z.astype(np.float16).astype(np.float32) for z in (k, v))
        k, v = (np.repeat(z, hq//hk, axis=1) for z in (k, v))
        score = np.einsum("thd,shd->hts", q, k)/np.sqrt(np.float32(hd))
        score = np.where(np.tri(len(x), dtype=bool), score, -np.inf)
        out = np.einsum("hts,shd->thd", softmax(score), v)*sigmoid(gate)
        return out.reshape(len(x), -1) @ self.w(name+".o_proj").T

    def engram(self, tokens):
        p = self.a["ple"]
        _, shards = engram_names(self.ckpt, self.a["ple_layer"])
        ends = np.cumsum([self.ckpt.shape(k)[0] for k in shards])
        starts = np.concatenate(([0], ends[:-1]))
        heads = []
        eos = self.a["eos_token_id"]
        mask = (1 << 64)-1
        for t, token in enumerate(tokens):
            ctx = [token]
            cut = False
            for j in range(1, p["ngram_size"]):
                cut = cut or t-j < 0 or tokens[t-j] == eos
                ctx.append(eos if cut else tokens[t-j])
            mixed = 0
            rows = []
            for n, (tok, mul) in enumerate(zip(ctx, p["multipliers"])):
                mixed ^= (tok*mul)&mask
                if n:
                    for j in range(p["heads_per_ngram"]):
                        h = (n-1)*p["heads_per_ngram"]+j
                        rows.append(mixed % p["head_vocab_sizes"][h]+p["head_offsets"][h])
            emb = []
            for row in rows:
                s = int(np.searchsorted(ends, row, side="right"))
                data = self.ckpt.array(shards[s])[row-starts[s]]
                x = to_f32(data, self.ckpt.info(shards[s])[2]["dtype"])
                if self.recipe:
                    x = fake_quant(x, 127, p["head_dim"])
                emb.append(x)
            heads.append(np.concatenate(emb))
        return np.stack(heads)

    def ple(self, x, emb, name):
        key = (emb @ self.w(name+".key_proj").T).reshape(x.shape)
        val = emb @ self.w(name+".value_proj").T
        k, q = (rms(z, self.w(name+".norm_"+g+".weight").reshape(self.hc,self.d), self.eps)
                for z, g in ((key, "key"), (x, "query")))
        s = np.sum(k*q, axis=-1, keepdims=True)/np.sqrt(np.float32(self.d))
        gate = sigmoid(np.sign(s)*np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gv = gate*val[:, None, :]
        normed = rms(gv,self.w(name+".norm_conv.weight").reshape(self.hc,self.d),self.eps)
        delta = conv(normed.reshape(len(x), -1),self.w(name+".conv1d.weight"),self.a["ple"]["ngram_size"])
        return x+gv+delta.reshape(x.shape)

    def forward(self, tokens, refusal=None):
        names, _ = self.specs["embed_tokens.weight"]
        data = self.ckpt.array(names[0])[tokens]
        x = to_f32(data, self.ckpt.info(names[0])[2]["dtype"])
        res = np.repeat(x[:, None, :], self.hc, axis=1)
        emb = self.engram(tokens) if self.a["ple"] else None
        for i, kind in enumerate(self.a["layer_types"]):
            name = f"layers.{i}"
            if i == self.a["ple_layer"]:
                res = self.ple(res, emb, name+".ple")
            x, inj = self.mix(res, name+".attn_hc")
            y = self.gdn(x, name+".linear_attn") if kind == "linear_attention" else self.attention(x, name+".self_attn")
            res += y[:, None, :]*inj[:, :, None]
            x, inj = self.mix(res, name+".mlp_hc")
            y = self.moe(x, name+".mlp")
            res += y[:, None, :]*inj[:, :, None]
            if refusal is not None:
                direction = refusal["directions"][i]
                res -= refusal["strength"][i]*(res @ direction)[..., None]*direction
        x = self.mix(res, "hc_head", inject=False)
        names, _ = self.specs["lm_head.weight"]
        data = self.ckpt.array(names[0])
        dtype = self.ckpt.info(names[0])[2]["dtype"]
        out = np.empty((len(x), len(data)), np.float32)
        for start in range(0, len(data), 4096):
            stop = min(start+4096, len(data))
            out[:, start:stop] = x @ to_f32(data[start:stop], dtype).T
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--zinfer", default="zinfer", help="path to the built binary")
    p.add_argument("--tokens", default="1,2,3")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--hf-precision", action="store_true")
    p.add_argument("--atol", type=float, default=0.02)
    p.add_argument("--rtol", type=float, default=0.02)
    args = p.parse_args()
    meta_path = args.bundle/"zinfer_meta.json"
    try:
        meta = json.loads(meta_path.read_text())
    except FileNotFoundError:
        meta = json.loads((args.bundle/"zenfer_meta.json").read_text())
    tokens = [int(t) for t in args.tokens.split(",")]
    ref = Reference(Checkpoint(args.checkpoint), None if args.hf_precision else meta["quant"]["recipe"])
    if ref.a != meta["arch"]:
        p.error("checkpoint and bundle architectures differ")
    if not tokens or any(t < 0 or t >= ref.a["vocab_size"] for t in tokens):
        p.error("tokens must be valid vocabulary IDs")
    if len(tokens) > ref.a["indexer_budget"]:
        p.error("reference uses dense QSA; keep token count <= indexer budget")
    refusal_path = meta.get("sidecars", {}).get("overrefusal")
    refusal = load_file(args.bundle/refusal_path) if refusal_path else None
    expected = ref.forward(tokens, refusal)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"logits.npy"
        subprocess.run([args.zinfer, "dump-logits", "--bundle", str(args.bundle), "--tokens", args.tokens,
                        "--out",str(path),"--all-rows","--no-loop","--kv-dtype","f16","--gpu", str(args.gpu)], check=True)
        actual = np.load(path, allow_pickle=False)
    if actual.shape != expected.shape:
        p.error(f"wrong logits shape {actual.shape}, expected {expected.shape}")
    error = np.abs(actual-expected)
    print(f"max abs={error.max():.6g}, RMS={np.sqrt(np.mean(error**2)):.6g}, argmax match={np.mean(actual.argmax(-1)==expected.argmax(-1)):.3f}")
    np.testing.assert_allclose(actual, expected, atol=args.atol, rtol=args.rtol)


if __name__ == "__main__":
    main()
