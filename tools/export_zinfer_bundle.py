#!/usr/bin/env python3
"""Export Qwen4/Hua HF checkpoints to Zinfer's group-128 safetensors bundle."""
import argparse
import json
import re
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

DTYPES = {"BF16": "<u2", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I8": "i1", "U8": "u1", "U32": "<u4"}
PREFIX = "model.language_model."
CHUNK_ROWS = 4096


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


class Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        self.config = read_json(self.root / "config.json")
        self.index = read_json(self.root / "model.safetensors.index.json")["weight_map"]
        self.headers = {}

    def info(self, name):
        path = self.root / self.index[name]
        if path not in self.headers:
            with path.open("rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                self.headers[path] = (8 + size, json.loads(f.read(size)))
        base, header = self.headers[path]
        return path, base, header[name]

    def array(self, name):
        path, base, t = self.info(name)
        return np.memmap(path, mode="r", dtype=DTYPES[t["dtype"]], offset=base+t["data_offsets"][0], shape=tuple(t["shape"]))

    def shape(self, name):
        return self.info(name)[2]["shape"]

    def floats(self, name):
        return to_f32(self.array(name), self.info(name)[2]["dtype"])


def to_f32(a, dtype):
    if dtype == "BF16":
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32, copy=False)


def bf16_bits(a):
    bits = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')


def engram_names(ckpt, layer):
    prefix = PREFIX + f"layers.{layer}.ple.ple_embedding."
    pattern = re.compile(re.escape(prefix) + r"ngram_embedding\.shard_(\d+)\.weight$")
    shards = sorted((int(match[1]), k) for k in ckpt.index if (match := pattern.fullmatch(k)))
    if [i for i, _ in shards] != list(range(len(shards))):
        raise ValueError("PLE shard indices must be contiguous from zero")
    return prefix, [k for _, k in shards]


def architecture(ckpt):
    cfg = ckpt.config
    c = cfg.get("text_config", cfg)
    rope = c.get("rope_parameters", c)
    hd = c["head_dim"]
    layer_ids = c.get("ple_layer_ids", [])
    if len(layer_ids) > 1:
        raise ValueError("Zinfer supports one PLE layer")
    p = layer_ids[0]-1 if layer_ids else None
    ple = None
    if p is not None:
        prefix, shards = engram_names(ckpt, p)
        shapes = [ckpt.shape(k) for k in shards]
        if len(shards) != c["split_ngram_parts"] or not shapes or any(len(s) != 2 or s[1] != shapes[0][1] for s in shapes):
            raise ValueError("invalid PLE shard geometry")
        ple = dict(ngram_size=c["ngram_size"], heads_per_ngram=c["heads_per_ngram"], head_dim=shapes[0][1],
                   conv_kernel=c["ple_conv_kernel_size"], multipliers=ckpt.array(prefix+"layer_multipliers").tolist(),
                   head_offsets=ckpt.array(prefix+"ngram_heads_offsets").tolist(), head_vocab_sizes=ckpt.array(prefix+"ngram_heads_vocab_sizes").tolist(),
                   rows=sum(s[0] for s in shapes), shards=len(shards))
    return dict(hidden_size=c["hidden_size"], hc_count=c["hc_count"], hc_low_rank=c["hc_lowrank"], vocab_size=c["vocab_size"],
                rms_eps=c["rms_norm_eps"], rope_theta=rope["rope_theta"], rotary_dim=int(hd*rope.get("partial_rotary_factor", c.get("partial_rotary_factor", 1))),
                head_dim=hd, num_q_heads=c["num_attention_heads"], num_kv_heads=c["num_key_value_heads"], indexer_heads=c["indexer_n_heads"],
                indexer_head_dim=c["indexer_head_dim"], indexer_compress_ratio=c["indexer_compress_ratio"], indexer_budget=c["indexer_budget"],
                linear_k_heads=c["linear_num_key_heads"], linear_v_heads=c["linear_num_value_heads"], linear_k_dim=c["linear_key_head_dim"],
                linear_v_dim=c["linear_value_head_dim"], conv_kernel=c["linear_conv_kernel_dim"], num_experts=c["num_experts"], experts_per_tok=c["num_experts_per_tok"],
                moe_intermediate=c["moe_intermediate_size"], shared_intermediate=c["shared_expert_intermediate_size"], layer_types=c["layer_types"],
                ple_layer=p, ple=ple, mtp_layers=c.get("mtp_num_hidden_layers", c.get("mtp", {}).get("num_hidden_layers", 0)),
                eos_token_id=c["eos_token_id"], image_token_id=cfg.get("image_token_id"))


def mixer_specs(dst, src, inject=False):
    yield dst+".norm.weight", (src+".hc_norm.weight",), "float"
    down = (src+".input_mix_weight_down.weight",)
    if inject:
        down += (src+".block_inject_weight.weight",)
    yield dst+(".down_inject" if inject else ".down"), down, "linear"
    yield dst+".up", (src+".input_mix_weight_up.weight",), "linear"


def layer_specs(dst, src, kind, ple=False):
    for n in ("attn", "mlp"):
        yield from mixer_specs(dst+f".{n}_hc", src+f".{n}_hyper_connection", True)

    def spec(to, *fr, mode="linear"):
        return dst+"."+to, tuple(src+"."+x for x in fr), mode

    yield spec("mlp.router", "mlp.gate.weight")
    yield spec("mlp.experts.gate_up", "mlp.experts.gate_up_proj")
    yield spec("mlp.experts.down", "mlp.experts.down_proj")
    yield spec("mlp.shared.gate_up", "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight")
    yield spec("mlp.shared.down", "mlp.shared_expert.down_proj.weight")
    yield spec("mlp.shared_gate", "mlp.shared_expert_gate.weight")
    if kind == "linear_attention":
        yield spec("linear_attn.in_qkvz", "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight")
        yield spec("linear_attn.in_ba", "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight")
        yield spec("linear_attn.out_proj", "linear_attn.out_proj.weight")
        yield spec("linear_attn.conv1d.weight", "linear_attn.conv1d.weight", mode="conv")
        for n in ("A_log", "dt_bias", "norm.weight"):
            yield spec("linear_attn."+n.removesuffix(".weight")+".weight", "linear_attn."+n, mode="float")
    elif kind == "full_attention":
        yield spec("self_attn.q_proj", "self_attn.q_proj.weight")
        yield spec("self_attn.kv_proj", "self_attn.k_proj.weight", "self_attn.v_proj.weight")
        yield spec("self_attn.o_proj", "self_attn.o_proj.weight")
        yield spec("self_attn.indexer.qk_proj", "self_attn.indexer.index_qk_proj.weight")
        for n in ("q", "k"):
            yield spec(f"self_attn.{n}_norm.weight", f"self_attn.{n}_norm.weight", mode="float")
            yield spec(f"self_attn.indexer.{n}_norm.weight", f"self_attn.indexer.{n}_layernorm.weight", mode="float")
    else:
        raise ValueError(f"unsupported layer kind {kind}")
    if ple:
        for n in ("key_proj", "value_proj"):
            yield spec("ple."+n, "ple."+n+".weight")
        for n in ("norm_key", "norm_query", "norm_conv"):
            yield spec("ple."+n+".weight", "ple."+n+".weight", mode="float")
        yield spec("ple.conv1d.weight", "ple.conv1d.weight", mode="conv")


def tensor_specs(a):
    yield "embed_tokens.weight", (PREFIX+"embed_tokens.weight",), "bf16"
    yield "lm_head.weight", ("lm_head.weight",), "bf16"
    yield from mixer_specs("hc_head", PREFIX+"hyper_connection_mixer")
    for i, kind in enumerate(a["layer_types"]):
        yield from layer_specs(f"layers.{i}", PREFIX+f"layers.{i}", kind, i == a["ple_layer"])
    if a["mtp_layers"]:
        for n in ("fc_embedding", "fc_hidden"):
            yield "mtp."+n, ("mtp."+n+".weight",), "linear"
        for n in ("pre_fc_norm_embedding", "pre_fc_norm_hidden"):
            yield "mtp."+n+".weight", ("mtp."+n+".weight",), "float"
        yield from mixer_specs("mtp.hc_head", "mtp.hyper_connection_mixer")
        yield from layer_specs("mtp.layer", "mtp.layers.0", "full_attention")


def source_tensor(ckpt, names, mode):
    if len(names) == 1:
        data = ckpt.array(names[0])
        dtype = ckpt.info(names[0])[2]["dtype"]
    else:
        dtypes = [ckpt.info(name)[2]["dtype"] for name in names]
        if len(set(dtypes)) == 1:
            dtype = dtypes[0]
            data = np.concatenate([ckpt.array(name) for name in names], axis=0)
        else:
            data = np.concatenate([ckpt.floats(name) for name in names], axis=0)
            dtype = "F32"
    if mode == "conv" and data.ndim == 3:
        data = data.squeeze(1)
    return data, dtype


def weight_kind(name, shape, recipe):
    n, k = shape[-2:]
    if k % 128 or n < 128 or name.endswith("mlp.router"):
        return "BF16"
    if recipe == "duorate_22gb":
        # Strict <=22 GiB VRAM & maximum decode bandwidth: W4 on mlp.experts.down, attn, GDN,
        # shared_expert, lm_head, MTP; BF16 only on tiny HC/PLE mixers; W3 on middle [4..36) gate_up.
        if "_hc." in name or ".ple." in name:
            return "BF16"
        if name.endswith("mlp.experts.gate_up") and name.startswith("layers.") and 4 <= int(name.split(".")[1]) < 36:
            return "U32"
        return "U8"
    if recipe in ("duorate_hq_bf16", "duorate_w4_hq") and (name.startswith("mtp.") or ".mlp.experts." not in name):
        return "BF16"
    if recipe in ("duorate_w3_w4", "duorate_hq_bf16"):
        # High-precision BF16 attn/GDN/shared/HC/PLE/MTP (~20.3 GiB weights, ~24.8 GiB VRAM).
        if (
            ".self_attn." in name
            or ".linear_attn." in name
            or ".mlp.shared." in name
            or "_hc." in name
            or ".ple." in name
            or name.startswith("mtp.")
        ):
            return "BF16"
        if name.endswith("mlp.experts.gate_up") and name.startswith("layers.") and 4 <= int(name.split(".")[1]) < 36:
            return "U32"
    return "U8"


def quantize(data, dtype, kind, clip_mse=False):
    k = data.shape[-1]
    width = k//2 if kind == "U8" else k//32*3
    rows = data.reshape(-1, k)
    packed = np.empty((len(rows), width), DTYPES[kind])
    scales = np.empty((len(rows), k//128), np.float16)
    qmax = 7 if kind == "U8" else 3
    for start in range(0, len(rows), CHUNK_ROWS):
        stop = min(start+CHUNK_ROWS, len(rows))
        block = to_f32(rows[start:stop], dtype).reshape(-1, k//128, 128)
        scale = np.max(np.abs(block), axis=-1)/qmax
        scales[start:stop] = scale
        q = np.rint(block/np.where(scale == 0, 1, scale)[..., None]).clip(-qmax-1, qmax).astype(np.int8)
        if clip_mse:
            # Score the actual FP16 wire representation, including the original
            # absmax codes as a candidate so clipping cannot worsen group MSE.
            best_scale = scales[start:stop].astype(np.float32)
            error = np.mean((block - q * best_scale[..., None])**2, axis=-1)
            for alpha in (1.00, 0.96, 0.92, 0.88, 0.84, 0.80):
                candidate = (alpha * scale).astype(np.float16).astype(np.float32)
                trial = np.rint(block/np.where(candidate == 0, 1, candidate)[..., None]).clip(-qmax-1, qmax).astype(np.int8)
                mse = np.mean((block - trial * candidate[..., None])**2, axis=-1)
                better = mse < error
                q[better] = trial[better]
                best_scale[better] = candidate[better]
                error[better] = mse[better]
            scales[start:stop] = best_scale
        if kind == "U8":
            u = q.reshape(-1, k).astype(np.uint8) & 15
            packed[start:stop] = u[:, ::2] | (u[:, 1::2] << 4)
        else:
            # Pack groups of 32 as three little-endian words, including the two crossing fields.
            u = (q.reshape(-1, k//32, 32)+4).astype(np.uint32)
            words = np.zeros((*u.shape[:-1], 3), np.uint32)
            for i in range(32):
                word, bit = divmod(i*3, 32)
                words[..., word] |= u[..., i] << bit
                if bit > 29:
                    words[..., word+1] |= u[..., i] >> (32-bit)
            packed[start:stop] = words.reshape(-1, width)
    return packed.reshape(*data.shape[:-1], width), scales.reshape(*data.shape[:-1], k//128)


class ShardWriter:
    """Stage payloads on disk: no shard-sized Python byte buffer or retained tensor list."""
    def __init__(self, dest, cap):
        self.dest = dest
        self.cap = cap
        self.files = []
        self.header = {}
        self.payload = tempfile.TemporaryFile(dir=dest)

    def add(self, name, data, dtype):
        data = np.asarray(data, dtype=DTYPES[dtype])
        if not data.flags.c_contiguous:
            data = np.ascontiguousarray(data)
        offset = self.payload.tell()
        if offset and offset+data.nbytes > self.cap:
            self.flush()
            offset = 0
        self.header[name] = dict(dtype=dtype, shape=list(data.shape), data_offsets=[offset, offset+data.nbytes])
        data.tofile(self.payload)

    def flush(self):
        if not self.header:
            return
        path = self.dest/f"zinfer_weights-{len(self.files)+1:05d}.safetensors"
        hdr = json.dumps(self.header, separators=(",", ":")).encode()
        hdr += b" "*((-len(hdr)) % 8)
        self.payload.seek(0)
        with path.open('wb') as output:
            output.write(struct.pack('<Q', len(hdr)))
            output.write(hdr)
            shutil.copyfileobj(self.payload, output, 8*1024*1024)
        self.files.append(path)
        self.header.clear()
        self.payload.seek(0)
        self.payload.truncate(0)

    def finish(self):
        self.flush()
        self.payload.close()
        names = []
        for i, path in enumerate(self.files, 1):
            name = f"zinfer_weights-{i:05d}-of-{len(self.files):05d}.safetensors"
            path.rename(self.dest/name)
            names.append(name)
        return names


def export_engram(ckpt, a, dest):
    dest.mkdir(exist_ok=True)
    _, shards = engram_names(ckpt, a["ple_layer"])
    entries = []
    for i, name in enumerate(shards):
        data = ckpt.array(name)
        dtype = ckpt.info(name)[2]["dtype"]
        q = np.empty(data.shape, np.int8)
        scale = np.empty(len(data), np.float16)
        for start in range(0, len(data), CHUNK_ROWS):
            stop = min(start+CHUNK_ROWS, len(data))
            block = to_f32(data[start:stop], dtype)
            s = np.max(np.abs(block), axis=-1)/127
            q[start:stop] = np.rint(block/np.where(s == 0, 1, s)[:, None]).clip(-127, 127).astype(np.int8)
            scale[start:stop] = s
        file = f"shard_{i:03d}.safetensors"
        save_file({"q": q, "scale": scale}, dest/file)
        entries.append(dict(file=file, rows=len(data)))
    write_json(dest/"ple_meta.json", dict(rows=a["ple"]["rows"], head_dim=a["ple"]["head_dim"], shards=entries))

def reuse_engram(source, a, dest):
    source = source.resolve(strict=True)
    if not (source/"ple_meta.json").is_file() and (source/"ple_engram").is_dir():
        source = (source/"ple_engram").resolve(strict=True)
    meta = read_json(source/"ple_meta.json")
    if (meta["rows"], meta["head_dim"]) != (a["ple"]["rows"], a["ple"]["head_dim"]):
        raise ValueError("reused PLE engram geometry differs from checkpoint")
    if sum(s["rows"] for s in meta["shards"]) != meta["rows"] or not all(
        (source/s["file"]).is_file() for s in meta["shards"]
    ):
        raise ValueError("reused PLE engram has missing or inconsistent shards")
    dest.symlink_to(source, target_is_directory=True)



def export(args):
    ckpt = Checkpoint(args.checkpoint)
    a = architecture(ckpt)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    if any((dest/name).exists() for name in ("zinfer_meta.json", "zenfer_meta.json")):
        raise FileExistsError(f"a bundle already exists in {dest}")
    if args.shard_gb <= 0:
        raise ValueError("--shard-gb must be positive")
    clip_mse = args.clip_mse if args.clip_mse is not None else args.recipe == "duorate_w4_hq"
    writer = ShardWriter(dest, int(args.shard_gb * 1024**3))
    for name, names, mode in tensor_specs(a):
        data, dtype = source_tensor(ckpt, names, mode)
        if mode in ("float", "conv"):
            writer.add(name, to_f32(data, dtype), "F32")
        else:
            kind = "BF16" if mode == "bf16" else weight_kind(name, data.shape, args.recipe)
            if kind == "BF16":
                writer.add(name if mode == "bf16" else name+".weight", data if dtype == "BF16" else bf16_bits(to_f32(data, dtype)), "BF16")
            else:
                q, scales = quantize(data, dtype, kind, clip_mse=clip_mse)
                writer.add(name+".qweight", q, kind)
                writer.add(name+".scales", scales, "F16")
                del q, scales
        del data
    files = writer.finish()
    sidecars = {}
    if a["ple"]:
        if args.reuse_engram is not None:
            reuse_engram(args.reuse_engram, a, dest/"ple_engram")
        else:
            export_engram(ckpt, a, dest/"ple_engram")
        sidecars["ple_engram"] = "ple_engram"
    for key, arg, filename in [("loop_modules", args.loop_modules, "hua35b_loop_modules.safetensors"),
                               ("loop_config", args.loop_config, "loop_config.json"), ("overrefusal", args.overrefusal, "overrefusal.safetensors")]:
        source = arg or ckpt.root/filename
        if source.is_file():
            shutil.copy2(source, dest/filename)
            sidecars[key] = filename
        elif arg:
            raise FileNotFoundError(source)
    if ("loop_config" in sidecars) != ("loop_modules" in sidecars):
        raise ValueError("loop_config and loop_modules must be supplied together")
    tokenizer = args.tokenizer or ckpt.root/"tokenizer-compat"
    if not tokenizer.is_dir() and args.tokenizer is None:
        tokenizer = ckpt.root
    if (tokenizer/"tokenizer.json").is_file():
        target = dest/"tokenizer"
        target.mkdir(exist_ok=True)
        for path in tokenizer.iterdir():
            if path.is_file() and path.suffix in (".json", ".jinja", ".txt", ".model") and path.name not in ("config.json", "model.safetensors.index.json", "loop_config.json"):
                shutil.copy2(path, target/path.name)
        sidecars["tokenizer"] = "tokenizer/tokenizer.json"
    elif args.tokenizer:
        raise FileNotFoundError(tokenizer/"tokenizer.json")
    write_json(dest/"zinfer_meta.json", dict(format="zinfer-bundle", version=1, model_name=args.model_name or ckpt.root.name,
                                             arch=a, quant=dict(recipe=args.recipe, group_size=128, clip_mse=clip_mse), weights=files, sidecars=sidecars))
    print(f"Exported {len(files)} weight shards to {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recipe", choices=["w4_g128", "duorate_22gb", "duorate_w3_w4", "duorate_hq_bf16", "duorate_w4_hq"], default="duorate_22gb")
    parser.add_argument("--clip-mse", action=argparse.BooleanOptionalAction, default=None, help="MSE-optimal group clipping (default on for duorate_w4_hq)")
    parser.add_argument("--reuse-engram", type=Path, help="existing ple_engram directory or bundle containing it")
    parser.add_argument("--shard-gb", type=float, default=4)
    parser.add_argument("--loop-modules", type=Path)
    parser.add_argument("--loop-config", type=Path)
    parser.add_argument("--overrefusal", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="directory containing tokenizer.json and companion files")
    parser.add_argument("--model-name")
    export(parser.parse_args())


if __name__ == "__main__":
    main()
