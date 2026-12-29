"""Write a tiny random-weight encoder for one model family (recall P13, ADR-1659).

    python3 -E -s .github/test-models/generate.py <bert|modernbert> <dir>

The shared `ci-pr.yaml` `test` job runs this for each `generate:<family>` line in
`.github/test-models/manifest`, then checks every file it wrote against that
line's SHA-256 with `sha256sum -c`. So the output must be byte-identical on
every run: the standard library alone, one seed per family, and
`random.Random.random()`, the one method whose sequence Python guarantees for a
seed across versions.

WHY GENERATED AND NOT FETCHED (O-R7, decided under ADR-1804). No public
tiny-random checkpoint of either family carries a licence: the
`hf-internal-testing` and `sentence-transformers-testing` repositories declare
none, and have no LICENSE file. Trained tiny models (TinyBERT, bert-tiny) are
not random-weight, and the `cross-encoder/ms-marco-*` ones carry MS MARCO
training (#1342). So only the weights and the two configs are generated here.
The tokenizer files are the real models' own, fetched by pinned URL at a fixed
revision: all-MiniLM-L6-v2 at 1110a243fdf4 (ADR-1875) and ModernBERT-base,
both Apache-2.0.

THE SHAPE IS THE REAL MODEL'S ARCHITECTURE, SHRUNK. The vocabulary is the real
one, so the fetched tokenizer's ids index this embedding table. Hidden size 32
keeps each file about 4-7 MB; at the real 384 the embedding table alone is
47 MB, which is no longer the tiny model ADR-1659 asks for. The tensor names
are the ones candle-transformers 0.11.1 loads: `BertModel` with no prefix, and
`ModernBert` under `model.`.
"""

import json
import random
import struct
import sys
from pathlib import Path

SCALE = 0.04  # weights are uniform in [-0.02, 0.02)

BERT = {
    "seed": 1659,
    "config": {
        "architectures": ["BertModel"],
        "attention_probs_dropout_prob": 0.1,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.1,
        "hidden_size": 32,
        "initializer_range": 0.02,
        "intermediate_size": 64,
        "layer_norm_eps": 1e-12,
        "max_position_embeddings": 512,
        "model_type": "bert",
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "pad_token_id": 0,
        "position_embedding_type": "absolute",
        "type_vocab_size": 2,
        "vocab_size": 30522,
    },
}

MODERNBERT = {
    "seed": 1820,
    "config": {
        "architectures": ["ModernBertModel"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 50281,
        "cls_token_id": 50281,
        "eos_token_id": 50282,
        "global_attn_every_n_layers": 3,
        "global_rope_theta": 160000.0,
        "hidden_activation": "gelu",
        "hidden_size": 32,
        "intermediate_size": 64,
        "layer_norm_eps": 1e-05,
        "local_attention": 128,
        "local_rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "mlp_bias": False,
        "model_type": "modernbert",
        "norm_bias": False,
        "norm_eps": 1e-05,
        "num_attention_heads": 2,
        "num_hidden_layers": 3,
        "pad_token_id": 50283,
        "sep_token_id": 50282,
        "vocab_size": 50368,
    },
}


def bert_tensors(c):
    """(name, shape, kind) in load order; kind is rand, ones or zeros."""
    h, i = c["hidden_size"], c["intermediate_size"]
    out = [
        ("embeddings.word_embeddings.weight", [c["vocab_size"], h], "rand"),
        ("embeddings.position_embeddings.weight", [c["max_position_embeddings"], h], "rand"),
        ("embeddings.token_type_embeddings.weight", [c["type_vocab_size"], h], "rand"),
        ("embeddings.LayerNorm.weight", [h], "ones"),
        ("embeddings.LayerNorm.bias", [h], "zeros"),
    ]
    for n in range(c["num_hidden_layers"]):
        p = f"encoder.layer.{n}."
        for lin, o, k in (
            ("attention.self.query", h, h),
            ("attention.self.key", h, h),
            ("attention.self.value", h, h),
            ("attention.output.dense", h, h),
            ("intermediate.dense", i, h),
            ("output.dense", h, i),
        ):
            out.append((p + lin + ".weight", [o, k], "rand"))
            out.append((p + lin + ".bias", [o], "zeros"))
            if lin in ("attention.output.dense", "output.dense"):
                ln = p + lin.rsplit(".", 1)[0] + ".LayerNorm"
                out.append((ln + ".weight", [h], "ones"))
                out.append((ln + ".bias", [h], "zeros"))
    return out


def modernbert_tensors(c):
    h, i = c["hidden_size"], c["intermediate_size"]
    out = [
        ("model.embeddings.tok_embeddings.weight", [c["vocab_size"], h], "rand"),
        ("model.embeddings.norm.weight", [h], "ones"),
    ]
    for n in range(c["num_hidden_layers"]):
        p = f"model.layers.{n}."
        if n > 0:  # layer 0's attention norm is an identity, as in ModernBERT-base
            out.append((p + "attn_norm.weight", [h], "ones"))
        out.append((p + "attn.Wqkv.weight", [3 * h, h], "rand"))
        out.append((p + "attn.Wo.weight", [h, h], "rand"))
        out.append((p + "mlp_norm.weight", [h], "ones"))
        out.append((p + "mlp.Wi.weight", [2 * i, h], "rand"))
        out.append((p + "mlp.Wo.weight", [h, i], "rand"))
    out.append(("model.final_norm.weight", [h], "ones"))
    return out


FAMILIES = {"bert": (BERT, bert_tensors), "modernbert": (MODERNBERT, modernbert_tensors)}


def tensor_bytes(rng, shape, kind):
    count = 1
    for d in shape:
        count *= d
    if kind == "ones":
        values = [1.0] * count
    elif kind == "zeros":
        values = [0.0] * count
    else:
        values = [(rng.random() - 0.5) * SCALE for _ in range(count)]
    return struct.pack(f"<{count}f", *values)


def safetensors(seed, tensors):
    """A safetensors file: u64 header length, JSON header, then F32 data."""
    rng = random.Random(seed)
    header, blobs, offset = {"__metadata__": {"format": "pt"}}, [], 0
    for name, shape, kind in tensors:
        blob = tensor_bytes(rng, shape, kind)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    head += b" " * (-len(head) % 8)  # the data starts 8-byte aligned
    return struct.pack("<Q", len(head)) + head + b"".join(blobs)


def pooling(c):
    return {
        "word_embedding_dimension": c["hidden_size"],
        "pooling_mode_cls_token": False,
        "pooling_mode_mean_tokens": True,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
    }


def write(family, out):
    spec, tensors = FAMILIES[family]
    c = spec["config"]
    (out / "1_Pooling").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(c, indent=2, sort_keys=True) + "\n")
    (out / "1_Pooling" / "config.json").write_text(
        json.dumps(pooling(c), indent=2, sort_keys=True) + "\n"
    )
    (out / "model.safetensors").write_bytes(safetensors(spec["seed"], tensors(c)))


def main(argv):
    if len(argv) != 3 or argv[1] not in FAMILIES:
        sys.exit(f"usage: generate.py <{'|'.join(FAMILIES)}> <dir>")
    write(argv[1], Path(argv[2]))


if __name__ == "__main__":
    main(sys.argv)
