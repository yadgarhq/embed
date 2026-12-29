"""The tiny test models E1 and E2 read (recall P13, yaadgaar 760, ADR-1659).

ADR-1659: "CI unit and contract tests for embed and rank use a tiny
random-weight model of the same architecture, fetched by pinned URL and SHA-256
and cached." The shared `ci-pr.yaml` `test` job (yadgarhq/actions) reads
`.github/test-models/manifest`, puts every file it names under one directory
per variable, checks each with `sha256sum -c`, and exports the variable to
`cargo test`. E1's model tests read `EMBED_TEST_MODEL_DIR_BERT` and
`EMBED_TEST_MODEL_DIR_MODERNBERT` (plans/the-recall-module.md, E1: two
encoders, one per family, ADR-1820) and fail, never skip, when either is unset.

These tests pin the manifest:

- exactly those two variables, each with a config, weights, a tokenizer and a
  pooling config;
- every URL is huggingface.co at a 40-hex commit, never a branch or a short
  revision, and the BERT tokenizer is all-MiniLM-L6-v2's at ADR-1875's
  revision;
- every digest is 64 lowercase hex digits;
- `generate.py` reproduces every `generate:` line's digest, byte for byte, so
  a digest here cannot drift from what CI generates;
- the weights it writes have the shapes the config names.
"""

import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / ".github" / "test-models"
MANIFEST = DIR / "manifest"
GENERATOR = DIR / "generate.py"
MINILM_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # ADR-1875: 1110a243fdf4
VARS = {"EMBED_TEST_MODEL_DIR_BERT": "bert", "EMBED_TEST_MODEL_DIR_MODERNBERT": "modernbert"}
FILES = {
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "1_Pooling/config.json",
}
URL = re.compile(
    r"^https://huggingface\.co/(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"/resolve/(?P<rev>[0-9a-f]{40})/(?P<path>[A-Za-z0-9_./-]+)$"
)


def lines():
    out = []
    for raw in MANIFEST.read_text().splitlines():
        if raw.strip() and not raw.lstrip().startswith("#"):
            out.append(raw.split())
    return out


def test_every_line_has_four_fields():
    assert lines(), "the manifest names no file"
    for fields in lines():
        assert len(fields) == 4, fields


def test_the_variables_are_the_two_e1_reads():
    assert {var for var, *_ in lines()} == set(VARS)


@pytest.mark.parametrize("var", sorted(VARS))
def test_each_directory_holds_a_whole_model(var):
    files = [f for v, f, *_ in lines() if v == var]
    assert sorted(files) == sorted(FILES), files


def test_every_digest_is_64_lowercase_hex():
    for _, _, digest, _ in lines():
        assert re.fullmatch(r"[0-9a-f]{64}", digest), digest


def test_every_url_is_pinned_at_a_commit():
    urls = [src for *_, src in lines() if not src.startswith("generate:")]
    assert urls
    for src in urls:
        assert URL.match(src), f"not huggingface.co at a 40-hex revision: {src}"


def test_each_url_fetches_the_file_it_names():
    for _, file, _, src in lines():
        if not src.startswith("generate:"):
            assert URL.match(src)["path"] == file, (file, src)


def test_the_bert_tokenizer_is_the_production_models():
    for var, file, _, src in lines():
        if var == "EMBED_TEST_MODEL_DIR_BERT" and not src.startswith("generate:"):
            m = URL.match(src)
            assert (m["repo"], m["rev"]) == ("sentence-transformers/all-MiniLM-L6-v2", MINILM_REV)


def test_the_weights_configs_and_pooling_are_generated():
    for var, file, _, src in lines():
        if file in {"config.json", "model.safetensors", "1_Pooling/config.json"}:
            assert src == f"generate:{VARS[var]}", (var, file, src)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = {}
    for var, family in VARS.items():
        d = tmp_path_factory.mktemp(family)
        subprocess.run([sys.executable, "-I", str(GENERATOR), family, str(d)], check=True)
        out[var] = d
    return out


def test_the_generator_reproduces_every_pinned_digest(generated):
    for var, file, digest, src in lines():
        if src.startswith("generate:"):
            got = hashlib.sha256((generated[var] / file).read_bytes()).hexdigest()
            assert got == digest, f"{var}/{file}: generate.py writes {got}, manifest pins {digest}"


def safetensors_header(path):
    data = path.read_bytes()
    (size,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + size])
    header.pop("__metadata__")
    end = max(t["data_offsets"][1] for t in header.values())
    assert len(data) == 8 + size + end
    return header


@pytest.mark.parametrize(
    "var, embedding",
    [
        ("EMBED_TEST_MODEL_DIR_BERT", "embeddings.word_embeddings.weight"),
        ("EMBED_TEST_MODEL_DIR_MODERNBERT", "model.embeddings.tok_embeddings.weight"),
    ],
)
def test_the_weights_match_the_config(generated, var, embedding):
    config = json.loads((generated[var] / "config.json").read_text())
    header = safetensors_header(generated[var] / "model.safetensors")
    assert header[embedding]["shape"] == [config["vocab_size"], config["hidden_size"]]
    assert all(t["dtype"] == "F32" for t in header.values())
    pooling = json.loads((generated[var] / "1_Pooling" / "config.json").read_text())
    assert pooling["word_embedding_dimension"] == config["hidden_size"]
    assert pooling["pooling_mode_mean_tokens"] is True
