"""O-R10 (h): the chart values that override the model files' prefixes and
sequence limit (yaadgaar #1391).

The recall plan decided "(g) with (h) as the override": the prefixes and the
sequence limit come from the model's own files (E2), and chart values beside
`model` override them. ABSENT OR NULL MEANS THE FILES: none of the three keys
is required or shipped in `values.yaml`, and an unset key renders no variable,
so a deployment that sets none renders exactly as before. A set key renders one
`EMBED_MODEL_*` variable, the empty prompt included (it strips the files'
prefix).

Every render goes through `chart/ci/values.yaml` first, then a case-specific
file, as every other suite here does.

Run: python3 -m pytest scripts/tests/ -q
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
CHART = REPO / "chart"
CI_VALUES = CHART / "ci" / "values.yaml"
SCHEMA = CHART / "values.schema.json"
VALUES = CHART / "values.yaml"

# Each override, the variable it renders, and a set value.
OVERRIDES = {
    "queryPrompt": "EMBED_MODEL_QUERY_PROMPT",
    "documentPrompt": "EMBED_MODEL_DOCUMENT_PROMPT",
    "maxSeqLength": "EMBED_MODEL_MAX_SEQ_LENGTH",
}


def helm(*arguments: str) -> subprocess.CompletedProcess[str]:
    binary = shutil.which("helm")
    # NOT A SKIP (ADR-0650): a pass reported without helm is a pass nobody earned.
    assert binary, "helm is not on PATH; install it rather than skipping"
    return subprocess.run([binary, *arguments], capture_output=True, text=True)


def template(tmp_path: Path, body: dict | None) -> subprocess.CompletedProcess[str]:
    extra: tuple[str, ...] = ()
    if body is not None:
        values = tmp_path / "o-r10.yaml"
        values.write_text(yaml.safe_dump(body))
        extra = ("-f", str(values))
    return helm("template", "x", str(CHART), "-f", str(CI_VALUES), *extra)


def env(stdout: str) -> dict[str, str]:
    docs = [d for d in yaml.safe_load_all(stdout) if isinstance(d, dict)]
    (deployment,) = [d for d in docs if d.get("kind") == "Deployment"]
    (container,) = deployment["spec"]["template"]["spec"]["containers"]
    return {e["name"]: e.get("value") for e in container["env"]}


def rendered(tmp_path: Path, body: dict | None) -> str:
    result = template(tmp_path, body)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_no_override_renders_no_variable_and_the_same_bytes(tmp_path):
    """Absent keeps (g): no `EMBED_MODEL_*` override variable, and the render
    is byte-identical to one whose override keys are all null."""
    plain = rendered(tmp_path, None)
    for var in OVERRIDES.values():
        assert var not in env(plain), var
    nulled = rendered(tmp_path, {"model": {key: None for key in OVERRIDES}})
    assert nulled == plain


def test_each_set_override_renders_its_variable_alone(tmp_path):
    for key, var, value, text in [
        ("queryPrompt", OVERRIDES["queryPrompt"], "search_query: ", "search_query: "),
        ("documentPrompt", OVERRIDES["documentPrompt"], "passage: ", "passage: "),
        ("maxSeqLength", OVERRIDES["maxSeqLength"], 256, "256"),
    ]:
        got = env(rendered(tmp_path, {"model": {key: value}}))
        assert got[var] == text, key
        for other in set(OVERRIDES.values()) - {var}:
            assert other not in got, f"{key} set rendered {other}"


def test_an_empty_prompt_is_an_override_and_renders(tmp_path):
    """`""` strips the files' prefix, so it must reach the binary: a template
    that gated on truthiness would drop it and silently keep the files'."""
    got = env(rendered(tmp_path, {"model": {"queryPrompt": "", "documentPrompt": ""}}))
    assert got[OVERRIDES["queryPrompt"]] == ""
    assert got[OVERRIDES["documentPrompt"]] == ""


@pytest.mark.parametrize(
    "key,value",
    [
        ("maxSeqLength", 1),
        ("maxSeqLength", 0),
        ("maxSeqLength", 1048577),
        ("maxSeqLength", 16.5),
        ("maxSeqLength", "16"),
        ("maxSeqLength", True),
        ("queryPrompt", 3),
        ("documentPrompt", ["a"]),
    ],
    ids=repr,
)
def test_a_mistyped_override_is_refused_naming_the_key(key, value, tmp_path):
    result = template(tmp_path, {"model": {key: value}})
    assert result.returncode != 0, result.stdout
    assert f"model/{key}" in result.stderr or f"model.{key}" in result.stderr, result.stderr


def test_the_sequence_limit_renders_both_ends_as_whole_numbers(tmp_path):
    for value in (2, 1048576):
        got = env(rendered(tmp_path, {"model": {"maxSeqLength": value}}))
        assert got[OVERRIDES["maxSeqLength"]] == str(value)


def test_the_schema_declares_the_overrides_optional_and_values_yaml_ships_none():
    model = json.loads(SCHEMA.read_text())["properties"]["model"]
    for key in OVERRIDES:
        assert key in model["properties"], key
        assert key not in model["required"], key
    assert model["properties"]["queryPrompt"] == {
        "anyOf": [{"type": "null"}, {"type": "string"}]
    }
    assert model["properties"]["documentPrompt"] == {
        "anyOf": [{"type": "null"}, {"type": "string"}]
    }
    assert model["properties"]["maxSeqLength"] == {
        "anyOf": [{"type": "null"}, {"type": "integer", "minimum": 2, "maximum": 1048576}]
    }
    shipped = yaml.safe_load(VALUES.read_text())["model"]
    for key in OVERRIDES:
        assert key not in shipped, f"{key} has a default in values.yaml"


def test_the_schema_maximum_is_the_binarys():
    """`MAX_SEQ_LENGTH` in src/model/settings.rs is the schema's maximum, so the
    binary refuses nothing the chart admits and admits nothing it refuses."""
    source = (REPO / "src" / "model" / "settings.rs").read_text()
    assert "pub const MAX_SEQ_LENGTH: usize = 1_048_576;" in source
