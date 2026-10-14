"""Published real-source artifacts obey the frozen wire contracts."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_contract_hashes_and_captured_position_result():
    lock = json.loads((ROOT / "schemas/neural-v2.lock.json").read_text())
    for name, expected in lock["hashes"].items():
        path = ROOT / "schemas" / (name + ".schema.json")
        assert sha256(path.read_bytes()).hexdigest() == expected
        Draft202012Validator.check_schema(json.loads(path.read_text()))
    path = ROOT / "docs/evidence/neural/connected-slice-v2"
    position = json.loads((path / "position.json").read_text())
    result = json.loads((path / "report.json").read_text())["engine"]
    for name, value in (("contextfish.position.v2", position), ("contextfish.select.v2", result)):
        schema = json.loads((ROOT / "schemas" / (name + ".schema.json")).read_text())
        Draft202012Validator(schema).validate(value)
    bad = deepcopy(result)
    bad["model"]["parameters"] = 11265
    with pytest.raises(ValidationError):
        Draft202012Validator(json.loads((ROOT / "schemas/contextfish.select.v2.schema.json").read_text())).validate(bad)
    bad = deepcopy(position)
    bad["budget"] = 1501
    with pytest.raises(ValidationError):
        Draft202012Validator(json.loads((ROOT / "schemas/contextfish.position.v2.schema.json").read_text())).validate(bad)
