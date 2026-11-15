import json
from pathlib import Path

import pytest

from src.aggregate import frozen_tier_a_keys, load_long


def test_frozen_tier_a_keys_match_manifest_and_loaded_records():
    keys = frozen_tier_a_keys()
    assert len(keys) == 105
    df = load_long(keys)
    assert len(df) == 105
    assert set(df["model"]) == {"rf", "xgb", "iforest", "ae", "scarf"}
    assert set(df["seed"]) == {0, 1, 2}


def test_frozen_tier_a_keys_rejects_changed_hash(tmp_path: Path):
    source = Path("results/tables/tier_a_freeze_manifest.json")
    manifest = json.loads(source.read_text())
    manifest["records"][0]["result_sha256"] = "0" * 64
    tampered = tmp_path / "manifest.json"
    tampered.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="hash mismatch"):
        frozen_tier_a_keys(tampered)
