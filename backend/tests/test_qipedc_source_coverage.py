from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException

from backend.app import _qipedc_practice_entry
from backend.models.lexicon import load_lexicon
from backend.training import build_qipedc_live_index as builder
from backend.vision import qipedc_live


def test_practice_accepts_exact_regional_variant_and_live_keeps_eligible_sources():
    entry = load_lexicon()["by_id"]["q-dia-chi"]
    assert _qipedc_practice_entry(entry["id"], "D0001B")[1] == "D0001B"
    assert _qipedc_practice_entry(entry["id"], "D0001T")[1] == "D0001T"
    with pytest.raises(HTTPException) as error:
        _qipedc_practice_entry(entry["id"], "D0005B")
    assert error.value.status_code == 404
    live = builder.select_entries("all", include_variants=True)
    assert {vid for eid, vid, _ in live if eid == entry["id"]} == {"D0001N"}
    assert {vid for eid, vid, _ in live if eid == "q-rua-mat"} == {"D0413", "W02887"}


def test_hybrid_keeps_canonical_and_independent_hand_counts(tmp_path, monkeypatch):
    one = builder.SEED_DIR / "v3_D0440.npy"
    two = builder.SEED_DIR / "v3_D0097.npy"
    cropped = tmp_path / "v4_example_crop.npy"
    cropped.write_bytes(two.read_bytes())
    monkeypatch.setattr(builder, "_existing_npy", lambda vid: one)
    monkeypatch.setattr(builder, "_existing_dual_npys", lambda vid: [two, cropped])
    items = builder.live_reference_items([("q-example", "W0000", "example")])
    assert [Path(path) for _, path in items] == [one, two, cropped]
    index = tmp_path / "live_index.npz"
    assert builder.pack_index(items, index) == (1, 1, 0)
    with np.load(index, allow_pickle=False) as data:
        assert data["feature_schema"].item() == qipedc_live.index_feature_schema()
        assert set(data["uni_sources"]) == {one.name}
        assert set(data["bi_sources"]) == {two.name, cropped.name}
    loaded = qipedc_live._load_index_cached(str(index), index.stat().st_mtime_ns)
    assert loaded["all_ids"] == ("q-example",)
    original = index.read_bytes()
    with pytest.raises(ValueError, match="existing word IDs"):
        builder.pack_index([("q-other", one)], index, protect_existing=True)
    assert index.read_bytes() == original
