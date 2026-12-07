"""Tests ensuring crop_knowledge.json covers all 32 dataset crops with valid schema."""

import pandas as pd

import config
from src.services.knowledge import get_crop_info, load_crop_knowledge


def test_knowledge_covers_all_dataset_crops() -> None:
    kb = load_crop_knowledge()
    df = pd.read_csv(config.CROP_HILL_CSV)
    dataset_crops = set(df["label"].unique())
    assert dataset_crops.issubset(set(kb.keys()))
    assert len(kb) == 32
    potato = get_crop_info("potato")
    assert potato["ph_min"] < potato["ph_max"]
    assert potato["N_req_kg_ha"] > 0
