import json

import joblib
import numpy as np
import pandas as pd

from scripts.train_yield_model import FEATURE_ORDER, input_medians, make_model
from farm_agent.tools.yield_tool import NEEDS_INPUTS_PREFIX, YieldPredictionTool


def test_rule_based_path_when_no_model(tmp_path):
    out = YieldPredictionTool(model_dir=str(tmp_path)).run(
        crop_type="Wheat", farm_area_acres=2, season="Rabi", soil_type="Loamy", irrigation_type="Drip")
    assert "rule-based" in out and "t/acre" in out


def test_missing_soil_and_irrigation_are_stated_as_assumptions(tmp_path):
    out = YieldPredictionTool(model_dir=str(tmp_path)).run(crop_type="paddy", farm_area_acres=1, season="Kharif")
    assert "Assumed (not provided): loamy soil, flood irrigation, typical fertilizer use" in out


def test_unknown_fertilizer_is_not_called_low(tmp_path):
    # Not giving an amount used to count as 0 kg and always produced "Fertilizer use looks low".
    tool = YieldPredictionTool(model_dir=str(tmp_path))
    out = tool.run(crop_type="Wheat", farm_area_acres=2, season="Rabi", soil_type="Loamy", irrigation_type="Drip")
    assert "looks low" not in out
    assert "looks low" in tool.run(crop_type="Wheat", farm_area_acres=2, season="Rabi", fertilizer_kg=20)
    assert "looks low" not in tool.run(crop_type="Wheat", farm_area_acres=2, season="Rabi", fertilizer_kg=250)


def test_invalid_area_and_unknown_crop(tmp_path):
    tool = YieldPredictionTool(model_dir=str(tmp_path))
    assert "greater than zero" in tool.run(crop_type="Wheat", farm_area_acres=0, season="Rabi")
    assert "don't have yield data" in tool.run(crop_type="Quinoa", farm_area_acres=1, season="Rabi")


MEDIANS = {
    "fertilizer_per_ha": {"by_crop_state": {"Wheat|Punjab": 180.0}, "by_crop": {"Wheat": 150.0, "Rice": 140.0},
                          "global": 120.0},
    "pesticide_per_ha": {"by_crop_state": {"Wheat|Punjab": 0.6}, "by_crop": {"Wheat": 0.5, "Rice": 0.4},
                         "global": 0.3},
}


def _train_tiny_model(model_dir, with_medians=True):
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({
        "Crop": rng.choice(["Wheat", "Rice"], n),
        "Season": rng.choice(["Rabi", "Kharif"], n),
        "State": rng.choice(["Punjab", "Karnataka"], n),
        "log_area": rng.uniform(5, 12, n),
        "fertilizer_per_ha": rng.uniform(50, 200, n),
        "pesticide_per_ha": rng.uniform(0.1, 1, n),
        "Annual_Rainfall": rng.uniform(500, 2500, n),
    })
    y = np.log1p(np.where(df.Crop == "Wheat", 4.0, 3.0) + rng.normal(0, 0.1, n))
    model = make_model().fit(df[FEATURE_ORDER], y)
    model_dir.mkdir()
    joblib.dump(model, model_dir / "yield_model.joblib")
    meta = {
        "feature_order": FEATURE_ORDER,
        "categories": {"Crop": ["Rice", "Wheat"], "Season": ["Kharif", "Rabi"], "State": ["Karnataka", "Punjab"]},
        "state_rainfall_median": {"Punjab": 650.0, "Karnataka": 1200.0},
        "global_rainfall_median": 1000.0,
        "metrics": {"test": {"mae_t_per_ha": 0.3}},
    }
    if with_medians:
        meta["input_medians"] = MEDIANS
    (model_dir / "metadata.json").write_text(json.dumps(meta))


def test_ml_path_for_known_crop_and_state(tmp_path):
    model_dir = tmp_path / "yield"
    _train_tiny_model(model_dir)
    tool = YieldPredictionTool(model_dir=str(model_dir))
    out = tool.run(crop_type="wheat", farm_area_acres=5, season="rabi", state="punjab",
                   fertilizer_kg=300, pesticide_kg=1, annual_rainfall_mm=700)
    assert "ML model" in out and "Wheat | Punjab | Rabi" in out and "±0.30 t/ha" in out
    assert "Assumed" not in out

    # an unseen state must not be extrapolated by the tree model
    assert "rule-based" in tool.run(crop_type="wheat", farm_area_acres=5, season="rabi", state="Kerala")


def test_ml_path_asks_for_missing_inputs_before_estimating(tmp_path):
    model_dir = tmp_path / "yield"
    _train_tiny_model(model_dir)
    tool = YieldPredictionTool(model_dir=str(model_dir))

    out = tool.run(crop_type="wheat", farm_area_acres=5, season="rabi", state="punjab")
    assert out.startswith(NEEDS_INPUTS_PREFIX)
    assert "fertilizer and pesticide" in out and "assume_typical_inputs=true" in out
    assert "t/ha" not in out                                  # no number until the farmer answers

    only_pesticide = tool.run(crop_type="wheat", farm_area_acres=5, season="rabi", state="punjab", fertilizer_kg=200)
    assert only_pesticide.startswith(NEEDS_INPUTS_PREFIX) and "fertilizer (" not in only_pesticide


def test_farmer_who_does_not_know_gets_typical_amounts_stated(tmp_path):
    model_dir = tmp_path / "yield"
    _train_tiny_model(model_dir)
    tool = YieldPredictionTool(model_dir=str(model_dir))
    out = tool.run(crop_type="wheat", farm_area_acres=5, season="rabi", state="punjab", assume_typical_inputs=True)
    assert "ML model" in out
    assert "Assumed (the farmer didn't give these)" in out
    assert "fertilizer ≈ 180.0 kg/ha" in out and "pesticide ≈ 0.6 kg/ha" in out   # crop×state medians
    assert "rainfall 650 mm" in out                                               # state rainfall median
    assert "based on these assumed values" in out

    # the assumed amounts are what the model sees — same as passing them explicitly
    area_ha = 5 * 0.404686
    explicit = tool.run(crop_type="wheat", farm_area_acres=5, season="rabi", state="punjab",
                        fertilizer_kg=180.0 * area_ha, pesticide_kg=0.6 * area_ha)
    line = next(ln for ln in out.splitlines() if ln.startswith("- Yield:"))
    assert line in explicit


def test_typical_amount_falls_back_from_state_to_crop_to_global(tmp_path):
    model_dir = tmp_path / "yield"
    _train_tiny_model(model_dir)
    tool = YieldPredictionTool(model_dir=str(model_dir))
    tool._load_model()
    assert tool.typical_input_per_ha("fertilizer_per_ha", "Wheat", "Punjab") == 180.0
    assert tool.typical_input_per_ha("fertilizer_per_ha", "Wheat", "Karnataka") == 150.0
    assert tool.typical_input_per_ha("fertilizer_per_ha", "Maize", "Karnataka") == 120.0


def test_old_metadata_without_medians_uses_rule_based_path(tmp_path):
    model_dir = tmp_path / "yield"
    _train_tiny_model(model_dir, with_medians=False)
    out = YieldPredictionTool(model_dir=str(model_dir)).run(
        crop_type="wheat", farm_area_acres=5, season="rabi", state="punjab", assume_typical_inputs=True)
    assert "rule-based" in out


def test_input_medians_prefer_recent_years():
    df = pd.DataFrame({
        "Crop": ["Wheat"] * 4 + ["Rice"],
        "State": ["Punjab"] * 4 + ["Bihar"],
        "Crop_Year": [2000, 2001, 2017, 2018, 2001],
        "fertilizer_per_ha": [50.0, 60.0, 150.0, 170.0, 80.0],
        "pesticide_per_ha": [0.1, 0.1, 0.5, 0.7, 0.2],
    })
    medians = input_medians(df, recent_from_year=2016)
    fert = medians["fertilizer_per_ha"]
    assert fert["by_crop_state"]["Wheat|Punjab"] == 160.0      # recent years only
    assert fert["by_crop_state"]["Rice|Bihar"] == 80.0         # no recent rows → all-years median
    assert fert["by_crop"]["Wheat"] == 160.0 and fert["global"] == 160.0
