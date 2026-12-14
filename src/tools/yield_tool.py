"""
YieldPredictionTool — expected crop yield from farm parameters.

Two paths:
  1. ML model (scripts/train_yield_model.py): gradient-boosted trees trained on
     the "Crop Yield in Indian States" dataset (1997–2020; crop, season, state,
     area, fertilizer, pesticide, rainfall → yield in tonnes/hectare). Used when
     the artifact exists AND the crop + state were seen in training.
  2. Rule-based fallback: typical tonnes/acre per crop × soil, adjusted for
     irrigation and fertilizer. Used otherwise, and labelled as such.

Every answer says which path produced it, so the farmer (and the interviewer)
can tell a learned estimate from a heuristic one.

Unknown is not zero. The ML model was trained only on rows that HAD fertilizer
and pesticide figures, so feeding it 0 for "the farmer didn't say" asks about a
farm unlike any it has seen (and, since per-hectare fertilizer rises with the
year in this dataset, roughly about the 1990s). So when the ML path needs those
amounts and they are missing, the tool asks the agent to get them from the
farmer first. Only if the farmer says they don't know (assume_typical_inputs)
are the typical amounts for that crop and state filled in, and the answer
states the assumption so the farmer knows what the number rests on.
"""

import json
import logging
import math
import threading
from pathlib import Path
from typing import Optional, Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger("farm-tools")

DEFAULT_MODEL_DIR = "outputs/yield_model"
HA_PER_ACRE = 0.404686

# Below this much fertilizer product per acre per season the rule-based path
# suggests a soil test. ~50 kg/acre is about one bag of urea: less than that is
# well under the usual NPK recommendation for the cereals in BASE_YIELDS.
LOW_FERTILIZER_KG_PER_ACRE = 50

NEEDS_INPUTS_PREFIX = "MISSING INPUTS"


class YieldInput(BaseModel):
    crop_type: str = Field(description="Crop, e.g. Wheat, Rice, Maize, Cotton, Potato")
    farm_area_acres: float = Field(description="Farm area in acres")
    season: str = Field(description="Season: Kharif, Rabi, Zaid/Summer, Autumn, Winter or Whole Year")
    state: Optional[str] = Field(default=None, description="Indian state, e.g. Punjab, Karnataka")
    soil_type: Optional[str] = Field(default=None, description="Soil type: Loamy, Sandy, Clay, Silty, Peaty")
    irrigation_type: Optional[str] = Field(default=None, description="Drip, Sprinkler, Flood, Rain-fed or Manual")
    fertilizer_kg: Optional[float] = Field(
        default=None,
        description="Total fertilizer the farmer applies on this farm in one season, in kg "
                    "(e.g. 4 bags of urea = 200 kg). Leave empty if the farmer has not said.",
    )
    pesticide_kg: Optional[float] = Field(
        default=None,
        description="Total pesticide applied on this farm in one season, in kg (or litres for liquids). "
                    "Leave empty if the farmer has not said.",
    )
    annual_rainfall_mm: Optional[float] = Field(default=None, description="Annual rainfall in mm, if known")
    assume_typical_inputs: bool = Field(
        default=False,
        description="Set true ONLY after you asked the farmer for the fertilizer/pesticide amounts and they "
                    "said they don't know. Typical amounts for the crop and state are then assumed.",
    )


class YieldPredictionTool:

    # Typical yields (tonnes/acre) by soil, for the rule-based fallback
    BASE_YIELDS = {
        "wheat": {"loamy": 2.1, "clay": 1.8, "silty": 2.0, "sandy": 1.5, "peaty": 1.6},
        "rice": {"loamy": 2.5, "clay": 2.8, "silty": 2.6, "sandy": 1.8, "peaty": 2.0},
        "tomato": {"loamy": 12.0, "clay": 10.0, "silty": 11.0, "sandy": 8.0, "peaty": 9.0},
        "cotton": {"loamy": 0.45, "clay": 0.5, "silty": 0.42, "sandy": 0.35, "peaty": 0.38},
        "sugarcane": {"loamy": 35.0, "clay": 32.0, "silty": 34.0, "sandy": 25.0, "peaty": 28.0},
        "potato": {"loamy": 8.0, "clay": 7.0, "silty": 7.5, "sandy": 6.0, "peaty": 6.5},
        "maize": {"loamy": 2.8, "clay": 2.5, "silty": 2.6, "sandy": 2.0, "peaty": 2.2},
        "soybean": {"loamy": 1.2, "clay": 1.0, "silty": 1.1, "sandy": 0.9, "peaty": 0.95},
    }
    CROP_ALIASES = {"corn": "maize", "paddy": "rice", "soyabean": "soybean"}
    IRRIGATION_MULTIPLIERS = {"drip": 1.30, "sprinkler": 1.15, "flood": 1.00, "rain-fed": 0.80, "manual": 0.90}
    WATER_M3_PER_ACRE = {"drip": 180, "sprinkler": 220, "flood": 300}

    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        self._model = None
        self._meta: Optional[dict] = None
        self._load_attempted = False
        self._load_lock = threading.Lock()   # concurrent requests must not load twice

    # ── ML path ───────────────────────────────────────────────────────────────

    def _load_model(self) -> bool:
        with self._load_lock:
            if not self._load_attempted:
                self._load_attempted = True
                self._load_model_unlocked()
        return self._model is not None

    def _load_model_unlocked(self) -> None:
        model_file, meta_file = self.model_dir / "yield_model.joblib", self.model_dir / "metadata.json"
        if not (model_file.exists() and meta_file.exists()):
            return
        try:
            import joblib
            import sklearn

            self._model = joblib.load(model_file)
            self._meta = json.loads(meta_file.read_text(encoding="utf-8"))
            trained_with = self._meta.get("sklearn_version")
            if trained_with and trained_with != sklearn.__version__:
                logger.warning(
                    "Yield model trained with scikit-learn %s, running %s — pin the version in "
                    "requirements.txt to avoid silent behaviour changes.", trained_with, sklearn.__version__)
            if "input_medians" not in self._meta:
                logger.warning("Yield metadata has no input_medians: unknown fertilizer/pesticide amounts can't be "
                               "assumed, so those requests use the rule-based path. Rerun "
                               "`python -m scripts.train_yield_model --add-input-medians`.")
            logger.info("Yield ML model loaded ✓")
        except Exception as e:
            logger.error("Could not load yield model: %s", e)
            self._model = None

    @staticmethod
    def _match_category(value: Optional[str], known: list[str]) -> Optional[str]:
        if not value:
            return None
        wanted = value.strip().lower()
        for k in known:
            if k.lower() == wanted:
                return k
        return None

    def _ml_categories(self, crop: str, state: Optional[str], season: str) -> Optional[tuple[str, str, str]]:
        """(crop, state, season) as spelled in training, or None if the ML model can't be used."""
        if not self._load_model():
            return None
        cats = self._meta["categories"]
        crop_c = self._match_category(crop, cats["Crop"])
        state_c = self._match_category(state, cats["State"])
        season_c = self._match_category(season, cats["Season"]) or self._match_category("Whole Year", cats["Season"])
        if not crop_c or not state_c or not season_c:
            return None   # unseen crop/state — don't extrapolate a tree model
        return crop_c, state_c, season_c

    def typical_input_per_ha(self, feature: str, crop: str, state: str) -> Optional[float]:
        """Median `feature` (fertilizer_per_ha / pesticide_per_ha) in the training data for
        this crop in this state, else for this crop anywhere, else overall."""
        medians = (self._meta or {}).get("input_medians", {}).get(feature)
        if not medians:
            return None
        for table, key in (("by_crop_state", f"{crop}|{state}"), ("by_crop", crop)):
            value = medians.get(table, {}).get(key)
            if value is not None:
                return float(value)
        value = medians.get("global")
        return float(value) if value is not None else None

    def _predict_ml(self, cats: tuple[str, str, str], area_ha: float, fertilizer_kg: Optional[float],
                    pesticide_kg: Optional[float], rainfall: Optional[float]) -> Optional[dict]:
        crop_c, state_c, season_c = cats
        area_ha = max(area_ha, 0.01)
        assumed = []

        rates = {}
        for feature, label, given_kg in (("fertilizer_per_ha", "fertilizer", fertilizer_kg),
                                         ("pesticide_per_ha", "pesticide", pesticide_kg)):
            if given_kg is not None:
                rates[feature] = given_kg / area_ha
                continue
            typical = self.typical_input_per_ha(feature, crop_c, state_c)
            if typical is None:
                return None   # no medians in this model's metadata → rule-based path
            rates[feature] = typical
            assumed.append(f"{label} ≈ {typical:.1f} kg/ha (about {typical * area_ha:.0f} kg for this farm), "
                           f"the typical amount for {crop_c} in {state_c}")

        if rainfall is None:
            rainfall = self._meta.get("state_rainfall_median", {}).get(state_c, self._meta["global_rainfall_median"])
            assumed.append(f"rainfall {rainfall:.0f} mm, the usual annual rainfall in {state_c}")

        import pandas as pd

        row = pd.DataFrame([{
            "Crop": crop_c, "Season": season_c, "State": state_c,
            "log_area": math.log1p(area_ha),
            "fertilizer_per_ha": rates["fertilizer_per_ha"],
            "pesticide_per_ha": rates["pesticide_per_ha"],
            "Annual_Rainfall": float(rainfall),
        }])[self._meta["feature_order"]]
        log_pred = float(self._model.predict(row)[0])
        return {"crop": crop_c, "state": state_c, "season": season_c, "t_per_ha": max(math.expm1(log_pred), 0.0),
                "rainfall": rainfall, "assumed": assumed,
                "test_mae": self._meta.get("metrics", {}).get("test", {}).get("mae_t_per_ha")}

    @staticmethod
    def _ask_for_inputs(missing: list[str], acres: float, crop: str, state: str) -> str:
        """Tool result telling the agent to ask the farmer before estimating."""
        asks = {
            "fertilizer": f"fertilizer (total kg per season for the {acres:g} acres — e.g. number of 50 kg bags "
                          "of urea/DAP)",
            "pesticide": "pesticide (total kg or litres per season)",
        }
        return (
            f"{NEEDS_INPUTS_PREFIX} — no estimate yet. The yield model uses how much "
            f"{' and '.join(missing)} the farm gets. In one short question, ask the farmer roughly how much "
            f"{' and '.join(asks[m] for m in missing)} they use. If the farmer says they don't know, call "
            "yield_prediction again with the same details and assume_typical_inputs=true: the estimate will then "
            f"use typical amounts for {crop} in {state}, and you must tell the farmer the result is based on that "
            "assumption."
        )

    # ── Public ────────────────────────────────────────────────────────────────

    def run(self, crop_type: str, farm_area_acres: float, season: str, state: Optional[str] = None,
            soil_type: Optional[str] = None, irrigation_type: Optional[str] = None,
            fertilizer_kg: Optional[float] = None, pesticide_kg: Optional[float] = None,
            annual_rainfall_mm: Optional[float] = None, assume_typical_inputs: bool = False) -> str:
        if farm_area_acres <= 0:
            return "Farm area must be greater than zero acres."
        crop = self.CROP_ALIASES.get(crop_type.lower().strip(), crop_type.lower().strip())
        area_ha = farm_area_acres * HA_PER_ACRE

        cats = self._ml_categories(crop, state, season)
        if cats:
            missing = [name for name, value in (("fertilizer", fertilizer_kg), ("pesticide", pesticide_kg))
                       if value is None]
            if missing and not assume_typical_inputs:
                return self._ask_for_inputs(missing, farm_area_acres, cats[0], cats[1])
            ml = self._predict_ml(cats, area_ha, fertilizer_kg, pesticide_kg, annual_rainfall_mm)
            if ml:
                return self._render_ml(ml, farm_area_acres)
        return self._rule_based(crop, crop_type, farm_area_acres, season, soil_type, irrigation_type, fertilizer_kg)

    @staticmethod
    def _render_ml(ml: dict, acres: float) -> str:
        t_per_acre = ml["t_per_ha"] * HA_PER_ACRE
        mae_line = f"\n- Typical error on unseen years: ±{ml['test_mae']:.2f} t/ha" if ml["test_mae"] else ""
        assumed_block = ""
        if ml["assumed"]:
            assumed_block = (
                "\n\nAssumed (the farmer didn't give these):\n" + "\n".join(f"- {a}" for a in ml["assumed"]) +
                "\nTell the farmer this estimate is based on these assumed values, and that their real amounts "
                "would make it more accurate."
            )
        return (
            f"Yield prediction (ML model: gradient-boosted trees on Indian state crop data, 1997–2020)\n"
            f"Inputs: {ml['crop']} | {ml['state']} | {ml['season']} | {acres} acres | "
            f"rainfall {ml['rainfall']:.0f} mm\n\n"
            f"- Yield: {ml['t_per_ha']:.2f} t/ha ({t_per_acre:.2f} t/acre)\n"
            f"- Total for the farm: {t_per_acre * acres:.2f} tonnes"
            f"{mae_line}"
            f"{assumed_block}\n\n"
            "Note: trained on state-level averages, so it reflects typical farms in that state and season, "
            "not your specific field, seed variety, or this year's weather. Confirm with the nearest KVK."
        )

    def _rule_based(self, crop: str, crop_type: str, acres: float, season: str, soil_type: Optional[str],
                    irrigation_type: Optional[str], fertilizer_kg: Optional[float]) -> str:
        assumed = []
        soil = (soil_type or "").lower().strip()
        if soil not in {"loamy", "clay", "silty", "sandy", "peaty"}:
            soil = "loamy"
            assumed.append("loamy soil")
        irrigation = (irrigation_type or "").lower().strip().replace("rainfed", "rain-fed")
        if irrigation not in self.IRRIGATION_MULTIPLIERS:
            irrigation = "flood"
            assumed.append("flood irrigation")
        if fertilizer_kg is None:
            # The typical yields already reflect typical fertilizer use, so no
            # adjustment — and no "fertilizer looks low" remark about an amount
            # the farmer never gave.
            assumed.append("typical fertilizer use")

        base = self.BASE_YIELDS.get(crop, {}).get(soil)
        if base is None:
            return (f"I don't have yield data for {crop_type}. Supported crops for estimates: "
                    f"{', '.join(sorted(self.BASE_YIELDS))}. Your nearest KVK can give local figures.")

        fert_kg_per_acre = (fertilizer_kg or 0.0) / acres
        fert_boost = min(fert_kg_per_acre / 1000 * 0.05, 0.25)
        yield_per_acre = base * self.IRRIGATION_MULTIPLIERS[irrigation] * (1.0 + fert_boost)
        water = acres * self.WATER_M3_PER_ACRE.get(irrigation, 150)

        recs = []
        if irrigation in ("flood", "rain-fed") and crop in ("tomato", "potato"):
            recs.append("Drip irrigation typically raises yield for this crop by 25–30% and saves water")
        if fertilizer_kg is not None and fert_kg_per_acre < LOW_FERTILIZER_KG_PER_ACRE:
            recs.append("Fertilizer use looks low — a soil test (Soil Health Card) would show which nutrients to add")
        if not recs:
            recs.append("Farm parameters look reasonable for this crop")

        assumed_line = (f"\nAssumed (not provided): {', '.join(assumed)} — tell the farmer the estimate "
                        "rests on these.") if assumed else ""
        return (
            f"Yield estimate (rule-based: typical values, not a trained model)\n"
            f"Inputs: {crop_type} | {acres} acres | {season} | {soil} soil | {irrigation} irrigation{assumed_line}\n\n"
            f"- Yield per acre: {yield_per_acre:.2f} t/acre\n"
            f"- Total yield: {yield_per_acre * acres:.2f} tonnes\n"
            f"- Water use: ~{water:,.0f} m³\n\n"
            "Recommendations:\n" + "\n".join(f"- {r}" for r in recs) +
            "\n\nActual yield depends on weather, seed variety and local conditions — confirm with your nearest KVK."
        )

    def as_tool(self) -> BaseTool:
        yield_instance = self

        class _YieldTool(BaseTool):
            name: str = "yield_prediction"
            description: str = (
                "Predict crop yield from farm parameters. Use when a farmer asks about expected yield, "
                "production estimates, or wants to compare farming approaches. "
                "Requires crop type, farm area in acres and season; state, soil, irrigation, fertilizer, "
                "pesticide and rainfall improve the estimate. Ask the farmer for missing required values. "
                "If the result starts with MISSING INPUTS, ask the farmer what it says before estimating."
            )
            args_schema: Type[BaseModel] = YieldInput

            def _run(self, **kwargs) -> str:
                return yield_instance.run(**kwargs)

        return _YieldTool()
