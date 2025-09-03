
import math
import re
import numpy as np
import pandas as pd

SAFE_TEXT_COLS = ["name","title","product_name","description","about","summary","category","sub_category","tags","material","materials"]

KEYWORD_BOOSTS = {
    "recycled": 8,
    "upcycled": 8,
    "bamboo": 7,
    "organic": 7,
    "hemp": 6,
    "cotton": 4,
    "biodegradable": 8,
    "compostable": 8,
    "stainless steel": 5,
    "glass": 4,
    "wood": 3,
    "solar": 7,
    "refillable": 6,
    "low power": 6,
    "energy saving": 6,
    "water saving": 6,
    "fair trade": 8,
    "fsc": 7,
    "epeat": 7,
    "energy star": 8,
    "eco": 3,
    "green": 3,
}

KEYWORD_PENALTIES = {
    "single-use": 8,
    "single use": 8,
    "disposable": 7,
    "plastic": 5,
    "pvc": 8,
    "vinyl": 6,
    "coal": 9,
    "diesel": 9,
    "petroleum": 7,
    "non-recyclable": 8
}

ENERGY_RATING_MAP = {
    "A+++": 1.0, "A++": 0.95, "A+": 0.9, "A": 0.85, "B": 0.7, "C": 0.5, "D": 0.3, "E": 0.1
}

def _textify(row):
    parts = []
    for c in SAFE_TEXT_COLS:
        if c in row and pd.notna(row[c]):
            parts.append(str(row[c]))
    return " ".join(parts).lower()

def _scale_series_minmax(s):
    try:
        s = s.astype(float)
        if (s.max() - s.min()) == 0:
            return pd.Series([0.5]*len(s), index=s.index)
        return (s - s.min())/(s.max()-s.min())
    except Exception:
        return pd.Series([0.5]*len(s), index=s.index)

def compute_green_score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    base = pd.Series(50.0, index=df.index)  # start neutral
    
    # 1) Keyword signals from text columns
    text = df.apply(_textify, axis=1)
    kw_boost = pd.Series(0.0, index=df.index)
    kw_pen = pd.Series(0.0, index=df.index)
    for k, w in KEYWORD_BOOSTS.items():
        kw_boost += text.str.contains(r"\b"+re.escape(k)+r"\b", na=False).astype(float) * w
    for k, w in KEYWORD_PENALTIES.items():
        kw_pen += text.str.contains(r"\b"+re.escape(k)+r"\b", na=False).astype(float) * w
    
    # 2) Energy rating if present
    energy_component = pd.Series(0.0, index=df.index)
    for col in ["energy_rating","energy_label","rating_energy"]:
        if col in df.columns:
            v = df[col].fillna("").astype(str).str.upper().map(ENERGY_RATING_MAP).fillna(0.0)
            energy_component = energy_component.combine(v*20.0, max)  # up to +20
    
    # 3) CO2e or similar impact (lower is better)
    co2_cols = [c for c in df.columns if c.lower() in {"co2e","co2e_kg","co2_kg","carbon_kg","carbon"}]
    co2_component = pd.Series(0.0, index=df.index)
    if co2_cols:
        for c in co2_cols:
            scaled = 1 - _scale_series_minmax(pd.to_numeric(df[c], errors="coerce").fillna(df[c].median() if pd.api.types.is_numeric_dtype(df[c]) else 0))
            co2_component = co2_component.add(scaled*20.0, fill_value=0)  # lower CO2 => higher score
        co2_component = co2_component / len(co2_cols)
    
    # 4) Price (assume lower price can correlate with accessibility; small weight)
    price_cols = [c for c in df.columns if c.lower() in {"price","mrp","cost","amount"}]
    price_component = pd.Series(0.0, index=df.index)
    if price_cols:
        p = None
        for c in price_cols:
            s = pd.to_numeric(df[c], errors="coerce")
            if p is None: p = s
            else: p = p.fillna(s)
        p = p.fillna(p.median())
        price_component = (1 - _scale_series_minmax(p)) * 5.0  # up to +5
    
    # 5) Warranty/years_of_use (durability)
    dur_cols = [c for c in df.columns if c.lower() in {"warranty_years","warranty","lifespan_years","durability_years"}]
    durability = pd.Series(0.0, index=df.index)
    if dur_cols:
        d = None
        for c in dur_cols:
            s = pd.to_numeric(df[c], errors="coerce")
            if d is None: d = s
            else: d = d.fillna(s)
        d = d.fillna(0)
        durability = _scale_series_minmax(d) * 10.0  # up to +10
    
    # Combine
    score = base + kw_boost - kw_pen + energy_component + co2_component + price_component + durability
    score = score.clip(0, 100)
    df["green_score"] = score.round(1)
    return df
