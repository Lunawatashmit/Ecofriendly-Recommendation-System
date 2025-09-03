
import os
import pandas as pd

PREFERRED_IMAGE_COLS = ["image_url","image","thumbnail","img","photo"]

def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df

def pick_image(row, assets_dir: str):
    # If dataset has an image url/path, return that; else rotate through local SVGs
    for c in PREFERRED_IMAGE_COLS:
        if c in row and pd.notna(row[c]) and str(row[c]).strip():
            return str(row[c])
    fallback = ["eco_leaf.svg","eco_globe.svg","eco_recycle.svg"]
    return os.path.join(assets_dir, fallback[int(row.name) % len(fallback)])
