
# EcoReco • AI Green Finder (Streamlit)

This Streamlit app integrates your dataset and adds:
- **AI search** (semantic search with Sentence Transformers if installed; falls back to TF‑IDF).
- **Green Score (0–100)** computed from eco keywords, energy labels, durability, carbon impact, and price.
- **Images**: uses your dataset `image_url` if available, else eco‑friendly SVG placeholders.
- **Charts & Filters** for quick exploration.

## Run locally

1. Install requirements (create a virtual environment if you like):
```bash
pip install -r requirements.txt
```

> If installing `sentence-transformers` is heavy for you, you can skip it — the app will automatically fall back to TF‑IDF.

2. Launch Streamlit:
```bash
streamlit run app.py
```

## Project structure
```
eco_reco_streamlit/
├─ app.py
├─ green_score.py
├─ search.py
├─ utils.py
├─ data/
│  └─ expanded_products_plus1000.csv
├─ assets/
│  ├─ eco_leaf.svg
│  ├─ eco_globe.svg
│  └─ eco_recycle.svg
└─ requirements.txt
```

## Notes
- The **Green Score** is heuristic and schema‑flexible. If you provide specific columns (e.g., `energy_rating`, `co2e_kg`, `warranty_years`, `image_url`, `category`, `price`) the scoring becomes richer.
- Missing values are **kept as‑is**; the app handles them gracefully.
