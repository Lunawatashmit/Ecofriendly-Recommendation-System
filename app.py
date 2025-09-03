
import os
import pandas as pd
import streamlit as st

from green_score import compute_green_score
from search import ai_search, simple_filter
from utils import load_data, pick_image

st.set_page_config(page_title="Eco Friendly Recommendation System", page_icon="🌍", layout="wide")

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "expanded_products_plus1000.csv")

@st.cache_data
def get_data():
    df = load_data(DATA_PATH)
    df = compute_green_score(df)
    # Derive a display title column
    title_col = None
    for c in ["name","title","product_name","item","sku_name"]:
        if c in df.columns:
            title_col = c
            break
    if title_col is None:
        df["title_fallback"] = df.apply(lambda r: f"Product #{r.name}", axis=1)
        title_col = "title_fallback"
    df["__display_title__"] = df[title_col].astype(str)
    # Category
    cat_col = None
    for c in ["category","cat","type","segment","department"]:
        if c in df.columns:
            cat_col = c
            break
    df["__display_category__"] = df[cat_col].astype(str) if cat_col else "General"
    return df

df = get_data()

# Sidebar
st.sidebar.title("⚙️ Controls")
query = st.sidebar.text_input("AI Search (natural language)", placeholder='e.g., "recycled bamboo bottle under 500"')
min_score, max_score = st.sidebar.slider("Green Score range", 0, 100, (0, 100), step=1)
top_k = st.sidebar.number_input("Top K results", 5, 200, 30, step=5)
do_sort = st.sidebar.selectbox("Sort by", ["AI relevance", "Green Score (high → low)", "Price (low → high)", "Title (A→Z)"])

# Optional filters by category if present
if "__display_category__" in df.columns:
    cats = sorted(list(set(df["__display_category__"].dropna().astype(str).tolist())))
    selected = st.sidebar.multiselect("Filter by category", cats)
else:
    selected = []

# Main header
st.markdown("# 🌍 Eco Friendly Recommendation System")
st.caption("Find eco-friendly products with AI-powered and keyword search, plus sustainability scoring.")

# --- New keyword search bar (product search) ---
product_query = st.text_input("🔍 Search products by name/keyword", placeholder="e.g., bamboo, solar, recycled")

# AI search
if query:
    results = ai_search(df, query, top_k=int(top_k))
else:
    results = df.copy()

# Keyword filter search (on top of AI results)
if product_query:
    results = simple_filter(results, product_query)

# Score filter
results = results[(results["green_score"] >= min_score) & (results["green_score"] <= max_score)]

# Category filter
if selected:
    results = results[results["__display_category__"].isin(selected)]

# Sorting
if do_sort == "AI relevance" and "_ai_score" in results.columns:
    results = results.sort_values("_ai_score", ascending=False)
elif do_sort == "Green Score (high → low)":
    results = results.sort_values("green_score", ascending=False)
elif do_sort == "Price (low → high)":
    price_cols = [c for c in results.columns if c.lower() in {"price","mrp","cost","amount"}]
    if price_cols:
        pcol = price_cols[0]
        results = results.sort_values(pcol, ascending=True, na_position="last")
else:
    results = results.sort_values("__display_title__", ascending=True)

# --- Remove Overview section (Charts) ---

# --- Show Results ---
st.subheader("🔎 Results")
if len(results) == 0:
    st.info("No matches. Try broader terms (e.g., 'recycled', 'bamboo', 'glass bottle').")
else:
    cols = st.columns(3)
    for i, (idx, row) in enumerate(results.head(int(top_k)).iterrows()):
        with cols[i % 3]:
            # AI image generation placeholder
            def generate_ai_image(prompt: str) -> str:
                """
                Placeholder for AI image generation. 
                You can connect this to OpenAI's Image API or Stable Diffusion.
                Currently falls back to dataset image or SVG.
                """
                return pick_image(row, ASSETS_DIR)

            img = generate_ai_image(row['__display_title__'])
            if isinstance(img, str) and (img.startswith("http://") or img.startswith("https://")):
                st.image(img, use_column_width=True)
            else:
                st.image(img, use_column_width=True)
            st.markdown(f"### {row['__display_title__']}")
            st.markdown(f"**Green Score:** {row['green_score']}")
            price_cols = [c for c in results.columns if c.lower() in {'price','mrp','cost','amount'}]
            if price_cols and pd.notna(row[price_cols[0]]):
                st.caption(f"Price: {row[price_cols[0]]}")
            if "__display_category__" in row:
                st.caption(f"Category: {row['__display_category__']}")
            desc_col = None
            for c in ["description","about","summary"]:
                if c in results.columns:
                    desc_col = c; break
            if desc_col and pd.notna(row[desc_col]):
                st.write(str(row[desc_col])[:180] + ("..." if len(str(row[desc_col]))>180 else ""))

# --- KPIs moved to bottom ---
st.markdown("---")
st.subheader("📊 Summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Products", len(df))
c2.metric("Search Results", len(results))
c3.metric("Avg Green Score", f"{df['green_score'].mean():.1f}")
c4.metric("Top Result Score", f"{results['green_score'].head(1).values[0]:.1f}" if len(results) else "—")

st.caption("Tip: The Green Score blends keyword signals, energy labels, durability, and carbon impact (if present) into a 0–100 score. Missing data is okay — the app adapts to your schema.")
