
import re
import pandas as pd
import numpy as np

def simple_filter(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Keyword AND filter across common text columns."""
    if not query or not isinstance(query, str):
        return df
    terms = [t.strip() for t in re.split(r"[,\s]+", query.lower()) if t.strip()]
    if not terms:
        return df
    text_cols = [c for c in df.columns if df[c].dtype==object or "name" in c.lower() or "desc" in c.lower() or "category" in c.lower()]
    mask = pd.Series(True, index=df.index)
    for term in terms:
        term_mask = pd.Series(False, index=df.index)
        for c in text_cols:
            try:
                term_mask = term_mask | df[c].astype(str).str.lower().str.contains(re.escape(term), na=False)
            except Exception:
                continue
        mask = mask & term_mask
    return df[mask]

def ai_search(df: pd.DataFrame, query: str, top_k: int = 50) -> pd.DataFrame:
    """Semantic search using sentence-transformers if available, else TF-IDF; fallback to keyword filter."""
    if not query or not isinstance(query, str) or not query.strip():
        return df
    
    text_cols = [c for c in df.columns if df[c].dtype==object or "name" in c.lower() or "desc" in c.lower() or "category" in c.lower()]
    if not text_cols:
        return df
    
    corpus = (df[text_cols].astype(str).agg(" ".join, axis=1)).fillna("")
    try:
        from sentence_transformers import SentenceTransformer, util  # type: ignore
        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb_corpus = model.encode(corpus.tolist(), convert_to_tensor=True, normalize_embeddings=True)
        emb_query = model.encode([query], convert_to_tensor=True, normalize_embeddings=True)
        import torch  # type: ignore
        scores = util.cos_sim(emb_query, emb_corpus).cpu().numpy().ravel()
        idx = np.argsort(-scores)[:top_k]
        return df.iloc[idx].assign(_ai_score=scores[idx])
    except Exception:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
            from sklearn.metrics.pairwise import cosine_similarity  # type: ignore
            vec = TfidfVectorizer(min_df=2, ngram_range=(1,2))
            X = vec.fit_transform(corpus.tolist())
            q = vec.transform([query])
            scores = cosine_similarity(q, X).ravel()
            idx = np.argsort(-scores)[:top_k]
            return df.iloc[idx].assign(_ai_score=scores[idx])
        except Exception:
            # Fallback: keyword AND filter
            return simple_filter(df, query).assign(_ai_score=0.0)
