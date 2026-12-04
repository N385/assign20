import re
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Recommendation System", page_icon="🎯", layout="centered")

st.title("🎯 Content-Based Recommendation System")
st.write("Select an item from the dropdown below to discover similar recommendations.")

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "once", "here", "there", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "is",
    "are", "was", "were", "be", "been", "being", "have", "has", "had", "do",
    "does", "did", "of", "it", "its", "this", "that", "as"
}

def preprocess_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    words = [word for word in text.split() if word not in STOP_WORDS]
    return " ".join(words)

@st.cache_data
def load_and_prepare_data(csv_path, title_col, text_col):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=[title_col]).reset_index(drop=True)
    df["clean_text"] = df[text_col].apply(preprocess_text)

    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(df["clean_text"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return df, cosine_sim

CSV_FILE = "dataset.csv"
ITEM_COL = "title"        
TEXT_COL = "description"  

try:
    df, cosine_sim = load_and_prepare_data(CSV_FILE, ITEM_COL, TEXT_COL)

    def recommend(item_name, top_n=5):
        idx = df[df[ITEM_COL] == item_name].index[0]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        top_indices = [i[0] for i in sim_scores[1 : top_n + 1]]
        return df[ITEM_COL].iloc[top_indices].tolist()

    
    item_list = df[ITEM_COL].unique().tolist()
    selected_item = st.selectbox("Choose an item:", item_list)

    
    num_recs = st.slider("Number of recommendations:", min_value=3, max_value=10, value=5)

    
    if st.button("Get Recommendations", type="primary"):
        recommendations = recommend(selected_item, top_n=num_recs)

        
        st.subheader(f"Top {num_recs} Recommendations for '{selected_item}':")
        for rank, rec in enumerate(recommendations, start=1):
            st.success(f"**{rank}.** {rec}")

except FileNotFoundError:
    st.error(f"Could not find `{CSV_FILE}`. Make sure it is in the same directory as `app.py`.")
except KeyError as e:
    st.error(f"Column {e} not found. Please update `ITEM_COL` and `TEXT_COL` in `app.py`.")
