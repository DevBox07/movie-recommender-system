# app.py
import os
import pickle
import requests
import pandas as pd
import streamlit as st
from typing import List, Tuple

# --- Configuration ---
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "97ebffc39a66772f81dd5c77900159da")
IMG_BASE = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER_POSTER = "https://via.placeholder.com/500x750?text=No+Image"
MOVIES_PKL = "movies_dict.pkl"
SIMILARITY_PKL = "similarity.pkl"

# --- Streamlit page config ---
st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("🎬 Movie Recommendation System")

# --- Helper functions ---
@st.cache_data(show_spinner=False)
def load_pickles(movies_path: str, similarity_path: str):
    """Load movies dict and similarity matrix from pickle files."""
    with open(movies_path, "rb") as f:
        movies_dict = pickle.load(f)
    with open(similarity_path, "rb") as f:
        similarity = pickle.load(f)
    movies_df = pd.DataFrame(movies_dict)
    return movies_df, similarity

@st.cache_data(ttl=24 * 3600, show_spinner=False)
def fetch_poster(movie_id: int) -> str:
    """
    Fetch poster URL for a given TMDB movie_id.
    Returns placeholder if anything goes wrong or poster missing.
    Cached for 24 hours to reduce API calls.
    """
    if movie_id is None:
        return PLACEHOLDER_POSTER

    url = f"https://api.themoviedb.org/3/movie/{movie_id}"
    params = {"api_key": TMDB_API_KEY, "language": "en-US"}

    try:
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
    except requests.RequestException as e:
        # network error, invalid key, 404, rate limit etc.
        print(f"[fetch_poster] request failed for id={movie_id}: {e}")
        return PLACEHOLDER_POSTER

    data = resp.json()
    poster_path = data.get("poster_path")
    if poster_path:
        return IMG_BASE + poster_path
    else:
        # No poster available for this movie id
        return PLACEHOLDER_POSTER

def recommend(movie_title: str, movies_df: pd.DataFrame, similarity_matrix) -> Tuple[List[str], List[str]]:
    """
    Return two lists: recommended movie titles and poster URLs.
    """
    # safe lookup for movie index
    matches = movies_df[movies_df['title'] == movie_title].index
    if len(matches) == 0:
        return [], []

    movie_index = matches[0]
    distances = similarity_matrix[movie_index]
    # get top 5 similar (skip the movie itself)
    top_similar = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]

    recommended_titles = []
    recommended_posters = []
    for idx, score in top_similar:
        movie_id = movies_df.iloc[idx].movie_id
        recommended_titles.append(movies_df.iloc[idx].title)
        recommended_posters.append(fetch_poster(movie_id))

    return recommended_titles, recommended_posters

# --- Load data ---
try:
    movies, similarity = load_pickles(MOVIES_PKL, SIMILARITY_PKL)
except FileNotFoundError as e:
    st.error(f"Required file not found: {e}. Make sure '{MOVIES_PKL}' and '{SIMILARITY_PKL}' exist.")
    st.stop()
except Exception as e:
    st.error(f"Failed to load data: {e}")
    st.stop()

# --- UI ---
selected_movie = st.selectbox("Choose a movie to get recommendations:", movies['title'].values)

if st.button("Recommend"):
    names, posters = recommend(selected_movie, movies, similarity)

    if not names:
        st.warning("No recommendations found for the selected movie.")
    else:
        cols = st.columns(5)
        for i, col in enumerate(cols):
            with col:
                if i < len(names):
                    st.markdown(f"**{names[i]}**")
                    # specify width instead of deprecated use_column_width
                    st.image(posters[i], width=200)
                else:
                    # empty slot if less than 5 results
                    st.write("")

# --- Footer / info ---
st.markdown("---")
st.caption("TMDB metadata is used for poster & movie details. Poster fallbacks shown if unavailable.")
