import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings("ignore")

# Page config
st.set_page_config(
    page_title="CineVault | Movie Recommendations",
    page_icon="🎬",
    layout="wide"
)

# --------------------------
# Load data (with caching)
# --------------------------
@st.cache_data
def load_data():
    movies = pd.read_csv("./data/raw/movies.csv")
    ratings = pd.read_csv("./data/raw/ratings.csv")
    return movies, ratings


@st.cache_resource
def build_content_model(movies):
    # Keep only movies that have genres
    movies_cb = movies[movies["genres"] != "(no genres listed)"].copy().reset_index(drop=True)

    # CountVectorizer on pipe-separated genres
    cv = CountVectorizer(tokenizer=lambda x: x.split("|"), token_pattern=None)
    genre_matrix = cv.fit_transform(movies_cb["genres"])

    # Cosine similarity
    content_sim = cosine_similarity(genre_matrix)

    # Title → index mapping
    title_to_idx = pd.Series(movies_cb.index, index=movies_cb["title"]).drop_duplicates()

    return movies_cb, content_sim, title_to_idx

def get_content_recommendations(title, movies_cb, content_sim, title_to_idx, n=10):
    if title not in title_to_idx:
        return pd.DataFrame()

    idx = title_to_idx[title]
    sim_scores = content_sim[idx]
    top_indices = np.argsort(sim_scores)[::-1][1 : n + 1]  # exclude itself

    recs = movies_cb.iloc[top_indices][["title", "genres"]].copy()
    recs["similarity"] = sim_scores[top_indices]
    recs = recs.reset_index(drop=True)
    return recs

# --------------------------
# Main App
# --------------------------
def main():
    st.title("🎬 CineVault")
    st.markdown("### Movie Recommendation System")
    st.markdown("Content-based recommendations powered by genre similarity (MovieLens data)")

    # Load data
    try:
        movies, ratings = load_data()
    except FileNotFoundError:
        st.error("❌ `movies.csv` or `ratings.csv` not found. Please put them in the same folder as `app.py`.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

    # Build model (only runs if data loaded successfully)
    movies_cb, content_sim, title_to_idx = build_content_model(movies)

    # Sidebar
    st.sidebar.header("Settings")
    num_recs = st.sidebar.slider("Number of recommendations", 5, 20, 10)

    # Movie selection
    st.subheader("Select a movie you like")
    movie_list = sorted(movies_cb["title"].unique())
    selected_movie = st.selectbox("Search or choose a movie:", movie_list)

    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Finding similar movies..."):
            recs = get_content_recommendations(
                selected_movie, movies_cb, content_sim, title_to_idx, n=num_recs
            )

        if recs.empty:
            st.warning("Movie not found in the model.")
        else:
            st.success(f"Movies similar to **{selected_movie}**")

            # Display results nicely
            for i, row in recs.iterrows():
                with st.container():
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.markdown(f"**{i+1}. {row['title']}**")
                        st.caption(row["genres"].replace("|", " • "))
                    with col2:
                        st.metric("Similarity", f"{row['similarity']:.2f}")
                    st.divider()

    # Extra info section
    with st.expander("About this recommender"):
        st.markdown("""
        - **Method**: Content-based filtering  
        - **Features**: Movie genres  
        - **Similarity**: Cosine similarity on genre vectors  
        - **Data**: MovieLens dataset  

        This model recommends movies that share similar genre combinations with the selected movie.
        """)

    # Quick stats
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Dataset Stats")
    st.sidebar.write(f"Movies: **{len(movies):,}**")
    st.sidebar.write(f"Ratings: **{len(ratings):,}**")
    st.sidebar.write(f"Users: **{ratings['userId'].nunique():,}**")

if __name__ == "__main__":
    main()