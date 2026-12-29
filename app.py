import streamlit as st
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import re
from difflib import SequenceMatcher


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CineMatch | Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main Background */

.stApp {
    background: #0b0b0f;
    color: #ffffff;
}

/* Hide Streamlit Branding */

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Main Container */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* Header */

.hero {
    background: linear-gradient(135deg, #211018, #32101c, #11111b);
    padding: 45px 30px;
    border-radius: 20px;
    text-align: center;
    border: 1px solid #38202b;
    margin-bottom: 30px;
}

.hero h1 {
    color: #ffffff;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #c4c4cc;
    font-size: 17px;
}

/* Accent Text */

.accent {
    color: #e50914;
}

/* Search Container */

.search-box {
    background: #17171e;
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #292932;
    margin-top: 20px;
}

/* Section Heading */

.section-title {
    font-size: 25px;
    font-weight: 700;
    color: white;
    margin-bottom: 15px;
}

/* Input Fields */

.stTextInput input {
    background: #22222b !important;
    color: white !important;
    border: 1px solid #393944 !important;
    border-radius: 10px !important;
    height: 48px;
}

.stTextInput input:focus {
    border: 1px solid #e50914 !important;
}

/* Buttons */

.stButton button {
    background: linear-gradient(90deg, #e50914, #b20710);
    color: white;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    font-size: 16px;
    transition: 0.3s;
}

.stButton button:hover {
    background: linear-gradient(90deg, #ff1722, #d0000d);
    color: white;
    border: none;
}

/* Movie Cards */

.movie-card {
    background: linear-gradient(145deg, #1c1c26, #14141b);
    border: 1px solid #30303a;
    border-radius: 15px;
    padding: 23px 15px;
    text-align: center;
    min-height: 135px;
    margin-bottom: 15px;
    transition: 0.3s;
}

.movie-card:hover {
    border: 1px solid #e50914;
    transform: translateY(-4px);
}

.movie-number {
    color: #e50914;
    font-size: 14px;
    font-weight: bold;
}

.movie-name {
    color: white;
    font-size: 16px;
    font-weight: 600;
    margin-top: 12px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #111117;
    border-right: 1px solid #292932;
}

/* Footer */

.custom-footer {
    text-align: center;
    color: #777782;
    padding: 25px;
    margin-top: 40px;
    border-top: 1px solid #292932;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL FILES
# ==========================================

MODEL_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_models():

    with (MODEL_DIR / "df.pkl").open("rb") as f:
        df = pickle.load(f)

    with (MODEL_DIR / "indices.pkl").open("rb") as f:
        indices = pickle.load(f)

    with (MODEL_DIR / "tfidf_matrix.pkl").open("rb") as f:
        tfidf_matrix = pickle.load(f)

    return df, indices, tfidf_matrix


try:

    df, indices, tfidf_matrix = load_models()
    genre_sets = [
        set(str(value).casefold().split()) if pd.notna(value) else set()
        for value in df["genres"]
    ]

except Exception as e:

    st.error(f"Unable to load model files: {e}")
    st.stop()


# ==========================================
# RECOMMENDATION FUNCTION
# ==========================================

def recommend(movie_name, n=10):
    """Return content-similar movies for a case-insensitive title."""
    if not isinstance(movie_name, str) or not movie_name.strip():
        return []

    try:
        n = int(n)
    except (TypeError, ValueError):
        return []
    if n <= 0:
        return []

    title_key = " ".join(movie_name.casefold().split())
    if title_key not in indices.index:
        return []

    movie_idx = int(indices.loc[title_key])
    source_title_key = " ".join(
        str(df.iloc[movie_idx]["title"]).casefold().split()
    )
    content_scores = cosine_similarity(
        tfidf_matrix[movie_idx], tfidf_matrix
    ).ravel()

    # Content remains the main signal; genre overlap provides a small tie-break.
    source_genres = genre_sets[movie_idx]
    genre_scores = []
    for candidate_genres in genre_sets:
        union = source_genres | candidate_genres
        genre_scores.append(
            len(source_genres & candidate_genres) / len(union) if union else 0.0
        )
    similarity_scores = 0.95 * content_scores + 0.05 * np.asarray(genre_scores)

    # Exclude every row with this title, including duplicate movie records.
    ranked_indices = (-similarity_scores).argsort(kind="stable")
    ranked_indices = [
        i for i in ranked_indices
        if " ".join(str(df.iloc[i]["title"]).casefold().split()) != source_title_key
    ][:n]

    return [
        {
            "title": df.iloc[i]["title"],
            "similarity": float(similarity_scores[i]),
        }
        for i in ranked_indices
        if pd.notna(df.iloc[i]["title"])
    ]


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#e50914;'>🎬 CineMatch</h2>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### About Project")

    st.write(
        "A Content-Based Movie Recommendation System "
        "that discovers similar movies using Machine Learning."
    )

    st.markdown("---")

    st.markdown("### Technologies")

    st.markdown("""
    - 🐍 Python
    - 📊 Pandas & NumPy
    - 🧠 Scikit-learn
    - 📝 NLP
    - 🔢 TF-IDF
    - 📐 Cosine Similarity
    - 🎨 Streamlit
    """)

    st.markdown("---")

    st.markdown("### Recommendation Engine")

    st.success("Content-Based Filtering")

    st.caption("Developed by Dolly Raj")


# ==========================================
# HERO SECTION
# ==========================================

st.markdown(
    "<div class='hero'><h1>🎬 Cine<span class='accent'>Match</span></h1><p>Discover your next favourite movie.<br>Find movies that match your taste.</p></div>",
    unsafe_allow_html=True
)


# ==========================================
# STATISTICS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "🎥 Movies Available",
        f"{len(df):,}"
    )

with col2:

    st.metric(
        "🧠 Recommendation",
        "Content-Based"
    )

with col3:

    st.metric(
        "⚙️ Technology",
        "TF-IDF + NLP"
    )


st.markdown("<br>", unsafe_allow_html=True)


# ==========================================
# SEARCH SECTION
# ==========================================

st.markdown(
    '<div class="section-title">🍿 Find Your Next Favourite Movie</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter a movie title and discover movies with similar content."
)

movie_list = df["title"].dropna().astype(str).unique().tolist()

title_map = {
    " ".join(title.casefold().split()): title
    for title in movie_list
}


def suggest_titles(query, titles, limit=15):
    query_key = " ".join(query.casefold().split())
    suggestions = []

    for title in titles:
        words = re.findall(r"[a-z0-9]+", title.casefold())
        normalized_words = [
            word[:-1] if word.endswith("s") and len(word) > 3 else word
            for word in words
        ]
        scores = [
            SequenceMatcher(None, query_key, word).ratio()
            for word in normalized_words
            if abs(len(query_key) - len(word)) <= 2
        ]
        best_score = max(scores, default=0)
        if best_score >= 0.72:
            suggestions.append((best_score, title))

    suggestions.sort(
        key=lambda item: (-item[0], abs(len(item[1]) - len(query_key)), item[1].casefold())
    )
    return [title for _, title in suggestions[:limit]]


movie_name = st.text_input(
    "Search Movie",
    placeholder="Try Avatar, Titanic, Batman..."
)

col1, col2 = st.columns([3, 1])

with col1:

    number = st.slider(
        "Number of Recommendations",
        min_value=1,
        max_value=8,
        value=5
    )

with col2:

    st.write("")
    st.write("")

    search_button = st.button(
        "✨ Find Movies",
        use_container_width=True
    )


# ==========================================
# DISPLAY RESULTS
# ==========================================

if search_button:

    if not movie_name.strip():

        st.warning("Please enter a movie name.")

    else:

        search_title = " ".join(movie_name.casefold().split())
        selected_movie = title_map.get(search_title)

        if selected_movie is None:
            suggestions = suggest_titles(movie_name, movie_list)
            st.warning(f"Sorry, I couldn't find an exact match for '{movie_name.strip()}'.")
            if suggestions:
                st.info("Did you mean one of these?\n" + "\n".join(f"- {title}" for title in suggestions))
                st.caption("Choose a title from the suggestions and enter it in the search box.")
            else:
                st.caption("Please check the spelling or try another movie title.")

        else:

            results = recommend(selected_movie, number)

            st.markdown("---")

            st.subheader(f"🎬 Movies Similar to {selected_movie}")

            if results:

                st.success(
                    f"Found {len(results)} movie recommendations!"
                )

                for start in range(0, len(results), 3):

                    cols = st.columns(3)

                    for i, (col, movie) in enumerate(
                        zip(cols, results[start:start + 3])
                    ):

                        with col:

                            movie_number = start + i + 1

                            card_html = f"""
<div class="movie-card">
    <div class="movie-number">
        RECOMMENDATION #{movie_number}
    </div>
    <div class="movie-name">
        🎬 {movie['title']}
    </div>
</div>
"""

                            st.markdown(
                                card_html,
                                unsafe_allow_html=True
                            )

            else:

                st.warning("No similar movies found.")

# ==========================================
# FOOTER
# ==========================================

# st.markdown(
#     """
#     <div class="custom-footer">

#         <p>🎬 CineMatch | Movie Recommendation System</p>

#         <p> Built with Python, Machine Learning, NLP and Streamlit</p>

#         <p>Developed by Dolly Raj ❤️</p>

#     </div>
#     """,
#     unsafe_allow_html=True
# )
# ==========================================
# FOOTER
# ==========================================

st.markdown(
    """
    <div class="custom-footer">
        <p>🎬 CineMatch | Movie Recommendation System</p>
        <p>Built with Python, Machine Learning, NLP and Streamlit</p>
        <p>Developed by Dolly Raj </p>
    </div>
    """,
    unsafe_allow_html=True
)