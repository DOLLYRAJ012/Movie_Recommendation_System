import streamlit as st
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches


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

@st.cache_resource
def load_models():

    with open("df.pkl", "rb") as f:
        df = pickle.load(f)

    with open("indices.pkl", "rb") as f:
        indices = pickle.load(f)

    with open("tfidf_matrix.pkl", "rb") as f:
        tfidf_matrix = pickle.load(f)

    return df, indices, tfidf_matrix


try:

    df, indices, tfidf_matrix = load_models()

except Exception as e:

    st.error(f"Unable to load model files: {e}")
    st.stop()


# ==========================================
# RECOMMENDATION FUNCTION
# ==========================================

def recommend(movie_name, n=10):

    if movie_name not in indices:
        return []

    idx = indices[movie_name]

    similarity_scores = cosine_similarity(
        tfidf_matrix[idx],
        tfidf_matrix
    ).flatten()

    # Exclude the selected movie itself

    ranked_indices = similarity_scores.argsort()[::-1]

    ranked_indices = [
        i for i in ranked_indices if i != idx
    ][:n]

    results = []

    for i in ranked_indices:

        movie = df.iloc[i]["title"]

        if pd.notna(movie):

            results.append({
                "title": movie,
                "similarity": similarity_scores[i]
            })

    return results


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
    title.lower(): title
    for title in movie_list
}

movie_name = st.text_input(
    "Search Movie",
    placeholder="Try Avatar, Titanic, Batman..."
)

col1, col2 = st.columns([3, 1])

with col1:

    number = st.slider(
        "Number of Recommendations",
        min_value=5,
        max_value=20,
        value=10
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

        search_title = movie_name.strip().lower()
        selected_movie = title_map.get(search_title)

        if selected_movie is None:

            matches = get_close_matches(
                search_title,
                list(title_map.keys()),
                n=1,
                cutoff=0.6
            )

            if matches:
                selected_movie = title_map[matches[0]]

                st.info(
                    f"Showing recommendations for: {selected_movie}"
                )

        if selected_movie is None:

            st.error("Movie not found. Please try another title.")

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