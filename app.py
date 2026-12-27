
import streamlit as st
import pandas as pd
import ast
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# TEXT PREPROCESSING
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# LOAD DATASET
@st.cache_data
def load_data():
    df = pd.read_csv("dataset/tmdb_5000_movies.csv")

    st.write("Dataset Shape:", df.shape)
    st.write("Column Names:", list(df.columns))

    df["overview"] = df["overview"].fillna("")
    df["genres"] = df["genres"].fillna("[]")

    def extract_genres(value):
        try:
            genres = ast.literal_eval(value)
            return " ".join(
                item["name"] for item in genres
            )
        except:
            return ""

    df["genres_text"] = df["genres"].apply(
        extract_genres
    )

    df["combined_features"] = (
        df["overview"] + " " + df["genres_text"]
    )

    df["clean_text"] = df["combined_features"].apply(
        clean_text
    )

    return df.reset_index(drop=True)


# TF-IDF VECTORIZATION
@st.cache_resource
def create_model(text_data):

    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english"
    )

    tfidf_matrix = tfidf.fit_transform(text_data)

    similarity_matrix = cosine_similarity(tfidf_matrix)

    return tfidf_matrix, similarity_matrix


# RECOMMENDATION FUNCTION
def recommend_movies(movie_name, df, similarity_matrix):

    movie_index = df[
        df["title"] == movie_name
    ].index[0]

    scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for index, score in scores:
        if index != movie_index:
            recommendations.append({
                "Movie": df.iloc[index]["title"],
                "Genre": df.iloc[index]["genres_text"],
                "Similarity Score": round(float(score), 3)
            })

        if len(recommendations) == 5:
            break

    return recommendations


# MAIN APPLICATION
st.title("🎬 Movie Recommendation System")

st.write(
    "Discover movies similar to your favourite movie "
    "using TF-IDF and Cosine Similarity."
)

try:

    df = load_data()

    tfidf_matrix, similarity_matrix = create_model(
        df["clean_text"].tolist()
    )

    st.success("Dataset loaded successfully!")

    # DATASET INFORMATION
    with st.expander("Dataset Information"):

        st.write("Dataset Shape:", df.shape)

        st.write("First 5 Rows:")
        st.dataframe(df.head())

        st.write("Text Column Used: clean_text")

    # VECTOR INFORMATION
    with st.expander("TF-IDF Vectorization Details"):

        st.write(
            "TF-IDF Matrix Shape:",
            tfidf_matrix.shape
        )

        st.write(
            "Cosine Similarity Matrix Shape:",
            similarity_matrix.shape
        )

        st.write(
            "Vectorization Method: TF-IDF"
        )

        st.write(
            "N-gram Range: (1, 2)"
        )

        st.write(
            "Maximum Features: 5000"
        )

    # RECOMMENDATION INTERFACE
    st.subheader("Select Your Favourite Movie")

    selected_movie = st.selectbox(
        "Choose a movie:",
        sorted(df["title"].unique())
    )

    if st.button("Recommend Movies"):

        results = recommend_movies(
            selected_movie,
            df,
            similarity_matrix
        )

        st.subheader("🎥 Recommended Movies")

        for movie in results:

            st.markdown(
                f"### {movie['Movie']}"
            )

            st.write(
                f"Genre: {movie['Genre']}"
            )

            st.write(
                f"Similarity Score: "
                f"{movie['Similarity Score']}"
            )

            st.divider()

except FileNotFoundError:

    st.error(
        "Dataset not found! Check dataset/tmdb_5000_movies.csv"
    )

except Exception as error:

    st.error(f"Error: {error}")
