import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="Movie Recommendation App",
    layout="wide"
)

st.title("🎬 AI Movie Recommendation App")


df = pd.read_csv("imdb_top_1000.csv")
ann_df = pd.read_csv("movie_ratings_dataset_500.csv")

st.sidebar.header("🎯 Movie Preferences")

selected_genre = st.sidebar.selectbox(
    "Select Genre",
    ["Any"] + sorted(df["Genre"].dropna().unique().tolist())
)

selected_year = st.sidebar.selectbox(
    "Released Year",
    ["Any"] + sorted(df["Released_Year"].dropna().astype(str).unique().tolist())
)
selected_duration = st.sidebar.slider(
    "Maximum Runtime (minutes)",
    0,
    300,
    120
)

selected_rating = st.sidebar.slider(
    "Minimum IMDb Rating",
    0.0,
    10.0,
    7.0
)

preferred_modern = st.sidebar.selectbox(
    "Do you prefer modern movies?",
    ["Yes", "No"]
)

likes_popular = st.sidebar.selectbox(
    "Do you like popular movies?",
    ["Yes", "No"]
)

if "search_clicked" not in st.session_state:
    st.session_state.search_clicked = False

if st.sidebar.button("🔍 Search Movies"):
    st.session_state.search_clicked = True


df["Runtime_Minutes"] = (
    df["Runtime"]
    .str.replace(" min", "", regex=False)
    .astype(int)
)


df["Released_Year"] = pd.to_numeric(
    df["Released_Year"],
    errors="coerce"
)


df["IMDB_Rating"] = pd.to_numeric(
    df["IMDB_Rating"],
    errors="coerce"
)


df["Meta_score"] = pd.to_numeric(
    df["Meta_score"],
    errors="coerce"
)


df["Meta_score"] = df["Meta_score"].fillna(0)

# -----------------------------------------
# ANN DATA PREPARATION
# -----------------------------------------

X = ann_df[
    ["Rating", "Runtime", "Votes", "Modern"]
]

y = ann_df["User Liked"]

# Scale features

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# Train ANN

ann_model = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    max_iter=1000,
    random_state=42
)

ann_model.fit(X_train, y_train)
# -----------------------------------------
# FEATURE VECTOR CREATION
# -----------------------------------------


df["Combined_Features"] = (
    df["Genre"].fillna('') + ' ' +
    df["Director"].fillna('') + ' ' +
    df["Star1"].fillna('') + ' ' +
    df["Star2"].fillna('')
)

# Convert text into vectors

vectorizer = CountVectorizer(stop_words='english')

feature_vectors = vectorizer.fit_transform(
    df["Combined_Features"]
)

# Compute cosine similarity matrix

similarity_matrix = cosine_similarity(feature_vectors)

# -----------------------------------------
# SIMILAR MOVIES FUNCTION
# -----------------------------------------

def get_similar_movies(movie_title, top_n=5):

    # Get movie index
    movie_index = df[
        df["Series_Title"] == movie_title
    ].index[0]

    # Get similarity scores
    similarity_scores = list(
        enumerate(similarity_matrix[movie_index])
    )

    # Sort movies by similarity
    sorted_movies = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Remove the movie itself
    sorted_movies = sorted_movies[1:top_n+1]

    # Get movie data
    similar_movies = []

    for movie in sorted_movies:

        similar_movies.append(
            df.iloc[movie[0]]
        )

    return similar_movies

# -----------------------------------------
# ANN PREDICTION FUNCTION
# -----------------------------------------

def predict_user_like(movie):

    modern_value = 1 if movie["Released_Year"] >= 2000 else 0

    input_data = [[
        movie["IMDB_Rating"],
        movie["Runtime_Minutes"],
        movie["No_of_Votes"],
        modern_value
    ]]

    input_scaled = scaler.transform(input_data)

    prediction = ann_model.predict(input_scaled)[0]

    return prediction

if st.session_state.search_clicked:



    filtered_movies = df.copy()

    # Genre Constraint
    if selected_genre != "Any":

        filtered_movies = filtered_movies[
            filtered_movies["Genre"].str.contains(
                selected_genre,
                case=False,
                na=False
            )
        ]

    # Year Constraint
    if selected_year != "Any":

        filtered_movies = filtered_movies[
            filtered_movies["Released_Year"] == int(selected_year)
        ]

    # Runtime Constraint
    filtered_movies = filtered_movies[
        filtered_movies["Runtime_Minutes"] <= selected_duration
    ]

    # IMDb Constraint
    filtered_movies = filtered_movies[
        filtered_movies["IMDB_Rating"] >= selected_rating
    ]

    # -----------------------------------------
    # NO RESULTS FOUND
    # -----------------------------------------

    if filtered_movies.empty:
        st.warning("No movies found matching your preferences.")
        st.stop()

    # -----------------------------------------
    # HEURISTIC FUNCTION
    # -----------------------------------------

    def calculate_heuristic(movie):

        score = 0

        # -----------------------------------------
        # IMDb Rating Importance
        # -----------------------------------------

        score += movie["IMDB_Rating"] * 10

        # -----------------------------------------
        # Meta Score Importance
        # -----------------------------------------

        score += movie["Meta_score"] * 0.5

        # -----------------------------------------
        # Runtime Closeness
        # Smaller difference = better score
        # -----------------------------------------

        runtime_difference = abs(
            selected_duration - movie["Runtime_Minutes"]
        )

        runtime_score = max(0, 30 - runtime_difference)

        score += runtime_score


        return round(score, 2)

    # -----------------------------------------
    # APPLY HEURISTIC
    # -----------------------------------------

    filtered_movies["Heuristic_Score"] = (
        filtered_movies.apply(calculate_heuristic, axis=1)
    )
    # -----------------------------------------
    # ANN PREDICTIONS
    # -----------------------------------------

    filtered_movies["ANN_Like"] = (
        filtered_movies.apply(predict_user_like, axis=1)
    )

    # -----------------------------------------
    # SORT MOVIES BY HEURISTIC
    # -----------------------------------------

    # filtered_movies = filtered_movies.sort_values(
    #     by="Heuristic_Score",
    #     ascending=False
    # )
    # -----------------------------------------
    # FINAL HYBRID SCORE
    # -----------------------------------------

    filtered_movies["Final_Score"] = (
        filtered_movies["Heuristic_Score"]
        +
        (filtered_movies["ANN_Like"] * 25)
    )

    filtered_movies = filtered_movies.sort_values(
        by="Final_Score",
        ascending=False
    )
    # -----------------------------------------
    # FINAL MOVIES
    # -----------------------------------------

    movies_to_display = filtered_movies.head(20)

    # -----------------------------------------
    # DISPLAY RESULTS
    # -----------------------------------------

    st.subheader("🍿 Recommended Movies")

    st.write(f"🎯 Movies Found: {len(filtered_movies)}")

    cols = st.columns(4)

    for index, movie in movies_to_display.iterrows():

        with cols[index % 4]:

            with st.container(border=True, height=650):

                # Poster
                st.image(movie["Poster_Link"], width=150)

                # Title
                st.markdown(f"### {movie['Series_Title']}")

                # IMDb Rating
                st.write(f"⭐ IMDb Rating: {movie['IMDB_Rating']}")

                # Heuristic Score
                st.write(
                    f"🧠 Heuristic Score: "
                    f"{movie['Heuristic_Score']}"
                )


                # -----------------------------------------
# SIMILAR MOVIES BUTTON
# -----------------------------------------

                
                if st.button(f"🎥 Similar Movies",key=f"similar_{index}"):

                    similar_movies = get_similar_movies(
                        movie["Series_Title"]
                    )

                    st.write("### Similar Movies")

                    for similar_movie in similar_movies:

                        st.write(
                            f"⭐ "
                            f"{similar_movie['Series_Title']} "
                            f"({similar_movie['Genre']})"
                        )
                # Expandable Details
                with st.expander("View Details"):

                    st.write(
                        f"📅 Released Year: "
                        f"{movie['Released_Year']}"
                    )

                    st.write(
                        f"🎭 Genre: "
                        f"{movie['Genre']}"
                    )

                    st.write(
                        f"⏱ Runtime: "
                        f"{movie['Runtime']}"
                    )

                    st.write(
                        f"🎬 Director: "
                        f"{movie['Director']}"
                    )

                    st.write("🌟 Cast:")

                    st.write(
                        f"{movie['Star1']}, "
                        f"{movie['Star2']}, "
                        f"{movie['Star3']}, "
                        f"{movie['Star4']}"
                    )

                    st.write("📝 Overview:")

                    st.write(movie["Overview"])

                    st.write(
                        f"📊 Meta Score: "
                        f"{movie['Meta_score']}"
                    )

                    st.write(
                        f"🗳 Votes: "
                        f"{movie['No_of_Votes']}"
                    )

                    st.write(
                        f"💰 Gross: "
                        f"{movie['Gross']}"
                    )

else:
    st.info("Select preferences and click 'Search Movies'")