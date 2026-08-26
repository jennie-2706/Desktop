import streamlit as st
import pandas as pd
import joblib
import base64
from pathlib import Path


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------
st.set_page_config(
    page_title="Anime Recommendation System",
    page_icon="🎌",
    layout="wide"
)


# -----------------------------------
# BACKGROUND IMAGE
# -----------------------------------
def get_base64_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()


BASE_DIR = Path(__file__).resolve().parent
background_path = BASE_DIR / "background.png"

background_image = get_base64_image(background_path)


# -----------------------------------
# CUSTOM CSS
# -----------------------------------
st.markdown(
    f"""
    <style>

    [data-testid="stAppViewContainer"] {{
        background-image: url(
            "data:image/png;base64,{background_image}"
        );
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    .block-container {{
        max-width: 1000px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }}

    .title {{
        text-align: center;
        font-size: 48px;
        font-weight: bold;
        color: #2d2438;
        text-shadow: 2px 2px 8px white;
    }}

    .subtitle {{
        text-align: center;
        font-size: 20px;
        margin-bottom: 40px;
        color: #2d2438;
    }}

    [data-testid="stSidebar"] {{
        background-color: rgba(255, 245, 250, 0.92);
    }}

    .stButton > button {{
        border-radius: 12px;
        font-size: 17px;
        font-weight: bold;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.title("🎌 Anime Recommender")

st.sidebar.write(
    "This application recommends anime based on "
    "similar user rating patterns."
)

st.sidebar.subheader("🧠 How it works")

st.sidebar.write("""
1. Select your favorite anime

2. Choose a minimum rating

3. Click Get Recommendations

4. KNN finds similar anime

5. Explore your recommendations ✨
""")


# -----------------------------------
# HEADER
# -----------------------------------
st.markdown(
    '<div class="title">🎌 Anime Recommendation System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover anime you might love based on your favorite series ✨'
    '</div>',
    unsafe_allow_html=True
)


# -----------------------------------
# LOAD DATA AND MODEL
# -----------------------------------
anime = pd.read_csv("data/anime_cleaned.csv")

pivot_table = joblib.load("data/pivot_table.pkl")

anime_matrix = joblib.load("data/anime_matrix.pkl")

model = joblib.load("data/knn_model.pkl")


# -----------------------------------
# ANIME LIST
# -----------------------------------
anime_list = sorted(
    pivot_table.index.tolist()
)


# -----------------------------------
# RECOMMENDATION FUNCTION
# -----------------------------------
def recommend(anime_name):

    query_index = pivot_table.index.get_loc(
        anime_name
    )

    distances, indices = model.kneighbors(
        anime_matrix[query_index],
        n_neighbors=30
    )

    recommendations = []

    # Skip first result because it is
    # the selected anime itself
    for distance, i in zip(
        distances.flatten()[1:],
        indices.flatten()[1:]
    ):

        recommended_anime = pivot_table.index[i]

        similarity = max(
            0,
            (1 - distance) * 100
        )

        recommendations.append(
            (recommended_anime, similarity)
        )

    return recommendations


# -----------------------------------
# ANIME SELECTION
# -----------------------------------
st.subheader("🎯 Choose your favorite anime")

selected_anime = st.selectbox(
    "Search and select an anime:",
    anime_list,
    index=None,
    placeholder="Select your favorite anime"
)


# -----------------------------------
# RATING FILTER
# -----------------------------------
min_rating = st.slider(
    "⭐ Minimum rating for recommendations:",
    min_value=0.0,
    max_value=10.0,
    value=7.0,
    step=0.1
)


# -----------------------------------
# BUTTON
# -----------------------------------
col1, col2, col3 = st.columns([1, 2, 1])

with col2:

    get_recommendations = st.button(
        "✨ Get Recommendations",
        use_container_width=True
    )


# -----------------------------------
# SHOW RESULTS
# -----------------------------------
if get_recommendations:

    if selected_anime is None:

        st.warning(
            "⚠️ Please select an anime first."
        )

    else:

        # -----------------------------------
        # SELECTED ANIME
        # -----------------------------------
        selected_details = anime[
            anime["name"] == selected_anime
        ]

        st.divider()

        st.subheader("🎯 Your Selected Anime")

        if not selected_details.empty:

            selected_details = selected_details.iloc[0]

            with st.container(border=True):

                st.markdown(
                    f"### 🎬 {selected_anime}"
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.write(
                        f"⭐ **Rating:** "
                        f"{selected_details['rating']}"
                    )

                    st.write(
                        f"🎭 **Genre:** "
                        f"{selected_details['genre']}"
                    )

                with col2:

                    st.write(
                        f"📺 **Type:** "
                        f"{selected_details['type']}"
                    )

                    st.write(
                        f"🎞️ **Episodes:** "
                        f"{selected_details['episodes']}"
                    )


        # -----------------------------------
        # GET RECOMMENDATIONS
        # -----------------------------------
        with st.spinner(
            "🔍 Finding your best anime matches..."
        ):

            recommendations = recommend(
                selected_anime
            )


        # -----------------------------------
        # FILTER RECOMMENDATIONS
        # -----------------------------------
        filtered_recommendations = []

        for anime_name, similarity in recommendations:

            details = anime[
                anime["name"] == anime_name
            ]

            if not details.empty:

                rating = details.iloc[0]["rating"]

                if (
                    pd.notna(rating)
                    and rating >= min_rating
                ):

                    filtered_recommendations.append(
                        (
                            anime_name,
                            similarity
                        )
                    )


        # Keep top 5
        filtered_recommendations = (
            filtered_recommendations[:5]
        )


        # -----------------------------------
        # DISPLAY RECOMMENDATIONS
        # -----------------------------------
        st.divider()

        st.subheader("✨ Your Top Recommendations")


        if filtered_recommendations:

            for i, item in enumerate(
                filtered_recommendations,
                start=1
            ):

                anime_name = item[0]
                similarity = item[1]

                details = anime[
                    anime["name"] == anime_name
                ]

                if not details.empty:

                    details = details.iloc[0]

                    with st.container(border=True):

                        st.markdown(
                            f"### 🎬 {i}. {anime_name}"
                        )

                        col1, col2 = st.columns(2)

                        with col1:

                            st.write(
                                f"⭐ **Rating:** "
                                f"{details['rating']}"
                            )

                            st.write(
                                f"🎭 **Genre:** "
                                f"{details['genre']}"
                            )

                        with col2:

                            st.write(
                                f"📺 **Type:** "
                                f"{details['type']}"
                            )

                            st.write(
                                f"🎞️ **Episodes:** "
                                f"{details['episodes']}"
                            )


        else:

            st.warning(
                "No recommendations found with this "
                "minimum rating. Try lowering the rating."
            )