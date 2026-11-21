import streamlit as st
from knn import load_data, build_model, recommend_from_text
# importing the separate KNN model for Find Similar Perfumes
from knn_sp import (
    load_similar_data,
    build_similar_model,
    find_similar_perfumes
)

# import kmeans
from kmeans import (
    load_kmeans_model,
    get_cluster_keywords
)

st.set_page_config(
    page_title="Perfume Finder",
    page_icon="🌸",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Great+Vibes&display=swap');

/* Main background */
.stApp {
    background-color: #fff0f6;
}

/* Sidebar background */
[data-testid="stSidebar"] {
    background-color: #f8d7e5;
}

/* Top header background */
[data-testid="stHeader"] {
    background-color: #fff0f6;
}

/* Fancy title font */
h1.perfume-title {
    font-family: 'Great Vibes', cursive !important;
    font-size: 4rem !important;
    font-weight: normal !important;
    color: #b04a78 !important;
}

@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&display=swap');

/* Page section titles created with st.header() */
h2 {
    font-family: 'DM Serif Display', serif !important;
    color: #b04a78 !important;
    font-size: 2.2rem !important;
}

/* Smaller subtitles created with st.subheader() */
h3 {
    font-family: 'DM Serif Display', serif !important;
    color: #c05a8a !important;
}

/* Hide Streamlit's default page navigation */
[data-testid="stSidebarNav"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)


# Load the perfume dataset
@st.cache_data
def load_dataset():
    return load_similar_data(
        "final_perfume_data.csv"
    )


@st.cache_resource
def load_model(df):
    return build_similar_model(df)


try:
    df = load_dataset()
    vectorizer, tfidf_matrix, knn = load_model(df)

except FileNotFoundError:
    st.error(
        "final_perfume_data.csv was not found. "
        "Place it in the same folder as app.py."
    )
    st.stop()


st.markdown(
    '<h1 class="perfume-title">Perfume Finder</h1>',
    unsafe_allow_html=True
)

st.write(
    "Find perfumes based on scent notes, descriptions, "
    "and fragrance families."
)


st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "What would you like to explore?",
    [
        "Find Similar Perfumes",
        "Search by Scent Preferences",
        "Explore Fragrance Families"
    ]
)


@st.cache_resource
def get_scent_knn():
    df = load_data()
    vectorizer, knn = build_model(df)
    return df, vectorizer, knn

@st.cache_resource
def get_model():
    return load_kmeans_model(
        path="final_perfume_data.csv",
        n_clusters=5
    )

# NEW: completed Find Similar Perfumes page
if page == "Find Similar Perfumes":

    st.header("Find Similar Perfumes")

    st.write(
        "Select a perfume to find similar fragrances."
    )

    perfume_names = sorted(
        df["Name"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_perfume = st.selectbox(
        "Choose a perfume:",
        perfume_names
    )

    number_of_results = st.slider(
        "Number of recommendations:",
        min_value=1,
        max_value=10,
        value=4
    )

    if st.button("Find Similar Perfumes"):

        recommendations = find_similar_perfumes(
            selected_perfume,
            df,
            tfidf_matrix,
            knn,
            number_of_results
        )

        st.subheader(
            f"Perfumes similar to {selected_perfume}"
        )

        for _, perfume in recommendations.iterrows():

            with st.container(border=True):

                left, right = st.columns([3, 1])

                with left:
                    st.subheader(perfume["Name"])

                    st.write(
                        f"**Brand:** {perfume['Brand']}"
                    )

                    st.write(
                        f"**Similarity:** "
                        f"{perfume['similarity']:.1%}"
                    )

                    st.write(
                        f"**Notes:** {perfume['Notes']}"
                    )

                with right:
                    st.image(perfume["Image URL"], width=150)


elif page == "Search by Scent Preferences":

    st.header("Search by Scent Preferences")

    st.write(
        "Enter scent notes such as sweet, floral, or vanilla."
    )
    scent_df, scent_vectorizer, scent_knn = get_scent_knn()

    query = st.text_input(
        "Scent notes:",
        placeholder="vanilla, jasmine, musk"
    )

    number_of_scent_results = st.slider(
        "Number of recommendations:",
        min_value=1,
        max_value=10,
        value=4,
        key="scent_slider"
    )

    if st.button("Search by Scent") and query.strip():

        try:
            results = recommend_from_text(
                scent_df,
                scent_vectorizer,
                scent_knn,
                query,
                number_of_scent_results
            )

            st.subheader(f"Perfumes matching: {query}")

            for _, perfume in results.iterrows():

                with st.container(border=True):

                    left, right = st.columns([3, 1])

                    with left:
                        st.subheader(perfume["Name"])

                        st.write(
                            f"**Brand:** {perfume['Brand']}"
                        )

                        st.write(
                            f"**Similarity:** "
                            f"{perfume['similarity']:.1%}"
                        )

                        st.write(
                            f"**Notes:** {perfume['Notes']}"
                        )

                    with right:
                        st.image(perfume["Image URL"], width=150)

        except ValueError as e:
            st.warning(str(e))

# K-Means 
elif page == "Explore Fragrance Families":

    st.header("Explore Fragrance Families")

    st.write(
        "Select a scent group to explore perfumes with similar "
        "fragrance patterns."
    )
    
    df, vectorizer, tfidf_matrix, kmeans = get_model()
    
    cluster_keywords = get_cluster_keywords(
        vectorizer,
        kmeans,
        number_of_words=10
    )
        
    fragrance_families = sorted(
        df["fragrance_family"]
        .dropna()
        .unique()
        .tolist()
    )
    
    for cluster_number, words in cluster_keywords.items():
        family_name = (
            df[df["cluster"] == cluster_number]
            ["fragrance_family"]
            .iloc[0]
        )

        print(
            f"Cluster {cluster_number} "
            f"({family_name}):"
        )
        print(", ".join(words))
        print()
    
    family_options = ["View All Groups"] + fragrance_families
    
    selected_family = st.selectbox(
        "Choose a fragrance family",
        family_options
    )
    
    if selected_family == "View All Groups":
        st.subheader("All Fragrance Groups")
        
        group_summary = (
            df.groupby("fragrance_family")
            .size()
            .reset_index(name="number_of_perfumes")
            .sort_values(
                by="number_of_perfumes",
                ascending=False
            )
        )
        
        st.dataframe(
            group_summary,
            hide_index=True,
            width="stretch"
        )
        
        for family in fragrance_families:
            st.write(f"### {family}")
            
            family_perfumes = df[
                df["fragrance_family"] == family
            ][
                ["Name", "Brand", "Notes"]
            ]
            
           
            # Show perfume names as clickable links
            family_table = family_perfumes.head(10)

            # Column headings
            h1, h2, h3 = st.columns([3, 2, 5])
            h1.write("**Name**")
            h2.write("**Brand**")
            h3.write("**Notes**")

            for index, perfume in family_table.iterrows():

                col1, col2, col3 = st.columns([3, 2, 5])

                with col1:
                    if st.button(
                        str(perfume["Name"]),
                        key=f"family_link_{family}_{index}",
                        type="tertiary"
                    ):
                        st.session_state["selected_family_perfume"] = perfume["Name"]
                        st.switch_page("pages/perfume_details.py")

                with col2:
                    st.write(perfume["Brand"])

                with col3:
                    st.write(perfume["Notes"])

                st.divider()

            
    else:
        st.subheader(f"{selected_family} Perfumes")
        
        selected_perfumes = df[
            df["fragrance_family"] == selected_family
        ][
            ["Name", "Brand", "Notes", "cluster"]
        ]
        
        st.write(
            f"Number of perfumes: "
            f"{len(selected_perfumes)}"
        )
        
        
        

        for family in fragrance_families:
            st.write(f"### {family}")

            family_perfumes = df[
                df["fragrance_family"] == family
            ][["Name", "Brand", "Notes"]]

            family_table = family_perfumes.head(10)

            
            # Show perfume names as clickable links
            for index, perfume in family_table.iterrows():

                name = perfume["Name"]
                brand = perfume["Brand"]
                notes = perfume["Notes"]

                col1, col2, col3 = st.columns([3, 2, 5])

                with col1:
                    if st.button(
                        name,
                        key=f"family_link_{family}_{index}",
                        type="tertiary"
                    ):
                        st.session_state["selected_family_perfume"] = name
                        st.switch_page("pages/perfume_details.py")

                with col2:
                    st.write(brand)

                with col3:
                    st.write(notes)

                st.divider()
