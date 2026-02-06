# IMDB-MOVIES
Project topic about predicting movies in IMDB according rating

ML topic that mainly uses:
pandas
numpy
scikitlearn 
CountVectorizer
cosine_similarity
literal_eval in ast
streamlit 




---------------------------------------------------------------------------------------------------------
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ast import literal_eval
import streamlit as st 
import re 


def clean_data(x):
    if isinstance(x, list):
        return [str(item).replace(" ", "").lower() for item in x]
    else:
        if isinstance(x, str):
            return x.replace(" ", "").lower()
        else:
            return ''

def extract_features(x):
    
    if isinstance(x, str):
    
        try:
            items = literal_eval(x)
        except (ValueError, SyntaxError):
            
            items = [x]
    elif isinstance(x, list):
        items = x
    else:
        items = []

    
    return clean_data(items[:3])


def create_soup(x):
    
    
    cast_str = ' '.join(x['cast'])
    writer_str = ' '.join(x['writer'])
    
    
    director_str = x['director'] * 3
    
    return f"{director_str} {cast_str} {writer_str}"


@st.cache_resource
def build_recommender(csv_path="IMDB_Movies_Dataset.csv"):
    
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        st.error(f"Error loading data: {e}. Please ensure the file is accessible.")
        return None, None, None


    df = df.drop_duplicates(subset=['Title'], keep='first')
    
    
    def parse_list_str(text):
        if isinstance(text, str):
            
            return [item.strip().strip('"') for item in text.split(',')]
        return []

    
    df['Cast'] = df['Cast'].apply(parse_list_str)
    df['Writer'] = df['Writer'].apply(parse_list_str)
    
    
    df['Director'] = df['Director'].fillna('')
    
    
    features_df = pd.DataFrame({
        'title': df['Title'],
    
        'cast': df['Cast'].apply(extract_features), 
        
        'writer': df['Writer'].apply(extract_features), 
        
        'director': df['Director'].apply(clean_data) 
    })
    
    
    features_df['soup'] = features_df.apply(create_soup, axis=1)

    
    count = CountVectorizer(stop_words='english')
    count_matrix = count.fit_transform(features_df['soup'])

    
    cosine_sim = cosine_similarity(count_matrix, count_matrix)

    
    features_df = features_df.reset_index()
    indices = pd.Series(features_df.index, index=features_df['title']).drop_duplicates()
    
    return df, indices, cosine_sim

def get_recommendations(title, indices, cosine_sim, data_df, n=10):
    """
    Generates top N movie recommendations based on similarity score.
    """
    if title not in indices:
        return None 

    
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    recommendations = data_df.iloc[movie_indices][['Title', 'Average Rating', 'Director', 'Cast']].copy()
    recommendations['Similarity Score'] = [f"{i[1]:.4f}" for i in sim_scores] # Format to 4 decimal places
    recommendations = recommendations[['Title', 'Average Rating', 'Similarity Score', 'Director', 'Cast']]
    
    return recommendations




def main():
    st.set_page_config(layout="centered", page_title="Movie Recommender")
    st.title("🎬 IMDB Content-Based Movie Recommender")
    st.markdown("""
        Find similar movies based on **shared Director, Cast, and Writer** using data from your provided CSV.
        The model gives the Director 3x the weight for better accuracy.
    """)

    file_id = "uploaded:IMDB_Movies_Dataset.csv"
    
    
    with st.spinner('Loading and building the recommendation model (this may take a moment)...'):
        df, indices, cosine_sim = build_recommender("IMDB_Movies_Dataset.csv")

    if df is None:
        st.stop() 

    movie_titles = df['Title'].tolist()
    
    
    st.subheader("Top Rated Movies in the Dataset")
    try:
        
        top_rated_movies = df.nlargest(10, "Average Rating")[['Title', 'Average Rating', 'Director']]
        st.dataframe(
            top_rated_movies, 
            use_container_width=True,
            hide_index=True
        )
    except Exception:
        
        st.error("Could not display top-rated movies. Check the 'Average Rating' column.")
    
    st.markdown("----")
    
    
    st.subheader("1. Select Your Favorite Movie")
    
    
    selected_movie = st.selectbox(
        'Start typing a movie title or select one from the list:',
        options=[''] + movie_titles, 
        index=0
    )

    st.subheader("2. How many recommendations?")
    n_recs = st.slider("Number of Movies to Recommend:", min_value=1, max_value=20, value=10)


    
    
    if selected_movie and selected_movie != '':
        
        if st.button('✨ Get Recommendations'):
            st.markdown("---")
            st.subheader(f"Recommendations for: **{selected_movie}**")
            
            with st.spinner('Calculating similarities...'):
                recommendations = get_recommendations(selected_movie, indices, cosine_sim, df, n_recs)

            if recommendations is not None:
                st.dataframe(
                    recommendations, 
                    use_container_width=True,
                    hide_index=True,
                    column_order=('Title', 'Average Rating', 'Similarity Score', 'Director', 'Cast')
                )
                
                
                st.info(f"""
            
                """)
            else:
                st.error(f"Could not find the movie '{selected_movie}' in the dataset.")


if __name__ == '__main__':
    
    main()
