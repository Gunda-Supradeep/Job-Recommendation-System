import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sentence_transformers import CrossEncoder
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(
    page_title="Job Recommendation System",
    layout="wide"
)

st.title(" Job Recommendation System")
st.write("Enter your skills and experience to get intelligent job recommendations.")

# ------------------------------
# LOAD DATA
# ------------------------------
@st.cache_data
def load_data():

    DATA_PATH = Path(__file__).resolve().parent / "LinkedInJobs_MLDataset.csv"

    df = pd.read_csv(DATA_PATH)
    
    # Select useful columns
    df = df[[
        "Job_Ttl",
        "Co_Nm",
        "loc",
        "Job_Desc",
        "views"
    ]]

    # Rename columns
    df = df.rename(columns={
        "Job_Ttl": "Job Title",
        "Co_Nm": "Company",
        "loc": "location",
        "Job_Desc": "Job Desc",
        "views": "Experience"
    })
    df = df[~df["Job Title"].str.contains("student|intern|trainee",case=False,na=False)]
    df = df.dropna(subset=["Company", "location"])
    # Handle missing values
    df["Job Desc"] = df["Job Desc"].fillna("")
    df["Job Title"] = df["Job Title"].fillna("")
    df["location"] = df["location"].fillna("")
    df["Experience"] = df["Experience"].astype(str).str.extract(r'(\d+)')
    df["Experience"] = pd.to_numeric(df["Experience"], errors='coerce')
    df["Experience"] = df["Experience"].fillna(0)
    df["Experience"] = df["Experience"] / 365
    df["Experience"] = df["Experience"].round(1)
    df["Experience"] = df["Experience"].astype(str).str.extract(r"(\d+)").fillna(0)
    df["Experience"] = df["Experience"].astype(int)
    # Reduce dataset for faster BERT processing
    df = df.sample(5000, random_state=42)
    df = df.reset_index(drop=True)

    # Combine text
    df["combined_text"] = (
    df["Job Title"] + " " +
    df["Job Desc"] + " " +
    df["Company"] + " " +
    df["location"]
)

    return df


df = load_data()

# ------------------------------
# LOAD BERT MODEL
# ------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()
@st.cache_resource
def load_cross_model():
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

cross_model = load_cross_model()

# ------------------------------
# CREATE EMBEDDINGS
# ------------------------------
@st.cache_resource
def create_embeddings(text_data):

    embeddings = model.encode(
        text_data.tolist(),
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return embeddings


job_embeddings = create_embeddings(df["combined_text"])

# ------------------------------
# USER INPUT
# ------------------------------
user_input = st.text_input(
    "🔧 Enter your skills",
    placeholder="python machine learning data science"
)

user_experience = st.slider(
    "📅 Years of Experience",
    min_value=0,
    max_value=30,
    value=2
)

top_n = st.slider(
    "📌 Number of job recommendations",
    min_value=1,
    max_value=10,
    value=5
)

# ------------------------------
# RECOMMENDATION FUNCTION
# ------------------------------
def recommend_jobs(user_skills, user_experience, top_n):

    user_embedding = model.encode(
        [user_skills],
        convert_to_numpy=True
    )

    similarity_scores = cosine_similarity(
        user_embedding,
        job_embeddings
    ).flatten()

    exp_diff = np.abs(df["Experience"].to_numpy() - user_experience)

    exp_score = 1 / (1 + exp_diff)

    final_score = (0.7 * similarity_scores) + (0.3 * exp_score)

        # Stage 1
    top_k = 50
    top_indices = final_score.argsort()[::-1][:top_k]
    candidates = df.iloc[top_indices].copy()

    # Stage 2
    pairs = [(user_skills, text) for text in candidates["combined_text"]]
    cross_scores = cross_model.predict(pairs)

    candidates["Cross Score"] = 1 / (1 + np.exp(-cross_scores))
    candidates = candidates.sort_values(by="Cross Score", ascending=False)

    recommendations = candidates.head(top_n)[
        ["Job Title", "Company", "location", "Job Desc", "Cross Score"]
    ]

    return recommendations


# ------------------------------
# BUTTON ACTION
# ------------------------------
if st.button("🔍 Recommend Jobs"):

    if user_input.strip() == "":
        st.warning("Please enter your skills.")

    else:
        results = recommend_jobs(user_input, user_experience, top_n)

        st.subheader("✅ Recommended Jobs")
        st.dataframe(results)
        col1, col2, col3 = st.columns([2, 2, 2])  # adjust ratio

        with col2:   # middle small column
            import matplotlib.pyplot as plt

            st.subheader("📊 Match Score Visualization")

            # Sort results
            results = results.sort_values(by="Cross Score", ascending=True)

            # Shorten titles
            results["Short Title"] = results["Job Title"].str[:35]

            # 🔥 Dark theme style
            plt.style.use("dark_background")

            fig, ax = plt.subplots(figsize=(6, 4))

            ax.barh(
                results["Short Title"],
                results["Cross Score"]
            )

            # Labels
            ax.set_xlabel("Match Score (0 to 1)")
            ax.set_ylabel("Job Title")
            ax.set_title("Top Job Recommendations")

            # Fix scale
            ax.set_xlim(0, 1)

            # Improve layout
            plt.tight_layout()

            # Show in Streamlit
            st.pyplot(fig)
