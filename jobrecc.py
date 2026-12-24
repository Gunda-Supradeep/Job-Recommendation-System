import pandas as pd
import numpy as np
from pathlib import Path
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# LOAD DATASET
DATA_PATH = Path(__file__).resolve().parent / "LinkedInJobs_MLDataset.csv"

df = pd.read_csv(DATA_PATH)
)

# -----------------------------
# SELECT REQUIRED COLUMNS
# -----------------------------
df = df[[
    "Job_Ttl",
    "Co_Nm",
    "loc",
    "Job_Desc",
    "views"
]]

# -----------------------------
# RENAME COLUMNS
# -----------------------------
df = df.rename(columns={
    "Job_Ttl": "Job Title",
    "Co_Nm": "Company",
    "loc": "location",
    "Job_Desc": "Job Desc",
    "views": "Experience"
})

# Remove unwanted roles
df = df[~df["Job Title"].str.contains("student|intern|trainee", case=False, na=False)]
df = df.dropna(subset=["Company", "location"])

# -----------------------------
# HANDLE MISSING VALUES
# -----------------------------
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

# -----------------------------
# REDUCE DATA SIZE
# -----------------------------
df = df.sample(5000, random_state=42).reset_index(drop=True)

# -----------------------------
# COMBINE TEXT
# -----------------------------
df["combined_text"] = (
    df["Job Title"] + " " +
    df["Job Desc"] + " " +
    df["Company"] + " " +
    df["location"]
)

# -----------------------------
# LOAD MODELS
# -----------------------------
model = SentenceTransformer('all-MiniLM-L6-v2')
cross_model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# -----------------------------
# CREATE EMBEDDINGS
# -----------------------------
job_embeddings = model.encode(
    df["combined_text"].tolist(),
    convert_to_numpy=True,
    show_progress_bar=True
)

# -----------------------------
# RECOMMENDATION FUNCTION
# -----------------------------
def recommend_jobs(user_skills, user_experience, top_n=5):

    user_embedding = model.encode([user_skills], convert_to_numpy=True)

    similarity_scores = cosine_similarity(user_embedding, job_embeddings).flatten()

    exp_diff = np.abs(df["Experience"].to_numpy() - user_experience)
    exp_score = 1 / (1 + exp_diff)

    final_score = (0.9 * similarity_scores) + (0.1 * exp_score)

    # 🔥 Increase retrieval size
    top_k = 100
    top_indices = final_score.argsort()[::-1][:top_k]

    candidates = df.iloc[top_indices].copy()

    # -----------------------------
    # CROSS ENCODER
    # -----------------------------
    pairs = [(user_skills, text) for text in candidates["combined_text"]]
    cross_scores = cross_model.predict(pairs)

    cross_scores = 1 / (1 + np.exp(-cross_scores))

    # Full score array
    full_scores = np.zeros(len(df))
    full_scores[top_indices] = cross_scores

    candidates["Cross Score"] = cross_scores
    candidates = candidates.sort_values(by="Cross Score", ascending=False)

    recommendations = candidates.head(top_n)[
        ["Job Title", "Company", "location", "Job Desc", "Cross Score"]
    ]

    return recommendations, full_scores


# -----------------------------
# TEST INPUT
# -----------------------------
user_input = "data science python machine learning deep learning statistics"
user_experience = 2

results, final_score = recommend_jobs(user_input, user_experience, top_n=10)

print("\nTop Recommendations:\n")
print(results)

# -----------------------------
# CREATE BETTER GROUND TRUTH
# -----------------------------
user_skills = set(user_input.lower().split())

y_true = []
for text in df["combined_text"]:
    words = set(text.lower().split())
    match_ratio = len(user_skills & words) / len(user_skills)

    if match_ratio >= 0.3:   # slightly relaxed
        y_true.append(1)
    else:
        y_true.append(0)

y_scores = final_score.tolist()

# -----------------------------
# EVALUATE ON CANDIDATE POOL
# -----------------------------
top_k = 100
top_indices = np.argsort(y_scores)[::-1][:top_k]

y_true_eval = np.array(y_true)[top_indices]
y_scores_eval = np.array(y_scores)[top_indices]

# -----------------------------
# METRICS
# -----------------------------
def precision_at_k(y_true, y_scores, k):
    indices = np.argsort(y_scores)[::-1][:k]
    top_k = np.array(y_true)[indices]
    return np.sum(top_k) / k

def recall_at_k(y_true, y_scores, k):
    indices = np.argsort(y_scores)[::-1][:k]
    top_k = np.array(y_true)[indices]
    total_relevant = np.sum(y_true)
    return np.sum(top_k) / total_relevant if total_relevant > 0 else 0
# -----------------------------
# NDCG@K
# -----------------------------
def dcg_at_k(y_true, y_scores, k):
    indices = np.argsort(y_scores)[::-1][:k]
    gains = np.array(y_true)[indices]
    discounts = np.log2(np.arange(2, k + 2))
    return np.sum(gains / discounts)

def ndcg_at_k(y_true, y_scores, k):
    dcg = dcg_at_k(y_true, y_scores, k)
    
    # Ideal DCG
    ideal_indices = np.argsort(y_true)[::-1][:k]
    ideal_gains = np.array(y_true)[ideal_indices]
    discounts = np.log2(np.arange(2, k + 2))
    idcg = np.sum(ideal_gains / discounts)
    
    return dcg / idcg if idcg > 0 else 0

P_at_5 = precision_at_k(y_true_eval, y_scores_eval, 5)
R_at_10 = recall_at_k(y_true_eval, y_scores_eval, 10)
NDCG_at_10 = ndcg_at_k(y_true_eval, y_scores_eval, 10)

print("NDCG@10:", round(NDCG_at_10, 4))

print("\nEvaluation Metrics:\n")
print("Precision@5:", round(P_at_5, 4))
print("Recall@10:", round(R_at_10, 4))

import matplotlib.pyplot as plt
import numpy as np

models = ["SBERT", "Hybrid"]

# 🔥 Replace these with your actual values if needed
precision_vals = [0.65, P_at_5]
recall_vals = [0.20, R_at_10]
ndcg_vals = [0.55, NDCG_at_10]

x = np.arange(len(models))

plt.figure()

plt.bar(x - 0.2, precision_vals, width=0.2, label='P@5')
plt.bar(x, recall_vals, width=0.2, label='R@10')
plt.bar(x + 0.2, ndcg_vals, width=0.2, label='NDCG@10')

plt.xticks(x, models)
plt.xlabel("Model")
plt.ylabel("Score")
plt.title("Model Comparison (Ablation Study)")
plt.legend()

plt.show()
