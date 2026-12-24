# Job Recommendation System

An intelligent Job Recommendation System that recommends relevant job opportunities based on user skills and experience using Natural Language Processing and Machine Learning.

## Features
- Skill-based job recommendations
- Experience-based matching
- Sentence Transformer embeddings
- Cosine Similarity for job matching
- Cross-Encoder for reranking recommendations
- Interactive Streamlit web application
- Job match score visualization
- Evaluation using Precision@K, Recall@K and NDCG@K

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Sentence Transformers
- Streamlit
- Matplotlib

## Project Structure

Job-Recommendation-System/
│
├── jobrecc.py
├── stream.py
├── requirements.txt
├── README.md
└── .gitignore

## Dataset Setup

The application requires:

LinkedInJobs_MLDataset.csv

Download or obtain the dataset separately and place it in the same folder as the Python files.

The dataset is not included in this repository because of its size.

Note: linkedin.csv is not required by the current application and is excluded from GitHub.

## Installation

Install the required dependencies:

pip install -r requirements.txt

## Run the Application

streamlit run stream.py

## Run the Recommendation Script

python jobrecc.py

## Author

Job Recommendation System Project
