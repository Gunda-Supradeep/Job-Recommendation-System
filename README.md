# Job Recommendation System

An intelligent Job Recommendation System that recommends relevant job opportunities based on user skills and years of experience using Machine Learning and NLP.

## Features
- Skill-based job recommendations
- Experience-based matching
- Sentence Transformer embeddings
- Cosine Similarity for job matching
- Cross-Encoder for reranking recommendations
- Interactive Streamlit web application
- Job match score visualization

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Sentence Transformers
- Streamlit
- Matplotlib

## Project Files
- jobrecc.py - Job recommendation and evaluation logic
- stream.py - Streamlit web application
- LinkedInJobs_MLDataset.csv - Main dataset (not included in this repository)

## Dataset
The application requires LinkedInJobs_MLDataset.csv.
Obtain the dataset separately and place it in the project folder.

## Installation

Install the required libraries:

pip install pandas numpy scikit-learn sentence-transformers streamlit matplotlib

## Run the Application

streamlit run stream.py

Note: Update the dataset file path in the Python files to match your local setup before running.

## Author
Job Recommendation System Project
