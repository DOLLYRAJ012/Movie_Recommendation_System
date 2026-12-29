# 🎬 Movie Recommendation System

A Python-based Movie Recommendation System that helps users discover movies similar to their interests. This project uses **Content-Based Filtering and TF-IDF (Term Frequency–Inverse Document Frequency)** to analyze movie information and identify similar movies.

The system processes movie metadata and generates recommendations based on content similarity.

---

## 📌 Project Overview

Finding movies that match personal interests can be difficult when thousands of movies are available.

The objective of this project is to build a recommendation system that suggests similar movies based on their content.

The system uses text-based movie features to calculate similarity and recommend relevant movies.

## 🎯 Project Objectives

- Build a content-based movie recommendation system.
- Explore and analyze movie metadata.
- Perform data preprocessing and cleaning.
- Apply TF-IDF for text feature extraction.
- Calculate similarity between movies.
- Generate movie recommendations based on similarity scores.

## ✨ Features

- Movie dataset processing and analysis.
- Text preprocessing and feature extraction.
- TF-IDF vectorization.
- Content-based filtering.
- Similarity-based movie recommendations.
- Reusable model components saved using Pickle.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and TF-IDF |
| TF-IDF | Text feature extraction |
| Cosine Similarity | Movie similarity calculation |
| Jupyter Notebook | Development and experimentation |
| Pickle | Saving processed data and models |
| Git & GitHub | Version control and project hosting |

## 🧠 Recommendation Approach

This project uses **Content-Based Filtering**.

Content-Based Filtering recommends movies by comparing their content and identifying movies with similar features.

### How It Works

1. Load the movie dataset.
2. Explore and preprocess movie information.
3. Extract relevant textual features.
4. Convert text into numerical vectors using TF-IDF.
5. Calculate similarity between movie vectors.
6. Identify movies with the highest similarity scores.
7. Display recommended movies.

### TF-IDF

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It converts textual information into numerical values based on the importance of words.

### Cosine Similarity

Cosine Similarity measures how similar two movie feature vectors are.

A higher similarity score indicates that two movies have more similar content.

## 📂 Project Structure

```text
Movie_recommendation/
│
├── first.ipynb
│
├── movies_metadata.csv
│
├── df.pkl
│
├── indices.pkl
│
├── tfidf.pkl
│
└── tfidf_matrix.pkl
```

## 📊 Dataset

**Dataset:** Movies Metadata Dataset

The project uses movie metadata for processing and generating recommendations.

The dataset contains movie-related information used to identify similarities between movies.

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/DOLLYRAJ012/Movie_recommendation.git
```

### 2. Navigate to the Project Folder

```bash
cd Movie_recommendation
```

### 3. Install Required Libraries

```bash
pip install pandas numpy scikit-learn jupyter notebook
```

### 4. Open Jupyter Notebook

```bash
jupyter notebook
```

### 5. Run the Project

Open `first.ipynb` and execute the notebook cells in sequence.

## 📈 Output

The recommendation system identifies movies with similar content and generates movie suggestions based on similarity scores.

**Expected workflow:**

```text
Movie Dataset
      |
      v
Data Preprocessing
      |
      v
Text Feature Extraction
      |
      v
TF-IDF Vectorization
      |
      v
Similarity Calculation
      |
      v
Movie Recommendations
```

The final output consists of movies recommended according to their content similarity.

## 💡 Key Learnings

Through this project, I gained practical experience in:

- Data preprocessing and cleaning.
- Working with real-world datasets.
- Natural Language Processing fundamentals.
- TF-IDF feature extraction.
- Content-Based Recommendation Systems.
- Similarity calculations.
- Saving and loading machine learning components.
- Developing projects using Python and Jupyter Notebook.

## 🚀 Future Improvements

- Develop an interactive web application using Streamlit.
- Add movie posters and descriptions.
- Improve recommendations using additional movie features.
- Explore collaborative filtering.
- Deploy the recommendation system online.

## 👩‍💻 Author

**Dolly Raj**

Aspiring Data Analyst | Python | Data Science | Machine Learning

- GitHub: [DOLLYRAJ012](https://github.com/DOLLYRAJ012)
- Project Repository: [Movie Recommendation System](https://github.com/DOLLYRAJ012/Movie_recommendation)

---

⭐ If you find this project interesting, feel free to explore the repository!
