# 🎬 Movie Recommendation System

A Content-Based Movie Recommendation System using Python, NLP, TF-IDF and Cosine Similarity.

🚀 **Live Demo:** [Click Here to Try the Movie Recommendation System](https://movierecommendationsystem-ug84d74rxcc2ucxiwexbch.streamlit.app/)

Explore the application and discover movies based on your interests!
---

## 📌 Project Overview

The **Movie Recommendation System** is a Machine Learning project that recommends movies based on their content and similarities.

It uses movie information such as genres, overview, and taglines to identify movies with similar characteristics.

The system applies **Content-Based Filtering**, **Natural Language Processing (NLP)**, **TF-IDF Vectorization**, and **Cosine Similarity** to generate personalized movie recommendations.

The main objective is to help users discover movies similar to the movies they already enjoy.

---

## 🎯 Project Objectives

- Build a Content-Based Movie Recommendation System.
- Analyze and preprocess movie metadata.
- Handle missing values and duplicate records.
- Extract meaningful information from movie descriptions.
- Apply NLP techniques for text preprocessing.
- Convert text data into numerical features using TF-IDF.
- Calculate similarity between movies using Cosine Similarity.
- Recommend similar movies based on user input.
- Save trained components using Pickle for future use.

---

## ✨ Key Features

- Movie dataset loading and exploration.
- Data cleaning and preprocessing.
- Missing value handling.
- Duplicate record removal.
- Genre extraction from structured data.
- Text preprocessing using NLTK.
- Lowercase conversion and punctuation removal.
- Stopword removal.
- Lemmatization.
- TF-IDF feature extraction.
- Cosine Similarity calculation.
- Top-N movie recommendations.
- Saved machine learning components using Pickle.

---

## 🛠️ Technologies Used

| Technology        | Purpose                          |
| ----------------- | -------------------------------- |
| Python            | Programming language             |
| Pandas            | Data manipulation and analysis   |
| NumPy             | Numerical operations             |
| Matplotlib        | Data visualization               |
| Seaborn           | Statistical visualization        |
| Scikit-learn      | Machine Learning                 |
| NLTK              | Natural Language Processing      |
| TF-IDF            | Text feature extraction          |
| Cosine Similarity | Measuring movie similarity       |
| Jupyter Notebook  | Development environment          |
| Pickle            | Saving processed data and models |
| Git & GitHub      | Version control and hosting      |

---

## 📂 Project Structure

```text
Movie_Recommendation_System/
│
├── app.py
├── movie_recommendation.ipynb
├── movies_metadata.csv
├── similarity.pkl
├── movie_list.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

### File Description

| File                         | Description                                                |
| ---------------------------- | ---------------------------------------------------------- |
| `movie_recommendation.ipynb` | Main Jupyter Notebook containing the complete project code |
| `movies_metadata.csv`        | Original movie dataset                                     |
| `df.pkl`                     | Stores the processed movie DataFrame                       |
| `indices.pkl`                | Stores movie title and index mapping                       |
| `tfidf.pkl`                  | Stores the fitted TF-IDF vectorizer                        |
| `tfidf_matrix.pkl`           | Stores the TF-IDF feature matrix                           |
| `README.md`                  | Project documentation                                      |

---

## 📊 Dataset Information

**Dataset:** Movies Metadata Dataset

The project uses movie metadata containing information about different movies.

### Dataset Features

Some important columns include:

- `title` – Movie name.
- `overview` – Movie description or storyline.
- `genres` – Movie categories.
- `tagline` – Short movie description.
- `vote_average` – Average movie rating.
- `popularity` – Movie popularity.
- `release_date` – Movie release date.
- `budget` – Movie production budget.
- `revenue` – Movie revenue.

### Dataset Overview

According to the notebook:

| Description                     |  Value |
| ------------------------------- | -----: |
| Total Records (Initial)         | 45,466 |
| Total Columns                   |     24 |
| Records After Duplicate Removal | 45,447 |
| Duplicate Records Removed       |     19 |

The dataset was inspected using Pandas to understand its structure, data types, missing values, and duplicate records.

---

## 🔄 Project Workflow

The recommendation system follows these steps:

```text
        Movie Dataset
              |
              ▼
      Data Exploration
              |
              ▼
      Data Preprocessing
              |
              ▼
       Feature Selection
              |
              ▼
       Text Processing
              |
              ▼
       NLP Techniques
              |
              ▼
       TF-IDF Vectorization
              |
              ▼
       Cosine Similarity
              |
              ▼
      Similarity Ranking
              |
              ▼
      Movie Recommendations
```

---

## 🧠 Methodology

### 1. Data Loading and Exploration

The movie dataset is loaded using Pandas.

Data exploration includes:

- Checking dataset dimensions.
- Understanding column names.
- Checking data types.
- Identifying missing values.
- Removing duplicate records.

### 2. Data Preprocessing

The dataset is cleaned to prepare it for recommendation.

Important preprocessing steps:

- Removing duplicate records.
- Handling missing values.
- Selecting useful movie features.
- Extracting genre names.
- Combining relevant text information.

### 3. Natural Language Processing (NLP)

NLP is used to clean and prepare movie-related text.

The following techniques are applied:

- Lowercase Conversion: Converts text into lowercase.
- Tokenization: Splits text into individual words.
- Punctuation Removal: Removes unnecessary symbols.
- Stopword Removal: Removes common words such as "the", "is", and "a".
- Lemmatization: Converts words into their base form.

NLTK is used for text preprocessing.

### 4. TF-IDF Vectorization

TF-IDF stands for **Term Frequency–Inverse Document Frequency**.

It converts textual information into numerical vectors.

It identifies important words in movie descriptions and gives them numerical importance.

The project uses:

```python
TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    stop_words='english'
)
```

The generated TF-IDF matrix contains:

- 45,447 movie records.
- 50,000 maximum features.
- 1,554,732 stored non-zero elements.

### 5. Cosine Similarity

Cosine Similarity measures the similarity between two movie vectors.

It compares movie content and calculates how similar two movies are.

A higher similarity score indicates more similar movie content.

The project uses:

```python
from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(
    tfidf_matrix[idx],
    tfidf_matrix
)
```

### 6. Movie Recommendation

The recommendation function accepts a movie title and the number of recommendations required.

```python
def recommend(title, n=10):

    if title not in indices:
        return ['Movie not found']

    idx = indices[title]

    sim_score = cosine_similarity(
        tfidf_matrix[idx],
        tfidf_matrix
    ).flatten()

    similar_idx = sim_score.argsort()[::-1][1:n+1]

    return df['title'].iloc[similar_idx]
```

The function:

1. Accepts a movie title.
2. Finds its corresponding index.
3. Calculates similarity with other movies.
4. Sorts movies by similarity.
5. Returns the top recommended movies.

---

## 📈 Actual Project Output

The following output is taken from the executed Jupyter Notebook.

### Example: Movie Recommendation

**Input:**

```python
recommend('Avatar', 5)
```

**Output:**

```text
26547                                  Avatar 2
36003    The Flash 2 - Revenge of the Trickster
20372                                    Désiré
43983                       Nightmare City 2035
28403                    France société anonyme

Name: title, dtype: object
```

The system successfully returns five movie recommendations for the input movie `Avatar`.

**Note:** Recommendations are based on content similarity, not personal user ratings.

---

## 💾 Model Saving

The processed data and machine learning components are saved using Pickle.

```python
import pickle

pickle.dump(
    tfidf_matrix,
    open('tfidf_matrix.pkl', 'wb')
)

pickle.dump(
    indices,
    open('indices.pkl', 'wb')
)

df.to_pickle('df.pkl')

pickle.dump(
    tfidf,
    open('tfidf.pkl', 'wb')
)
```

These files allow the processed components to be reused without repeating the entire preprocessing and vectorization process.

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/DOLLYRAJ012/Movie_Recommendation_System.git
```

### 2. Navigate to the Project Directory

```bash
cd Movie_Recommendation_System
```

### 3. Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk jupyter
```

### 4. Download NLTK Resources

```python
import nltk

nltk.download('stopwords')
nltk.download('wordnet')
```

### 5. Start Jupyter Notebook

```bash
jupyter notebook
```

### 6. Run the Project

Open:

```text
movie_recommendation.ipynb
```

Execute all notebook cells in sequence to explore the dataset and generate movie recommendations.

---

## 💡 Key Learnings

Through this project, I gained practical experience in:

- Python programming.
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Natural Language Processing.
- Text preprocessing techniques.
- TF-IDF Vectorization.
- Cosine Similarity.
- Content-Based Recommendation Systems.
- Machine Learning fundamentals.
- Saving and loading models using Pickle.
- Working with real-world datasets.

---

## 🚀 Future Improvements

- Develop an interactive web application using Streamlit.
- Display movie posters and descriptions.
- Add movie ratings and additional filtering options.
- Improve recommendation quality using additional features.
- Explore Collaborative Filtering.
- Deploy the recommendation system online.

---

## 👩‍💻 Author

**Dolly Raj**

Aspiring Data Analyst | Python | Data Analytics | Machine Learning

- GitHub: [https://github.com/DOLLYRAJ012](https://github.com/DOLLYRAJ012)
- Project: [https://github.com/DOLLYRAJ012/Movie_Recommendation_System](https://github.com/DOLLYRAJ012/Movie_Recommendation_System)

---

## ⭐ Support

If you find this project interesting, please consider giving it a ⭐ on GitHub!

Thank you for visiting my project!
