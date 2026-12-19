# Anime Recommendation System

A content-based Anime Recommendation System built using Python, Machine Learning and Streamlit.

## Features

- Select an anime from the available dataset.
- Get recommendations for similar anime.
- Filter recommendations using a minimum rating.
- View recommendations through an interactive Streamlit interface.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- SciPy
- Joblib
- Jupyter Notebook

## Project Structure

```text
anime_prediction/
│
├── app.py
├── anime_recommendation.ipynb
├── requirements.txt
├── background.png
├── README.md
├── .gitignore
│
└── data/
    ├── anime_cleaned.csv
    ├── anime_index.pkl
    ├── anime_matrix.pkl
    └── knn_model.pkl
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/jennie-2706/anime-recommendation-system.git
```

2. Navigate to the project folder:

```bash
cd anime-recommendation-system
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## How It Works

The application uses a K-Nearest Neighbors (KNN) model to identify similar anime and generate recommendations based on the selected anime.

## Author

GitHub: [jennie-2706](https://github.com/jennie-2706)