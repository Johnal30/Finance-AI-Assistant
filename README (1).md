
# Finance AI Assistant

## Project Overview

The Finance AI Assistant is an AI-powered application
designed to analyze financial news articles.

The application uses machine learning and natural
language processing to classify sentiment, summarize
financial news, extract important keywords, and answer
questions about submitted articles.

## Problem Statement

Financial news articles contain large amounts of
information. Reading and understanding these articles
can take time.

This project explores how AI can help organize and
analyze financial news more efficiently.

## Features

- Financial sentiment classification
- AI-generated article summaries
- Financial keyword extraction
- Question answering about financial articles
- Interactive Gradio user interface

## Technologies Used

- Python
- Google Colab
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Hugging Face Transformers
- DistilBART
- MiniLM
- Gradio

## Project Structure

```text
Finance-AI-Assistant/
├── app.py
├── Finance_AI_Assistant_Final_Project.ipynb
├── requirements.txt
├── README.md
├── .gitignore
├── dataset/
├── models/
└── outputs/
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the application using:

```bash
python app.py
```

The application loads its saved sentiment model
and pretrained Hugging Face models.

## Dataset

The project uses a small educational financial news
dataset containing positive, negative, and neutral
sentiment examples.

The dataset is synthetic and is intended for
demonstration purposes.

## Model Evaluation

The sentiment model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

The dataset is small, so the evaluation results
should be considered preliminary.

## Limitations

The sentiment model was trained using only 45
synthetic examples. Its predictions are not
validated for real-world financial news.

AI-generated summaries and answers may contain
errors and should be checked against original
articles.

This application is an educational project and
does not provide financial or investment advice.

## Future Improvements

- Expand the training dataset with real labeled
  financial news.
- Improve sentiment classification.
- Add additional languages.
- Improve summary quality.
- Expand question-answering capabilities.

## Author

AI Final Project
