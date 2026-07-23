# Project-7
# Disaster Tweet Classification using Natural Language Processing and Machine Learning

> An end-to-end Natural Language Processing (NLP) project that automatically classifies tweets as **Disaster** or **Non-Disaster** using Machine Learning. The project covers data preprocessing, exploratory data analysis, feature engineering, TF-IDF vectorization, model building, hyperparameter tuning, and deployment using Streamlit.

---

# Project Overview

Social media platforms such as Twitter provide real-time information during disasters. However, not every tweet containing words like *fire*, *earthquake*, or *storm* refers to an actual disaster.

This project develops an intelligent Machine Learning model that automatically classifies tweets into:

- Disaster Tweet
- Non-Disaster Tweet

The solution helps identify relevant disaster-related information for emergency response and decision-making.

---

# Project Objectives

- Perform data understanding and exploratory data analysis.
- Clean and preprocess tweet text.
- Generate additional text-based features.
- Convert text into numerical vectors using TF-IDF.
- Train and compare multiple Machine Learning models.
- Perform Hyperparameter Tuning.
- Deploy the best-performing model using Streamlit.

---

# Dataset Information

**Dataset Source:** Kaggle – Natural Language Processing with Disaster Tweets

| Feature | Description |
|----------|-------------|
| id | Unique Tweet ID |
| keyword | Disaster-related keyword |
| location | Tweet location |
| text | Tweet content |
| target | 0 = Non-Disaster Tweet, 1 = Disaster Tweet |

---

# Technologies Used

### Programming Language
- Python

### Libraries
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- WordCloud
- Scikit-learn
- Joblib
- Streamlit

---

# Project Workflow

```text
Dataset Collection
        │
        ▼
Data Understanding
        │
        ▼
Data Cleaning
        │
        ▼
Text Preprocessing
        │
        ▼
Feature Engineering
        │
        ▼
TF-IDF Vectorization
        │
        ▼
Train-Test Split
        │
        ▼
Machine Learning Models
        │
        ▼
Model Evaluation
        │
        ▼
Model Comparison
        │
        ▼
Hyperparameter Tuning
        │
        ▼
Save Best Model
        │
        ▼
Streamlit Deployment
```

---

# Exploratory Data Analysis

## Target Distribution

<img width="700" height="400" alt="Target distribution" src="https://github.com/user-attachments/assets/1fba3498-2701-4581-861b-22297ea5fa85" />

**Observation**

- The dataset contains both disaster and non-disaster tweets.
- The classes are moderately balanced.

---

## Tweet Length Distribution

<img width="700" height="400" alt="TweetLength_distribution" src="https://github.com/user-attachments/assets/caeb75ec-d48e-4fbe-a137-d65a4329005c" />

**Observation**

- Most tweets contain a moderate number of characters.

---

## Word Count Distribution

<img width="700" height="400" alt="WordCount_Distribution" src="https://github.com/user-attachments/assets/155a9410-6206-4b96-9220-eaa30233962b" />

**Observation**

- Most tweets contain a moderate number of words.

---

## Top 20 Frequent Words

<img width="700" height="400" alt="Top20_frequentwords" src="https://github.com/user-attachments/assets/2ebb6640-dbd0-4cbe-95a1-79d6aabcd37e" />

**Observation**

- Frequently occurring words are closely related to disasters and emergency situations.

---

## Word Cloud

<img width="700" height="400" alt="WordCloud" src="https://github.com/user-attachments/assets/68bf174e-f316-4288-a831-41d8002afda7" />

**Observation**

- The Word Cloud highlights the most frequently occurring words after preprocessing.

---

# Text Preprocessing

The following Natural Language Processing (NLP) techniques were applied:

- Convert text to lowercase
- Remove URLs
- Remove HTML tags
- Remove punctuation
- Remove numbers
- Remove emojis
- Tokenization
- Stopword Removal
- Lemmatization
- Convert tokens back to text
---

# Feature Engineering

Two additional numerical features were created:

| Feature | Description |
|----------|-------------|
| Tweet_Length | Number of characters in each tweet |
| Word_Count | Number of words in each tweet |

---

# TF-IDF Vectorization

The cleaned tweets were converted into numerical vectors using **Term Frequency–Inverse Document Frequency (TF-IDF)**.

### Benefits

- Converts text into numerical features.
- Assigns higher importance to informative words.
- Reduces the influence of common words.
- Improves text classification performance.

---

# Machine Learning Models

The following classification algorithms were trained and evaluated:

- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (Linear SVC)
- Random Forest Classifier

---

# Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|--------|---------:|----------:|-------:|---------:|
| Logistic Regression | **0.80** | **0.84** | **0.67** | **0.75** |
| Multinomial Naive Bayes | **0.80** | **0.87** | **0.64** | **0.74** |
| Linear SVM | **0.76** | **0.75** | **0.67** | **0.71** |
| Random Forest | **0.78** | **0.79** | **0.68** | **0.73** |

---

# Model Comparison

<img width="700" height="400" alt="AccuracyComparison" src="https://github.com/user-attachments/assets/5b3e56dd-4c70-43a3-9e04-9a8d98f3d65d" />

**Observation**

- Logistic Regression achieved the best overall performance.
- It provided the best balance between Accuracy, Precision, Recall, and F1-Score.

---

# Best Model

### Logistic Regression

**Performance**

- Accuracy : **80%**
- Precision : **84%**
- Recall : **67%**
- F1-Score : **75%**

### Why Logistic Regression?

- Highest overall performance
- Excellent performance with TF-IDF features
- Computationally efficient
- Balanced Precision and Recall
- Selected for deployment

---

# Hyperparameter Tuning

The best-performing Logistic Regression model was optimized using **GridSearchCV**.

### Parameter Grid

```python
{
    "C":[0.01,0.1,1,10,100],
    "solver":["liblinear","lbfgs"]
}
```

### Scoring Metric

- F1-Score

---

# Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

## Confusion Matrix

<img width="700" height="400" alt="Confusion_tuned LR" src="https://github.com/user-attachments/assets/65cfcf54-e889-4522-bde1-651b02f8a4e9" />

---

# Streamlit Deployment

The trained Logistic Regression model was deployed using **Streamlit**.

### Application Features

- User-friendly interface
- Real-time tweet classification
- Automatic text preprocessing
- TF-IDF Vectorization
- Instant prediction

## Streamlit Home Page

<img width="700" height="400" alt="streamlitHome" src="https://github.com/user-attachments/assets/f8acb828-d16e-4365-8979-f1207a6f6369" />

## Prediction Result

<img width="700" height="400" alt="Disater_Streamlit" src="https://github.com/user-attachments/assets/695fc4f8-fd28-49df-90ae-8da273081c75" />

<img width="700" height="400" alt="Non-Disater_Streamlit" src="https://github.com/user-attachments/assets/52f3f76e-c224-401f-8344-78085d1ee178" />

---

# Business Applications

- Disaster Management Authorities
- Emergency Response Teams
- Government Agencies
- News Organizations
- NGOs
- Social Media Monitoring Platforms

---

# Future Scope

- LSTM-based Deep Learning
- BERT-based Transformer Models
- Twitter/X API Integration
- Multilingual Tweet Classification
- Cloud Deployment
- Explainable AI (XAI)

---

# Project Structure

```text
Disaster-Tweet-Classification/
│
├── data/
├── images/
├── models/
├── notebook/
├── tweet_app.py
├── requirements.txt
├── README.md
└── LICENSE
```

---

# Run the Application

```bash
streamlit run tweet_app.py
```

---

# Author

**Ajay Kumar Sahu**

**Data Science Intern**

### Technical Skills

- Python
- Machine Learning
- Natural Language Processing (NLP)
- Scikit-learn
- Streamlit
- SQL
- Git & GitHub

---

## ⭐ If you found this project helpful, please consider giving this repository a Star!
