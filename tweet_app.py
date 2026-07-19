# Disaster tweet classification using Logistic Regression
# =======================================================

# Import libraries
import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")

# Load saved model and TF-IDF vectorizer
model=joblib.load("best_logistic_regression_model.pkl")
tfidf=joblib.load("tfidf_vectorizer.pkl")

# Initialize stopwords and lemmatizer
stop_words=set(stopwords.words("english"))
lemmatizer=WordNetLemmatizer()

# Text preprocessing function
def preprocess_text(text):
    text=text.lower() # Convert to lowercase
    text=re.sub(r"http\S+|www\S+|https\S+","",text) # Remove URLs
    text=re.sub(r"<.*?>","",text) # Remove HTML tags
    text=text.translate(str.maketrans("","",string.punctuation)) # Remove punctuation
    text=re.sub(r"\d+","",text) # Remove numbers
    emoji_pattern=re.compile("["u"\U0001F600-\U0001F64F" # Emoticons
                             u"\U0001F300-\U0001F5FF" # Symbols & pictographs
                             u"\U0001F680-\U0001F6FF" # Transport & symbols
                             u"\U0001F1E0-\U0001F1FF" # Flags(Country flags)
                             "]+",flags=re.UNICODE,)
    text=emoji_pattern.sub("",text) # Remove emojis
    words=text.split() # Tokenization
    words=[word for word in words if word.lower() not in stop_words] # Remove stopwords
    words=[lemmatizer.lemmatize(str(word)) for word in words] # Lemmatization
    text=" ".join(words) # Join words
    return text

# Streamlit User Interface
st.title("Disaster Tweet Classification")
st.write("Predict whether a tweet is related to disaster or not using Machine Learning.")
tweet=st.text_area("Enter Tweet")

# Prediction
if st.button("Predict"):
    if tweet.strip()=="":
        st.warning("Please enter a tweet")
    else:
        clean_text=preprocess_text(tweet) # Preprocess text
        vector=tfidf.transform([clean_text]) # TF-IDF transformation
        prediction=model.predict(vector)[0] # Prediction

        if prediction==1:
            st.success("Disaster Tweet")
        else:
            st.success("Non-Disaster Tweet")