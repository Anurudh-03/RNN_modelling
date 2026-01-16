import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences


st.set_page_config(page_title="IMDB Sentiment Analysis", layout="centered")

st.title("🎬 IMDB Movie Review Sentiment Analysis")
st.write("LSTM-based Sentiment Classification")


def load_lstm_model():
    return load_model("simple_rnn_imdb.h5")

model = load_lstm_model()


word_index = imdb.get_word_index()


reverse_word_index = {value: key for key, value in word_index.items()}


maxlen = 200
max_features = 1000


user_review = st.text_area("✍️ Enter your movie review here:")


def preprocess_review(review):
    review = review.lower().split()
    encoded_review = []

    for word in review:
        index = word_index.get(word)
        if index is not None and index < max_features:
            encoded_review.append(index)

    padded_review = pad_sequences(
        [encoded_review],
        maxlen=maxlen
    )

    return padded_review


 
if st.button("🔍 Predict Sentiment"):
    if user_review.strip() == "":
        st.warning("Please enter a review.")
    else:
        processed_review = preprocess_review(user_review)
        prediction = model.predict(processed_review)

        score = prediction[0][0]

        if score >= 0.5:
            st.success(f"✅ Positive Review (Score: {score:.2f})")
        else:
            st.error(f"❌ Negative Review (Score: {score:.2f})")


            

#The movie was amazing. The acting was excellent and the story was very engaging.