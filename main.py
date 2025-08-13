# Step 1: Import Libraries and Load  the Model
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model

## Mapping of words index bacl to words (for understanding)
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

model = load_model('simple_rnn_imdb.h5')

# Step 2: Helper functions
def decoded_review(encoded_review):
    decoded_review = ' '.join([reverse_word_index.get(i-3, '?') for i in encoded_review])
    return decoded_review

# Function to preprocess user input
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2)+3 for word in words]
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review

## Step 3: Create a prediction function
def predict_sent(review):
    preprocessed_text = preprocess_text(review)

    prediction = model.predict(preprocessed_text)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

    return sentiment, prediction[0][0]   

import streamlit as st
## Streamlit app
st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative')

# User Input
user_input = st.text_area('Movie review')

if st.button('Classify'):
    sentiment, prediction = predict_sent(user_input)

    # Display the result
    st.write(f"Sentiment: {sentiment}")
    st.write(f"Prediction Score: {prediction}")
else:
    st.write('Please enter a movie review.')