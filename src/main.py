import streamlit as st
import numpy as np
import pickle
import tensorflow as tf
import os

# --- CRITICAL FIX FOR KERAS 3 VS 2 ---
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tf_keras
from tensorflow.keras.preprocessing.sequence import pad_sequences # type: ignore
from transformers import DistilBertTokenizer, TFDistilBertForSequenceClassification
from transformers import BertTokenizer, TFBertForSequenceClassification

# Page Config
st.set_page_config(page_title="BG3 Sentiment Analysis", page_icon="🎲", layout="wide")

# Title
st.title("🎲 Baldur's Gate 3 Review Classification")
st.markdown("Enter a Steam review below to see if the sentiment is **Positive** or **Negative**.")

# --- LOAD MODELS (Cached for Speed) ---

@st.cache_resource
def load_lstm_resources():
    # Load Tokenizer
    with open('./model/tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    # Load Model (using tf_keras to be safe)
    model = tf.keras.models.load_model('./model/lstm_model.h5')
    return tokenizer, model

@st.cache_resource
def load_distilbert_resources():
    tokenizer = DistilBertTokenizer.from_pretrained('./model/model_distilbert_finetuned')
    model = TFDistilBertForSequenceClassification.from_pretrained('./model/model_distilbert_finetuned')
    return tokenizer, model

@st.cache_resource
def load_bert_resources():
    tokenizer = BertTokenizer.from_pretrained('./model/model_bert_finetuned')
    model = TFBertForSequenceClassification.from_pretrained('./model/model_bert_finetuned')
    return tokenizer, model

# --- SIDEBAR ---
st.sidebar.header("Model Configuration")
model_option = st.sidebar.selectbox(
    "Choose a Model for Prediction:",
    ("Neural Network (LSTM)", "DistilBERT (Transfer Learning)", "BERT Base (Transfer Learning)")
)

# --- MAIN INTERFACE ---

user_input = st.text_area("Review Text:", height=150, placeholder="e.g., This game is a masterpiece, I love Astarion!")

if st.button("Analyze Sentiment"):
    if not user_input.strip():
        st.warning("Please enter some text first!")
    else:
        with st.spinner(f"Analyzing using {model_option}..."):
            try:
                prediction_score = 0.0
                
                # --- LOGIC FOR LSTM ---
                if model_option == "Neural Network (LSTM)":
                    tokenizer, model = load_lstm_resources()
                    # Preprocess
                    seq = tokenizer.texts_to_sequences([user_input])
                    padded = pad_sequences(seq, maxlen=150) # Must match training length
                    # Predict
                    prediction_score = model.predict(padded)[0][0]

                # --- LOGIC FOR DISTILBERT ---
                elif model_option == "DistilBERT (Transfer Learning)":
                    tokenizer, model = load_distilbert_resources()
                    # Preprocess
                    inputs = tokenizer(
                        user_input, 
                        return_tensors="tf", 
                        padding="max_length", 
                        truncation=True, 
                        max_length=128
                    )
                    # Predict (returns logits)
                    logits = model(inputs).logits
                    prediction_score = tf.nn.sigmoid(logits).numpy()[0][0]

                # --- LOGIC FOR BERT ---
                elif model_option == "BERT Base (Transfer Learning)":
                    tokenizer, model = load_bert_resources()
                    # Preprocess
                    inputs = tokenizer(
                        user_input, 
                        return_tensors="tf", 
                        padding="max_length", 
                        truncation=True, 
                        max_length=128
                    )
                    # Predict
                    logits = model(inputs).logits
                    prediction_score = tf.nn.sigmoid(logits).numpy()[0][0]

                # --- DISPLAY RESULT ---
                st.divider()
                
                # Determine Label (Threshold 0.5)
                sentiment = "POSITIVE" if prediction_score > 0.5 else "NEGATIVE"
                color = "green" if sentiment == "POSITIVE" else "red"
                emoji = "👍" if sentiment == "POSITIVE" else "👎"
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"### Sentiment: :{color}[{sentiment}] {emoji}")
                
                with col2:
                    st.metric(label="Confidence Score", value=f"{prediction_score:.4f}")
                    st.progress(float(prediction_score))
                
                # Fun BG3 flavor text
                if sentiment == "POSITIVE":
                    st.caption("*The Absolute is pleased with this review.*")
                else:
                    st.caption("*Karlach disapproves.*")

            except Exception as e:
                st.error(f"An error occurred: {e}")