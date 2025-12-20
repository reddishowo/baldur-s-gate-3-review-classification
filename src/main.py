import streamlit as st
import numpy as np
import pickle
import os

# --- ADDITIONAL IMPORTS FOR PYTORCH ---
import torch
import torch.nn as nn
import re

# 1. Set Envars before importing any tensor libraries
os.environ["TF_USE_LEGACY_KERAS"] = "1"

# 2. Import the legacy keras specifically
import tf_keras
import tensorflow as tf

# 3. Use tf_keras for preprocessing to match the model's expectation
from tf_keras.preprocessing.sequence import pad_sequences

from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers import TFDistilBertForSequenceClassification, TFBertForSequenceClassification

# Page Config
st.set_page_config(page_title="BG3 Sentiment Analysis", page_icon="🎲", layout="wide")

# Title
st.title("🎲 Baldur's Gate 3 Review Classification")
st.markdown("Enter a Steam review below to see if the sentiment is **Positive** or **Negative**.")

# ==========================================
# [NEW] PYTORCH ARCHITECTURE DEFINITION
# ==========================================
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, dropout):
        super(LSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers, 
                            bidirectional=False, dropout=dropout, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, text):
        embedded = self.embedding(text)
        output, (hidden, cell) = self.lstm(embedded)
        final_hidden = self.dropout(hidden[-1])
        return self.sigmoid(self.fc(final_hidden))

# --- LOAD MODELS (Cached for Speed) ---

@st.cache_resource
def load_lstm_resources():
    with open('./model/tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)

    model = tf_keras.models.load_model(
        './model/lstm_model.h5',
        compile=False
    )

    return tokenizer, model


@st.cache_resource
def load_pytorch_resources():
    # [NEW] Load Manual Vocab for PyTorch
    with open('./model/pytorch_vocab.pkl', 'rb') as f:
        vocab = pickle.load(f)
    
    # Init Model (Hyperparams must match training exactly)
    VOCAB_SIZE = len(vocab) + 1
    model = LSTMClassifier(VOCAB_SIZE, 100, 100, 1, 1, 0.2)
    
    # Load Weights (Safe for CPU deployment)
    model.load_state_dict(torch.load('./model/pytorch_lstm_model.pth', map_location=torch.device('cpu')))
    model.eval()
    return vocab, model

@st.cache_resource
def load_distilbert_resources():
    tokenizer = AutoTokenizer.from_pretrained('./model/model_distilbert_finetuned')
    model = TFDistilBertForSequenceClassification.from_pretrained(
        './model/model_distilbert_finetuned'
    )
    return tokenizer, model

@st.cache_resource
def load_bert_resources():
    tokenizer = AutoTokenizer.from_pretrained('./model/model_bert_finetuned')
    model = TFBertForSequenceClassification.from_pretrained(
        './model/model_bert_finetuned'
    )
    return tokenizer, model

# --- SIDEBAR ---
st.sidebar.header("Model Configuration")
model_option = st.sidebar.selectbox(
    "Choose a Model for Prediction:",
    (
        "Neural Network (LSTM - TensorFlow)", 
        "Neural Network (LSTM - PyTorch)", 
        "DistilBERT (Transfer Learning)", 
        "BERT Base (Transfer Learning)"
    )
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
                
                # --- LOGIC FOR LSTM (TENSORFLOW) ---
                if model_option == "Neural Network (LSTM - TensorFlow)":
                    st.warning(
                            "⚠️ The TensorFlow LSTM model is currently experiencing compatibility issues "
                            "and may not work as expected. Please consider using the PyTorch LSTM or "
                            "BERT-based models instead."
                        )
                    tokenizer, model = load_lstm_resources()
                    # Preprocess
                    seq = tokenizer.texts_to_sequences([user_input])
                    padded = pad_sequences(seq, maxlen=150) # Must match training length
                    # Predict
                    prediction_score = model.predict(padded)[0][0]

                # --- LOGIC FOR LSTM (PYTORCH) ---
                elif model_option == "Neural Network (LSTM - PyTorch)":
                    vocab, model = load_pytorch_resources()
                    
                    # 1. Manual Tokenization
                    text_clean = re.sub(r'[^a-zA-Z\s]', '', user_input.lower())
                    tokens = text_clean.split()
                    
                    # 2. Convert to IDs
                    token_ids = [vocab.get(t, vocab.get('<UNK>', 0)) for t in tokens]
                    
                    # 3. Padding (Manual list manipulation)
                    max_len = 150
                    if len(token_ids) < max_len:
                        token_ids = token_ids + [0] * (max_len - len(token_ids))
                    else:
                        token_ids = token_ids[:max_len]
                        
                    # 4. Predict
                    tensor_input = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0)
                    with torch.no_grad():
                        prediction_score = model(tensor_input).item()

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