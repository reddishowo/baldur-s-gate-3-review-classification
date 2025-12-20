import streamlit as st
import numpy as np
import pickle
import os
import torch
import torch.nn as nn

# 1. Set Envars before importing any tensor libraries
os.environ["TF_USE_LEGACY_KERAS"] = "1"

# 2. Import the legacy keras specifically
import tf_keras
import tensorflow as tf

# 3. Use tf_keras for preprocessing
from tf_keras.preprocessing.sequence import pad_sequences

from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers import TFDistilBertForSequenceClassification, TFBertForSequenceClassification

# Page Config
st.set_page_config(page_title="BG3 Sentiment Analysis", page_icon="🎲", layout="wide")

# Title
st.title("🎲 Baldur's Gate 3 Review Classification")
st.markdown("Enter a Steam review below to see if the sentiment is **Positive** or **Negative**.")

# ==========================================
# PYTORCH ARCHITECTURE DEFINITION
# ==========================================
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, dropout):
        super(LSTMClassifier, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, 
                            hidden_dim, 
                            batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, text):
        embedded = self.embedding(text)
        output, (hidden, cell) = self.lstm(embedded)
        # Use the hidden state of the last time step
        final_hidden = hidden[-1] 
        final_hidden = self.dropout(final_hidden)
        return self.sigmoid(self.fc(final_hidden))

# --- LOAD RESOURCES ---

@st.cache_resource
def load_tokenizer():
    with open('./model/tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return tokenizer

@st.cache_resource
def load_tf_model():
    model = tf_keras.models.load_model('./model/lstm_model_tf.keras')
    return model

@st.cache_resource
def load_pytorch_model():
    # Hyperparams must match training exactly
    VOCAB_SIZE = 20000 
    EMBEDDING_DIM = 100
    HIDDEN_DIM = 100
    OUTPUT_DIM = 1
    DROPOUT = 0.2
    
    model = LSTMClassifier(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, OUTPUT_DIM, DROPOUT)
    
    # Load Weights (Map to CPU for inference)
    model.load_state_dict(torch.load('./model/pytorch_lstm_model.pth', map_location=torch.device('cpu')))
    model.eval()
    return model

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
                    st.error("🚫 **Model Unavailable**: The TensorFlow LSTM model is currently down for maintenance due to a technical bug.")
                    st.info("💡 **Recommendation**: Please switch to the **LSTM - PyTorch** model or one of the **BERT** models from the sidebar to continue.")
                    st.stop() # This halts execution here. Nothing below run

                # --- LOGIC FOR LSTM (PYTORCH) ---
                elif model_option == "Neural Network (LSTM - PyTorch)":
                    tokenizer = load_tokenizer() 
                    model = load_pytorch_model()
                    
                    # 1. Tokenize (Using Keras Tokenizer)
                    seq = tokenizer.texts_to_sequences([user_input])
                    
                    # 2. Pad (Using Keras Pad Sequences)
                    padded = pad_sequences(seq, maxlen=150)
                    
                    # 3. Convert to Torch Tensor
                    tensor_input = torch.tensor(padded, dtype=torch.long)
                    
                    # 4. Predict
                    with torch.no_grad():
                        prediction_score = model(tensor_input).item()

                # --- LOGIC FOR DISTILBERT ---
                elif model_option == "DistilBERT (Transfer Learning)":
                    tokenizer, model = load_distilbert_resources()
                    inputs = tokenizer(
                        user_input, 
                        return_tensors="tf", 
                        padding="max_length", 
                        truncation=True, 
                        max_length=128
                    )
                    logits = model(inputs).logits
                    prediction_score = tf.nn.sigmoid(logits).numpy()[0][0]

                # --- LOGIC FOR BERT ---
                elif model_option == "BERT Base (Transfer Learning)":
                    tokenizer, model = load_bert_resources()
                    inputs = tokenizer(
                        user_input, 
                        return_tensors="tf", 
                        padding="max_length", 
                        truncation=True, 
                        max_length=128
                    )
                    logits = model(inputs).logits
                    prediction_score = tf.nn.sigmoid(logits).numpy()[0][0]

                # --- DISPLAY RESULT ---
                st.divider()
                
                # Determine Label
                sentiment = "POSITIVE" if prediction_score > 0.5 else "NEGATIVE"
                color = "green" if sentiment == "POSITIVE" else "red"
                emoji = "👍" if sentiment == "POSITIVE" else "👎"
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"### Sentiment: :{color}[{sentiment}] {emoji}")
                
                with col2:
                    st.metric(label="Confidence Score", value=f"{prediction_score:.4f}")
                    st.progress(float(prediction_score))
                
                if sentiment == "POSITIVE":
                    st.caption("*The Absolute is pleased with this review.*")
                else:
                    st.caption("*Karlach disapproves.*")

            except Exception as e:
                st.error(f"An error occurred: {e}")