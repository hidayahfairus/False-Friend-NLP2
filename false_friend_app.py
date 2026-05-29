import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModel
import joblib
import numpy as np
import os

# Page Config
st.set_page_config(page_title="Malay-Indo False Friend AI", page_icon="🇲🇾", layout="centered")

# App Header
st.title("🇲🇾 Malay vs 🇮🇩 Indonesian AI")
st.markdown("### False Friend Disambiguator (BERT)")
st.write("Enter a sentence containing a 'false friend' word to identify its linguistic context.")

# Configuration
from transformers import AutoModelForSequenceClassification
import torch.nn.functional as F

# Configuration
FINE_TUNED_DIR = 'fine_tuned_bert'

# Cache the model to avoid reloading on every interaction
@st.cache_resource
def load_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if os.path.exists(FINE_TUNED_DIR):
        tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_DIR)
        model = AutoModelForSequenceClassification.from_pretrained(FINE_TUNED_DIR).to(device)
        model.eval()
    else:
        st.error(f"Fine-tuned model directory '{FINE_TUNED_DIR}' not found. Please run the fine-tuning script first: python fine_tune_bert.py")
        tokenizer = None
        model = None
    return tokenizer, model, device

tokenizer, model, device = load_models()

# Input Section
user_input = st.text_input("Enter your sentence:", "Saya memandu kereta baru ke pejabat.")

if st.button("Predict Language"):
    if user_input and model:
        with st.spinner("Analyzing context..."):
            # Get BERT prediction
            inputs = tokenizer(user_input, return_tensors='pt', padding=True, truncation=True, max_length=128).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
            
            # Apply softmax to get probabilities
            probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
            class_names = ["Indonesian", "Malay"]
            prediction_idx = probs.argmax()
            prediction = class_names[prediction_idx]
            
            # Show Results
            st.divider()
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == "Malay":
                    st.success(f"Language: **{prediction}** 🇲🇾")
                else:
                    st.info(f"Language: **{prediction}** 🇮🇩")
            
            with col2:
                st.metric("Confidence", f"{max(probs):.2%}")
                
            st.progress(float(max(probs)))
            
            # Explanation
            if "pejabat" in user_input.lower():
                st.info("**Context Note**: 'Pejabat' in Malay usually means 'Office', whereas in Indonesian it means 'Official'.")
            elif "kereta" in user_input.lower():
                st.info("**Context Note**: 'Kereta' in Malay usually means 'Car', whereas in Indonesian it means 'Train'.")
            elif "bisa" in user_input.lower():
                st.info("**Context Note**: 'Bisa' in Malay means 'Venom', whereas in Indonesian it usually means 'Can/Able'.")
    else:
        st.warning("Please enter a sentence to test.")

# Footer
st.divider()
st.caption("Developed for STINK3114 NLP Assignment - Universiti Utara Malaysia")
