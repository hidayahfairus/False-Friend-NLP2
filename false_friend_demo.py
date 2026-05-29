import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
import joblib
import os
import numpy as np
from colorama import init, Fore, Style
import pandas as pd
from tqdm import tqdm

# Initialize Colorama
init(autoreset=True)

from transformers import AutoModelForSequenceClassification
import torch.nn.functional as F

# Configuration
FINE_TUNED_DIR = 'fine_tuned_bert'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def run_demo():
    print(f"\n{Fore.MAGENTA}==================================================")
    print(f"{Fore.MAGENTA}   MALAY-INDO FALSE FRIEND DISAMBIGUATOR (BERT)   ")
    print(f"{Fore.MAGENTA}==================================================")
    
    if not os.path.exists(FINE_TUNED_DIR):
        print(f"{Fore.RED}Error: Fine-tuned model folder '{FINE_TUNED_DIR}' not found.")
        print(f"{Fore.YELLOW}Please run the fine-tuning script first: python fine_tune_bert.py")
        return
        
    print(f"{Fore.CYAN}Loading fine-tuned model and tokenizer from '{FINE_TUNED_DIR}'...")
    tokenizer = AutoTokenizer.from_pretrained(FINE_TUNED_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(FINE_TUNED_DIR).to(device)
    model.eval()
    print(f"{Fore.GREEN}Loaded model successfully!")

    print(f"\n{Fore.CYAN}Ready! Type a sentence below to test.")
    print(f"{Fore.WHITE}Type 'exit' to quit.\n")

    while True:
        try:
            user_input = input(f"{Fore.YELLOW}Sentence > {Style.RESET_ALL}").strip()
            
            if user_input.lower() == 'exit':
                print(f"{Fore.CYAN}Goodbye!")
                break
            
            if not user_input:
                continue

            # Prediction
            inputs = tokenizer(user_input, return_tensors='pt', padding=True, truncation=True, max_length=128).to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                
            probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
            class_names = ["Indonesian", "Malay"]
            prediction_idx = probs.argmax()
            prediction = class_names[prediction_idx]
            confidence = probs[prediction_idx]
            
            # Formatting Output
            color = Fore.GREEN if prediction == 'Malay' else Fore.BLUE
            print(f"  {Fore.WHITE}Prediction: {color}{prediction}")
            print(f"  {Fore.WHITE}Confidence: {Fore.WHITE}{confidence:.2%}")
            print("-" * 30)
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"{Fore.RED}Error: {e}")

if __name__ == "__main__":
    run_demo()
