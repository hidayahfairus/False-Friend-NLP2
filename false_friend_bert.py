import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def get_bert_embeddings(text_list, model_name='distilbert-base-multilingual-cased'):
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    
    embeddings = []
    print("Extracting BERT embeddings (this may take a few minutes)...")
    
    for text in tqdm(text_list):
        # Tokenize and encode
        inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
        # Use the mean of the last hidden states as the sentence embedding
        # This represents the "meaning" of the whole sentence
        sentence_embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        embeddings.append(sentence_embedding[0])
        
    return np.array(embeddings)

def load_data(file_path):
    df = pd.read_csv(file_path)
    df_clean = df.dropna(subset=['Sentence_Clean_Indo', 'Sentence_Clean_Malay'])
    
    indo_data = pd.DataFrame({'text': df_clean['Sentence_Clean_Indo'], 'label': 'Indonesian'})
    malay_data = pd.DataFrame({'text': df_clean['Sentence_Clean_Malay'], 'label': 'Malay'})
    
    return pd.concat([indo_data, malay_data], ignore_index=True)

if __name__ == "__main__":
    file_path = 'preprocessed_false_friends_dataset.csv'
    data = load_data(file_path)
    
    # 1. Extract BERT Features
    X = get_bert_embeddings(data['text'].tolist())
    y = data['label']
    
    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Train Classifier on BERT features
    print("\n--- Training Logistic Regression on BERT Embeddings ---")
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    
    # 4. Evaluate
    y_pred = clf.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")
    print(classification_report(y_test, y_pred))
    
    # 5. Confusion Matrix
    from sklearn.metrics import confusion_matrix
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("\n--- Confusion Matrix (BERT) ---")
    cm = confusion_matrix(y_test, y_pred, labels=['Indonesian', 'Malay'])
    print(pd.DataFrame(cm, index=['Actual Indo', 'Actual Malay'], columns=['Pred Indo', 'Pred Malay']))
    
    # Save Confusion Matrix as a Chart
    print("\nGenerating Confusion Matrix Chart (confusion_matrix.png)...")
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix: BERT Model')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Indo (Pred)', 'Malay (Pred)'])
    plt.yticks(tick_marks, ['Indo (Actual)', 'Malay (Actual)'])
    
    # Add numbers to the cells
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig('confusion_matrix.png')
    print("Chart saved successfully!")
    
    # 6. Simple Inference Test
    def predict_bert(text, model, clf, tokenizer):
        inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True, max_length=128).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        pred = clf.predict(emb)[0]
        prob = clf.predict_proba(emb)[0]
        print(f"\nText: \"{text}\" -> Predicted: {pred} ({max(prob):.2%})")

    # Load resources for inference
    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-multilingual-cased')
    model = AutoModel.from_pretrained('distilbert-base-multilingual-cased').to(device)
    
    print("\n" + "="*30)
    print("BERT INFERENCE TESTING")
    print("="*30)
    predict_bert("Bisa ular itu dirawat segera di hospital.", model, clf, tokenizer)
    predict_bert("Dia seorang budak yang bijak.", model, clf, tokenizer)
    predict_bert("Saya memandu kereta baru ke pejabat.", model, clf, tokenizer)
