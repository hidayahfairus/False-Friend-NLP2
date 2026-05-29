import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

def load_and_preprocess(file_path):
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Select only the relevant columns and drop rows with missing sentences
    df_clean = df.dropna(subset=['Sentence_Clean_Indo', 'Sentence_Clean_Malay'])
    
    # Prepare Indonesian data
    indo_data = pd.DataFrame({
        'text': df_clean['Sentence_Clean_Indo'],
        'label': 'Indonesian',
        'word': df_clean['Word']
    })
    
    # Prepare Malay data
    malay_data = pd.DataFrame({
        'text': df_clean['Sentence_Clean_Malay'],
        'label': 'Malay',
        'word': df_clean['Word']
    })
    
    # Combine datasets
    data = pd.concat([indo_data, malay_data], ignore_index=True)
    print(f"Dataset loaded. Total samples: {len(data)}")
    return data

from sklearn.pipeline import FeatureUnion

def train_models(X_train, X_test, y_train, y_test):
    # 1. Feature Representation: Hybrid TF-IDF (Word + Character N-grams)
    # Character n-grams help capture morphological differences (prefixes/suffixes)
    print("Vectorizing text using Hybrid TF-IDF (Word + Char n-grams)...")
    
    tfidf = FeatureUnion([
        ('word_tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=3000, analyzer='word')),
        ('char_tfidf', TfidfVectorizer(ngram_range=(3, 5), max_features=3000, analyzer='char_wb'))
    ])
    
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    # 2. Logistic Regression (Baseline)
    print("\n--- Training Logistic Regression (Hybrid) ---")
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train_tfidf, y_train)
    lr_pred = lr_model.predict(X_test_tfidf)
    print(f"Accuracy: {accuracy_score(y_test, lr_pred):.2%}")
    print(classification_report(y_test, lr_pred))
    
    # 3. Multinomial Naive Bayes (Comparison)
    print("\n--- Training Multinomial Naive Bayes (Hybrid) ---")
    nb_model = MultinomialNB()
    nb_model.fit(X_train_tfidf, y_train)
    nb_pred = nb_model.predict(X_test_tfidf)
    print(f"Accuracy: {accuracy_score(y_test, nb_pred):.2%}")
    print(classification_report(y_test, nb_pred))
    
    # 4. Confusion Matrix for LR
    print("\n--- Confusion Matrix (Logistic Regression) ---")
    cm = confusion_matrix(y_test, lr_pred, labels=['Indonesian', 'Malay'])
    print(pd.DataFrame(cm, index=['Actual Indo', 'Actual Malay'], columns=['Pred Indo', 'Pred Malay']))
    
    return tfidf, lr_model, nb_model

def predict_language(text, tfidf, model):
    processed_text = text.lower()
    vectorized = tfidf.transform([processed_text])
    prediction = model.predict(vectorized)[0]
    probabilities = model.predict_proba(vectorized)[0]
    classes = model.classes_
    
    print(f"\nText: \"{text}\"")
    print(f"Predicted Language: {prediction}")
    for cls, prob in zip(classes, probabilities):
        print(f"Confidence ({cls}): {prob:.2%}")

if __name__ == "__main__":
    file_path = 'preprocessed_false_friends_dataset.csv'
    
    # Load and split data
    data = load_and_preprocess(file_path)
    X_train, X_test, y_train, y_test = train_test_split(
        data['text'], data['label'], test_size=0.2, random_state=42
    )
    
    # Train and evaluate
    tfidf, lr_model, nb_model = train_models(X_train, X_test, y_train, y_test)
    
    # Select the best model for inference
    lr_acc = accuracy_score(y_test, lr_model.predict(tfidf.transform(X_test)))
    nb_acc = accuracy_score(y_test, nb_model.predict(tfidf.transform(X_test)))
    
    best_model = nb_model if nb_acc > lr_acc else lr_model
    model_name = "Naive Bayes" if nb_acc > lr_acc else "Logistic Regression"
    
    # Test with examples
    print("\n" + "="*30)
    print(f"INFERENCE TESTING (Using {model_name})")
    print("="*30)
    
    test_cases = [
        # Word: 'Bisa'
        "Saya bisa selesaikan tugasan ini hari ini.", # Indo (Can)
        "Bisa ular itu dirawat segera di hospital.", # Malay (Venom)
        
        # Word: 'Budak'
        "Jangan panggil kami budak!", # Indo (Slave)
        "Dia seorang budak yang bijak.", # Malay (Child)
        
        # Word: 'Kereta'
        "Kereta api itu tiba di stasiun tepat waktu.", # Indo (Train)
        "Saya memandu kereta baru ke pejabat.", # Malay (Car)
        
        # Word: 'Pejabat'
        "Pejabat imigresen itu memeriksa paspor.", # Indo (Official)
        "Saya ke pejabat untuk bekerja.", # Malay (Office)
    ]
    
    for text in test_cases:
        predict_language(text, tfidf, best_model)
