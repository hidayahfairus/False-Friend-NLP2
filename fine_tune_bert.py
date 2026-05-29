import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, precision_recall_fscore_support

def load_data(file_path):
    print(f"Loading and preprocessing data from {file_path}...")
    df = pd.read_csv(file_path)
    df_clean = df.dropna(subset=['Sentence_Clean_Indo', 'Sentence_Clean_Malay'])
    
    # 0 = Indonesian, 1 = Malay
    indo_data = pd.DataFrame({'text': df_clean['Sentence_Clean_Indo'], 'label': 0})
    malay_data = pd.DataFrame({'text': df_clean['Sentence_Clean_Malay'], 'label': 1})
    
    data = pd.concat([indo_data, malay_data], ignore_index=True)
    print(f"Loaded {len(data)} total samples (Balanced: {len(indo_data)} Indonesian, {len(malay_data)} Malay).")
    return data

class FalseFriendDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    # Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training using device: {device}")
    
    # Configuration
    model_name = 'indobenchmark/indobert-base-p1'
    output_dir = './fine_tuned_bert'
    dataset_path = 'preprocessed_false_friends_dataset.csv'
    
    # Load and split data
    data = load_data(dataset_path)
    X_train, X_val, y_train, y_val = train_test_split(
        data['text'].tolist(), 
        data['label'].tolist(), 
        test_size=0.2, 
        random_state=42
    )
    
    # Tokenizer
    print(f"Loading Tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Tokenize data
    print("Tokenizing train and validation splits...")
    train_encodings = tokenizer(X_train, truncation=True, padding=True, max_length=128)
    val_encodings = tokenizer(X_val, truncation=True, padding=True, max_length=128)
    
    train_dataset = FalseFriendDataset(train_encodings, y_train)
    val_dataset = FalseFriendDataset(val_encodings, y_val)
    
    # Model
    print(f"Loading Pre-trained Model {model_name}...")
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    
    # Training Arguments
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
        report_to='none', # Turn off wandb/tensorboard reporting for simplicity
        learning_rate=2e-5,
        use_cpu=(device.type == 'cpu')
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
    )
    
    # Fine-Tune Model
    print("\n--- Starting End-to-End Fine-Tuning ---")
    trainer.train()
    print("Fine-tuning completed successfully!")
    
    # Evaluate
    print("\n--- Evaluating Model ---")
    eval_results = trainer.evaluate()
    print(f"Validation Accuracy: {eval_results['eval_accuracy']:.2%}")
    
    # Detailed predictions on validation set for reporting
    predictions = trainer.predict(val_dataset)
    y_pred = predictions.predictions.argmax(-1)
    
    target_names = ['Indonesian', 'Malay']
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=target_names))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_val, y_pred)
    cm_df = pd.DataFrame(cm, index=['Actual Indo', 'Actual Malay'], columns=['Pred Indo', 'Pred Malay'])
    print(cm_df)
    
    # Save confusion matrix plot
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix: Fine-Tuned IndoBERT')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Pred Indo', 'Pred Malay'])
    plt.yticks(tick_marks, ['Actual Indo', 'Actual Malay'])
    
    # Populate cell values
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
                 
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig('confusion_matrix_finetuned.png')
    print("Saved confusion matrix visualization to confusion_matrix_finetuned.png")
    
    # Save the model and tokenizer to output_dir
    print(f"\nSaving fine-tuned model and tokenizer to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Model saved successfully!")

if __name__ == "__main__":
    main()
