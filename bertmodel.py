# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from transformers import EarlyStoppingCallback, EvalPrediction
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder
import os # Import os to potentially unset WANDB environment variables if they were set

# Set random seed for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Load the dataset
df = pd.read_excel('post.xlsx')
df = df.dropna(subset=['post', 'label'])

# Encode labels
label_encoder = LabelEncoder()
df['encoded_label'] = label_encoder.fit_transform(df['label'])

# Split data
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['post'], df['encoded_label'], test_size=0.2, random_state=42, stratify=df['encoded_label']
)
train_texts, val_texts, train_labels, val_labels = train_test_split(
    train_texts, train_labels, test_size=0.1, random_state=42, stratify=train_labels
)

# Load tokenizer
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Tokenize
def tokenize_function(texts):
    return tokenizer(texts, padding="max_length", truncation=True, max_length=256)

train_encodings = tokenize_function(train_texts.tolist())
val_encodings = tokenize_function(val_texts.tolist())
test_encodings = tokenize_function(test_texts.tolist())

# Create Dataset class
class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels.tolist()

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = TextDataset(train_encodings, train_labels)
val_dataset = TextDataset(val_encodings, val_labels)
test_dataset = TextDataset(test_encodings, test_labels)

# Load model
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(label_encoder.classes_),
    ignore_mismatched_sizes=True
)

# Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=20,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    eval_strategy="steps", # Corrected argument name
    eval_steps=100,
    save_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    seed=42,
    report_to=[] # Explicitly set report_to to an empty list to disable all reporting integrations
)

# Evaluation metrics
def compute_metrics(p: EvalPrediction):
    preds = np.argmax(p.predictions, axis=1)
    acc = accuracy_score(p.label_ids, preds)
    report = classification_report(p.label_ids, preds, target_names=label_encoder.classes_, output_dict=True)
    return {
        'accuracy': acc,
        'precision': report['weighted avg']['precision'],
        'recall': report['weighted avg']['recall'],
        'f1': report['weighted avg']['f1-score'],
    }

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

# Ensure WANDB environment variables are unset if they were set previously
if "WANDB_API_KEY" in os.environ:
    del os.environ["WANDB_API_KEY"]
if "WANDB_PROJECT" in os.environ:
    del os.environ["WANDB_PROJECT"]
if "WANDB_RUN_GROUP" in os.environ:
    del os.environ["WANDB_RUN_GROUP"]
if "WANDB_RUN_ID" in os.environ:
    del os.environ["WANDB_RUN_ID"]
if "WANDB_RUN_NAME" in os.environ:
    del os.environ["WANDB_RUN_NAME"]
if "WANDB_NOTEBOOK_NAME" in os.environ:
    del os.environ["WANDB_NOTEBOOK_NAME"]


# Train
trainer.train()

# Evaluate
test_results = trainer.predict(test_dataset)
test_predictions = np.argmax(test_results.predictions, axis=1)

print("\nTest Set Classification Report:")
print(classification_report(test_labels, test_predictions, target_names=label_encoder.classes_))

# Confusion matrix
def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

plot_confusion_matrix(test_labels, test_predictions, label_encoder.classes_)

# Predict function
def predict_text(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=256)
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_class = torch.argmax(logits, dim=1).item()
    return label_encoder.inverse_transform([predicted_class])[0]

# Sample prediction
sample_text = "I feel so overwhelmed with everything going on in my life right now."
print(f"\nPrediction for sample text: {predict_text(sample_text)}")
