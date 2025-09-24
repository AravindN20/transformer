# Mental Health Text Classification Using Transformer-Based Models

**Author:** Aravind Nakka (220102064)  
**Supervisor:** Dr. Anirban Dasgupta  
**Institution:** IIT Guwahati  

---

## Introduction
In today's digital age, large amounts of unstructured textual data are generated daily through social media, forums, and messaging platforms. This data can provide valuable insights into human thoughts, emotions, and behaviors. The ability to automatically analyze and interpret such text is crucial, particularly in areas like mood analysis, mental health monitoring, and user feedback systems.

This project is built around the **BERT (Bidirectional Encoder Representations from Transformers)** model, a state-of-the-art model in natural language processing developed by Google. BERT's uniqueness lies in its ability to read text in both directions simultaneously, allowing it to understand the meaning of each word based on its complete context. In this project, BERT is fine-tuned for a text classification task, demonstrating its ability to accurately interpret and distinguish even small variations in language.

---

## Objectives
- Load and preprocess the text data from the `posts` column of the provided Excel sheet.  
- Classify the text data into three categories: **stressed, depressed, and normal** using a transformer-based model.  
- Fine-tune a pre-trained BERT model for effective multi-class text classification.  
- Evaluate the model's performance using a confusion matrix.  
- Calculate and report key evaluation metrics: accuracy, precision, recall, and F1-score.  

---

## Dataset and Preprocessing
The dataset used in this project was provided in an Excel file containing real-world user-generated text data. Each row includes a short post and a corresponding label indicating the category: **stressed, depressed, or normal**.

### Preprocessing Steps
1. **Data Loading and Cleaning:** The dataset was loaded using the pandas library. Rows with missing values were dropped to ensure data completeness.  
2. **Text Normalization:** Aggressive cleaning was avoided to preserve the original context of user expressions. Basic normalization, such as converting text to lowercase, was considered.  
3. **Class Distribution Check:** The distribution of samples across the three categories was analyzed to ensure dataset balance.  
4. **Label Encoding:** The categorical labels were converted into numerical values using `LabelEncoder` from scikit-learn.  

```python
# Example: Loading and preprocessing data
df = pd.read_excel('SDN_text_database.xlsx')
df = df.dropna(subset=['post', 'label'])
print(df['label'].value_counts())
label_encoder = LabelEncoder()
df['encoded_label'] = label_encoder.fit_transform(df['label'])
```

---

## Methodology
1. **Data Splitting:** Train (72%), Validation (8%), Test (20%) using stratified sampling.  
2. **Tokenization:** Using `bert-base-uncased` tokenizer (max length = 256 tokens).  
3. **Dataset Wrapping:** Custom PyTorch-compatible dataset class defined.  
4. **Model Setup:** Pre-trained BERT model with classification head (3 labels).  
5. **Training:** Hugging Face Trainer with batch size, learning rate, and early stopping.  
6. **Evaluation:** Accuracy, precision, recall, F1-score, and confusion matrix.  
7. **Inference:** Real-time classification function for unseen inputs.  

---

## Training Configuration
| Parameter              | Value              |
|------------------------|--------------------|
| Model Used             | bert-base-uncased  |
| Epochs                 | 3                  |
| Training Batch Size    | 8                  |
| Evaluation Batch Size  | 16                 |
| Max Token Length       | 256                |
| Warm-up Steps          | 100                |
| Weight Decay           | 0.01               |
| Evaluation Strategy    | Every 100 steps    |
| Metric for Best Model  | Evaluation Loss    |
| Early Stopping Patience| 2 evaluation steps |
| Load Best Model at End | True               |

---

## Evaluation Metrics
- **Accuracy:** Proportion of total correct predictions.  
- **Precision (Weighted):** Positive predictions that were correct, averaged by class support.  
- **Recall (Weighted):** Actual positives correctly identified, averaged by class support.  
- **F1-score (Weighted):** Harmonic mean of precision and recall.  

### Results
**Test Set Classification Report:**  

| Label      | Precision | Recall | F1-score | Support |
|------------|-----------|--------|----------|---------|
| Depressed  | 0.93      | 0.98   | 0.96     | 66      |
| Normal     | 0.66      | 0.91   | 0.76     | 67      |
| Stressed   | 0.92      | 0.51   | 0.65     | 67      |
| **Accuracy** |       |        | **0.80** | 200     |

**Confusion Matrix:**  

| True \ Predicted | Depressed | Normal | Stressed |
|-------------------|-----------|--------|----------|
| Depressed         | 65        | 0      | 1        |
| Normal            | 4         | 61     | 2        |
| Stressed          | 1         | 32     | 34       |

---

## Real-Time Prediction
A utility function was developed for inference:  

**Example:**  

```python
input_text = "I feel so overwhelmed with everything going on in my life right now."
prediction = model.predict(input_text)
print(prediction)  # Output: stressed
```

This feature enables potential use in real-world applications like automated mental health screening.  

---

## Tools and Libraries Used
- Python  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- scikit-learn  
- PyTorch  
- Hugging Face Transformers  

---

## Conclusion
This project successfully demonstrated how a transformer-based model like **BERT** can be fine-tuned for classifying mental health-related text. The model achieved high accuracy, and a real-time inference function was developed, showcasing its potential for practical applications in mental health monitoring systems.
