# Twitter Sentiment Analysis  

This project implements a 7-step sentiment analysis pipeline on a labeled Twitter dataset. The goal was to classify tweets as **positive** or **negative**, train multiple models, and evaluate their performance.  

---

## Class Distribution  

After filtering neutral tweets, the dataset had a balanced split of positive and negative samples:  

- **Positive (label = 1):** 51,150  
- **Negative (label = 0):** 50,009  

This balance reduces bias toward one class during training.  

---

## Pipeline Overview  

### 1. Load Dataset  
- Used `pd.read_csv(DATASET, encoding="latin-1")` to load the file.  
- Verified the shape matched expectations and the first few rows were inspected to confirm tweet + target labels.  
- **Observation:** The dataset had a `tweet` column, which I renamed to `text` for consistency.  

### 2. Keep Only Positive & Negative  
- Neutral tweets (`target = 2`) were removed.  
- Re-mapped sentiment labels:  
  - `0 → Negative`  
  - `4 → Positive`  
- **Observation:** After filtering, the dataset became nearly balanced, which should improve classification reliability.  

### 3. Preprocess Text  
- Applied lowercasing with `_lowercase`.  
- **Observation:** Many tweets had links, @mentions, and punctuation. For the baseline run, I kept them as-is, but noted they might affect word patterns. I applied minimal preprocessing to preserve reproducibility.  

### 4. Train-Test Split  
- Split with `train_test_split(..., stratify=df["target"])` ensuring both train/test kept class balance.  
- Output sizes: **Train = 80,927, Test = 20,232**.  
- **Observation:** Stratification confirmed no skew in the test set, giving more reliable accuracy results.  

### 5. TF-IDF Vectorization  
- Used `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))`.  
- **Observation:** Including bigrams improved context (e.g., "not good" vs "good"), which is crucial for sentiment tasks.  

### 6. Train Models  
Three classifiers were trained and evaluated:  

| Model                | Accuracy |
|-----------------------|----------|
| BernoulliNB           | **76.36%** |
| Linear SVC            | **78.34%** |
| Logistic Regression   | **78.56%** |

- **Observation:** Logistic Regression slightly outperformed the others. Naive Bayes was faster but less accurate. SVC and LR both captured richer patterns in TF-IDF features.  
- Models were saved to `models/` as `.pkl` files for reuse.  

### 7. Inference  
Tested with sample sentences:  

- **Positive detections:** “I love iPhones…” → classified positive by all three models.  
- **Negative detections:** “The relic domains… are the worst.” → classified negative.  
- **Ambiguities:** Tweets like “Apple phones suck compared to android” showed **inconsistencies** across models, revealing model sensitivity to wording.  

- **Observation:** The models generally aligned on clear cases but diverged on mixed or sarcastic phrases. Logistic Regression provided the most stable predictions with more reasonable confidence scores.  

---

## Key Takeaways  

- A **simple TF-IDF + ML pipeline** achieves ~78% accuracy on Twitter sentiment classification.  
- Logistic Regression and Linear SVC performed better than BernoulliNB, but NB was faster.  
- Preprocessing choices (links, mentions, punctuation) noticeably affect predictions.  
- Balanced datasets help prevent skew in accuracy.    

---

## Example Output  

| Text                                            | BNB          | SVC          | LR           |
|------------------------------------------------|-------------|-------------|-------------|
| *I love iPhones…*                              | Positive (95%) | Positive (60%) | Positive (78%) |
| *The relic domains… are the worst.*            | Negative (12%) | Negative (34%) | Negative (21%) |
| *Apple phones suck compared to android.*       | Positive (55%) | Negative (50%) | Negative (43%) |

---


