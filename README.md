# News Headline Topic Classification: Traditional ML vs DistilBERT

NLP group project (Kulliyyah of ICT, IIUM). Classifies news headlines into 11 topic categories and compares classical models on sparse features against a fine-tuned DistilBERT model.

## Approach
- **Data:** [News Category Dataset v3](https://www.kaggle.com/datasets/rmisra/news-category-dataset), filtered to 11 categories (Politics, Entertainment, Travel, Style & Beauty, Parenting, Health, Food & Drink, Business, Comedy, Sports, Home & Living). The dataset is not included; download `News_Category_Dataset_v3.json` and place it next to the notebook.
- **Classical models:** Naive Bayes, Logistic Regression and Linear SVM on Bag-of-Words and TF-IDF features, with light hyperparameter tuning (3-fold cross-validation).
- **Contextual model:** DistilBERT fine-tuned on raw headlines (Hugging Face Transformers).
- **Extras:** error analysis, K-Means clustering with PCA visualisation, and a real-time headline prediction demo.

## Results (test set)
| Model | Features | Accuracy | F1 |
|---|---|---|---|
| Naive Bayes | BoW | 0.7308 | 0.7288 |
| Logistic Regression | TF-IDF | 0.7566 | 0.7517 |
| Linear SVM (best classical) | TF-IDF | 0.7621 | 0.7584 |
| **DistilBERT (fine-tuned)** | Contextual | **0.7848** | **0.7831** |

## Run it
Open `news_headline_classification.ipynb` in Google Colab (GPU recommended for the DistilBERT step) and run the cells in order.

## Team
Adni Nisrina Binti Zailanee, Hannah Sufiyyah Binti Rushdan, Nur Habriyah Binti Mohd Ibrahim, Umairah Izzati Binti Badly Shah.
