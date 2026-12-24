Sentiment Analysis Using Machine Learning

1. Project Overview

This project implements a Machine Learning-based Sentiment Analysis system that classifies customer reviews into two categories:

- Positive: Reviews expressing satisfaction or positive opinions.
- Negative: Reviews expressing dissatisfaction or negative opinions.

The main goal is to analyze textual customer reviews, extract meaningful features, train multiple classification algorithms, and compare their performance using different evaluation metrics.

2. Dataset Description

The dataset contains customer reviews with two main columns:

Column| Description
"text"| Customer review written in natural language.
"label"| Sentiment category: Positive or Negative.

Dataset Information:

- Total samples: 507,426
- Positive samples: 402,469 (79.3%)
- Negative samples: 104,957 (20.7%)
- Problem type: Binary Text Classification.
- Data type: Unstructured Text Data.

3. Project Workflow

The project follows these main steps:

1. Dataset Loading and Exploration.
2. Data Cleaning and Preprocessing.
3. Duplicate and Missing Values Handling.
4. Train-Test Splitting.
5. Text Feature Extraction using TF-IDF.
6. Class Imbalance Handling.
7. Machine Learning Model Training.
8. Hyperparameter Tuning using GridSearchCV.
9. Model Evaluation and Comparison.
10. Saving the Best Model.

4. Data Preprocessing

The preprocessing stage prepares the textual data for machine learning.

The preprocessing operations include:

- Handling missing values.
- Removing duplicate reviews.
- Converting text to lowercase.
- Removing unnecessary characters and noise.
- Cleaning HTML tags and URLs when present.
- Preparing clean text for feature extraction.

5. Train-Test Split

The dataset is divided into:

Dataset| Percentage| Samples
Training Set| 80%| 405,940
Testing Set| 20%| 101,486

We use "train_test_split" with:

- "test_size=0.2"
- "stratify=y"
- "random_state=42"

Stratification preserves the original class distribution in both sets.

6. Feature Extraction – TF-IDF

Since machine learning algorithms require numerical input, we use TF-IDF (Term Frequency–Inverse Document Frequency) to convert textual reviews into numerical feature vectors.

TF-IDF measures the importance of each word based on:

- Term Frequency (TF): How frequently a word appears in a review.
- Inverse Document Frequency (IDF): How rare or common the word is across all reviews.

The vectorizer configuration:

TfidfVectorizer(
    max_features=50000,
    min_df=2,
    sublinear_tf=True
)

The resulting vocabulary contains approximately 34,161 features in the original experiment.

7. Handling Imbalanced Data

The dataset contains more positive reviews than negative reviews.

To address this imbalance, we use:

RandomUnderSampler

It reduces the number of samples from the majority class to balance the training data.

Training distribution after undersampling:

Class| Samples
Positive| 83,965
Negative| 83,965

The testing dataset retains its original class distribution.

8. Machine Learning Algorithms

We experiment with multiple classification algorithms:

Decision Tree

A tree-based classifier that makes decisions using feature-based splits.

Random Forest

An ensemble learning algorithm that combines multiple decision trees using voting.

Extra Trees Classifier

An ensemble algorithm that introduces additional randomness when selecting decision splits.

Bagging Classifier

Uses multiple models trained on different bootstrap samples and combines their predictions.

AdaBoost

A boosting algorithm that focuses on samples misclassified by previous weak learners.

Logistic Regression

A linear classification algorithm that estimates the probability of a review belonging to a particular sentiment class.

XGBoost

An advanced gradient boosting algorithm that builds decision trees sequentially to minimize prediction errors.

9. Splitting Criteria

For tree-based algorithms, we experiment with different splitting criteria:

- Gini Impurity: Measures the impurity of a node.
- Entropy: Measures uncertainty in a node.
- Log Loss: A probabilistic criterion available in supported scikit-learn tree classifiers.

The objective is to compare different splitting strategies and identify their impact on classification performance.

10. Hyperparameter Optimization

We use GridSearchCV to find the best hyperparameter combinations.

The tuning process includes:

- Testing different hyperparameter values.
- Using Stratified Cross-Validation.
- Evaluating configurations using F1-score.
- Selecting the best-performing configuration.

Cross-validation helps evaluate model stability across different training and validation folds.

11. Evaluation Metrics

We evaluate the models using multiple metrics:

Metric| Purpose
Accuracy| Overall classification correctness.
Precision| Correctness of positive predictions.
Recall| Ability to identify positive samples.
F1-score| Balance between Precision and Recall.
ROC-AUC| Ability to distinguish between classes.
PR-AUC| Precision-Recall performance.
Log Loss| Quality of predicted probabilities.
Balanced Accuracy| Average recall across both classes.
CV-F1| Cross-validation F1 performance.

12. Experimental Results

The following table shows the results of the current experiments:

Model| CV-F1| Accuracy| Precision| Recall| F1
Logistic Regression| 0.8944| 0.8441| 0.9710| 0.8352| 0.8980
Extra Trees - Entropy| 0.8506| 0.7775| 0.9484| 0.7712| 0.8506
Extra Trees - Log Loss| 0.8506| 0.7775| 0.9484| 0.7712| 0.8506
Extra Trees - Gini| 0.8435| 0.7736| 0.9491| 0.7654| 0.8474
Random Forest - Entropy| 0.8408| 0.7647| 0.9531| 0.7505| 0.8398

Additional Results

Model| ROC-AUC| PR-AUC| Log Loss
Logistic Regression| 0.9317| 0.9831| 0.3569
Extra Trees - Entropy| 0.8686| 0.9671| 0.5966
Extra Trees - Log Loss| 0.8686| 0.9671| 0.5966
Extra Trees - Gini| 0.8672| 0.9671| 0.5974
Random Forest - Entropy| 0.8694| 0.9682| 0.5456

Best Performing Model

Based on the reported experimental results, Logistic Regression achieved the highest performance among the displayed models:

- Accuracy: 84.41%
- Precision: 97.10%
- Recall: 83.52%
- F1-score: 89.80%
- ROC-AUC: 93.17%
- PR-AUC: 98.31%
- Log Loss: 0.3569

Logistic Regression performs well on high-dimensional sparse TF-IDF features, making it a strong choice for text classification.

13. Technologies and Libraries

The project is implemented using Python and the following libraries:

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Joblib
- Matplotlib
- Seaborn
- XGBoost (if included in the executed experiments)

14. Installation

Clone the repository:

git clone https://github.com/Hassanhanyq/mlhnu

Navigate to the project directory:

cd Sentiment-Analysis

Install dependencies:

pip install -r requirements.txt

15. Usage

Open the Jupyter Notebook:

jupyter notebook

Run the notebook cells in order to:

1. Load the dataset.
2. Perform preprocessing.
3. Extract TF-IDF features.
4. Train classification models.
5. Tune hyperparameters.
6. Evaluate and compare results.
7. Save the final trained model.

16. Saved Model

The best trained pipeline can be saved using Joblib:

import joblib

joblib.dump(pipeline, "best_classic.joblib")

Load the model:

model = joblib.load("best_classic.joblib")

prediction = model.predict([
    "This product is amazing and excellent"
])

print(prediction)

Example output:

['positive']

17. Conclusion

This project demonstrates how traditional Machine Learning algorithms can be applied to Natural Language Processing and Sentiment Analysis.

By combining TF-IDF feature extraction, class imbalance handling, multiple classification algorithms, and hyperparameter optimization, we can build and evaluate a system capable of automatically identifying positive and negative customer opinions.

The experimental results show that Logistic Regression achieved the strongest performance among the models displayed in the current comparison.

18. Team Members

1| [Mohamed Said]
2| [Hassan Hany]
3| [Amer Khaled]
4| [Hamza Turky]
5| [Mahmoud]
6| [Gamal Ahmed]

---

Course: Machine Learning
Academic Year: 2026/2027
University: Helwan National University – Faculty of Computers and Information Technology
