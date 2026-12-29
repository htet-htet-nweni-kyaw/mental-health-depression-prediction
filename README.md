## Project Visualisations

### 1. Model Performance Comparison

![Model Comparison](images/model_comparison.png)

### 2. Confusion Matrices

![Confusion Matrices](images/confusion_matrix.png)

### 3. ROC Curve Analysis

![ROC Curves](images/roc_curves.png)

### 4. Optimal Cluster Selection

![Elbow and Silhouette Analysis](images/elbow_silhouette.png)

### 5. Hierarchical Clustering

![Dendrogram](images/dendrogram.png)

### 6. PCA Cluster Visualisation

![PCA Clusters](images/pca_clusters.png)

### 7. Random Forest Feature Importance

![Feature Importance](images/feature_importance.png)

### 8. Explainable AI (SHAP)

![SHAP Summary](images/shap_summary.png)

# Mental Health Analysis and Depression Prediction

An academic machine learning project exploring workplace mental health patterns and depression classification through supervised and unsupervised learning techniques.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

## Project Overview

This project applies machine learning techniques to explore workplace mental health patterns, identify potential associated factors, and evaluate depression classification models.

The project combines supervised learning, unsupervised learning, statistical analysis, and explainable AI.

## Project Highlights

| Component | Details |
|---|---|
| Total Dataset Records | 7,054 across two datasets |
| Supervised Learning Models | 4 |
| Clustering Algorithms | 2 |
| Best Performing Model by F1-score | SVM (RBF Kernel) |
| Reported Best Accuracy | 97.08% |
| Class Imbalance Technique | SMOTE |
| Dimensionality Reduction | PCA |
| Model Explainability | SHAP |

## Project Objectives

- Explore workplace mental health patterns.
- Identify clusters based on workplace support and mental health indicators.
- Develop and compare depression classification models.
- Address class imbalance through SMOTE.
- Evaluate model performance using multiple classification metrics.
- Investigate influential features through explainable AI.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming and machine learning |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computation |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Machine learning algorithms |
| SciPy | Hierarchical clustering |
| Imbalanced-learn | SMOTE |
| SHAP | Model explainability |
| Jupyter Notebook | Development and experimentation |

## Datasets

### 1. Mental Health in Tech Survey

- Records: 5,000
- Columns: 27
- Data type: Synthetic survey data
- Purpose: Unsupervised learning

Source: [Mental Health in Tech Survey – 5K Responses](https://www.kaggle.com/datasets/lorenzoscaturchio/mental-health-in-tech-survey-5k)

### 2. Depression Professional Dataset

- Records: 2,054
- Columns: 11
- Purpose: Supervised learning
- Target variable: Depression
- Source: Kaggle (original dataset URL pending verification)

The datasets are analysed separately for their respective machine learning tasks.

## Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Categorical Feature Encoding
4. Feature Scaling
5. Feature Engineering
6. Exploratory Data Analysis
7. Unsupervised Learning
8. Supervised Learning
9. Model Evaluation
10. Feature Importance and Explainability

## Data Preprocessing

- Missing value analysis
- Removal of unnecessary features
- Label encoding
- Ordinal encoding
- StandardScaler
- MinMaxScaler
- Workplace Support Score feature engineering
- Stratified 80:20 train-test split
- SMOTE applied to training data

## Unsupervised Learning

### Algorithms

- K-Means Clustering
- Hierarchical Clustering (Ward Linkage)

### Evaluation Techniques

- Elbow Method
- Silhouette Score
- Principal Component Analysis (PCA)
- Hierarchical Clustering Dendrogram

### Reported Clustering Results

| Algorithm | Number of Clusters | Silhouette Score |
|---|---:|---:|
| K-Means | 3 | 0.1230 |
| Hierarchical Clustering | 3 | 0.1565 |

The results indicate weak cluster separation. The identified groups represent exploratory patterns rather than clinically validated mental health categories.

## Supervised Learning

### Models

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

### Reported Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 95.38% | 68.33% | 100.00% | 81.19% | 99.90% |
| Decision Tree | 90.02% | 50.00% | 65.85% | 56.84% | 87.69% |
| Random Forest | 94.89% | 79.41% | 65.85% | 72.00% | 98.91% |
| SVM (RBF) | 97.08% | 80.85% | 92.68% | 86.36% | 99.45% |

### Best Performing Model

Support Vector Machine (RBF Kernel) achieved the highest reported accuracy and F1-score.

- Accuracy: 97.08%
- Precision: 80.85%
- Recall: 92.68%
- F1-Score: 86.36%
- ROC-AUC: 99.45%

These results represent academic test-set performance and have not been independently or clinically validated.

## Model Explainability

The project explores feature importance using:

- Random Forest Feature Importance
- SHAP Summary Analysis

The analysis examines the contribution of demographic, occupational, lifestyle, and mental health-related features to model predictions.

Feature importance does not establish causation.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/htet-htet-nweni-kyaw/mental-health-depression-prediction.git
```

### 2. Navigate to the repository

```bash
cd mental-health-depression-prediction
```

### 3. Install dependencies

Python 3.12 is recommended.

```bash
pip install -r requirements.txt
```

### 4. Prepare the datasets

Obtain both datasets from their original sources.

Place the datasets in the expected Dataset directory and adjust the relative paths in the notebook if necessary.

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `mental_health_depression_ML_fixed.ipynb` and run the cells sequentially.

## Project Limitations

- Limited dataset representativeness.
- Synthetic data used for clustering.
- Class imbalance in the classification dataset.
- Weak separation between identified clusters.
- Potential bias in self-reported information.
- No external clinical validation.
- Limited generalisability to other populations.

## Ethical Considerations

This project is intended for academic and educational purposes only.

The models are not clinical diagnostic tools and must not be used for employment decisions, individual mental health screening, or medical recommendations.

Mental health information must be handled with appropriate privacy, confidentiality, and fairness safeguards.

## Academic Information

- University: Albukhary International University
- Programme: Bachelor of Computer Science
- Course: CCS2213 Machine Learning
- Academic Session: 2025/2026
- Project Type: Academic Group Project

## Project Contributors

- May Mon Ko Ko — Data Preprocessing
- Htet Htet Nweni Kyaw — Report Writing and Presentation
- Min Khant Maung — Supervised Learning
- Aung Zay Yan Phyo — Supervised Learning
- Syed Aliff Hilmi Bin Syed Abd Khadir — Unsupervised Learning

## Acknowledgements

Special thanks to the original dataset creators, Kaggle, and the open-source Python machine learning community.
