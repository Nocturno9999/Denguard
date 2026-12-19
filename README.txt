# DengGuard
## Machine Learning-Based Dengue Screening System

An end-to-end machine learning project for preliminary dengue screening using routine Complete Blood Count (CBC) measurements. Developed as the group project for **AIT201: Applied Machine Learning** at Xiamen University Malaysia.

**Python · Scikit-learn · Pandas · NumPy · Streamlit · Jupyter Notebook · GitHub**

---

## Overview

DengGuard is a machine learning-based screening system designed to identify potential dengue-positive cases using demographic and hematological measurements.

The system analyses routine CBC-related patient data and uses trained classification models to estimate whether a patient is likely to be dengue-positive or dengue-negative.

The project follows a complete machine learning workflow, from dataset preparation and exploratory analysis to model development, evaluation, and application integration.

Its main components include:

- **Data preparation** — cleaning, duplicate removal, feature encoding, feature engineering, and scaling.
- **Exploratory Data Analysis** — investigating feature distributions, correlations, and differences between dengue-positive and dengue-negative patients.
- **Feature selection** — identifying informative demographic and hematological predictors.
- **Machine learning classification** — developing and comparing nine successfully evaluated machine learning algorithms.
- **Model evaluation** — assessing performance using cross-validation and held-out test data, with particular emphasis on recall.
- **Screening application** — integrating the machine learning workflow into a user-facing application.

The system is intended to support preliminary screening and does not replace laboratory confirmation or professional medical assessment.

---

## Dataset

The project uses a dengue-related hematological dataset collected at **Jamalpur General Hospital, Bangladesh**.

| Dataset characteristic | Value |
|---|---:|
| Original records | 1,523 |
| Duplicate records removed | 12 |
| Final records | 1,511 |
| Demographic and hematological features | 18 |
| Training records | 1,208 |
| Testing records | 303 |
| Train-test ratio | 80:20 |

The dataset was divided using a **stratified train-test split** with `random_state=42`, preserving the original class proportions across the training and testing subsets.

The training data was also used for stratified 5-fold cross-validation to support model comparison and evaluation.

---

## Machine Learning Workflow

The project follows these development stages:

1. **Data acquisition** — obtaining the dengue hematological dataset.
2. **Data preprocessing** — checking data quality, removing duplicates, encoding variables, and preparing features.
3. **Feature engineering** — preparing relevant hematological predictors.
4. **Exploratory Data Analysis** — analysing distributions, relationships, and class differences.
5. **Feature selection** — identifying informative predictors.
6. **Data splitting** — creating stratified training and testing subsets.
7. **Model development** — training multiple traditional machine learning algorithms.
8. **Hyperparameter optimisation** — searching for suitable model configurations using cross-validation.
9. **Model evaluation** — comparing classification metrics and confusion matrices.
10. **Final model assessment** — identifying a suitable recall-oriented screening model.
11. **Application integration** — bringing the trained models into the screening application.

---

## Models Developed

Nine successfully evaluated machine learning algorithms were compared.

| Model | Algorithm |
|---|---|
| Logistic Regression | Linear classification |
| K-Nearest Neighbors | Distance-based classification |
| Naive Bayes | Probabilistic classification |
| Decision Tree | Tree-based classification |
| Random Forest | Ensemble learning |
| AdaBoost | Adaptive boosting |
| Linear SVM | Linear support vector classification |
| RBF SVM | Non-linear support vector classification |
| Multi-Layer Perceptron | Neural-network-based classification |

Gradient Boosting was also explored, but its implementation encountered a compatibility issue and it was excluded from the successful model comparison.

---

## Model Evaluation

The evaluation process prioritises **Recall**, because failing to identify an actual dengue-positive case is an important concern in a preliminary screening application.

The models were assessed using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrices
- Stratified cross-validation

### Results — Held-out Test Set

The following table summarises the main results reported for the successfully evaluated models.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| AdaBoost | 0.749 | 0.739 | **0.981** | 0.843 |
| Logistic Regression | 0.739 | 0.735 | 0.971 | 0.836 |
| MLP | 0.726 | 0.724 | 0.971 | 0.830 |
| Random Forest | **0.756** | 0.750 | 0.966 | **0.845** |
| Linear SVM | 0.736 | 0.734 | 0.966 | 0.834 |
| RBF SVM | 0.752 | 0.749 | 0.962 | 0.842 |
| KNN | 0.739 | **0.755** | 0.918 | 0.829 |
| Decision Tree | 0.756 | 0.770 | 0.918 | 0.838 |
| Naive Bayes | 0.743 | 0.766 | 0.899 | 0.827 |

### Selected Screening Model — AdaBoost

AdaBoost was provisionally selected as the recall-oriented screening model.

At the default classification threshold of 0.50, its held-out test performance was:

| Metric | Result |
|---|---:|
| Test Recall | 0.9808 |
| Test Precision | 0.7391 |
| Test F1-score | 0.8430 |
| Correctly identified positive cases | 204 / 208 |
| False negatives | 4 |
| False positives | 72 |

Although AdaBoost achieved the highest test recall, it also produced a considerable number of false positives. This trade-off is important when interpreting its suitability for screening.

Random Forest achieved the highest test F1-score (0.8453), illustrating the difference between maximising recall and balancing precision with recall.

The classification threshold should therefore be considered carefully when adapting the model for further testing.

---

## Application

The project includes a user-facing application designed to make the trained machine learning workflow accessible.

The application is intended to:

- Accept relevant demographic and hematological patient measurements.
- Process inputs using the project's preprocessing workflow.
- Generate a dengue screening prediction.
- Present the model's classification output to the user.

The application is intended for educational and preliminary screening purposes, not independent clinical diagnosis.

---

## Repository Structure

The project is organised into a shared GitHub repository containing the individual development work, consolidated execution notebook, supporting source code, models, and results.

```text
DengGuard/
│
├── app/
│   └── app.py
│
├── data/
│
├── models/
│
├── notebooks/
│   ├── 01_data_prep.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_models_lr_knn_nb.ipynb
│   ├── 04_models_trees_ensembles.ipynb
│   ├── 05_models_svm_mlp.ipynb
│   ├── 06_evaluation_comparison.ipynb
│   └── 07_run_all.ipynb
│
├── results/
│
├── src/
│   ├── preprocess.py
│   └── evaluate.py
│
├── README.md
└── requirements.txt
```

The consolidated notebook combines the individual contributions into a unified machine learning workflow.

---

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd DengGuard
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

If a requirements file is not available, the main development libraries include:

```bash
python -m pip install pandas numpy scikit-learn matplotlib seaborn joblib streamlit imbalanced-learn jupyter
```

### 3. Run the application

```bash
python -m streamlit run app/app.py
```

### 4. Run the consolidated notebook

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open `notebooks/07_run_all.ipynb` and execute the cells from top to bottom.

**Note:** Keep the original project directory structure intact so that dataset, model, and results paths resolve correctly.

---

## Limitations

The project has several limitations that must be considered when interpreting its results:

- **Dataset scope:** The dataset contains 1,511 records from a single hospital source.
- **External validation:** The models have not been independently validated on a separate external clinical dataset.
- **False positives:** The selected AdaBoost model achieves high recall but also produces a substantial number of false-positive predictions.
- **Generalisation:** Performance on the held-out test set does not guarantee equivalent performance on patients from other hospitals or populations.
- **Clinical limitations:** CBC-based machine learning predictions cannot independently confirm dengue infection.

These limitations mean that DengGuard should be interpreted as a preliminary screening aid rather than a clinically validated diagnostic system.

---

## Future Work

Potential improvements include:

- External validation using independent dengue datasets.
- Evaluation on larger and more diverse patient populations.
- Further classification threshold optimisation using training or out-of-fold predictions.
- Improved handling of false-positive predictions.
- Additional feature engineering and model calibration.
- Further application development and usability testing.
- Integration with laboratory-confirmation workflows, subject to appropriate clinical validation.

---

## Team

**Group Project — AIT201 Applied Machine Learning**  
Xiamen University Malaysia

| Student ID | Name | Role |
|---|---|---|
| AIT2509120 | Chikhi Mohamed Yahia | Project Leader |
| — | Tarek Ben Slimen | Data Preparation & Application |
| — | Member 3 | EDA & Feature Selection |
| — | Member 4 | Logistic Regression, KNN & Naive Bayes |
| — | Ulykhpan Arsen | Decision Trees & Ensemble Models |
| — | Aissat Fethi Malik | SVM & MLP |
| — | Rana Saim Ahmed | Model Evaluation & Interpretation |

---

## References

The project draws upon research and resources relating to dengue, hematological indicators, and machine learning classification.

Key references include:

- Nirob et al. (2025). Dengue-related hematological dataset. *Data in Brief*. https://doi.org/10.1016/j.dib.2025.111664
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- World Health Organization. (2025). Dengue and severe dengue.
- Additional dengue, CBC, feature engineering, and algorithm references are documented in the project report.

---

## Disclaimer

DengGuard is an academic machine learning project developed for educational and research purposes. It is not a certified medical device and has not been clinically validated for diagnosis or treatment decisions.

Predictions should not replace laboratory testing, professional medical advice, or assessment by qualified healthcare professionals.

---

## Acknowledgements

Developed as part of AIT201 Applied Machine Learning at Xiamen University Malaysia, with contributions from all members of the project team and guidance from the course lecturer.
