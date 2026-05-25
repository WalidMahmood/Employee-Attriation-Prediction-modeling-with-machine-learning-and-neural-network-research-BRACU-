# Employee Attrition Project

This repository contains a complete, detailed notebook-based analysis of an employee attrition dataset. The notebook covers end-to-end work: data loading, exploratory analysis, preprocessing, feature engineering, multiple model baselines, hyperparameter tuning, final test evaluation, a neural network baseline, and an unsupervised clustering section.

## Project Files
- FarhanLabib22201635_WalidMahmood_22201456_422_09_team04.ipynb
- employee attriation dataset.csv

## Environment and Dependencies
The notebook was created in a Colab-style environment and uses both classic ML and deep learning libraries.

Core stack:
- Python 3.9+
- numpy, pandas
- matplotlib, seaborn
- scikit-learn

Additional packages used in the notebook:
- xgboost
- imbalanced-learn
- torch, torchvision

## How to Run
1. Open the notebook in Jupyter or VS Code.
2. If running locally, update the dataset path used in the notebook:
    - Current path in notebook: /content/employee attriation dataset.csv
    - Local path expected in this repo: employee attriation dataset.csv
3. Run cells top-to-bottom to reproduce outputs.

## Dataset Loading
The dataset is loaded from a CSV file.
- File: employee attriation dataset.csv
- Target column: Attrition
- Initial load uses: pd.read_csv("/content/employee attriation dataset.csv")

## Exploratory Data Analysis (EDA)
The notebook walks through a structured EDA process with explicit questions and visualizations.

### Dataset overview and structure
- Uses df.info() and df.describe() to inspect:
   - Column types
   - Basic statistics (count, mean, std, min, quartiles, max)
- Computes the number of rows and columns:
   - num_rows, num_features = df.shape

### Problem framing
- The target variable is Attrition.
- It is framed as a classification task (binary outcomes).
- The notebook confirms the unique target values using:
   - df['Attrition'].unique()

### Feature types
- Separates categorical vs quantitative features:
   - categorical_features = df.select_dtypes(include=['object'])
   - quantitative_features = df.select_dtypes(include=[np.number])
- Checks if any features are missing from the type split.

### Correlation analysis
- Computes correlation for numerical features:
   - correlation_matrix = df.select_dtypes(include=['number']).corr()
- Visualizes a heatmap with seaborn:
   - sns.heatmap(correlation_matrix, annot=True, fmt='.3f', cmap='coolwarm')

### Correlation interpretation
The notebook includes written interpretation with key takeaways:
- Direction and strength of relationships.
- Redundancy and multicollinearity awareness.
- Feature selection implications.

### Irrelevant feature removal
Drops non-informative columns if present:
- id
- EmployeeCount
- StandardHours
- Over18

### High-correlation feature pruning
- Sets a correlation threshold of 0.9.
- Builds an upper-triangular correlation matrix.
- Identifies features to drop if highly correlated.

### Class imbalance analysis
The notebook verifies and visualizes class imbalance:
- Bar chart of class counts
- Bar chart of class percentages with labels

### Additional EDA summaries
- Numerical descriptive stats and categorical summaries:
   - df_cleaned.describe(include=[np.number])
   - df_cleaned.describe(include=['object'])
- Variance of numerical features
- Skewness of numerical features

### Skewness interpretation
Includes a table of skewness values and interpretation for each numeric feature, with clear rules:
- ~0: symmetric
- > 0.5 or < -0.5: moderately skewed
- > 1 or < -1: highly skewed

### Skewness reduction via log transform
- Identifies highly skewed features where |skew| > 1.
- Applies log1p transform to those features (excluding Attrition).
- Re-computes skewness and prints a comparison table.

### Histograms and outlier inspection
- Plots histograms for numeric features.
- Creates per-feature boxplots to visualize outliers.
- Lists unique value counts per feature.

### Missing values check
- Confirms missing values per column with:
   - df_transformed.isnull().sum()

### Categorical cardinality
- Computes and plots unique value counts for categorical features.

### Correlation with target (multiple methods)
Calculates correlation between numeric features and Attrition using:
- Pearson
- Spearman
- Kendall
Then visualizes each as a heatmap.

### Density plots
- KDE plots for each numerical column.
- Adds mean and median lines for each distribution.

## Data Preprocessing and Feature Engineering
The notebook implements a standard preprocessing pipeline with explicit steps.

### Missing values handling
- Checks missing values and imputes:
   - Numeric columns -> median
   - Categorical columns -> mode
- If no missing values, it prints a message.

### Categorical encoding
- Label encoding for binary categorical columns.
- One-hot encoding for categorical columns with more than two categories:
   - pd.get_dummies(..., drop_first=True)

### Feature scaling
- StandardScaler is applied to all numeric features except Attrition.

### Train, validation, test splits
- Splits into train and test:
   - test_size=0.2
   - stratify=y
   - random_state=42
- Creates a validation set from the training data:
   - validation split size=0.2
   - stratify=y_train

## Supervised Models (Baseline + Validation)
The notebook trains and compares multiple classification models on the training and validation split.

### Models evaluated
- K-Nearest Neighbors (KNN)
- Decision Tree (class_weight='balanced')
- Logistic Regression (class_weight='balanced')
- Naive Bayes (GaussianNB)
- Random Forest (class_weight='balanced')
- XGBoost (scale_pos_weight based on class imbalance)

### Metrics tracked
For each model on train and validation:
- Accuracy
- Precision
- Recall
- F1 Score
- AUC (when predict_proba is available)

### Outputs generated
- Bar plots comparing train vs validation metrics
- Confusion matrices for train and validation
- ROC curves on validation data
- Classification reports for train and validation

## Hyperparameter Tuning (Overfitting Control)
Focused on improving minority-class F1 using RandomizedSearchCV.

### Target metric
- minority class F1 (pos_label=1)

### Tuned models
- Decision Tree (balanced, with max_depth, min_samples_leaf, min_samples_split, ccp_alpha, max_features)
- Random Forest (balanced, with n_estimators, max_depth, min_samples_leaf, min_samples_split, max_features)
- XGBoost (scale_pos_weight and regularization + sampling hyperparameters)

### Evaluation
For each tuned model, the notebook prints classification reports on:
- Training set
- Validation set

### Model registry update
The tuned models are added back into the models dictionary for final testing.

## Final Evaluation on Test Set
All models in the registry (baseline + tuned) are evaluated on the test split.

### Test metrics recorded
- Accuracy
- Precision
- Recall
- F1 Score
- AUC

### Outputs generated
- Test metric comparison bar chart
- Test confusion matrices
- Test ROC curves
- Test classification reports

### Test Set Leaderboard (Scores)
The following scores are taken from the test-set confusion matrices and ROC curves stored in the notebook outputs. Metrics are computed for the positive class (Attrition = 1).

| Model | Accuracy | Precision | Recall | F1 Score | AUC |
| --- | --- | --- | --- | --- | --- |
| KNN | 0.887 | 1.000 | 0.050 | 0.095 | 0.67 |
| Decision Tree | 0.872 | 0.444 | 0.300 | 0.358 | 0.62 |
| Logistic Regression | 0.783 | 0.319 | 0.725 | 0.443 | 0.81 |
| Naive Bayes | 0.690 | 0.229 | 0.675 | 0.342 | 0.72 |
| Random Forest | 0.881 | 0.500 | 0.025 | 0.048 | 0.82 |
| XGBoost | 0.875 | 0.458 | 0.275 | 0.344 | 0.80 |
| Decision Tree (Tuned) | 0.801 | 0.304 | 0.525 | 0.385 | 0.69 |
| Random Forest (Tuned) | 0.845 | 0.380 | 0.475 | 0.422 | 0.81 |
| XGBoost (Tuned) | 0.866 | 0.442 | 0.475 | 0.458 | 0.82 |
| Neural Network | 0.878 | 0.480 | 0.300 | 0.369 | 0.75 |

## Neural Network Model
The notebook includes a neural network baseline with resampling.

### Data preparation
- Separates features and target
- Converts all features to float32 numpy arrays
- Train/test split with stratification
- Applies SMOTE on training data
- Creates a validation split from the resampled training data

### Model architecture
- Fully connected MLP:
   - Input -> Linear(64) -> ReLU -> Linear(32) -> ReLU -> Linear(1)
- Sigmoid activation at the output

### Training setup
- Loss: BCEWithLogitsLoss with class weights
- Optimizer: SGD (lr=0.01, momentum=0.9)
- Epochs: 50

### Neural network evaluation
- Prints training and validation loss per epoch
- Computes test confusion matrix
- Plots ROC curve and AUC
- Prints classification report
- Plots bar chart of precision/recall/f1 by class

## Unsupervised Learning (Clustering)
The notebook explores clustering after removing the target.

### SSE (Elbow) analysis
- Computes SSE for k=1..29
- Plots SSE vs K to choose a cluster count

### KMeans clustering
- Applies one-hot encoding before clustering
- Fits KMeans with a selected k (example: k=5)
- Stores cluster labels as a new column

### PCA visualization
- Reduces to 2 components for visualization
- Plots clusters with centroids

### Cluster evaluation
- Computes silhouette score for the chosen k

## Notes and Practical Considerations
- The notebook includes Colab-style pip install commands (e.g., !pip install xgboost).
- If running locally, install dependencies before running cells.
- The dataset is imbalanced; this is addressed via class weights and SMOTE.
- Scaling is applied after encoding and before model training.

## Reproducibility and Output
- Random seeds are set in multiple models (random_state=42).
- Results are generated through visualizations and printed reports.
- The notebook does not export model artifacts by default.

## Repository Scope
This repository is only for the employee attrition project. All other coursework files have been removed from the repo.

## Citation
If you use this project, reference the notebook and dataset included in this repository.
