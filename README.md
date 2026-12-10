# Task 1: Data Cleaning & Preprocessing (Titanic Dataset)

AI & ML Internship — Task 1

## Objective
Learn how to clean and prepare raw data for Machine Learning.

## Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## Files

| File | Description |
|---|---|
| `Task1_Data_Cleaning_Preprocessing.ipynb` | Main notebook with code, outputs and explanations |
| `Titanic-Dataset.csv` | Original raw dataset (891 rows, 12 columns) |
| `titanic_cleaned.csv` | Final cleaned dataset (749 rows, 10 columns) |
| `*.png` | Missing-value heatmap and before/after outlier boxplots |

## Steps Performed

1. **Explored the data** — shape, data types, summary statistics, missing values.
   Missing values found in `Age` (177), `Cabin` (687) and `Embarked` (2).
2. **Handled missing values**
   - `Age` → filled with median age of each `Pclass` + `Sex` group
   - `Embarked` → filled with mode (`S`)
   - `Cabin` → too many nulls (~77%), replaced with a `HasCabin` (0/1) flag
   - Dropped `PassengerId`, `Name`, `Ticket` (identifiers / free text)
3. **Encoded categorical features**
   - `Sex` → label encoding (male = 0, female = 1)
   - `Embarked` → one-hot encoding (`Embarked_Q`, `Embarked_S`)
4. **Detected and removed outliers** — boxplots for `Age`, `Fare`, `SibSp`, `Parch`; outliers in `Age` and `Fare` removed using the IQR rule (142 rows removed).
5. **Standardized numerical features** — `Age`, `Fare`, `SibSp`, `Parch` scaled with `StandardScaler` (mean 0, std 1).

## Visuals

**Missing values**
![Missing values](missing_values_heatmap.png)

**Before outlier removal**
![Before](boxplots_before.png)

**After outlier removal**
![After](boxplots_after.png)

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Task1_Data_Cleaning_Preprocessing.ipynb
```

## Interview Questions

**1. What are the different types of missing data?**
- **MCAR (Missing Completely At Random):** missingness has no relation to any data.
- **MAR (Missing At Random):** missingness depends on other observed columns (e.g. age missing more often for 3rd class passengers).
- **MNAR (Missing Not At Random):** missingness depends on the missing value itself (e.g. people with high income not reporting income).

**2. How do you handle categorical variables?**
Convert them to numbers using label encoding (binary or ordered categories), one-hot encoding (unordered categories), or ordinal / target encoding. Rare categories can be grouped together first.

**3. What is the difference between normalization and standardization?**
- **Normalization (Min-Max):** scales values to a fixed range, usually 0–1. `x' = (x - min) / (max - min)`. Sensitive to outliers.
- **Standardization (Z-score):** gives mean 0 and std 1. `z = (x - mean) / std`. Better when data has outliers or is roughly normal.

**4. How do you detect outliers?**
Boxplots, the IQR rule (`< Q1 - 1.5·IQR` or `> Q3 + 1.5·IQR`), Z-score (`|z| > 3`), scatter plots, and model-based methods like Isolation Forest.

**5. Why is preprocessing important in ML?**
Real data has missing values, text categories, different scales and noise. Models need clean numeric input; preprocessing improves accuracy, speeds up training and prevents misleading results ("garbage in, garbage out").

**6. What is one-hot encoding vs label encoding?**
- **Label encoding:** each category gets an integer (male = 0, female = 1). Simple, but implies an order — fine for binary or ordinal data.
- **One-hot encoding:** creates a separate 0/1 column for each category. No false order, but adds more columns.

**7. How do you handle data imbalance?**
Oversampling the minority class (e.g. SMOTE), undersampling the majority class, using class weights, and judging the model with precision, recall, F1 or ROC-AUC instead of plain accuracy.

**8. Can preprocessing affect model accuracy?**
Yes, a lot. Good imputation, correct encoding, scaling (important for KNN, SVM, logistic regression) and outlier handling usually improve accuracy. Wrong preprocessing, like data leakage or dropping useful data, can hurt it.
