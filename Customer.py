# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.cluster import KMeans, AgglomerativeClustering


# ==============================
# 2. Load Dataset
# ==============================
df = pd.read_csv(r"E:\Study_Material\Data Analyst\Resume Projects\Customer Churn\customer_churn.csv")

print(df.head())
print(df.info())


# ==============================
# 3. Data Cleaning
# ==============================

# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing values (fixed warning)
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Remove duplicates
print("\nDuplicate Rows:", df.duplicated().sum())
df.drop_duplicates(inplace=True)

# Drop unnecessary column
df.drop('customerID', axis=1, inplace=True)


# ==============================
# 4. EDA
# ==============================

# Churn distribution
plt.figure()
sns.countplot(x='Churn', data=df)
plt.title("Churn Distribution")
plt.show()

# Monthly Charges vs Churn
plt.figure()
sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title("Monthly Charges vs Churn")
plt.show()

# Contract vs Churn
plt.figure()
sns.countplot(x='Contract', hue='Churn', data=df)
plt.xticks(rotation=30)
plt.title("Contract vs Churn")
plt.show()

# Tenure vs Churn
plt.figure()
sns.boxplot(x='Churn', y='tenure', data=df)
plt.title("Tenure vs Churn")
plt.show()

# Correlation heatmap (FIXED)
plt.figure(figsize=(10,6))
numeric_df = df.select_dtypes(include=['int64','float64'])
sns.heatmap(numeric_df.corr(), cmap='coolwarm', annot=True)
plt.title("Correlation Heatmap")
plt.show()


# ==============================
# 5. Outlier Detection + Capping
# ==============================

numerical_col = df.select_dtypes(include=['int64','float64']).columns

# Boxplots
plt.figure(figsize=(10,7))
for i, col in enumerate(numerical_col, 1):
    plt.subplot(2, 3, i)
    sns.boxplot(x=df[col])
    plt.title(col)
plt.tight_layout()
plt.show()

# Capping
def cap_outliers(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df[col] = np.where(df[col] < lower, lower, df[col])
    df[col] = np.where(df[col] > upper, upper, df[col])

for col in numerical_col:
    cap_outliers(df, col)


# ==============================
# 6. Encoding
# ==============================
le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])


# ==============================
# 7. Features & Target
# ==============================
X = df.drop('Churn', axis=1)
y = df['Churn']


# ==============================
# 8. Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# 9. Scaling
# ==============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ==============================
# 10. Models & Evaluation
# ==============================
models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB()
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print("\n==============================")
    print(name)
    print("Accuracy:", acc)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


# ==============================
# 11. Feature Importance
# ==============================
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)

importances = rf_model.feature_importances_
feature_names = X.columns

feat_imp = pd.Series(importances, index=feature_names)
feat_imp.sort_values().plot(kind='barh')
plt.title("Feature Importance")
plt.show()


# ==============================
# 12. K-Means Clustering
# ==============================
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

df['KMeans_Cluster'] = clusters

print("\nKMeans Cluster vs Churn:")
print(df.groupby('KMeans_Cluster')['Churn'].mean())


# ==============================
# 13. Hierarchical Clustering
# ==============================
hc = AgglomerativeClustering(n_clusters=3)
hc_clusters = hc.fit_predict(X)

df['Hierarchical_Cluster'] = hc_clusters

print("\nHierarchical Cluster vs Churn:")
print(df.groupby('Hierarchical_Cluster')['Churn'].mean())


# ==============================
# 14. High-Risk Customers
# ==============================
risk_clusters = df.groupby('KMeans_Cluster')['Churn'].mean()

print("\nHigh Risk Clusters:")
print(risk_clusters.sort_values(ascending=False))


# ==============================
# Model Comparison Graph
# ==============================

results_df = pd.DataFrame(results.items(), columns=['Model', 'Accuracy'])

# Sort for better visualization
results_df = results_df.sort_values(by='Accuracy', ascending=False)

plt.figure()
plt.bar(results_df['Model'], results_df['Accuracy'])

plt.title("Model Comparison (Accuracy)")
plt.xlabel("Models")
plt.ylabel("Accuracy")

plt.xticks(rotation=30)
plt.tight_layout()
plt.show()