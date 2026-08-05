# ============================================================
# Python Version of Notebook: app.ipynb
# ============================================================
import os
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for terminal execution

# Set working directory to script directory for relative file paths
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Helper display function for console execution
def display(obj):
    print(obj)

# ============================================================
# # BigBasket Products - Classification & Regression Machine Learning Pipeline
#
# Notebook ini berisi analisis data eksploratif (EDA), *feature engineering*, serta pembuatan dan evaluasi model **Klasifikasi** dan **Regresi** menggunakan dataset BigBasket-Products.csv.
#
# ---
#
# ## Tujuan Project
# 1. **Klasifikasi (Classification)**: Memprediksi **category** (Kategori Produk dari 11 kelas utama seperti *Beauty & Hygiene*, *Gourmet & World Food*, *Kitchen, Garden & Pets*, dll.) berdasarkan nama produk, tipe, dan brand.
# 2. **Regresi (Regression)**: Memprediksi **sale_price** (Harga Jual Produk secara kontinu) berdasarkan harga pasar (market_price), persentase diskon, rating, dan kategori produk.
# ============================================================

# Import Library Utama
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Model & Preprocessing Scikit-Learn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

# Klasifikasi
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

# Regresi
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Styling Visualisasi
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.size"] = 11
plt.rcParams["figure.figsize"] = (10, 6)

# ============================================================
# ## 1. Data Loading & Initial Exploration
# ============================================================

# Load Dataset
df = pd.read_csv('BigBasket-Products.csv')

print("Dimensi Data (Baris, Kolom):", df.shape)
print("\n--- 5 Baris Pertama Data ---")
display(df.head())

print("\n--- Informasi Tipe Data & Missing Values ---")
df.info()

# ============================================================
# ## 2. Exploratory Data Analysis (EDA)
# ============================================================

# Statistik Deskriptif Variabel Numerik
print("Statistik Deskriptif Numerik:")
display(df.describe().T)

# Visualisasi Distribusi Kategori Produk
plt.figure(figsize=(12, 6))
order = df['category'].value_counts().index
ax = sns.countplot(data=df, y='category', order=order, palette='viridis')
plt.title('Distribusi Produk Berdasarkan Kategori', fontsize=14, fontweight='bold')
plt.xlabel('Jumlah Produk')
plt.ylabel('Kategori')
for p in ax.patches:
    ax.annotate(f"{int(p.get_width()):,}", (p.get_width() + 100, p.get_y() + p.get_height() / 2),
                ha='left', va='center', fontsize=10)
plt.tight_layout()
plt.show()

# Visualisasi Perbandingan Sale Price vs Market Price
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.histplot(df['sale_price'], kde=True, bins=50, ax=axes[0], color='blue')
axes[0].set_title('Distribusi Sale Price', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Sale Price (INR)')

sns.histplot(df['market_price'], kde=True, bins=50, ax=axes[1], color='green')
axes[1].set_title('Distribusi Market Price', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Market Price (INR)')

plt.tight_layout()
plt.show()

# ============================================================
# ## ️ 3. Preprocessing & Feature Engineering
# ============================================================

# Handling Missing Values
df['rating'] = df['rating'].fillna(df.groupby('category')['rating'].transform('median'))
df['rating'] = df['rating'].fillna(df['rating'].median())
df['brand'] = df['brand'].fillna('Unknown')
df['product'] = df['product'].fillna('Unknown')
df['description'] = df['description'].fillna('No description')

# Feature Engineering
df['discount_amount'] = (df['market_price'] - df['sale_price']).clip(lower=0)
df['discount_percentage'] = ((df['discount_amount'] / df['market_price']) * 100).clip(lower=0, upper=100)
df['product_name_len'] = df['product'].apply(len)
df['desc_len'] = df['description'].apply(len)

print("Jumlah missing values setelah perbaikan:")
print(df.isnull().sum())

print("\nFitur Baru yang Dibuat:")
display(df[['sale_price', 'market_price', 'discount_amount', 'discount_percentage', 'rating', 'product_name_len', 'desc_len']].head())

# ============================================================
# ## ️ 4. Model Klasifikasi (Predicting Product Category)
#
# Tujuan: Memprediksi target **category** (Multi-class Classification) menggunakan gabungan fitur teks product, brand, dan type melalui ekstraksi **TF-IDF**.
# ============================================================

# Persiapan Data Klasifikasi
X_cls_raw = df['product'] + " " + df['brand'] + " " + df['type']
y_cls_raw = df['category']

# Encoding Target Variable
le_category = LabelEncoder()
y_cls = le_category.fit_transform(y_cls_raw)

# Train Test Split (80% Train, 20% Test)
X_train_cls_text, X_test_cls_text, y_train_cls, y_test_cls = train_test_split(
    X_cls_raw, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

# TF-IDF Feature Extraction
tfidf = TfidfVectorizer(max_features=1500, stop_words='english')
X_train_cls_vec = tfidf.fit_transform(X_train_cls_text)
X_test_cls_vec = tfidf.transform(X_test_cls_text)

print(f"Bentuk Matriks TF-IDF Train: {X_train_cls_vec.shape}")
print(f"Bentuk Matriks TF-IDF Test: {X_test_cls_vec.shape}")

# Training & Evaluation Beberapa Model Klasifikasi
cls_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=15, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=50, max_depth=5, random_state=42)
}

cls_results = []
best_cls_model = None
best_cls_acc = 0
best_cls_name = ""

for name, model in cls_models.items():
    model.fit(X_train_cls_vec, y_train_cls)
    y_pred = model.predict(X_test_cls_vec)
    
    acc = accuracy_score(y_test_cls, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test_cls, y_pred, average='weighted')
    
    cls_results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1
    })
    
    if acc > best_cls_acc:
        best_cls_acc = acc
        best_cls_model = model
        best_cls_name = name

cls_df = pd.DataFrame(cls_results).sort_values(by="Accuracy", ascending=False)
print("--- Hasil Performa Model Klasifikasi ---")
display(cls_df)

# Visualisasi Perbandingan Akurasi Klasifikasi
plt.figure(figsize=(10, 5))
ax = sns.barplot(data=cls_df, x='Model', y='Accuracy', palette='magma')
plt.title('Perbandingan Akurasi Model Klasifikasi', fontsize=14, fontweight='bold')
plt.ylim(0, 1.0)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.4f}", (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                ha='center', va='center', color='white', fontweight='bold', fontsize=11)
plt.tight_layout()
plt.show()

# Heatmap Confusion Matrix Model Terbaik
y_pred_best = best_cls_model.predict(X_test_cls_vec)
cm = confusion_matrix(y_test_cls, y_pred_best)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le_category.classes_,
            yticklabels=le_category.classes_)
plt.title(f'Confusion Matrix - {best_cls_name}', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Category')
plt.ylabel('True Category')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# ============================================================
# ## 5. Model Regresi (Predicting Sale Price)
#
# Tujuan: Memprediksi target kontinu **sale_price** menggunakan fitur numerik (market_price, discount_percentage, rating, desc_len, product_name_len) dan fitur kategorikal (category, sub_category).
# ============================================================

# Persiapan Feature Matrix & Target untuk Regresi
num_features = ['market_price', 'discount_percentage', 'rating', 'desc_len', 'product_name_len']
cat_features = ['category', 'sub_category']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)
    ]
)

X_reg = df[num_features + cat_features]
y_reg = df['sale_price']

# Train Test Split (80% Train, 20% Test)
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

X_train_reg_proc = preprocessor.fit_transform(X_train_reg)
X_test_reg_proc = preprocessor.transform(X_test_reg)

print(f"Bentuk Feature Matrix Regresi Train: {X_train_reg_proc.shape}")
print(f"Bentuk Feature Matrix Regresi Test: {X_test_reg_proc.shape}")

# Training & Evaluation Beberapa Model Regresi
reg_models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Decision Tree Regressor": DecisionTreeRegressor(max_depth=12, random_state=42),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1),
    "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, max_depth=6, random_state=42)
}

reg_results = []
best_reg_model = None
best_reg_r2 = -1
best_reg_name = ""

for name, model in reg_models.items():
    model.fit(X_train_reg_proc, y_train_reg)
    y_pred = model.predict(X_test_reg_proc)
    
    mae = mean_absolute_error(y_test_reg, y_pred)
    mse = mean_squared_error(y_test_reg, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_reg, y_pred)
    
    reg_results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })
    
    if r2 > best_reg_r2:
        best_reg_r2 = r2
        best_reg_model = model
        best_reg_name = name

reg_df = pd.DataFrame(reg_results).sort_values(by="R2 Score", ascending=False)
print("--- Hasil Performa Model Regresi ---")
display(reg_df)

# Visualisasi Perbandingan R2 Score
plt.figure(figsize=(10, 5))
ax = sns.barplot(data=reg_df, x='Model', y='R2 Score', palette='viridis')
plt.title('Perbandingan R² Score Model Regresi', fontsize=14, fontweight='bold')
plt.ylim(0, 1.0)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.4f}", (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                ha='center', va='center', color='white', fontweight='bold', fontsize=11)
plt.tight_layout()
plt.show()

# Visualisasi Prediksi vs Actual Value untuk Model Terbaik
y_pred_reg_best = best_reg_model.predict(X_test_reg_proc)

plt.figure(figsize=(8, 6))
plt.scatter(y_test_reg, y_pred_reg_best, alpha=0.3, color='teal')
plt.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 'r--', lw=2, label='Ideal Perfect Fit')
plt.title(f'Actual vs Predicted Sale Price ({best_reg_name})', fontsize=14, fontweight='bold')
plt.xlabel('Actual Sale Price (INR)')
plt.ylabel('Predicted Sale Price (INR)')
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# ## 6. Kesimpulan & Penutup
#
# - **Model Klasifikasi Terbaik**: Berhasil mengklasifikasikan kategori produk dengan akurasi sangat baik menggunakan ekstraksi fitur kata kunci (TF-IDF).
# - **Model Regresi Terbaik**: Berhasil memprediksi harga jual (sale_price) dengan $R2$ Score yang sangat tinggi mendekati 1.0, menunjukkan korelasi yang sangat kuat antara harga pasar, persentase diskon, dan kategori produk.
# - Pipeline ini siap dikembangkan lebih lanjut untuk pengujian data baru maupun deployment.
# ============================================================
