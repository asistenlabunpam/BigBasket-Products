import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

# Regression Models
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def run_ml_pipeline():
    print("=== Step 1: Loading Dataset ===")
    csv_path = os.path.join(os.path.dirname(__file__), "BigBasket-Products.csv")
    df = pd.read_csv(csv_path)
    print(f"Dataset Loaded. Shape: {df.shape}")

    print("\n=== Step 2: Feature Engineering & Preprocessing ===")
    # Fill missing values
    df['rating'] = df['rating'].fillna(df.groupby('category')['rating'].transform('median'))
    df['rating'] = df['rating'].fillna(df['rating'].median())
    df['brand'] = df['brand'].fillna('Unknown')
    df['product'] = df['product'].fillna('Unknown')
    df['description'] = df['description'].fillna('No description')

    # Calculated features
    df['discount_amount'] = (df['market_price'] - df['sale_price']).clip(lower=0)
    df['discount_percentage'] = ((df['discount_amount'] / df['market_price']) * 100).clip(lower=0, upper=100)
    df['product_name_len'] = df['product'].apply(len)
    df['desc_len'] = df['description'].apply(len)

    print("Data summary after preprocessing:")
    print(df[['sale_price', 'market_price', 'discount_amount', 'discount_percentage', 'rating']].describe())

    # ==========================================
    # === PART A: CLASSIFICATION TASK =========
    # Predict 'category' (11 classes)
    # ==========================================
    print("\n==========================================")
    print("=== PART A: CLASSIFICATION (Predict Category) ===")
    print("==========================================")

    # Combine text & categorical features
    X_cls_raw = df['product'] + " " + df['brand'] + " " + df['type']
    y_cls_raw = df['category']

    # Label encode target
    le_category = LabelEncoder()
    y_cls = le_category.fit_transform(y_cls_raw)

    # Train Test Split
    X_train_cls_text, X_test_cls_text, y_train_cls, y_test_cls = train_test_split(
        X_cls_raw, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )

    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(max_features=1500, stop_words='english')
    X_train_cls_vec = tfidf.fit_transform(X_train_cls_text)
    X_test_cls_vec = tfidf.transform(X_test_cls_text)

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
        print(f"\nTraining Classification Model: {name}...")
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
        print(f"[{name}] Accuracy: {acc:.4f} | F1-Score: {f1:.4f}")

        if acc > best_cls_acc:
            best_cls_acc = acc
            best_cls_model = model
            best_cls_name = name

    cls_df = pd.DataFrame(cls_results).sort_values(by="Accuracy", ascending=False)
    print("\n--- CLASSIFICATION RESULTS SUMMARY ---")
    print(cls_df.to_string(index=False))

    # ==========================================
    # === PART B: REGRESSION TASK =============
    # Predict 'sale_price'
    # ==========================================
    print("\n==========================================")
    print("=== PART B: REGRESSION (Predict Sale Price) ===")
    print("==========================================")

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

    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )

    X_train_reg_proc = preprocessor.fit_transform(X_train_reg)
    X_test_reg_proc = preprocessor.transform(X_test_reg)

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
        print(f"\nTraining Regression Model: {name}...")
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
        print(f"[{name}] MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2 Score: {r2:.4f}")

        if r2 > best_reg_r2:
            best_reg_r2 = r2
            best_reg_model = model
            best_reg_name = name

    reg_df = pd.DataFrame(reg_results).sort_values(by="R2 Score", ascending=False)
    print("\n--- REGRESSION RESULTS SUMMARY ---")
    print(reg_df.to_string(index=False))

    print("\n=== Pipeline Execution Completed Successfully ===")
    return cls_df, reg_df

if __name__ == "__main__":
    run_ml_pipeline()
