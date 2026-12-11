import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split, RandomizedSearchCV, learning_curve
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.naive_bayes import GaussianNB 

from imblearn.pipeline import Pipeline 
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler, NearMiss 

import warnings
warnings.filterwarnings("ignore")

DATASET_FILE = 'Combined_with_Benign.csv'
MODEL_OUTPUT = 'naive_bayes_ddos_multiclass_hybrid_7030.joblib' 

def train_local():
    print(f">>> Membaca dataset {DATASET_FILE}")
    if not os.path.exists(DATASET_FILE):
        print("File tidak ditemukan!")
        return

    df = pd.read_csv(DATASET_FILE)
    df.columns = df.columns.str.strip()

    cols_to_drop = ['Unnamed: 0', 'Flow ID', 'Source IP', 'Source Port', 
                    'Destination IP', 'Destination Port', 'Timestamp', 'SimillarHTTP'
    ]

    df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
    df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_clean.dropna(inplace=True)

    target_col = 'Label'
    label_counts = df_clean[target_col].value_counts()
    valid_labels = label_counts[label_counts >= 2].index
    df_clean = df_clean[df_clean[target_col].isin(valid_labels)]

    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]

    X = X.apply(pd.to_numeric, errors='coerce')
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(0, inplace=True)

    le = LabelEncoder()
    y_enc = le.fit_transform(y.astype(str))
    num_classes = len(np.unique(y_enc))
    print(f">>> Label Mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # =========================================================================
    # --- SPLIT DATA 70:30 ---
    # =========================================================================
    print("\n>>> Melakukan Split Data (Train 70%, Test 30%)...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_enc, test_size=0.40, random_state=0, stratify=y_enc
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=0, stratify=y_temp
    )

    print(f"    - Train Set      : {len(X_train)} baris")
    print(f"    - Validation Set : {len(X_val)} baris")
    print(f"    - Test Set       : {len(X_test)} baris")

    train_counts = pd.Series(y_train).value_counts()
    print(f"\n>>> Distribusi Train Asli: {train_counts.to_dict()}")

    # =========================================================================
    # --- STRATEGI HYBRID (SMOTE + RUS + NEARMISS) ---
    # =========================================================================
    print("\n>>> Mengatur Strategi Resampling Manual...")

    # 1. Target SMOTE (Naik ke 100.000)
    TARGET_SMOTE_0 = 100000  

    # 2. Target RUS (Turun Kasar ke 150.000)
    TARGET_RUS_1   = 150000  
    TARGET_RUS_2   = 150000
    TARGET_RUS_3   = 150000

    smote_dict = {0: TARGET_SMOTE_0}
    rus_dict = {1: TARGET_RUS_1, 2: TARGET_RUS_2, 3: TARGET_RUS_3}

    print(f"    - Target SMOTE (Naik)         : {smote_dict}")
    print(f"    - Target RUS (Potong Kasar)   : {rus_dict}")

    langkah_pipeline = [
        ('smote', SMOTE(sampling_strategy=smote_dict, random_state=0)),
        ('rus', RandomUnderSampler(sampling_strategy=rus_dict, random_state=0)),
        ('nearmiss', NearMiss(version=1, sampling_strategy='not minority')),
        ('scaler', StandardScaler()),
        ('nb', GaussianNB()) 
    ]

    pipeline = Pipeline(langkah_pipeline)

    param_dist = {
        'nb__var_smoothing': np.logspace(0, -9, num=20)
    }

    print("\n>>> Memulai RandomizedSearchCV (Mencari var_smoothing Terbaik)...")
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=10, 
        scoring='f1_macro', 
        cv=5,
        n_jobs=3, 
        verbose=1,
        random_state=0,
        error_score='raise'
    )

    random_search.fit(X_train, y_train)
    best_pipeline = random_search.best_estimator_
    print(f"\n>>> Parameter Terbaik: {random_search.best_params_}")

    # =========================================================================
    # --- EVALUASI AKHIR ---
    # =========================================================================
    print("\n>>> Evaluasi Penengah:")
    y_val_pred = best_pipeline.predict(X_val)
    print("Classification Report (Validation):")
    print(classification_report(y_val, y_val_pred, target_names=[str(c) for c in le.classes_], digits=4))

    print("\n>>> Evaluasi Akhir:")
    y_test_pred = best_pipeline.predict(X_test)
    print("Classification Report (Test):")
    print(classification_report(y_test, y_test_pred, target_names=[str(c) for c in le.classes_], digits=4))

    # =========================================================================
    # --- VISUALISASI ---
    # =========================================================================
    print("\n>>> Menghitung ulang untuk membuat Learning Curve (Mohon tunggu sebentar)...")

    custom_sizes = np.array([0.001, 0.01, 0.05, 0.1, 0.5, 1.0])

    train_sizes, train_scores, test_scores = learning_curve(
        best_pipeline, X_train, y_train, 
        cv=5, scoring='f1_macro', n_jobs=3, 
        train_sizes=custom_sizes
    )

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    fig, ax = plt.subplots(1, 2, figsize=(16, 6))

    ax[0].plot(train_sizes, train_mean, 'o-', color='blue', label='Train Score (F1)')
    ax[0].fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    ax[0].plot(train_sizes, test_mean, 'o-', color='orange', label='Cross-Validation Score (F1)')
    ax[0].fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='orange')
    
    ax[0].set_title('Learning Curve')
    ax[0].set_xlabel('Jumlah Baris Data Training')
    ax[0].set_ylabel('F1 Macro Score')
    ax[0].grid(True)
    ax[0].legend(loc='best')

    cm = confusion_matrix(y_test, y_test_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=[str(c) for c in le.classes_])
    disp.plot(ax=ax[1], cmap=plt.cm.Blues, colorbar=False)
    ax[1].set_title('Confusion Matrix')

    plt.tight_layout()
    plt.savefig('NB-Multi-60-20-20-SmoteRUSNS.png', dpi=300)
    plt.show(block=False)
    plt.pause(2)
    print("\n>>> Gambar Evaluasi Gabungan disimpan ke NB-Multi-60-20-20-SmoteRUSNS.png")

    joblib.dump(best_pipeline, MODEL_OUTPUT)
    print(f"\n>>> Selesai! Model Naive Bayes disimpan ke {MODEL_OUTPUT}")

if __name__ == "__main__":
    train_local()