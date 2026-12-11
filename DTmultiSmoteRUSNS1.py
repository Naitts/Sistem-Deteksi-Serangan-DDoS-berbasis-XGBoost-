import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, learning_curve
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler, NearMiss
from imblearn.pipeline import Pipeline

import warnings
warnings.filterwarnings("ignore")
 
DATASET_FILE = 'Combined_with_Benign.csv'  
MODEL_OUTPUT = 'decision_tree_pure_7030.joblib' # Nama output disesuaikan jadi 7030
 
def run_decision_tree_pure():
    print(f">>> Membaca dataset {DATASET_FILE}")
    if not os.path.exists(DATASET_FILE):
        print("File tidak ditemukan!")
        return
 
    df = pd.read_csv(DATASET_FILE)
    df.columns = df.columns.str.strip()
    
    print(f"Total baris          : {len(df)}")
    print(f"Total kolom          : {len(df.columns)}")
    print(f"Jumlah nilai NaN     : {df.isnull().sum().sum()}")
    print(f"Jumlah nilai +inf    : {(df == np.inf).sum().sum()}")
    print(f"Jumlah nilai -inf    : {(df == -np.inf).sum().sum()}")
    print(f"\nDistribusi Label Awal:")
    print(df['Label'].value_counts())
 
    # Drop kolom yang tidak relevan
    cols_to_drop = ['Unnamed: 0', 'Flow ID', 'Source IP', 'Source Port', 
                    'Destination IP', 'Destination Port', 'Timestamp', 'SimillarHTTP'
    ]
    df_clean = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
 
    before_drop = len(df_clean)
    df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_clean.dropna(inplace=True)
    
    after_drop = len(df_clean)
    
    target_col = 'Label'
    label_counts = df_clean[target_col].value_counts()
    valid_labels = label_counts[label_counts >= 2].index
    df_clean = df_clean[df_clean[target_col].isin(valid_labels)]
    
    after_filter = len(df_clean)
    
    print(f">>> Distribusi kelas:\n{label_counts}")
    
    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]
    
    X = X.apply(pd.to_numeric, errors='coerce')
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    nan_before_fill = X.isnull().sum().sum()
    
    X.fillna(0, inplace=True)
    
    print(f"Total baris          : {len(X)}")
    print(f"Total kolom fitur    : {len(X.columns)}")
    print(f"Jumlah nilai NaN     : {X.isnull().sum().sum()}")
    print(f"Jumlah nilai inf     : {(X == np.inf).sum().sum()}")
    print(f"\nDistribusi Label Akhir:")
    print(y.value_counts())
    
    print(f"Baris awal                                  : {len(df)}")
    print(f"Baris setelah drop kolom                    : {before_drop}")
    print(f"Baris setelah drop NaN & infinity           : {after_drop}")
    print(f"Baris setelah filter label < 2              : {after_filter}")
    print(f"NaN pada fitur X (diisi 0)                  : {nan_before_fill}")
    print(f"Baris hilang total                          : {len(df) - after_filter}")
    print(f"Persentase data tersisa                     : {(after_filter / len(df) * 100):.2f}%")
 
    le = LabelEncoder()
    y_enc = le.fit_transform(y.astype(str))
    print(f">>> Label Mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
 
    # =========================================================================
    # --- STRATEGI SPLIT DATA ---
    # =========================================================================
    print("\n>>> Melakukan Split Data")
    
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_enc, test_size=0.20, random_state=42, stratify=y_enc
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    
    print(f"--- Distribusi Data ---")
    print(f"Total Train      : {len(X_train)} samples")
    print(f"Total Validation : {len(X_val)} samples")
    print(f"Total Test       : {len(X_test)} samples")
    
    train_counts = pd.Series(y_train).value_counts()
    print(f">>> Distribusi Train Asli: {train_counts.to_dict()}")
    
    print("\n>>> Mengatur Strategi Resampling Manual...")

    TARGET_SMOTE_0 = 100000  
    TARGET_RUS_1   = 150000  
    TARGET_RUS_2   = 150000  
    TARGET_RUS_3   = 150000  

    smote_dict = {0: TARGET_SMOTE_0}
    rus_dict = {1: TARGET_RUS_1, 2: TARGET_RUS_2, 3: TARGET_RUS_3}
    
    print(f"    - Target SMOTE (Naik): {smote_dict}")
    print(f"    - Target RUS (Turun): {rus_dict}")
    
    steps = []

    if smote_dict:
        steps.append(('smote', SMOTE(sampling_strategy=smote_dict, random_state=42)))
        
    # 2. RUS (Potong Kasar Mayoritas agar komputasi ringan)
    if rus_dict:
        steps.append(('rus', RandomUnderSampler(sampling_strategy=rus_dict, random_state=42)))
        
    # 3. NearMiss (Potong Halus/Pembersihan batas untuk semua kecuali minoritas)
    steps.append(('nearmiss', NearMiss(version=1, sampling_strategy='not minority'))) 
        
    steps.append(('scaler', StandardScaler()))
    
    steps.append(('dt', DecisionTreeClassifier(random_state=42, class_weight='balanced')))
    
    pipeline = Pipeline(steps)
    
    param_dist = {
        'dt__criterion': ['gini', 'entropy'],
        'dt__max_depth': [10, 20, 30],
        'dt__min_samples_split': [2, 5, 10],
        'dt__min_samples_leaf': [1, 2, 4]
    }
 
    print("\n>>> Memulai RandomizedSearchCV (Training menggunakan 70% data)...")
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=10,          
        scoring='f1_macro',
        cv=5,               
        n_jobs=3,
        verbose=1,
        random_state=42,
        error_score='raise'
    )
 
    random_search.fit(X_train, y_train)
    best_pipeline = random_search.best_estimator_
    
    print(f"\n>>> Parameter Terbaik: {random_search.best_params_}")
 
    # =========================================================================
    # --- EVALUASI ---
    # =========================================================================
    y_val_pred = best_pipeline.predict(X_val)
    print("\n>>> EVALUASI PENENGAH PADA DATA VALIDATION")
    print(classification_report(y_val, y_val_pred, target_names=[str(c) for c in le.classes_], digits=4))

    y_pred = best_pipeline.predict(X_test)
    print("\n>>> EVALUASI AKHIR PADA DATA TEST")
    print(classification_report(y_test, y_pred, target_names=[str(c) for c in le.classes_], digits=4))
 
    # =========================================================================
    # --- VISUALISASI GABUNGAN (CM, FEATURE IMPORTANCE, LEARNING CURVE) ---
    # =========================================================================
    print("\n>>> Menghitung Learning Curve (Harap tunggu)...")
    
    train_sizes, train_scores, val_scores = learning_curve(
        best_pipeline.named_steps['dt'],
        X_train, y_train,
        train_sizes=np.linspace(0.1, 1.0, 10),   
        scoring='f1_macro',
        cv=5,
        n_jobs=3,
        verbose=1
    )
 
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std  = np.std(train_scores, axis=1)
    val_scores_mean   = np.mean(val_scores, axis=1)
    val_scores_std    = np.std(val_scores, axis=1)

    # Menyiapkan canvas 1 Baris x 3 Kolom
    fig, ax = plt.subplots(1, 3, figsize=(24, 6))
    model_final = best_pipeline.named_steps['dt']
 
    # --- 1. Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[str(c) for c in le.classes_])
    disp.plot(ax=ax[0], cmap=plt.cm.Greens, colorbar=False)
    ax[0].set_title('Confusion Matrix (Test Data)')
 
    # --- 2. Feature Importance ---
    importances = model_final.feature_importances_
    feature_names = X.columns
    top_n = 15 
    indices = np.argsort(importances)[-top_n:] 
    
    ax[1].barh(range(len(indices)), importances[indices], align='center', color='forestgreen')
    ax[1].set_yticks(range(len(indices)))
    ax[1].set_yticklabels([feature_names[i] for i in indices])
    ax[1].set_title(f'Top {top_n} Feature Importance')

    # --- 3. Learning Curve ---
    ax[2].fill_between(train_sizes,
                       train_scores_mean - train_scores_std,
                       train_scores_mean + train_scores_std,
                       alpha=0.15, color='forestgreen')
    ax[2].fill_between(train_sizes,
                       val_scores_mean - val_scores_std,
                       val_scores_mean + val_scores_std,
                       alpha=0.15, color='steelblue')
 
    ax[2].plot(train_sizes, train_scores_mean, 'o-', color='forestgreen', label='Training Score')
    ax[2].plot(train_sizes, val_scores_mean,   'o-', color='steelblue',   label='Validation Score (CV)')
 
    ax[2].set_title('Learning Curve - Decision Tree (F1 Macro)')
    ax[2].set_xlabel('Jumlah Sampel Training')
    ax[2].set_ylabel('F1 Macro Score')
    ax[2].legend(loc='best')
    ax[2].grid(True, linestyle='--', alpha=0.5)
    ax[2].set_ylim(0.0, 1.05)
 
    plt.tight_layout()
    plt.savefig('DT-Multi-80-10-10-SMOTERUSNS.png', dpi=300)
    plt.show(block=False)
    plt.pause(2)
    print("\n>>> Gambar Evaluasi Gabungan disimpan ke DT-Multi-80-10-10-SMOTERUSNS.png")
 
    joblib.dump(best_pipeline, MODEL_OUTPUT)
    print(f"\n>>> Selesai! Model disimpan ke {MODEL_OUTPUT}")
 
if __name__ == "__main__":
    run_decision_tree_pure()