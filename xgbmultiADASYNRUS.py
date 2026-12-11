import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# --- IMPORT IMBLEARN ---
from imblearn.pipeline import Pipeline 
# PERUBAHAN: Import ADASYN menggantikan SMOTE
from imblearn.over_sampling import ADASYN
from imblearn.under_sampling import RandomUnderSampler

import warnings
warnings.filterwarnings("ignore")

DATASET_FILE = 'Combined_with_Benign.csv'
# PERUBAHAN: Nama file output disesuaikan
MODEL_OUTPUT = 'xgboost_ddos_multiclass_adasyn.joblib' 

def train_local():
    print(f">>> Membaca dataset {DATASET_FILE}")
    if not os.path.exists(DATASET_FILE):
        print("File tidak ditemukan!")
        return

    df = pd.read_csv(DATASET_FILE)
    df.columns = df.columns.str.strip()

    # --- CLEANING FITUR BOCOR (AGRESIF) ---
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

    # --- ENCODING LABEL MULTICLASS ---
    le = LabelEncoder()
    y_enc = le.fit_transform(y.astype(str))
    num_classes = len(np.unique(y_enc))
    print(f">>> Label Mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # =========================================================================
    # --- SPLIT DATA HANYA TRAIN & TEST (70:15:15) ---
    # =========================================================================
    print("\n>>> Melakukan Split Data (Train 70%, Val 15%, Test 15%)...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_enc, test_size=0.30, random_state=42, stratify=y_enc
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    train_counts = pd.Series(y_train).value_counts()
    print(f">>> Distribusi Train Asli: {train_counts.to_dict()}")

    # =========================================================================
    # --- STRATEGI HYBRID (ADASYN + RUS) DINAMIS ---
    # =========================================================================
    print("\n>>> Mengatur Strategi Resampling Manual...")

    # PERUBAHAN: Variabel target disesuaikan untuk ADASYN
    TARGET_ADASYN_0 = 150000  
    TARGET_RUS_1   = 150000 
    TARGET_RUS_2   = 150000 
    TARGET_RUS_3   = 150000 

    adasyn_dict = {0: TARGET_ADASYN_0}
    rus_dict = {1: TARGET_RUS_1, 2: TARGET_RUS_2, 3: TARGET_RUS_3}

    print(f"    - Target ADASYN (Naik): {adasyn_dict}")
    print(f"    - Target RUS (Turun): {rus_dict}")

    # Membangun daftar tahapan Pipeline secara dinamis
    langkah_pipeline = []
    
    # PERUBAHAN: Menambahkan ADASYN ke dalam pipeline
    if rus_dict:
        langkah_pipeline.append(('rus', RandomUnderSampler(sampling_strategy=rus_dict, random_state=42)))
    if adasyn_dict:
        langkah_pipeline.append(('adasyn', ADASYN(sampling_strategy=adasyn_dict, random_state=42)))
    langkah_pipeline.append(('scaler', StandardScaler()))
    langkah_pipeline.append(('xgb', xgb.XGBClassifier(
        tree_method='hist',
        random_state=42,
        use_label_encoder=False,
        objective='multi:softprob',   
        num_class=num_classes,
        eval_metric='mlogloss'
    )))

    pipeline = Pipeline(langkah_pipeline)

    param_dist = {
        'xgb__n_estimators': [300, 500],
        'xgb__max_depth': [2, 3],
        'xgb__min_child_weight': [5, 10],
        'xgb__reg_lambda': [1, 10, 100],
        'xgb__reg_alpha': [0, 1, 5],
        'xgb__colsample_bytree': [0.3, 0.5],
        'xgb__subsample': [0.6, 0.8],
        'xgb__learning_rate': [0.01, 0.05],
        'xgb__gamma': [0, 1, 5]   
    }

    print("\n>>> Memulai RandomizedSearchCV (Training dengan Strategi Hybrid)...")
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=10,
        scoring='f1_macro', 
        cv=5,
        n_jobs=3, # Menggunakan seluruh Core CPU agar lebih cepat
        verbose=1,
        random_state=42,
        error_score='raise'
    )

    random_search.fit(X_train, y_train)
    best_pipeline = random_search.best_estimator_
    print(f"\n>>> Parameter Terbaik: {random_search.best_params_}")

    # =========================================================================
    # --- EVALUASI AKHIR (TEST DATA 15%) ---
    # =========================================================================
    print("\n>>> Evaluasi Penengah (Pada Data Validation 15%):")
    y_val_pred = best_pipeline.predict(X_val)
    print("Classification Report (Validation):")
    print(classification_report(y_val, y_val_pred, target_names=[str(c) for c in le.classes_], digits=4))

    print("\n>>> Evaluasi Akhir (Pada Data Test Murni 15%):")
    y_pred = best_pipeline.predict(X_test)
    print("Classification Report (Test Data):")
    print(classification_report(y_test, y_pred, target_names=[str(c) for c in le.classes_], digits=4))

    # =========================================================================
    # --- VISUALISASI ULANG (MENGGUNAKAN DATA VALIDASI) ---
    # =========================================================================
    print("\n>>> Membangun Visualisasi Grafik menggunakan Data Validation...")

    xgb_model = best_pipeline.named_steps['xgb']
    scaler_step = best_pipeline.named_steps['scaler']

    # Simulasi ulang resampling untuk mendapatkan data Train yang sudah seimbang (untuk Eval Set)
    X_res, y_res = X_train, y_train
    
    # PERUBAHAN: Menyesuaikan simulasi dengan ADASYN
    if 'adasyn' in dict(best_pipeline.steps):
        X_res, y_res = best_pipeline.named_steps['adasyn'].fit_resample(X_res, y_res)
    if 'rus' in dict(best_pipeline.steps):
        X_res, y_res = best_pipeline.named_steps['rus'].fit_resample(X_res, y_res)

    print(f">>> Distribusi Train Setelah Hybrid Resampling: {pd.Series(y_res).value_counts().to_dict()}")

    X_train_scaled = scaler_step.transform(X_res)
    X_val_scaled = scaler_step.transform(X_val)

    best_xgb_params = {k.replace('xgb__', ''): v for k, v in random_search.best_params_.items() if 'xgb__' in k}
    xgb_model.set_params(**best_xgb_params)
    xgb_model.set_params(eval_metric=['mlogloss', 'merror'])

    xgb_model.fit(
        X_train_scaled, y_res,
        eval_set=[(X_train_scaled, y_res), (X_val_scaled, y_val)],
        verbose=False
    )

    results = xgb_model.evals_result()
    x_axis = range(len(results['validation_0']['mlogloss']))

    fig, ax = plt.subplots(1, 4, figsize=(24, 6))

    # 1. Log Loss
    ax[0].plot(x_axis, results['validation_0']['mlogloss'], label='Train (Hybrid)')
    ax[0].plot(x_axis, results['validation_1']['mlogloss'], label='Validation')
    ax[0].set_title('Log Loss')
    ax[0].legend()

    # 2. Accuracy
    train_acc = [1 - x for x in results['validation_0']['merror']]
    val_acc = [1 - x for x in results['validation_1']['merror']]
    ax[1].plot(x_axis, train_acc, label='Train (Hybrid)')
    ax[1].plot(x_axis, val_acc, label='Validation')
    ax[1].set_title('Accuracy')
    ax[1].legend()

    # 3. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=[str(c) for c in le.classes_])
    disp.plot(ax=ax[2], cmap=plt.cm.Blues, colorbar=False)
    ax[2].set_title('Confusion Matrix (Data Test)')

    # 4. Feature Importance
    importances = xgb_model.feature_importances_
    features = X.columns
    top_n = 15
    indices = np.argsort(importances)[-top_n:]

    ax[3].barh(range(len(indices)), importances[indices], color='teal')
    ax[3].set_yticks(range(len(indices)))
    ax[3].set_yticklabels([features[i] for i in indices])
    ax[3].set_title('Top Feature Importance')

    plt.tight_layout()
    plt.savefig('XGB-Multi-70-15-15-ADASYNRUS.png', dpi=300)
    plt.show(block=False)
    plt.pause(2)

    joblib.dump(best_pipeline, MODEL_OUTPUT)
    print(f"\n>>> Selesai! Model Hybrid disimpan ke {MODEL_OUTPUT}")

if __name__ == "__main__":
    train_local()