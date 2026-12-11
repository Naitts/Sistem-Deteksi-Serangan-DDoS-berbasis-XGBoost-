import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline # <-- Diubah kembali ke Pipeline bawaan sklearn
from sklearn.feature_selection import SelectFromModel # <-- TAMBAHAN: Untuk menerapkan metode embedded aktif

import warnings
warnings.filterwarnings("ignore")

DATASET_FILE = 'Combined_with_Benign.csv'
MODEL_OUTPUT = 'xgboost_ddos_multiclass_pure.joblib' # <-- Ubah nama output agar tidak menimpa

def train_local():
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

    # --- CLEANING FITUR BOCOR ---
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
    print(f"Baris setelah drop NaN & infinity   : {after_drop}")
    print(f"Baris setelah filter label < 2      : {after_filter}")
    print(f"NaN pada fitur X (diisi 0)          : {nan_before_fill}")
    print(f"Baris hilang total                  : {len(df) - after_filter}")
    print(f"Persentase data tersisa             : {(after_filter / len(df) * 100):.2f}%")

    # --- ENCODING LABEL MULTICLASS ---
    le = LabelEncoder()
    y_enc = le.fit_transform(y.astype(str))
    num_classes = len(np.unique(y_enc))

    print(f">>> Label Mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # =========================================================================
    # --- SPLIT DATA HANYA TRAIN & TEST (70:30) ---
    # =========================================================================
    print("\n>>> Melakukan Split Data.")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_enc, test_size=0.40, random_state=42, stratify=y_enc
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print(f"    - Train Set      : {len(X_train)} baris")
    print(f"    - Test Set       : {len(X_test)} baris")
    train_counts = pd.Series(y_train).value_counts()
    print(f">>> Distribusi Train Asli: {train_counts.to_dict()}")

    # =========================================================================
    # --- PIPELINE DENGAN IMPLEMENTASI METODE EMBEDDED ---
    # =========================================================================
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        # TAMBAHAN: SelectFromModel bertindak sebagai penyeleksi fitur embedded aktif menggunakan estimator berbasis tree
        ('embedded_select', SelectFromModel(
            xgb.XGBClassifier(tree_method='hist', random_state=42, n_estimators=100, max_depth=3, eval_metric='mlogloss'),
            threshold='median' # Mengeliminasi 50% fitur yang memiliki tingkat kepentingan di bawah median
        )),
        ('xgb', xgb.XGBClassifier(
            tree_method='hist',
            random_state=42,
            use_label_encoder=False,
            objective='multi:softprob',   # Multiclass
            num_class=num_classes,
            eval_metric='mlogloss'
        ))
    ])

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

    print("\n>>> Memulai RandomizedSearchCV (Training Data Asli + Embedded Feature Selection)...")
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=10,
        scoring='f1_macro', # Tetap pakai f1_macro agar adil pada kelas minoritas
        cv=5,
        n_jobs=3, # Gunakan semua core CPU
        verbose=1,
        random_state=42,
        error_score='raise'
    )

    random_search.fit(X_train, y_train)
    best_pipeline = random_search.best_estimator_

    print(f"\n>>> Best Params: {random_search.best_params_}")

    # =========================================================================
    # --- EVALUASI AKHIR (TEST DATA 30%) ---
    # =========================================================================
    print("\n>>> Evaluasi Penengah:")
    y_val_pred = best_pipeline.predict(X_val)
    print("Classification Report (Validation):")
    print(classification_report(y_val, y_val_pred, target_names=[str(c) for c in le.classes_], digits=4))

    print("\n>>> Evaluasi Akhir:")
    y_pred = best_pipeline.predict(X_test)
    print("Classification Report (Test):")
    print(classification_report(y_test, y_pred, target_names=[str(c) for c in le.classes_], digits=4))

    # =========================================================================
    # --- VISUALISASI ULANG ---
    # =========================================================================
    print("\n>>> Menghitung ulang untuk visualisasi grafik...")

    scaler_step = best_pipeline.named_steps['scaler']
    selector_step = best_pipeline.named_steps['embedded_select'] # TAMBAHAN
    xgb_model = best_pipeline.named_steps['xgb']

    # Transformasi data sesuai urutan pipeline untuk keperluan grafik eval_set
    X_train_scaled = scaler_step.fit_transform(X_train)
    X_val_scaled = scaler_step.transform(X_val)
    
    # Menerapkan seleksi fitur yang telah dipelajari oleh SelectFromModel
    X_train_selected = selector_step.transform(X_train_scaled)
    X_val_selected = selector_step.transform(X_val_scaled)

    # Set parameter terbaik ke model XGBoost
    best_xgb_params = {k.replace('xgb__', ''): v for k, v in random_search.best_params_.items() if 'xgb__' in k}
    xgb_model.set_params(**best_xgb_params)
    xgb_model.set_params(eval_metric=['mlogloss', 'merror'])
    
    # Fit menggunakan fitur yang sudah disaring oleh metode embedded
    xgb_model.fit(
        X_train_selected, y_train,
        eval_set=[(X_train_selected, y_train), (X_val_selected, y_val)], 
        verbose=False
    )

    results = xgb_model.evals_result()
    x_axis = range(len(results['validation_0']['mlogloss']))

    fig, ax = plt.subplots(1, 4, figsize=(24, 6))

    # 1. Log Loss
    ax[0].plot(x_axis, results['validation_0']['mlogloss'], label='Train')
    ax[0].plot(x_axis, results['validation_1']['mlogloss'], label='Validation')
    ax[0].set_title('Log Loss')
    ax[0].legend()

    # 2. Accuracy
    train_acc = [1 - x for x in results['validation_0']['merror']]
    val_acc = [1 - x for x in results['validation_1']['merror']]

    ax[1].plot(x_axis, train_acc, label='Train')
    ax[1].plot(x_axis, val_acc, label='Validation')
    ax[1].set_title('Accuracy')
    ax[1].legend()

    # 3. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=[str(c) for c in le.classes_])
    disp.plot(ax=ax[2], cmap=plt.cm.Blues, colorbar=False)
    ax[2].set_title('Confusion Matrix (Data Asli)')

    # 4. Feature Importance (Menampilkan fitur yang lolos seleksi)
    importances = xgb_model.feature_importances_
    
    # TAMBAHAN: Memetakan nama kolom asli hanya pada fitur yang lolos seleksi embedded
    features = X.columns[selector_step.get_support()]

    top_n = min(15, len(features))
    indices = np.argsort(importances)[-top_n:]

    ax[3].barh(range(len(indices)), importances[indices], color='teal')
    ax[3].set_yticks(range(len(indices)))
    ax[3].set_yticklabels([features[i] for i in indices])
    ax[3].set_title('Top Feature Importance')

    plt.tight_layout()
    plt.show()

    joblib.dump(best_pipeline, MODEL_OUTPUT)
    print(f"\n>>> Selesai! Model dengan Embedded Feature Selection disimpan ke {MODEL_OUTPUT}")

if __name__ == "__main__":
    train_local()