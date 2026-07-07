import os
import sys
import json
import numpy as np
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
import pickle

# Add project root to path so imports work correctly
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from database import init_db, save_model_metrics

# ─── Paths ────────────────────────────────────────────────────────────────────
IMG_H, IMG_W = 224, 224
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
DATASET_PATH = os.path.join(PROJECT_ROOT, "Dataset_BUSI_with_GT")
os.makedirs(MODEL_DIR, exist_ok=True)

CLASSES = ['benign', 'malignant', 'normal']

# ─── Data Loader ──────────────────────────────────────────────────────────────
def load_data():
    """
    Load images from the BUSI dataset.
    Labels: benign=0, normal=0 (non-cancerous), malignant=1
    Returns arrays for DL (224x224x3) and Random Forest (64x64 flattened).
    """
    X_dl, X_rf, y = [], [], []

    for cls in CLASSES:
        class_dir = os.path.join(DATASET_PATH, cls)
        if not os.path.exists(class_dir):
            print(f"  [WARNING] Class folder not found: {class_dir}")
            continue

        images = [
            f for f in os.listdir(class_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg')) and 'mask' not in f
        ]
        label = 1 if cls == 'malignant' else 0
        print(f"  Loading {cls}: {len(images)} images (label={label})")

        for img_name in images:
            img_path = os.path.join(class_dir, img_name)
            try:
                # For DL models - 224x224
                img_dl = tf.keras.preprocessing.image.load_img(
                    img_path, target_size=(IMG_H, IMG_W)
                )
                arr_dl = tf.keras.preprocessing.image.img_to_array(img_dl) / 255.0
                X_dl.append(arr_dl)

                # For Random Forest - 64x64 flattened
                img_rf = tf.keras.preprocessing.image.load_img(
                    img_path, target_size=(64, 64)
                )
                arr_rf = tf.keras.preprocessing.image.img_to_array(img_rf) / 255.0
                X_rf.append(arr_rf.flatten())

                y.append(label)
            except Exception as e:
                print(f"  [SKIP] {img_name}: {e}")

    return np.array(X_dl, dtype=np.float32), np.array(X_rf, dtype=np.float32), np.array(y)


# ─── Training ─────────────────────────────────────────────────────────────────
def train_and_evaluate():
    init_db()

    print("=" * 55)
    print("  Breast Cancer Model Training Pipeline")
    print("=" * 55)
    print(f"\nDataset path : {DATASET_PATH}")
    print(f"Model output : {MODEL_DIR}\n")

    print("[1/4] Loading dataset ...")
    X_dl, X_rf, y = load_data()
    n = len(X_dl)
    print(f"\n  Total images loaded: {n}")
    print(f"  Benign/Normal: {int((y == 0).sum())}  |  Malignant: {int((y == 1).sum())}")

    if n == 0:
        print("\n[ERROR] No images found. Check that DATASET_PATH is correct.")
        return

    # Train / Validation split (80/20, stratified)
    X_dl_tr, X_dl_val, X_rf_tr, X_rf_val, y_tr, y_val = train_test_split(
        X_dl, X_rf, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train size : {len(X_dl_tr)}  |  Val size: {len(X_dl_val)}")

    # ── Data Augmentation Generator ──────────────────────────────────────────
    print("\n  Setting up data augmentation generator ...")
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=40,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2
    )

    # ── VGG16 Transfer Learning ──────────────────────────────────────────────
    print("\n[2/4] Training VGG16 Transfer Learning ...")
    base = tf.keras.applications.VGG16(
        weights='imagenet', include_top=False,
        input_shape=(IMG_H, IMG_W, 3)
    )
    base.trainable = False  # Freeze pretrained weights

    vgg = tf.keras.Sequential([
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(2, activation='softmax')
    ])
    vgg.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    vgg.fit(
        datagen.flow(X_dl_tr, y_tr, batch_size=8),
        validation_data=(X_dl_val, y_val),
        epochs=20, verbose=1
    )
    vgg_preds = np.argmax(vgg.predict(X_dl_val, verbose=0), axis=1)
    vgg_acc   = float(accuracy_score(y_val, vgg_preds))
    vgg_prec  = float(precision_score(y_val, vgg_preds, zero_division=0))
    vgg_rec   = float(recall_score(y_val, vgg_preds, zero_division=0))
    vgg_f1    = float(f1_score(y_val, vgg_preds, zero_division=0))
    vgg_cm    = confusion_matrix(y_val, vgg_preds).tolist()
    print(f"  VGG16  -> Acc={vgg_acc:.3f} | Prec={vgg_prec:.3f} | Rec={vgg_rec:.3f} | F1={vgg_f1:.3f}")
    save_model_metrics("VGG16 Transfer Learning", vgg_acc, vgg_prec, vgg_rec, vgg_f1, json.dumps(vgg_cm))
    vgg.save(os.path.join(MODEL_DIR, "vgg16_breast_cancer.h5"))
    print("  VGG16 model saved.")

    # ── Custom CNN ───────────────────────────────────────────────────────────
    print("\n[3/4] Training Custom CNN ...")
    cnn = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(IMG_H, IMG_W, 3)),
        tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2,2)),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(2, activation='softmax')
    ])
    cnn.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    cnn.fit(
        datagen.flow(X_dl_tr, y_tr, batch_size=8),
        validation_data=(X_dl_val, y_val),
        epochs=20, verbose=1
    )
    cnn_preds = np.argmax(cnn.predict(X_dl_val, verbose=0), axis=1)
    cnn_acc   = float(accuracy_score(y_val, cnn_preds))
    cnn_prec  = float(precision_score(y_val, cnn_preds, zero_division=0))
    cnn_rec   = float(recall_score(y_val, cnn_preds, zero_division=0))
    cnn_f1    = float(f1_score(y_val, cnn_preds, zero_division=0))
    cnn_cm    = confusion_matrix(y_val, cnn_preds).tolist()
    print(f"  CNN    -> Acc={cnn_acc:.3f} | Prec={cnn_prec:.3f} | Rec={cnn_rec:.3f} | F1={cnn_f1:.3f}")
    save_model_metrics("Custom CNN", cnn_acc, cnn_prec, cnn_rec, cnn_f1, json.dumps(cnn_cm))
    cnn.save(os.path.join(MODEL_DIR, "custom_cnn_breast_cancer.h5"))
    print("  Custom CNN model saved.")

    # ── Random Forest ────────────────────────────────────────────────────────
    print("\n[4/4] Training Random Forest Baseline ...")
    rf = RandomForestClassifier(n_estimators=150, max_depth=20, random_state=42, n_jobs=-1)
    rf.fit(X_rf_tr, y_tr)
    rf_preds = rf.predict(X_rf_val)
    rf_acc   = float(accuracy_score(y_val, rf_preds))
    rf_prec  = float(precision_score(y_val, rf_preds, zero_division=0))
    rf_rec   = float(recall_score(y_val, rf_preds, zero_division=0))
    rf_f1    = float(f1_score(y_val, rf_preds, zero_division=0))
    rf_cm    = confusion_matrix(y_val, rf_preds).tolist()
    print(f"  RF     -> Acc={rf_acc:.3f} | Prec={rf_prec:.3f} | Rec={rf_rec:.3f} | F1={rf_f1:.3f}")
    save_model_metrics("Random Forest (Baseline)", rf_acc, rf_prec, rf_rec, rf_f1, json.dumps(rf_cm))
    rf_path = os.path.join(MODEL_DIR, "random_forest_breast_cancer.pkl")
    with open(rf_path, 'wb') as fh:
        pickle.dump(rf, fh)
    print("  Random Forest model saved.")

    print("\n" + "=" * 55)
    print("  ALL MODELS TRAINED & METRICS SAVED SUCCESSFULLY!")
    print("  You can now launch the GUI:  python gui/main.py")
    print("=" * 55)


if __name__ == '__main__':
    train_and_evaluate()
