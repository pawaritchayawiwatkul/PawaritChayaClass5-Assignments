"""
Image Classification Evaluation Script (Transfer Learning)
- Loads a saved .h5 model
- Evaluates on test directory
- Confusion matrix (counts + normalized)
- Classification report
- Saves plots + metrics text
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support


# ------------------------
# CONFIG
# ------------------------
TEST_DATA_DIR = "data/test"
MODEL_PATH    = "models/cats_dogs_vgg16_transfer_final.h5"   # <-- your requested model
OUT_DIR       = "results/eval_outputs"

IMG_HEIGHT = 224
IMG_WIDTH  = 224
BATCH_SIZE = 32


# ------------------------
# UTILS
# ------------------------
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_model_safely(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    model = keras.models.load_model(model_path)
    return model


def make_test_generator(test_dir):
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    gen = test_datagen.flow_from_directory(
        test_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="categorical",   # because your model outputs softmax (num_classes)
        shuffle=False
    )
    return gen


def plot_confusion_matrix_counts(cm, class_names, save_path):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm)
    plt.title("Confusion Matrix (Counts)")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)

    # annotate cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix_normalized(cm, class_names, save_path):
    # normalize by row (true label)
    cm = cm.astype(np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm_norm)
    plt.title("Confusion Matrix (Normalized by True Label)")
    plt.xlabel("Predicted")
    plt.ylabel("True")

    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)

    # annotate as %
    for i in range(cm_norm.shape[0]):
        for j in range(cm_norm.shape[1]):
            plt.text(j, i, f"{cm_norm[i, j]*100:.1f}%", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_sample_predictions(model, generator, class_names, save_path, num_samples=16):
    generator.reset()
    images, y_true_oh = next(generator)

    n = min(num_samples, images.shape[0])
    images = images[:n]
    y_true_oh = y_true_oh[:n]

    probs = model.predict(images, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    y_true = np.argmax(y_true_oh, axis=1)

    rows = int(np.ceil(np.sqrt(n)))
    cols = int(np.ceil(n / rows))

    plt.figure(figsize=(4 * cols, 4 * rows))
    for i in range(n):
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(images[i])
        true_name = class_names[y_true[i]]
        pred_name = class_names[y_pred[i]]
        conf = probs[i, y_pred[i]] * 100.0

        color = "green" if y_true[i] == y_pred[i] else "red"
        ax.set_title(f"T: {true_name}\nP: {pred_name}\n{conf:.1f}%", color=color, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def compute_summary_metrics(y_true, y_pred):
    # macro + weighted (works for binary or multiclass)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    acc = (y_true == y_pred).mean()

    return {
        "accuracy": float(acc),
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(p_w),
        "weighted_recall": float(r_w),
        "weighted_f1": float(f1_w),
    }


# ------------------------
# MAIN
# ------------------------
def main():
    ensure_dir(OUT_DIR)

    print("=" * 70)
    print("Transfer Learning Model Evaluation")
    print("=" * 70)

    # Load model
    print(f"\nLoading model: {MODEL_PATH}")
    model = load_model_safely(MODEL_PATH)
    model.summary()

    total_params = model.count_params()
    trainable_params = int(sum(tf.size(w).numpy() for w in model.trainable_weights))
    non_trainable_params = total_params - trainable_params

    print(f"\nTotal params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Non-trainable params: {non_trainable_params:,}")

    # Data
    print(f"\nLoading test set: {TEST_DATA_DIR}")
    test_gen = make_test_generator(TEST_DATA_DIR)
    class_names = list(test_gen.class_indices.keys())

    print(f"\nTest samples: {test_gen.samples}")
    print(f"Classes: {test_gen.num_classes} -> {class_names}")
    print(f"Class indices: {test_gen.class_indices}")

    # Evaluate
    print("\nEvaluating with model.evaluate() ...")
    results = model.evaluate(test_gen, verbose=1)
    metric_names = getattr(model, "metrics_names", [f"metric_{i}" for i in range(len(results))])

    for name, val in zip(metric_names, results):
        print(f"{name:>20}: {val:.6f}")

    # Predictions
    print("\nPredicting...")
    test_gen.reset()
    probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = test_gen.classes

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:\n", cm)

    # Summary metrics
    summary = compute_summary_metrics(y_true, y_pred)
    print("\nSummary Metrics:")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}")

    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    print("\nClassification Report:\n", report)

    # Save plots
    model_tag = os.path.basename(MODEL_PATH).replace(".h5", "")

    cm_path = os.path.join(OUT_DIR, f"cm_counts_{model_tag}.png")
    cm_norm_path = os.path.join(OUT_DIR, f"cm_norm_{model_tag}.png")
    samples_path = os.path.join(OUT_DIR, f"samples_{model_tag}.png")
    metrics_path = os.path.join(OUT_DIR, f"metrics_{model_tag}.txt")

    plot_confusion_matrix_counts(cm, class_names, cm_path)
    plot_confusion_matrix_normalized(cm, class_names, cm_norm_path)
    plot_sample_predictions(model, test_gen, class_names, samples_path)

    # Save metrics text
    with open(metrics_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("Transfer Learning Model Evaluation\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Model path: {MODEL_PATH}\n")
        f.write(f"Test data:  {TEST_DATA_DIR}\n\n")
        f.write(f"Total params: {total_params:,}\n")
        f.write(f"Trainable params: {trainable_params:,}\n")
        f.write(f"Non-trainable params: {non_trainable_params:,}\n\n")

        f.write("model.evaluate() metrics:\n")
        for name, val in zip(metric_names, results):
            f.write(f"  {name}: {val:.6f}\n")
        f.write("\n")

        f.write("Summary metrics:\n")
        for k, v in summary.items():
            f.write(f"  {k}: {v:.6f}\n")
        f.write("\n")

        f.write("Confusion Matrix:\n")
        f.write(str(cm) + "\n\n")

        f.write("Classification Report:\n")
        f.write(report + "\n")

    print("\nSaved outputs to:", OUT_DIR)
    print("  -", os.path.basename(cm_path))
    print("  -", os.path.basename(cm_norm_path))
    print("  -", os.path.basename(samples_path))
    print("  -", os.path.basename(metrics_path))
    print("=" * 70)

    return {
        "model": model,
        "probs": probs,
        "y_true": y_true,
        "y_pred": y_pred,
        "confusion_matrix": cm,
        "summary": summary,
        "report": report,
        "files": [cm_path, cm_norm_path, samples_path, metrics_path],
    }


if __name__ == "__main__":
    out = main()