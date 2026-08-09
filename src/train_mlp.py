"""Train MLP for hand digit recognition."""

import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

DATASET_PATH = DATA_DIR / "hand_digits.csv"
MODEL_PATH = MODELS_DIR / "digit_mlp.keras"
PREPROCESS_PATH = MODELS_DIR / "digit_mlp_preprocess.npz"
PLOT_PATH = DATA_DIR / "training_history.png"

FEATURE_COUNT = 63
NUM_CLASSES = 6
SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

AUGMENTATION_MULTIPLIER = 3
AUGMENTATION_MIRROR_PROBABILITY = 0.2
AUGMENTATION_ROTATION_DEGREES = 12.0
AUGMENTATION_SCALE_RANGE = (0.92, 1.08)
AUGMENTATION_TRANSLATION = 0.03
AUGMENTATION_NOISE_XY = 0.008
AUGMENTATION_NOISE_Z = 0.004


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        print(f"Dataset non trovato: {path}")
        print("Esegui prima src/collect_dataset.py per raccogliere i campioni.")
        sys.exit(1)

    try:
        raw = np.loadtxt(path, delimiter=",", skiprows=1)
    except Exception as error:
        print(f"Errore durante la lettura del dataset: {error}")
        sys.exit(1)

    if raw.size == 0:
        print("Il dataset è vuoto.")
        sys.exit(1)

    if raw.ndim == 1:
        raw = raw.reshape(1, -1)

    if raw.shape[1] != FEATURE_COUNT + 1:
        print(f"Il dataset ha {raw.shape[1]} colonne, attese {FEATURE_COUNT + 1}.")
        sys.exit(1)

    labels = raw[:, 0].astype(np.int32)
    features = raw[:, 1:].astype(np.float32)

    valid_rows = np.isfinite(features).all(axis=1)
    valid_labels = (labels >= 0) & (labels < NUM_CLASSES)
    valid = valid_rows & valid_labels

    return features[valid], labels[valid]


def print_class_distribution(labels: np.ndarray) -> None:
    counts = np.bincount(labels, minlength=NUM_CLASSES)

    print("Distribuzione classi:")

    for label, count in enumerate(counts):
        print(f"  classe {label}: {count} campioni")

    print(f"Totale: {len(labels)} campioni")


def stratified_split(
    features: np.ndarray,
    labels: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for label in np.unique(labels):
        class_indices = np.where(labels == label)[0]
        rng.shuffle(class_indices)

        count = len(class_indices)

        train_count = int(count * train_ratio)
        val_count = int(count * val_ratio)
        test_count = count - train_count - val_count

        if test_count < 1:
            if val_count > 1:
                val_count -= 1
                test_count = 1
            elif train_count > 1:
                train_count -= 1
                test_count = 1
            else:
                test_count = 0

        train_indices.extend(class_indices[:train_count].tolist())
        val_indices.extend(class_indices[train_count : train_count + val_count].tolist())
        test_indices.extend(
            class_indices[train_count + val_count : train_count + val_count + test_count].tolist()
        )

    train_indices_array = np.array(train_indices)
    val_indices_array = np.array(val_indices)
    test_indices_array = np.array(test_indices)

    rng.shuffle(train_indices_array)
    rng.shuffle(val_indices_array)
    rng.shuffle(test_indices_array)

    return (
        features[train_indices_array],
        labels[train_indices_array],
        features[val_indices_array],
        labels[val_indices_array],
        features[test_indices_array],
        labels[test_indices_array],
    )


def augment_sample(sample: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    points = sample.reshape(-1, 3).copy()

    angle = rng.uniform(
        -np.deg2rad(AUGMENTATION_ROTATION_DEGREES),
        np.deg2rad(AUGMENTATION_ROTATION_DEGREES),
    )

    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)

    x = points[:, 0].copy()
    y = points[:, 1].copy()

    points[:, 0] = x * cos_angle - y * sin_angle
    points[:, 1] = x * sin_angle + y * cos_angle

    scale = rng.uniform(*AUGMENTATION_SCALE_RANGE)
    points[:, 0] *= scale
    points[:, 1] *= scale

    points[:, 0] += rng.uniform(-AUGMENTATION_TRANSLATION, AUGMENTATION_TRANSLATION)
    points[:, 1] += rng.uniform(-AUGMENTATION_TRANSLATION, AUGMENTATION_TRANSLATION)

    points[:, 0] += rng.normal(0.0, AUGMENTATION_NOISE_XY, size=points.shape[0])
    points[:, 1] += rng.normal(0.0, AUGMENTATION_NOISE_XY, size=points.shape[0])
    points[:, 2] += rng.normal(0.0, AUGMENTATION_NOISE_Z, size=points.shape[0])

    if rng.random() < AUGMENTATION_MIRROR_PROBABILITY:
        points[:, 0] = -points[:, 0]

    return points.reshape(-1).astype(np.float32)


def augment_training_set(
    features: np.ndarray,
    labels: np.ndarray,
    multiplier: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if multiplier <= 0:
        return features, labels

    rng = np.random.default_rng(seed)

    augmented_features = [features]
    augmented_labels = [labels]

    for _ in range(multiplier):
        augmented_samples = np.empty_like(features)

        for index, sample in enumerate(features):
            augmented_samples[index] = augment_sample(sample, rng)

        augmented_features.append(augmented_samples)
        augmented_labels.append(labels)

    combined_features = np.vstack(augmented_features)
    combined_labels = np.concatenate(augmented_labels)

    shuffle_indices = rng.permutation(len(combined_labels))

    return combined_features[shuffle_indices], combined_labels[shuffle_indices]


def make_class_weights(labels: np.ndarray) -> dict[int, float]:
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float32)
    total = float(len(labels))

    weights: dict[int, float] = {}

    for label in range(NUM_CLASSES):
        if counts[label] > 0:
            weights[label] = total / (NUM_CLASSES * counts[label])
        else:
            weights[label] = 0.0

    return weights


def build_model() -> keras.Model:
    model = keras.Sequential(
        [
            layers.Input(shape=(FEATURE_COUNT,)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def save_training_plot(history: keras.callbacks.History, path: Path) -> None:
    history_data = history.history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history_data["loss"], label="train")
    if "val_loss" in history_data:
        axes[0].plot(history_data["val_loss"], label="validation")

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(history_data["accuracy"], label="train")
    if "val_accuracy" in history_data:
        axes[1].plot(history_data["val_accuracy"], label="validation")

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    keras.utils.set_random_seed(SEED)
    tf.random.set_seed(SEED)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    features, labels = load_dataset(DATASET_PATH)

    print_class_distribution(labels)

    if len(features) < 30:
        print("Servono almeno alcune decine di campioni per iniziare il training.")
        sys.exit(1)

    (
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    ) = stratified_split(features, labels, TRAIN_RATIO, VAL_RATIO, SEED)

    print()
    print(f"Train samples before augmentation: {len(x_train)}")
    print(f"Validation samples: {len(x_val)}")
    print(f"Test samples: {len(x_test)}")

    x_train, y_train = augment_training_set(
        x_train,
        y_train,
        AUGMENTATION_MULTIPLIER,
        SEED + 1,
    )

    print(f"Train samples after augmentation: {len(x_train)}")

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-8] = 1.0

    x_train = (x_train - mean) / std

    if len(x_val) > 0:
        x_val = (x_val - mean) / std

    if len(x_test) > 0:
        x_test = (x_test - mean) / std

    class_weight = make_class_weights(y_train)

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=25,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=10,
            min_lr=1e-5,
        ),
    ]

    validation_data = None
    validation_split = 0.0

    if len(x_val) > 0:
        validation_data = (x_val, y_val)
    else:
        validation_split = 0.1

    history = model.fit(
        x_train,
        y_train,
        validation_data=validation_data,
        validation_split=validation_split,
        epochs=300,
        batch_size=16,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    if len(x_test) > 0:
        test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
        print()
        print(f"Test loss: {test_loss:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")

    model.save(MODEL_PATH)
    np.savez(PREPROCESS_PATH, mean=mean, std=std)
    save_training_plot(history, PLOT_PATH)

    print()
    print(f"Modello salvato in: {MODEL_PATH}")
    print(f"Preprocessing salvato in: {PREPROCESS_PATH}")
    print(f"Grafico training salvato in: {PLOT_PATH}")


if __name__ == "__main__":
    main()
