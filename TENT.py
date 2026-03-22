import os
import glob
import numpy as np
import tensorflow as tf
from scipy.io import loadmat
from tensorflow.keras.models import load_model


def load_all_models(model_paths):
    models = []
    for path in model_paths:
        model = load_model(path)
        models.append(model)
    return models


def freeze_all_but_bn(model):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
        else:
            layer.trainable = False


def entropy_loss(logits):
    prob = tf.nn.softmax(logits, axis=1)
    entropy = -tf.reduce_sum(prob * tf.math.log(prob + 1e-6), axis=1)
    return tf.reduce_mean(entropy)


def tent_adaptation(model, x_test, learning_rate=0.01):
    with tf.GradientTape() as tape:
        logits = model(x_test, training=True)
        loss = entropy_loss(logits)

    trainable_vars = [var for var in model.trainable_variables if 'batch_normalization' in var.name]
    gradients = tape.gradient(loss, trainable_vars)

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    optimizer.apply_gradients(zip(gradients, trainable_vars))
    return logits


def tt_adaptation_with_classification_multiple_models(models, x_test, y_test, batch_size=288, learning_rate=0.01):
    results = {}
    for idx, model in enumerate(models):
        freeze_all_but_bn(model)

        correct_predictions = 0
        total_predictions = 0

        num_batches = len(x_test) // batch_size
        for i in range(num_batches):
            x_batch = x_test[i * batch_size:(i + 1) * batch_size]
            y_batch = y_test[i * batch_size:(i + 1) * batch_size]

            adapted_logits = tent_adaptation(model, x_batch, learning_rate=learning_rate)
            predictions = tf.argmax(adapted_logits, axis=1)
            correct_predictions += np.sum(predictions.numpy() == np.argmax(y_batch, axis=1))
            total_predictions += len(y_batch)

        accuracy = correct_predictions / total_predictions
        results[f'Model_{idx + 1}'] = accuracy

    return results


if __name__ == '__main__':
    num_runs = 10
    num_subjects = 9

    # Arrays to store per-run, per-subject mean accuracies
    # shape: (num_runs, num_subjects)
    run_subject_accuracies = np.zeros((num_runs, num_subjects))

    for run in range(num_runs):
        print(f"\n=== Run {run + 1}/{num_runs} ===")
        subject_accuracies = []
        for s_idx, subject in enumerate(range(1, num_subjects + 1)):
            model_dir = f"normal_CNN/cross subject deep 2D 7-1/subject {subject}"
            model_path = glob.glob(os.path.join(model_dir, "*.h5"))
            models = [load_model(m) for m in model_path]

            data_dir = "prepro"
            data = loadmat(os.path.join(data_dir, f"subject{subject}.mat"))
            X_train, y_train, X_test, y_test = data['X_train'], data['y_train'], data['X_test'], data['y_test']

            results = tt_adaptation_with_classification_multiple_models(models, X_test, y_test, batch_size=24,
                                                                        learning_rate=0.001)

            # Compute mean accuracy across all models for this subject
            model_accuracies = list(results.values())
            subject_mean_acc = np.mean(model_accuracies)
            subject_accuracies.append(subject_mean_acc)

        run_subject_accuracies[run, :] = subject_accuracies

    # After all runs:
    # Compute mean and std per subject across runs
    mean_per_subject = np.mean(run_subject_accuracies, axis=0)
    std_per_subject = np.std(run_subject_accuracies, axis=0)

    # Print per-subject results
    print("\nPer-subject TENT Accuracies (over runs):")
    for i in range(num_subjects):
        print(f"  Subject {i + 1}: {mean_per_subject[i] * 100:.2f} ± {std_per_subject[i] * 100:.2f}")

    # Compute overall mean and std across subjects
    overall_mean = np.mean(mean_per_subject)
    overall_std = np.std(mean_per_subject)

    print(
        f"\nOverall Mean ± Std across all subjects (averaged over runs): {overall_mean * 100:.2f} ± {overall_std * 100:.2f}")
