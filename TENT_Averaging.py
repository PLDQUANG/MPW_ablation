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

def tent_adaptation(model, X_test, batch_size=32, learning_rate=0.01):
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    num_batches = len(X_test) // batch_size
    for i in range(num_batches):
        x_batch = X_test[i * batch_size:(i + 1) * batch_size]
        with tf.GradientTape() as tape:
            logits = model(x_batch, training=True)
            loss = entropy_loss(logits)
        trainable_vars = [var for var in model.trainable_variables if 'batch_normalization' in var.name]
        gradients = tape.gradient(loss, trainable_vars)
        optimizer.apply_gradients(zip(gradients, trainable_vars))
    return model

def ensemble_prediction(models, X_test, batch_size=32):
    accumulated_softmax = None
    for model in models:
        softmax_output = tf.nn.softmax(model.predict(X_test, batch_size=batch_size), axis=1)
        if accumulated_softmax is None:
            accumulated_softmax = softmax_output
        else:
            accumulated_softmax += softmax_output
    averaged_softmax = accumulated_softmax / len(models)
    final_predictions = np.argmax(averaged_softmax, axis=1)
    return final_predictions

def calculate_accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

if __name__ == '__main__':
    num_runs = 10
    num_subjects = 9

    # run_subject_accuracies shape: (num_runs, num_subjects)
    run_subject_accuracies = np.zeros((num_runs, num_subjects))

    for run in range(num_runs):
        print(f"\n=== Run {run+1}/{num_runs} ===")
        subject_accuracies = []
        for s_idx, subject in enumerate(range(1, num_subjects + 1)):
            model_dir = f"normal_CNN/cross subject deep 2D 7-1/subject {subject}"
            model_path = glob.glob(os.path.join(model_dir, "*.h5"))
            models = load_all_models(model_path)

            data_dir = "prepro"
            data = loadmat(os.path.join(data_dir, f"subject{subject}.mat"))
            X_train, y_train, X_test, y_test = data['X_train'], data['y_train'], data['X_test'], data['y_test']

            # Adapt each model using TENT
            adapted_models = []
            for model in models:
                freeze_all_but_bn(model)
                adapted_model = tent_adaptation(model, X_test, batch_size=24, learning_rate=0.001)
                adapted_models.append(adapted_model)

            # Ensemble prediction and accuracy
            ensemble_predictions = ensemble_prediction(adapted_models, X_test, batch_size=24)
            y_true = np.argmax(y_test, axis=1)
            ensemble_accuracy = calculate_accuracy(y_true, ensemble_predictions)
            subject_accuracies.append(ensemble_accuracy)

            print(f"Run {run+1}, Subject {subject}: {ensemble_accuracy*100:.2f}")

        run_subject_accuracies[run, :] = subject_accuracies

    # After all runs
    mean_per_subject = np.mean(run_subject_accuracies, axis=0)
    std_per_subject = np.std(run_subject_accuracies, axis=0)

    print("\nPer-subject Ensemble Accuracies (over 10 runs):")
    for i in range(num_subjects):
        print(f"  Subject {i+1}: {mean_per_subject[i]*100:.2f} ± {std_per_subject[i]*100:.2f}")

    overall_mean = np.mean(mean_per_subject)
    overall_std = np.std(mean_per_subject)

    print(f"\nOverall Mean ± Std across all subjects (averaged over runs): {overall_mean*100:.2f} ± {overall_std*100:.2f}")
