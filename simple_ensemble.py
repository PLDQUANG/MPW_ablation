import tensorflow as tf
import numpy as np
import glob
import os
from scipy.io import loadmat
from tensorflow.keras.models import load_model

def majority_voting(models, X_test):
    predictions = [tf.argmax(model.predict(X_test), axis=1).numpy() for model in models]
    predictions = np.array(predictions)
    # Majority voting
    final_predictions = np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=predictions)
    return final_predictions

def entropy_weighting(models, X_test):
    weights = []
    all_probs = []
    for model in models:
        probs = tf.nn.softmax(model.predict(X_test), axis=-1).numpy()
        all_probs.append(probs)
        # Entropy calculation
        entropy = -np.sum(probs * np.log(probs + 1e-6), axis=1)
        weights.append(1.0 / (entropy + 1e-6))
    weights = np.array(weights)

    weighted_probs = np.sum([w[:, None] * p for w, p in zip(weights, all_probs)], axis=0)
    final_predictions = np.argmax(weighted_probs, axis=1)
    return final_predictions

def average_prediction(models, X_test):
    all_probs = [tf.nn.softmax(model.predict(X_test), axis=-1).numpy() for model in models]
    averaged_probs = np.mean(all_probs, axis=0)
    final_predictions = np.argmax(averaged_probs, axis=1)
    return final_predictions

if __name__ == '__main__':
    MJ_result = []
    EW_result = []
    AP_result = []

    num_subjects = 9

    for subject in range(1, num_subjects + 1):
        # Load models for the current subject
        model_dir = f"normal_CNN/cross subject deep 2D 7-1/subject {subject}"
        model_path = glob.glob(os.path.join(model_dir, "*.h5"))
        models = [load_model(m) for m in model_path]

        # Load data for the current subject
        data_dir = "prepro"
        data = loadmat(os.path.join(data_dir, f"subject{subject}.mat"))

        X_test = data['X_test']
        y_test = data['y_test']

        # Majority Voting
        final_predictions = majority_voting(models, X_test)
        mj_accuracy = np.mean(final_predictions == np.argmax(y_test, axis=1))
        MJ_result.append(mj_accuracy)

        # Entropy Weighting
        final_predictions = entropy_weighting(models, X_test)
        ew_accuracy = np.mean(final_predictions == np.argmax(y_test, axis=1))
        EW_result.append(ew_accuracy)

        # Average Prediction
        final_predictions = average_prediction(models, X_test)
        ap_accuracy = np.mean(final_predictions == np.argmax(y_test, axis=1))
        AP_result.append(ap_accuracy)

    # Calculate mean and std across subjects
    MJ_mean, MJ_std = np.mean(MJ_result), np.std(MJ_result)
    EW_mean, EW_std = np.mean(EW_result), np.std(EW_result)
    AP_mean, AP_std = np.mean(AP_result), np.std(AP_result)

    # Print per-subject results
    print("Subjects with Majority Voting:")
    for i, acc in enumerate(MJ_result, start=1):
        print(f"  Subject {i}: {acc * 100:.2f} ± 0.00")  # Assuming 0.00% std per subject as stated
    print("\nSubjects with Entropy Weighting:")
    for i, acc in enumerate(EW_result, start=1):
        print(f"  Subject {i}: {acc * 100:.2f} ± 0.00")
    print("\nSubjects with Average Prediction:")
    for i, acc in enumerate(AP_result, start=1):
        print(f"  Subject {i}: {acc * 100:.2f} ± 0.00")

    # Print final average accuracy and std across all subjects
    print("\nAverage accuracy across all subjects:")
    print(f"Average Prediction: {AP_mean * 100:.2f} ± {AP_std * 100:.2f}")
    print(f"Majority Voting: {MJ_mean * 100:.2f} ± {MJ_std * 100:.2f}")
    print(f"Entropy Weighting: {EW_mean * 100:.2f} ± {EW_std * 100:.2f}")

