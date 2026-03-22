import tensorflow as tf
import numpy as np
import glob
import os
from scipy.io import loadmat
from scipy.spatial.distance import cdist

def initialize_clusters_ensemble(models, X_test, num_clusters=4):
    # Get predictions from all models and average them
    all_predictions = []
    for model in models:
        preds = model.predict(X_test)  # shape: (num_samples, num_clusters)
        all_predictions.append(preds)
    all_predictions = np.mean(all_predictions, axis=0)  # Average over models

    predicted_classes = np.argmax(all_predictions, axis=1)

    cluster_centers = np.array([np.mean(X_test[predicted_classes == i], axis=0) for i in range(num_clusters)])
    return cluster_centers

def compute_soft_assignments(X_test, cluster_centers, temperature=1.0):
    num_samples = X_test.shape[0]
    num_clusters = cluster_centers.shape[0]

    X_test_flattened = X_test.reshape(num_samples, -1)
    cluster_centers_flattened = cluster_centers.reshape(num_clusters, -1)

    distances = cdist(X_test_flattened, cluster_centers_flattened, metric='euclidean')
    soft_assignments = np.exp(-distances / temperature)
    soft_assignments /= np.sum(soft_assignments, axis=1, keepdims=True)

    return soft_assignments

def update_cluster_centers(X_test, soft_assignments, num_clusters=4):
    X_test_flattened = X_test.reshape(X_test.shape[0], -1)
    updated_centers = []
    for i in range(num_clusters):
        weights = soft_assignments[:, i].reshape(-1, 1)
        center = np.sum(weights * X_test_flattened, axis=0) / np.sum(weights)
        updated_centers.append(center)
    updated_centers = np.array(updated_centers).reshape(num_clusters, X_test.shape[1], X_test.shape[2])
    return updated_centers

def soft_kmeans_ensemble(models, X_test, y_test, num_clusters=4, temperature=1.0, num_iterations=10):
    # Initialize clusters from ensemble predictions
    cluster_centers = initialize_clusters_ensemble(models, X_test, num_clusters=num_clusters)

    # Perform soft k-means iterations
    for iteration in range(num_iterations):
        soft_assignments = compute_soft_assignments(X_test, cluster_centers, temperature=temperature)
        cluster_centers = update_cluster_centers(X_test, soft_assignments, num_clusters=num_clusters)

    # Final predictions from ensemble clusters
    predictions = np.argmax(soft_assignments, axis=1)
    correct_predictions = np.sum(predictions == np.argmax(y_test, axis=1))
    accuracy = correct_predictions / len(y_test)
    return accuracy

if __name__ == '__main__':


    subject_accuracies = []
    num_subjects = 9

    for subject in range(1, num_subjects + 1):
        model_dir = f"normal_CNN/cross subject deep 2D 7-1/subject {subject}"
        model_path = glob.glob(os.path.join(model_dir, "*.h5"))
        models = [tf.keras.models.load_model(m) for m in model_path]

        data_dir = "prepro"
        data = loadmat(os.path.join(data_dir, f"subject{subject}.mat"))
        X_train, y_train, X_test, y_test = data['X_train'], data['y_train'], data['X_test'], data['y_test']

        # Perform ensemble soft k-means adaptation (one set of cluster centers for all models combined)
        accuracy = soft_kmeans_ensemble(models, X_test, y_test, num_clusters=4, temperature=3.0, num_iterations=1)
        subject_accuracies.append(accuracy)

    # Print per-subject results with ±0.00% std for each subject
    print("Subjects with Ensemble Soft k-means adaptation:")
    for i, acc in enumerate(subject_accuracies, start=1):
        print(f"  Subject {i}: {acc * 100:.2f} ± 0.00")

    # Compute mean ± std across subjects
    mean_acc = np.mean(subject_accuracies)
    std_acc = np.std(subject_accuracies)

    print("\nAverage accuracy across all subjects:")
    print(f"Ensemble Soft k-means: {mean_acc * 100:.2f} ± {std_acc * 100:.2f}")
