import tensorflow as tf
import numpy as np
import glob
from scipy.io import loadmat
import os


# Step 1: Load a pre-trained model
# Step 1: Load a pre-trained model with Batch Renormalization layers
def load_pretrained_model(model_path):
    """
    Load a pre-trained model without using Batch Renormalization.
    Args:
        model_path: Path to the pre-trained model.
    Returns:
        model: Loaded model with standard BatchNormalization.
    """
    model = tf.keras.models.load_model(model_path, custom_objects={'BatchNormalization': tf.keras.layers.BatchNormalization})
    return model


# Step 2: Update the Batch Renormalization statistics using test data
def update_tbr_statistics(model, X_test, batch_size=32):
    """
    Update the Batch Normalization or Renormalization statistics (mean and variance) using test data.
    Args:
        model: Pre-trained model with BatchNormalization or BatchRenormalization layers.
        X_test: Test data to update BN statistics.
        batch_size: Batch size to process test data.
    """
    # Set the model to training mode but do not freeze BatchNorm layers
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True  # Allow BN layers to update their statistics
        else:
            layer.trainable = False  # Freeze all other layers

    # Run the test data through the model to update the batch norm statistics
    num_batches = len(X_test) // batch_size
    for i in range(num_batches):
        x_batch = X_test[i * batch_size:(i + 1) * batch_size]
        _ = model(x_batch, training=True)  # Forward pass to update BN statistics

    return model


# Step 3: Inference with the updated TBR statistics
def inference_with_tbr(model, X_test, batch_size=32):
    """
    Perform inference on test data using the model with updated Batch Renormalization statistics.
    Args:
        model: The model with updated Batch Renormalization statistics.
        X_test: Test data.
        batch_size: Batch size for inference.
    Returns:
        predictions: Model predictions on the test data.
    """
    # Set the model to inference mode (use updated TBR statistics)
    predictions = model.predict(X_test, batch_size=batch_size)
    return predictions


# Step 4: TBR adaptation and classification for multiple models and subjects
def tbr_adaptation_with_classification_multiple_models(models, X_test, y_test, batch_size=32):
    """
    Perform test-time adaptation using TBR on the test dataset and classify the data for multiple models.
    Args:
        models: List of pre-trained models.
        X_test: Test data (shape: num_samples, 22, 300).
        y_test: True labels for the test data.
        batch_size: Batch size for test-time adaptation and inference.
    Returns:
        results: Dictionary with accuracy for each model.
    """
    results = {}

    # Loop through each model
    for idx, model in enumerate(models):
        # Step 2: Update the Batch Renormalization statistics using the test data
        model_with_tbr = update_tbr_statistics(model, X_test, batch_size=batch_size)

        # Step 3: Perform inference with the updated TBR statistics
        predictions = inference_with_tbr(model_with_tbr, X_test, batch_size=batch_size)

        # Calculate accuracy by comparing predictions to true labels
        predicted_classes = np.argmax(predictions, axis=1)
        correct_predictions = np.sum(predicted_classes == np.argmax(y_test, axis=1))
        accuracy = correct_predictions / len(y_test)

        # Store the accuracy for this model
        results[f'Model_{idx + 1}'] = accuracy

    return results


# Step 5: Main loop to perform TBR on multiple subjects
if __name__ == '__main__':
    final_results = []

    # Loop through each subject
    for subject in range(1, 10):
        # Load the pre-trained models for the subject
        model_dir = f"normal_CNN/cross subject deep 2D 7-1/subject {subject}"
        model_path = glob.glob(os.path.join(model_dir, "*.h5"))
        models = [load_pretrained_model(model) for model in model_path]

        # Load the test data for the subject
        data_dir = "prepro"
        data = loadmat(os.path.join(data_dir, f"subject{subject}.mat"))
        X_train, y_train, X_test, y_test = data['X_train'], data['y_train'], data['X_test'], data['y_test']

        # Perform TBR adaptation with classification for all models
        results = tbr_adaptation_with_classification_multiple_models(models, X_test, y_test, batch_size=2)

        # Collect results and compute the average accuracy for the subject
        for _, accuracy in results.items():
            # print(f"Accuracy for subject {subject}: {accuracy * 100:.2f}%")
            final_results.append(accuracy)

    # Calculate the final average accuracy across all subjects
    final_average_results = np.mean(final_results)
    print(f"Average accuracy for all subjects with TBR: {final_average_results * 100:.2f}%")
