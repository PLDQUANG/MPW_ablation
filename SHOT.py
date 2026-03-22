import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import glob
from scipy.io import loadmat
import os
import tensorflow.keras.backend as K

# Step 1: Load all models
def load_all_models(model_paths):
    models = []
    for path in model_paths:
        model = load_model(path)
        models.append(model)
    return models

# Step 2: Freeze all layers except the classifier layers
def freeze_feature_extractor(model):
    """
    Freeze all layers except the classifier layers.
    """
    for layer in model.layers:
        if 'classifier' in layer.name:  # Assuming classifier layers contain 'classifier' in their name
            layer.trainable = True  # Keep classifier layers trainable
        else:
            layer.trainable = False  # Freeze feature extractor layers

# Step 3: Define Entropy Loss Function
def entropy_loss(logits):
    """
    Computes the entropy loss for the output logits.
    Entropy Loss = - sum(p * log(p))
    """
    prob = tf.nn.softmax(logits, axis=1)  # Convert logits to probabilities
    entropy = -tf.reduce_sum(prob * tf.math.log(prob + 1e-6), axis=1)  # Entropy for each sample

    return tf.reduce_mean(entropy)  # Average entropy over the batch

# Step 4: Implement SHOT Adaptation with Pseudo-labeling
def shot_adaptation(model, x_test, learning_rate=0.01):
    """
    Perform SHOT adaptation on a batch of test data.
    Args:
        model: The pre-trained model with frozen feature extractor and trainable classifier layers.
        x_test: A batch of test data (shape: batch_size, 22, 300).
        learning_rate: The learning rate for updating classifier parameters.
    Returns:
        logits: The output predictions after test-time adaptation.
        pseudo_labels: Pseudo-labels generated from the model's predictions.
    """
    with tf.GradientTape() as tape:
        logits = model(x_test, training=True)  # Forward pass (training=True ensures classifier layers update)
        pseudo_labels = tf.argmax(logits, axis=1)  # Generate pseudo-labels
        loss = entropy_loss(logits)  # Compute entropy loss

    # Get gradients for the classifier layers only
    trainable_vars = [var for var in model.trainable_variables if 'classifier' in var.name]
    gradients = tape.gradient(loss, trainable_vars)

    # Apply gradients to update the classifier layers
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    optimizer.apply_gradients(zip(gradients, trainable_vars))

    return logits, pseudo_labels

# Step 5: Test-time Adaptation and Classification for Multiple Models using SHOT
def shot_adaptation_with_classification_multiple_models(models, x_test, y_test, batch_size=288, learning_rate=0.01):
    """
    Perform test-time adaptation using SHOT on the test dataset and classify the data for multiple models.
    Args:
        models: List of pre-trained models.
        x_test: Test data (shape: num_samples, 22, 300).
        y_test: True labels for the test data.
        batch_size: Batch size for test-time adaptation.
        learning_rate: Learning rate for updating classifier layers.
    Returns:
        results: Dictionary with accuracy for each model.
    """
    results = {}

    # Loop through each model
    for idx, model in enumerate(models):
        # print(f"Adapting model {idx + 1}...")

        # Freeze feature extractor layers, keep classifier layers trainable
        freeze_feature_extractor(model)

        # Initialize counters for accuracy calculation
        correct_predictions = 0
        total_predictions = 0

        num_batches = len(x_test) // batch_size

        for i in range(num_batches):
            # Get a batch of test data and labels
            x_batch = x_test[i * batch_size:(i + 1) * batch_size]
            y_batch = y_test[i * batch_size:(i + 1) * batch_size]

            # Perform SHOT adaptation
            adapted_logits, pseudo_labels = shot_adaptation(model, x_batch, learning_rate=learning_rate)

            # Get predictions
            predictions = tf.argmax(adapted_logits, axis=1)  # Predicted class for each sample

            correct_predictions += np.sum(predictions.numpy() == np.argmax(y_batch, axis=1))
            total_predictions += len(y_batch)

        # Calculate accuracy for this model
        accuracy = correct_predictions / total_predictions
        results[f'Model_{idx + 1}'] = accuracy

    return results

if __name__ == '__main__':
    final_results = []
    for subject in range(1, 10):

        model_dir = "normal_CNN/cross subject deep 2D 7-1/subject %d" % subject
        model_path = glob.glob(os.path.join(model_dir, "*.h5"))
        models = [load_model(model) for model in model_path]

        # load data
        data_dir = "prepro"
        data = loadmat(os.path.join(data_dir, "subject%d.mat" % subject))

        X_train, y_train, X_test, y_test = data['X_train'], data['y_train'], data['X_test'], data['y_test']

        # Perform test-time adaptation with SHOT and classify the data for all models
        results = shot_adaptation_with_classification_multiple_models(models, X_test, y_test, batch_size=12,
                                                                      learning_rate=0.001)

        # # Print the results for each model
        # for model_name, accuracy in results.items():
        #     print(f"{model_name} Test-time adaptation accuracy: {accuracy * 100:.2f}%")

        # subject_average = np.mean(list(results.values()))
        # print(f"Average accuracy for Subject {subject}: {subject_average * 100:.2f}%")

        for _, accuracy in results.items():
            final_results.append(accuracy)

    final_average_results = np.mean(final_results)
    print(f"Average accuracy for all subjects in SHOT: {final_average_results * 100:.2f}%")
