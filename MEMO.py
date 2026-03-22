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


# Step 2: Add Multiple Output Heads to the Model
def add_multiple_output_heads(model, num_heads=50, num_classes=4):
    """
    Add multiple output heads to the model.
    Args:
        model: Pre-trained base model.
        num_heads: Number of output heads to add.
        num_classes: Number of output classes.
    Returns:
        new_model: The new model with multiple output heads.
    """
    # Get the output from the base model (assuming it's the penultimate layer)

    base_output = model.layers[-2].output

    # Create multiple output heads
    outputs = []
    for i in range(num_heads):
        output = tf.keras.layers.Dense(num_classes, activation='softmax', name=f'head_{i + 1}')(base_output)
        outputs.append(output)

    # Create a new model with multiple heads
    new_model = tf.keras.Model(inputs=model.input, outputs=outputs)

    return new_model


# Step 3: Define Entropy Loss Across Multiple Heads
def memo_entropy_loss(logits_list):
    """
    Compute the entropy loss for multiple output heads.
    Entropy Loss = - sum(p * log(p)) across all output heads.
    Args:
        logits_list: List of logits from multiple output heads.
    Returns:
        total_entropy_loss: The combined entropy loss across all heads.
    """
    total_entropy_loss = 0
    for logits in logits_list:
        prob = tf.nn.softmax(logits, axis=1)  # Convert logits to probabilities
        entropy = -tf.reduce_sum(prob * tf.math.log(prob + 1e-6), axis=1)  # Entropy for each sample
        total_entropy_loss += tf.reduce_mean(entropy)  # Average entropy over the batch

    return total_entropy_loss / len(logits_list)  # Average entropy across all heads


# Step 4: Implement MEMO Adaptation
def memo_adaptation(model, x_test, learning_rate=0.01):
    """
    Perform MEMO adaptation on a batch of test data with multiple output heads.
    Args:
        model: The pre-trained model with multiple output heads.
        x_test: A batch of test data (shape: batch_size, 22, 300).
        learning_rate: The learning rate for updating model parameters.
        num_heads: The number of output heads in the model.
    Returns:
        logits_list: List of output logits from each head after adaptation.
    """
    with tf.GradientTape() as tape:
        logits_list = model(x_test, training=True)  # Forward pass (training=True ensures layers are trainable)
        loss = memo_entropy_loss(logits_list)  # Compute entropy loss across all heads

    # Get gradients for trainable variables (e.g., BatchNorm or classifier layers)
    trainable_vars = model.trainable_variables
    gradients = tape.gradient(loss, trainable_vars)

    # Apply gradients to update the model parameters
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    optimizer.apply_gradients(zip(gradients, trainable_vars))

    return logits_list


# Step 5: Test-time Adaptation and Classification for Multiple Models using MEMO
def memo_adaptation_with_classification_multiple_models(models, x_test, y_test, batch_size=288, learning_rate=0.001,
                                                        num_heads=3):
    """
    Perform test-time adaptation using MEMO on the test dataset and classify the data for multiple models.
    Args:
        models: List of pre-trained models.
        x_test: Test data (shape: num_samples, 22, 300).
        y_test: True labels for the test data.
        batch_size: Batch size for test-time adaptation.
        learning_rate: Learning rate for updating model parameters.
        num_heads: Number of output heads in the model.
    Returns:
        results: Dictionary with accuracy for each model.
    """
    results = {}

    # Loop through each model
    for idx, model in enumerate(models):
        # Add multiple output heads to the model
        model_with_heads = add_multiple_output_heads(model, num_heads=num_heads, num_classes=y_test.shape[1])

        # Initialize counters for accuracy calculation
        correct_predictions = 0
        total_predictions = 0

        num_batches = len(x_test) // batch_size
        for i in range(num_batches):
            # Get a batch of test data and labels
            x_batch = x_test[i * batch_size:(i + 1) * batch_size]
            y_batch = y_test[i * batch_size:(i + 1) * batch_size]

            # Perform MEMO adaptation
            logits_list = memo_adaptation(model_with_heads, x_batch, learning_rate=learning_rate)

            # Get predictions (average logits across heads and select the class with the highest score)
            avg_logits = tf.reduce_mean(logits_list, axis=0)
            predictions = tf.argmax(avg_logits, axis=1)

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

        # Perform test-time adaptation with MEMO and classify the data for all models
        results = memo_adaptation_with_classification_multiple_models(models, X_test, y_test, batch_size=288,
                                                                      learning_rate=0.001, num_heads=100)

        for _, accuracy in results.items():
            final_results.append(accuracy)

    final_average_results = np.mean(final_results)
    print(f"Average accuracy for all subjects in MEMO: {final_average_results * 100:.2f}%")
