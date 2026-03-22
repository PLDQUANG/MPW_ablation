import os
import glob
import numpy as np
import tensorflow as tf
from scipy.io import loadmat
from tqdm import tqdm
from tensorflow.keras.models import load_model

def tepla_adaptation(models, X_test, num_epochs=10, batch_size=32, learning_rate=0.001, alpha=0.1):
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    for epoch in range(num_epochs):
        for i in tqdm(range(0, len(X_test), batch_size), desc=f"Epoch {epoch+1}/{num_epochs}", leave=False):
            X_batch = X_test[i:i + batch_size]

            all_logits = [model(X_batch, training=True) for model in models]
            averaged_logits = tf.reduce_mean(all_logits, axis=0)
            pseudo_labels = tf.argmax(tf.nn.softmax(averaged_logits, axis=-1), axis=1)

            total_loss = 0
            for model in models:
                with tf.GradientTape() as tape:
                    logits = model(X_batch, training=True)
                    pl_loss = tf.keras.losses.sparse_categorical_crossentropy(pseudo_labels, logits, from_logits=True)
                    pl_loss = tf.reduce_mean(pl_loss)

                    probs = tf.nn.softmax(logits, axis=-1)
                    entropy = -tf.reduce_sum(probs * tf.math.log(probs + 1e-6), axis=-1)
                    ent_loss = tf.reduce_mean(entropy)

                    loss = pl_loss + alpha * ent_loss
                gradients = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(gradients, model.trainable_variables))
                total_loss += loss
            total_loss /= len(models)
    return models

def calculate_accuracy(models, X_test, y_test):
    all_logits = [model(X_test, training=False) for model in models]
    averaged_logits = tf.reduce_mean(all_logits, axis=0)
    predictions = tf.argmax(averaged_logits, axis=1)
    y_true = np.argmax(y_test, axis=1)
    accuracy = np.mean(predictions.numpy() == y_true)
    return accuracy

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
            models = [load_model(m) for m in model_path]

            data_dir = "prepro"
            data = loadmat(os.path.join(data_dir, f"subject{subject}.mat"))
            X_train, y_train, X_test, y_test = data['X_train'], data['y_train'], data['X_test'], data['y_test']

            # Perform TEPLA adaptation
            adapted_models = tepla_adaptation(models, X_test, num_epochs=3, batch_size=144, learning_rate=0.0001, alpha=0.1)

            # Calculate accuracy after adaptation
            accuracy = calculate_accuracy(adapted_models, X_test, y_test)
            subject_accuracies.append(accuracy)
            print(f"Run {run+1}, Subject {subject}: {accuracy*100:.2f}%")

        run_subject_accuracies[run, :] = subject_accuracies

    # After all runs
    mean_per_subject = np.mean(run_subject_accuracies, axis=0)
    std_per_subject = np.std(run_subject_accuracies, axis=0)

    print("\nPer-subject TEPLA Accuracies (over runs):")
    for i in range(num_subjects):
        print(f"  Subject {i+1}: {mean_per_subject[i]*100:.2f} ± {std_per_subject[i]*100:.2f}")

    overall_mean = np.mean(mean_per_subject)
    overall_std = np.std(mean_per_subject)
    print(f"\nOverall Mean ± Std across all subjects (averaged over runs): {overall_mean*100:.2f} ± {overall_std*100:.2f}")
