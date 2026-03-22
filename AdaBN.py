import os
import glob
import numpy as np
import tensorflow as tf
from scipy.io import loadmat

def load_pretrained_model(model_path):
    model = tf.keras.models.load_model(model_path)
    return model

def update_bn_statistics(model, X_test, batch_size=32):
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
        else:
            layer.trainable = False

    num_batches = len(X_test) // batch_size
    for i in range(num_batches):
        x_batch = X_test[i * batch_size:(i + 1) * batch_size]
        _ = model(x_batch, training=True)

    return model

def inference_with_adabn(model, X_test, batch_size=32):
    predictions = model.predict(X_test, batch_size=batch_size)
    return predictions

def adabn_adaptation_with_classification_multiple_models(models, X_test, y_test, batch_size=32):
    results = {}
    predicted_list = []
    for idx, model in enumerate(models):
        model_with_adabn = update_bn_statistics(model, X_test, batch_size=batch_size)
        predictions = inference_with_adabn(model_with_adabn, X_test, batch_size=batch_size)

        predicted_list.append(predictions)

        predicted_classes = np.argmax(predictions, axis=1)
        correct_predictions = np.sum(predicted_classes == np.argmax(y_test, axis=1))
        accuracy = correct_predictions / len(y_test)
        results[f'Model_{idx + 1}'] = accuracy

    ave = np.mean(predicted_list, axis=0)
    ensemble_accuracy = np.sum(np.argmax(ave, axis=1) == np.argmax(y_test, axis=1)) / len(y_test)
    return results, ensemble_accuracy

if __name__ == '__main__':
    from tqdm import tqdm

    num_runs = 10
    num_subjects = 9

    # Arrays to store results:
    # shape: (num_runs, num_subjects)
    # We'll store the mean accuracy of all models per subject (AdaBN mean) and the ensemble accuracy per subject.
    run_subject_adabn_means = np.zeros((num_runs, num_subjects))
    run_subject_ensemble = np.zeros((num_runs, num_subjects))

    for run in range(num_runs):
        print(f"\n=== Run {run+1} of {num_runs} ===")
        subject_adabn_means = []    # per run, per subject mean accuracy (avg over models)
        subject_ensemble_accs = []  # per run, per subject ensemble accuracy

        for subject_idx, subject in enumerate(range(1, num_subjects + 1)):
            model_dir = f"normal_CNN/cross subject deep 2D 7-1/subject {subject}"
            model_path = glob.glob(os.path.join(model_dir, "*.h5"))
            models = [load_pretrained_model(m) for m in model_path]

            data_dir = "prepro"
            data = loadmat(os.path.join(data_dir, f"subject{subject}.mat"))
            X_train, y_train, X_test, y_test = data['X_train'], data['y_train'], data['X_test'], data['y_test']

            results, ensemble = adabn_adaptation_with_classification_multiple_models(models, X_test, y_test, batch_size=24)

            # Compute the mean accuracy across models for this subject
            model_accuracies = list(results.values())
            adabn_mean_accuracy = np.mean(model_accuracies)

            subject_adabn_means.append(adabn_mean_accuracy)
            subject_ensemble_accs.append(ensemble)

        # Store per-subject results for this run
        run_subject_adabn_means[run, :] = subject_adabn_means
        run_subject_ensemble[run, :] = subject_ensemble_accs

    # After all runs:
    # Compute mean and std across runs per subject
    adabn_mean_per_subject = np.mean(run_subject_adabn_means, axis=0)
    adabn_std_per_subject = np.std(run_subject_adabn_means, axis=0)

    ensemble_mean_per_subject = np.mean(run_subject_ensemble, axis=0)
    ensemble_std_per_subject = np.std(run_subject_ensemble, axis=0)

    # Print per-subject results
    print("\nPer-subject AdaBN Mean Accuracy (averaged across models) over 5 runs:")
    for s in range(num_subjects):
        print(f"Subject {s+1}: {adabn_mean_per_subject[s]*100:.2f} ± {adabn_std_per_subject[s]*100:.2f}")

    print("\nPer-subject Ensemble Accuracy over 5 runs:")
    for s in range(num_subjects):
        print(f"Subject {s+1}: {ensemble_mean_per_subject[s]*100:.2f} ± {ensemble_std_per_subject[s]*100:.2f}")

    # Finally, print the overall average accuracy across all subjects and runs
    overall_adabn_mean = np.mean(adabn_mean_per_subject)
    overall_adabn_std = np.std(adabn_mean_per_subject)
    overall_ensemble_mean = np.mean(ensemble_mean_per_subject)
    overall_ensemble_std = np.std(ensemble_mean_per_subject)

    print(f"\nOverall AdaBN Mean ± Std across all subjects (averaged over runs): {overall_adabn_mean*100:.2f} ± {overall_adabn_std*100:.2f}")
    print(f"Overall Ensemble Mean ± Std across all subjects (averaged over runs): {overall_ensemble_mean*100:.2f} ± {overall_ensemble_std*100:.2f}")
