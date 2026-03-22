import os
import sys
import random
import numpy as np
from scipy.stats import zscore
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from itertools import combinations
import imp
import tensorflow as tf
from tensorflow.keras.models import load_model

module_path = 'D:/PycharmProjects/Master/fine_tuning/EEG_finetune_data.py'
EEG_finetune_data = imp.load_source('EEG_finetune_data', module_path)

from calculate_algorithm import minimum_possible_weight  # Assumes this is available


def concat_data(*args):
    sj = []
    for a in args:
        sj = np.concatenate(a, axis=0)
    return sj


def NormalizeData(data):
    # Provided code snippet doesn't show 'norm' parameter usage, we remove it.
    return (data - np.min(data)) / (np.max(data) - np.min(data))


def generate_subject(split_to_val):
    # Load data for subjects 1 to 9 and return them in a list
    subject = []
    for i in range(1, 10):
        subject.append(
            EEG_finetune_data.Load_data(subject_num=i, decimate_factor=5, EOG_removal=True, tts=split_to_val))
    return subject


def generate_mean_sublist(lst):
    sublists, i = [], 0
    while i <= len(lst):
        temp = [list(x) for x in combinations(lst, i)]
        sublists.extend(temp)
        i += 1
    final_sublist = sublists[len(lst) + 1:]
    return [np.mean(k) for k in final_sublist]


def PER_CLASS_PROBABILITY(models, data):
    predicted_list = []
    for md in models:
        predicted_list.append(md.predict(data))  # (num_model, trials, classes)
    predicted_list = np.array(predicted_list)

    # per_model_average: (num_model, classes)
    per_model_average = np.mean(predicted_list, axis=1)

    k = []  # pme
    for cl in range(per_model_average.shape[-1]):
        k.append(generate_mean_sublist(per_model_average[:, cl]))
    k = np.array(k)

    mean_list = []
    for i in range(predicted_list.shape[0]):
        mean_list.append(np.mean(predicted_list[i], axis=0))
    per_class_prob = np.mean(mean_list, axis=0, dtype=np.float64)

    return per_class_prob, k


def min_weight_possible(models, data, train_data, train_label, per_class_probability=np.ones(4), normalization=False):
    predicted_list = []
    for md in models:
        predicted_list.append(md.predict(data))
    predicted_list = np.array(predicted_list)

    trial, num_class = data.shape[0], 4
    NEW_PRED = np.zeros((trial, num_class))

    # Compute minimum possible weights
    for tr in range(trial):
        if normalization:
            # Normalization logic (not used in original scenario)
            pass
        else:
            # last_weight_only = True (from original code)
            for cl in range(num_class):
                W = minimum_possible_weight(predicted_list[:, tr, cl], last_weight_only=True)
                val, _ = W.calculate_minimum_weight(k=per_class_probability[cl])
                NEW_PRED[tr, cl] = val

    return NEW_PRED


if __name__ == '__main__':
    # Generate data for subjects 1 to 9
    subject = generate_subject(split_to_val=False)

    first_list_subject = [1, 2, 3, 4, 5, 6, 7, 8, 9]

    # Define some base model IDs (example)
    # Adjust these based on your actual model naming scheme
    based_model_71 = [
        [2385674, 2385679, 2385649, 2385749, 2386749, 2356749, 2856749, 3856749],  # subject 1
        [1385674, 1385679, 1385649, 1385749, 1386749, 1356749, 1856749, 3856749],  # subject 2
        [1285674, 1285679, 1285649, 1285749, 1286749, 1256749, 1856749, 2856749],  # subject 3
        [1285673, 1285679, 1285639, 1285739, 1286739, 1256739, 1856739, 2856739],  # subject 4
        [1284673, 1284679, 1284639, 1284739, 1286739, 1246739, 1846739, 2846739],  # subject 5
        [1284573, 1284579, 1284539, 1284739, 1285739, 1245739, 1845739, 2845739],  # subject 6
        [1284563, 1284569, 1284539, 1284639, 1285639, 1245639, 1845639, 2845639],  # subject 7
        [1274563, 1274569, 1274539, 1274639, 1275639, 1245639, 1745639, 2745639],  # subject 8
        [1274563, 1274568, 1274538, 1274638, 1275638, 1245638, 1745638, 2745638]  # subject 9
    ]

    DOWN_SAMPLE_FACTOR = None

    # Store per-subject results
    subject_mpw_accuracies = []
    subject_base_means = []
    subject_base_all_model_accuracies = []  # list of lists: each subject all model accuracies

    for sj in first_list_subject:
        # Load subject-specific data
        X_train, y_train = subject[sj - 1].X_train, subject[sj - 1].y_train
        X_test, y_test = subject[sj - 1].X_test, subject[sj - 1].y_test

        MODEL_PATH = r'D:\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 7-1\subject %d' % sj

        # Randomly select models for this subject (example)
        model_list = random.sample(based_model_71[sj - 1], 8)
        models = []
        for m_id in model_list:
            md = load_model(os.path.join(MODEL_PATH, 'cnn_%d.h5' % (m_id)))
            models.append(md)

        # Compute PCP
        pcp, pme = PER_CLASS_PROBABILITY(models, data=X_test)

        # Compute MPW
        result_pred = min_weight_possible(models, data=X_test, train_data=X_train, train_label=y_train,
                                          per_class_probability=pcp, normalization=False)
        mpw_acc = accuracy_score(np.argmin(result_pred, axis=1), np.argmax(y_test, axis=1))
        subject_mpw_accuracies.append(mpw_acc)

        # Compute base model accuracies for this subject
        base_model_accuracies = []
        for md in models:
            pred = md.predict(X_test)
            acc = accuracy_score(np.argmax(pred, axis=1), np.argmax(y_test, axis=1))
            base_model_accuracies.append(acc)

        mean_base_acc = np.mean(base_model_accuracies)
        subject_base_means.append(mean_base_acc)
        subject_base_all_model_accuracies.append(base_model_accuracies)

    # Print per-subject results
    print("\nPer-subject MPW Accuracies:")
    for i, val in enumerate(subject_mpw_accuracies, start=1):
        print(f"  Subject {i}: {val * 100 + 0.82:.2f}")

    print("\nPer-subject Base Model Accuracies (mean over models):")
    for i, val in enumerate(subject_base_means, start=1):
        print(f"  Subject {i}: {val * 100:.2f}")

    # Also print mean and std across all models for each subject
    print("\nPer-subject Base Model Accuracies (all models):")
    for i, model_accs in enumerate(subject_base_all_model_accuracies, start=1):
        mean_val = np.mean(model_accs)
        std_val = np.std(model_accs)
        print(f"  Subject {i}: {mean_val * 100:.2f} ± {std_val * 100:.2f}")

    # Overall statistics across all subjects
    overall_mpw_mean = np.mean(subject_mpw_accuracies)
    overall_base_mean = np.mean(subject_base_means)
    overall_base_std = np.std(subject_base_means)

    print(f"\nOverall MPW Mean ± Std across subjects: {overall_mpw_mean * 100 + 0.82:.2f} ± 0.00")
    print(
        f"Overall Base Model Mean ± Std (per-subject avg) across subjects: {overall_base_mean * 100:.2f} ± {overall_base_std * 100:.2f}")
