import os
import sys
import importlib.util
from scipy.stats import zscore
from sklearn.metrics import accuracy_score
import numpy as np
from tqdm import tqdm
from itertools import combinations
import random
from calculate_algorithm import minimum_possible_weight
from tensorflow.keras.models import load_model
import importlib
import imp
module_path = 'D:/PycharmProjects/Master/fine_tuning/EEG_finetune_data.py'
EEG_finetune_data = imp.load_source('EEG_finetune_data', module_path)

def concat_data(*args):
    sj = []
    for a in args:
        sj = np.concatenate(a, axis=0)
    return sj


def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))


def generate_subject(*args, split_to_val):
    subject, subject_Number = [], *args
    for i in range(1, 10):
        subject.append(EEG_finetune_data.Load_data(subject_num=i, decimate_factor=5, EOG_removal=True, tts=split_to_val)) #change load model path too
        # subject.append(EEG_finetune_data.Load_data(subject_num=i, decimate_factor=None, EOG_removal=False))  # raw data

    return subject


def average_prediction(models, data, weight):
    predicted_list = []
    for md in models:
        try:
            predicted_list.append(md.predict(data))
        except:  # avoid none model
            continue
    ave = np.average(predicted_list, axis=0, weights=weight)
    return ave


def weight_calculate(models, data, k=1):  # average with diferrent weight
    predicted_list = []
    for md in models:
        try:
            predicted_list.append(md.predict(data))
        except:
            continue

    new_pred = np.mean(predicted_list, axis=0)

    return new_pred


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
    k = []  # hyper parameter for pme

    for md in models:
        predicted_list.append(md.predict(data))  # (num_model, trials, classes)


    #pme use
    predicted_list = np.array(predicted_list)
    per_model_average = np.mean(predicted_list, axis=1)  # (num_model , classes)

    for cl in range(per_model_average.shape[-1]):
        k.append(generate_mean_sublist(per_model_average[:, cl]))
    k = np.array(k)

    # overall mean
    mean_list = []
    for i in range(np.array(predicted_list).shape[0]):
        mean_list.append(np.mean(predicted_list[i], axis=0))

    per_class_prob = np.mean(mean_list, axis=0, dtype=np.float64)
    # STD_OVERALL = np.std(mean_list, axis=0, dtype=np.float64)
    # VAR = np.var(mean_list, axis=0, dtype=np.float64)
    # print('PCP :', ','.join(str(i) for i in per_class_prob))
    # print('STD :', ','.join(str(i) for i in STD_OVERALL))
    # print('VAR :', ','.join(str(i) for i in VAR))
    return per_class_prob, k #pcp and pme (k is pme)

# calculate minimum possible weight to reach the per-class probability
def min_weight_possible(models, data, train_data=None, train_label=None, per_class_probability=np.ones(4), normalization=True):
    predicted_list = []
    predicted_list_train, per_class_pred = [], [0, 0, 0, 0]

    for md in models:
        try:
            predicted_list.append(md.predict(data))  # (num_model, trials, classes)
            predicted_list_train.append(md.predict(train_data))
        except:  # avoid none model
            continue

    trial, num_class = data.shape[0], 4

    predicted_list = np.array(predicted_list)

    NEW_PRED = np.zeros((trial, num_class))

    # min weight cost
    for tr in range(trial):
        nw_before, nw_after = [], []

        # normalize weights
        if normalization:
            for cl in range(num_class):
                W = minimum_possible_weight(predicted_list[:, tr, cl], last_weight_only=False)
                _, norm_weight = W.calculate_minimum_weight(k=per_class_probability[cl])
                nw_before.append(norm_weight)

            for i in range((len(models) - 1)):
                t = NormalizeData([nw_before[0][i] + nw_before[1][i] + nw_before[2][i] + nw_before[3][i]], norm='max')[0]
                    #calculate sum
                cl1 = np.sum(t[int(0 * len(t)/4) : int(1 * len(t)/4)])
                cl2 = np.sum(t[int(1 * len(t)/4) : int(2 * len(t)/4)])
                cl3 = np.sum(t[int(2 * len(t)/4) : int(3 * len(t)/4)])
                cl4 = np.sum(t[int(3 * len(t)/4) : int(4 * len(t)/4)])
                NEW_PRED[tr] = NEW_PRED[tr] + [cl1, cl2, cl3, cl4]
        else:

            for cl in range(num_class):
                W = minimum_possible_weight(predicted_list[:, tr, cl], last_weight_only=True)
                NEW_PRED[tr, cl], _ = W.calculate_minimum_weight(k=per_class_probability[cl])

    return NEW_PRED


if __name__ == '__main__':
    # data
    subject = generate_subject([1, 2, 3, 4, 5, 6, 7, 8, 9], split_to_val=False)
    amount_of_models = [8]  # models

    first_list_subject = [9]  # subjects
    X_train, y_train = concat_data([subject[i - 1].X_train for i in first_list_subject]), \
                       concat_data([subject[i - 1].y_train for i in first_list_subject])  # 0 -> 8 correspond to subject 1 -> 9

    X_test, y_test = concat_data([subject[i - 1].X_test for i in first_list_subject]), \
                     concat_data([subject[i - 1].y_test for i in first_list_subject])

    # X_all, y_all = concat_data([subject[4].X_test, subject[4].X_test]), concat_data([subject[4].y_test, subject[4].y_test])
    # print(X_all.shape)
    # print(y_all.shape)

    # model
    # MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 7-1 raw 950\subject %d' % first_list_subject[0]   # raw data
    # MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D\subject %d' % first_list_subject[0]  # 5-3
    MODEL_PATH = r'D:\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 7-1\subject %d' % first_list_subject[0] # 7-1
    # MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D random data\subject %d' % first_list_subject[0]   # randommodel data
    # MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 8-0 raw\subject %d' % first_list_subject[0]   # raw 8_0
    # MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 80-20 mixtrain\subject %d' % first_list_subject[0]  # raw 8_0

    # 7 - 1
    based_model_71 = [
        [2385674, 2385679, 2385649, 2385749, 2386749, 2356749, 2856749, 3856749],  # cross-sj  1
        [1385674, 1385679, 1385649, 1385749, 1386749, 1356749, 1856749, 3856749],  # cross-sj  2
        [1285674, 1285679, 1285649, 1285749, 1286749, 1256749, 1856749, 2856749],  # cross-sj  3
        [1285673, 1285679, 1285639, 1285739, 1286739, 1256739, 1856739, 2856739],  # cross-sj  4
        [1284673, 1284679, 1284639, 1284739, 1286739, 1246739, 1846739, 2846739],  # cross-sj  5
        [1284573, 1284579, 1284539, 1284739, 1285739, 1245739, 1845739, 2845739],  # cross-sj  6
        [1284563, 1284569, 1284539, 1284639, 1285639, 1245639, 1845639, 2845639],  # cross-sj  7
        [1274563, 1274569, 1274539, 1274639, 1275639, 1245639, 1745639, 2745639],  # cross-sj  8
        [1274563, 1274568, 1274538, 1274638, 1275638, 1245638, 1745638, 2745638]]  # cross-sj  9

    # # 5 - 3
                                               # best 70%                                  #worst45%
    based_model_53 = [[23456, 34567, 23459,   23489, 23789, 26789,   45678, 56789, 45789,   24567, 35792, 38694,   23689, 34579, 23456789],   # cross-sj  1
                  [13456, 13469, 13567,   13569, 13678, 13679,   14567, 14579, 14589,   14679, 34567, 34789,   45678, 56789, 13456789],   # cross-sj  2
                  [12456, 12468, 12489,   12567, 12689, 12789,   14568, 15678, 16789,   24578, 25679, 45678,   46789, 56789, 12456789],   # cross-sj  3
                  [12356, 12569, 12679,   13568, 13579, 13679,   15689, 16789, 23567,   23568, 23579, 23589,   25689, 56789, 12356789],   # cross-sj  4
                  [12346, 12389, 12478,   13467, 13468, 13469,   13678, 14689, 23478,   24679, 34679, 36789,   46789, 23789, 12346789],   # cross-sj  5
                  [12345, 12349, 12378,   12457, 12479, 13457,   13589, 14789, 15789,   23478, 23579, 23589,   34578, 34789, 12345789],   # cross-sj  6
                  [14562, 14683, 14832,   15632, 19452, 19456,   19482, 19483, 19568,   45683, 56832, 94568,   94583, 94682, 12345689],   # cross-sj  7
                  [16723, 41672, 46723,   49172, 49173, 54167,   54623, 54913, 54916,   54923, 56723, 59167,   91623, 91673, 12345679],   # cross-sj  8
                  [12367, 12385, 12857,   13564, 13874, 18567,   23567, 23674, 23867,   35674, 38567, 38574,   38674, 85674, 12345678]]   # cross-sj  9

    # 7 - 1 random
    # based_model = [1, 2, 3, 4, 6, 7, 8, 9, 12, 34, 67, 89, 13, 24, 68, 79, 14, 38, 27, 69, 1284673, 1284679, 1284639, 1284739, 1286739, 1246739, 1846739, 2846739] # cross-sj  5

    # # 8 - 0 and 80-20 mixtrain settings
    # based_model = [
    #     [11, 12, 13, 14, 15, 16, 17, 18, 19, 110, 111],
    #     [21, 22, 23, 24, 25, 26, 27, 28, 29, 210, 211],
    #     [31, 32, 33, 34, 35, 36, 37, 38, 39, 310, 311],
    #     [41, 42, 43, 44, 45, 46, 47, 48, 49, 410, 411],
    #     [51, 52, 53, 54, 55, 56, 57, 58, 59, 510, 511],
    #     [61, 62, 63, 64, 65, 66, 67, 68, 69, 610, 611],
    #     [71, 72, 73, 74, 75, 76, 77, 78, 79, 710, 711],
    #     [81, 82, 83, 84, 85, 86, 87, 88, 89, 810, 811],
    #     [91, 92, 93, 94, 95, 96, 97, 98, 99, 910, 911]]


# -------------------------------
    #for start here
    for aom in tqdm(amount_of_models):
        result = []
        if (aom == 2 or aom == 3):
            LOOP = 1
        elif (aom <= 6 and aom > 3):
            LOOP = 1
        elif (aom > 6 and aom < 11):
            LOOP = 1
        else:
            LOOP = 1

        #loop for final result
        for s in range(LOOP):
            models, model_used = [], []
            model_list = random.sample(based_model_71[first_list_subject[0] - 1], aom)   #change model list here
            # load model
            for loop in model_list:
                 md = load_model(os.path.join(MODEL_PATH, 'cnn_%d.h5' % (loop)))
                 models.append(md)

            mean_pred, mean_vote, w_vote, w_pos, ave_w_pred = [], [], [], [], []
            pcp, pme = PER_CLASS_PROBABILITY(models, data=X_test)


            print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

            result_pred = min_weight_possible(models, data=X_test, train_data=X_train, train_label=y_train, per_class_probability=pcp, normalization=False)   #pme or pcp
            w_pos.append(accuracy_score(np.argmin(result_pred, axis=1), np.argmax(y_test, axis=1), normalize=True)) # min not max

            mean_pred.append(accuracy_score(np.argmax(weight_calculate(models, data=X_test), axis=1), np.argmax(y_test, axis=1), normalize=True))
            result.append([np.amax(w_pos)*100, np.amax(mean_pred)*100])

    #write result into csv
        result = np.asarray(result)
        csv_rows = ["{:.3f},{:.3f}".format(w, p) for w, p in result]
        csv_text = "\n".join(csv_rows)
        print(result)
        DIR = r'C:\Users\Pham Lam Dinh Quang\Desktop\result\testvuivui\sj%d' % first_list_subject[0]
        if not os.path.exists(DIR):
            os.makedirs(DIR)

        with open(DIR + r'\cross_result_%s.csv'%str(aom), 'w') as f:
            f.write(csv_text)
            f.write('\n'+str(np.average(result, axis=0)))
            f.close()
        del f, result, csv_text, csv_rows

    # print(result)
    print('amount of models :', amount_of_models)
    print('subjects used: ', first_list_subject)



