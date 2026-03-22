import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import sys
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.svm import SVC
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import GridSearchCV
from tensorflow.keras.utils import to_categorical
from calculate_algorithm import minimum_possible_weight, random_sample

sys.path.append(r'Master\fine_tuning')
from fine_tuning import EEG_finetune_data


def concat_data(*args): #
    sj = []
    for a in args:
        sj = np.concatenate(a, axis=0)
    return sj

def NormalizeData(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))

def generate_subject(*args, split_to_val):

    subject, subject_Number = [], *args
    for i in range(1, 10):
        subject.append(EEG_finetune_data.Load_data(subject_num=i, decimate_factor=5, EOG_removal=True, tts=split_to_val))
        # subject.append(EEG_finetune_data.Load_data(subject_num=i, decimate_factor=None, EOG_removal=False)) # raw data

    return subject

def SVM(train_data, test_data, train_label, test_label):
    svc = SVC()
    parameters = {'kernel': ['poly'],
                  'C': [1],
                  'degree': [1],
                  'gamma': ['auto'],
                  }
    clf = GridSearchCV(svc, parameters, verbose=True, scoring='accuracy')
    train_label, test_label = np.argmax(train_label, axis=1), np.argmax(test_label, axis=1)
    clf.fit(train_data, train_label)
    svm_acc = clf.score(test_data, test_label)
    return svm_acc

def misclassified_data(X, truelabel, model):
    # change from categorical to normal form
    if len(truelabel.shape) > 1:
        truelabel = np.argmax(truelabel, axis=-1)
    else:
        pass
    predicted = np.argmax(model.predict(X), axis=-1)
    indices = [i for i, v in enumerate(predicted) if predicted[i] != truelabel[i]]
    subset_of_wrongly_predicted = [X[i] for i in indices]
    return np.array(subset_of_wrongly_predicted), indices

def average_prediction(models, data, weight): #k is best weighted value
    predicted_list = []
    for md in models:
        try:
            predicted_list.append(md.predict(data))
        except: #avoid none model
            continue
    ave = np.average(predicted_list, axis=0, weights=weight)
    return ave

# def weight_generate_ontrain(models, data, label, test_data):
#     pred_list_train = []
#     pred_list_test = []
#
#     for md in models:
#         try:
#             pred_list_train.append(md.predict(data))
#             pred_list_test.append(md.predict(test_data))
#         except:  # avoid none model
#             continue
#
#     trial, num_class, num_model = test_data.shape[0], 4, len(pred_list_train)
#     pred_list_train, pred_list_test = np.array(pred_list_train), np.array(pred_list_test)
#     print(pred_list_test.shape)
#     # averaged weight vector
#     weight_vector = np.ones((num_model, trial, num_class))
#
#     for tr in range(trial): # calculate weight for each tr
#         sum_weight = np.sum(pred_list_train[:, tr], axis=0)  # a vector of 4 class
#
#         #calculate weight for each prediction
#         for pred in range(num_model):
#             weight_vector[pred, tr] = pred_list_train[pred, tr]/sum_weight
#
#     weight_vector = weight_vector.transpose([1, 0, 2])  # (288, amount of model, 4)
#
#     # #average for each vector
#     # w0, w1, w2, w3 = [], [], [], []
#     # for tr in range(trial):
#     #     if np.argmax(label[tr]) == 0:
#     #         w0.append(weight_vector[tr])
#     #     elif np.argmax(label[tr]) == 1:
#     #         w1.append(weight_vector[tr])
#     #     elif np.argmax(label[tr]) == 2:
#     #         w2.append(weight_vector[tr])
#     #     elif np.argmax(label[tr]) == 3:
#     #         w3.append(weight_vector[tr])
#     #     else:
#     #         print("something wrong")
#     #         break
#     #
#     # w_ave0 = np.mean(w0, axis=0)
#     # w_ave1 = np.mean(w1, axis=0)
#     # w_ave2 = np.mean(w2, axis=0)
#     # w_ave3 = np.mean(w3, axis=0)
#
#     new_pred, new_pred0, new_pred1, new_pred2, new_pred3 = np.zeros((trial, num_class)), np.zeros((trial, num_class)), \
#                                                            np.zeros((trial, num_class)), np.zeros((trial, num_class)), np.zeros((trial, num_class))
#     # for cl in range(num_class):
#     #     new_pred0[:, cl] = np.average(pred_list_test[:, :, cl], axis=0, weights=w_ave0[:, cl])
#     #     new_pred1[:, cl] = np.average(pred_list_test[:, :, cl], axis=0, weights=w_ave1[:, cl])
#     #     new_pred2[:, cl] = np.average(pred_list_test[:, :, cl], axis=0, weights=w_ave2[:, cl])
#     #     new_pred3[:, cl] = np.average(pred_list_test[:, :, cl], axis=0, weights=w_ave3[:, cl])
#     #
#     # for tr in range(trial):
#     #     k = np.argmax([np.amax(new_pred0[tr]), np.amax(new_pred1[tr]), np.amax(new_pred2[tr]), np.amax(new_pred3[tr])])
#     #     if k == 0:
#     #         new_pred[tr] = new_pred0[tr]
#     #     elif k == 1:
#     #         new_pred[tr] = new_pred1[tr]
#     #     elif k == 2:
#     #         new_pred[tr] = new_pred2[tr]
#     #     elif k == 3:
#     #         new_pred[tr] = new_pred3[tr]
#     #     else:
#     #         print("bruh bruh dark dark lmao")
#     #         break
#
#     fin_pred = []
#     for tr in range(trial):
#         max_pred = new_pred0[tr].copy()
#         cl1, cl2, cl3, cl4 = 0, 0, 0, 0
#         for inner_tr in range(data.shape[0]):
#             for cl in range(num_class):
#                 new_pred0[tr, cl] = np.average(pred_list_test[:, tr, cl], axis=0, weights=weight_vector[inner_tr][:, cl])
#
#             #voting based on maximum number of trials
#             a = np.argmax(new_pred0[tr], axis=-1)
#             if a == 0:
#                 cl1 += 1
#
#             elif a == 1:
#                 cl2 += 1
#
#             elif a == 2:
#                 cl3 += 1
#
#             elif a == 3:
#                 cl4 += 1
#             else:
#                 print("wtf")
#
#         fin_pred.append(np.argmax([cl1, cl2, cl3, cl4]))
#
#     new_pred = to_categorical(fin_pred)
#         #     #maximum prediction overall 288 vector
#         #     if np.amax(new_pred0[tr]) > np.amax(max_pred):
#         #         max_pred = new_pred0[tr].copy()
#         #     else:
#         #         continue
#         # new_pred[tr] = max_pred
#
#     return new_pred

def weight_calculate(models, data, k=1):  # average with diferrent weight
    predicted_list = []
    for md in models:
        try:
            predicted_list.append(md.predict(data))
        except:  # avoid none model
            continue

    trial, num_class, num_model = data.shape[0], 4, len(predicted_list)
    predicted_list = np.array(predicted_list)

    # w1 = np.random.randint(low=0, high=1000, size=(288, 4)) #random
    # w1 = np.full((trial, num_class), k)
    # w2 = np.ones((trial, num_class))
    # new_pred = np.ones((trial, num_class))

    # averaged weight vector
    weight_vector = np.ones((num_model, trial, num_class))

    for tr in range(data.shape[0]): # calculate weight for each tr
        sum_weight = np.sum(predicted_list[:, tr], axis=0)  #a vector of 4 class

        #calculate weight for each prediction
        for pred in range(num_model):
            weight_vector[pred, tr] = predicted_list[pred, tr]/sum_weight

    w_ave = np.mean(weight_vector, axis=1)

    # for i in range(weight_vector.shape[0]):
    #     print('model %d'%(i+1))
    #     for cl in range(num_class):
    #         print('class %d :' % (cl+1))
    #         print("max:", np.amax(weight_vector[i, :, cl], axis=0))
    #         print("min:", np.amin(weight_vector[i, :, cl], axis=0))

    # # singularity
    # w_init, i = k, 1
    # w = [w_init]
    # while i < len(predicted_list):
    #     w.append(np.log(w_init) ** i)
    #     i += 1
    # new_pred = np.average(predicted_list, axis=0, weights=w)

    #  # average-weighted sum
    # new_pred = np.ones((trial, num_class))
    # for cl in range(num_class):
    #     new_pred[:, cl] = np.average(predicted_list[:, :, cl], axis=0, weights=w_ave[:, cl])

    # # weighted sum ONLY
    # new_pred = np.sum(predicted_list ** 2, axis=0)/np.sum(predicted_list, axis=0)

    # normal average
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

def n_max_elements(data, N):
    final_list = []
    a = data
    print(a.shape)
    for i in range(N):
        final_list.append(np.amin(a, axis=0))
        a = np.delete(a, obj=np.argmin(a, axis=0))
    print(final_list)
    return final_list

def PER_CLASS_PROBABILITY(models, data, N=10):
    predicted_list = []
    k = []   # hyper parameter pme

    for md in models:
        try:
            predicted_list.append(md.predict(data))  # (num_model, trials, classes)
        except:  # avoid none model
            continue

    predicted_list = np.array(predicted_list)
    per_model_average = np.mean(predicted_list, axis=1)  # (num_model , classes)

    for cl in range(per_model_average.shape[-1]):
        k.append(generate_mean_sublist(per_model_average[:, cl]))
    k = np.array(k)

    # all mean
    # mean_list = []
    # for i in range(predicted_list.shape[0]):
    #     mean_list.append(np.mean(predicted_list[i], axis=0))
    #
    # per_class_prob = np.mean(mean_list, axis=0)
    # print(per_class_prob)

    # # n_max_element mean
    n_element_pcp = np.ones((predicted_list.shape[0], predicted_list.shape[-1]))
    for md_num in range(predicted_list.shape[0]):
        for cl in range(predicted_list.shape[-1]):
            n_element_pcp[md_num, cl] = np.mean(n_max_elements(predicted_list[md_num, :, cl], N), axis=0)
    per_class_prob = np.mean(n_element_pcp, axis=0)

    return per_class_prob, k

def min_weight_possible(models, data, train_data=None, train_label=None, per_class_probability=np.ones(4)):  # calculate minimum possible weight to reach the per-class probability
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
    predicted_list_train = np.array(predicted_list_train)
    #vote_weight, vote_pred = [], []
    new_pred = np.zeros((trial, num_class))

    #per_class_pred
    # for tr in range(trial):
    #     try:
    #         CLASS = np.argmax(train_label[tr])
    #         per_class_pred[CLASS] += np.mean(predicted_list_train[:, tr, CLASS], axis=0)
    #     except:
    #         pass
    #
    # per_class_pred = np.array(per_class_pred)
    # print(per_class_pred)

    # #max_on_traindata
    # class_max_pred, class_mean_pred = np.ones(num_class), np.ones(num_class)
    # for cl in range(num_class):
    #     class_max_pred[cl] = np.mean(np.max(predicted_list_train[:, :, cl], axis=1))     #maximum prediction

    #min weight cost
    for tr in range(trial):
        # CLASS_COUNT_W, CLASS_COUNT_P = [0 for i in range(num_class)], [0 for i in range(num_class)]
        #ALL_PREDS, ALL_WEIGHTS = [[] for i in range(num_class)], [[] for i in range(num_class)]

        for cl in range(num_class):
            W = minimum_possible_weight(predicted_list[:, tr, cl])
            new_pred[tr, cl] = W.calculate_minimum_weight(k=per_class_probability[cl])  # weights
            # ALL_PREDS[cl] = W.pred_voting()  # predictions

        # iter = 0
        # ALL_WEIGHTS = np.array(ALL_WEIGHTS)
        #
        # while iter < len(ALL_WEIGHTS[0]):
        #     k = np.argmin(ALL_WEIGHTS[:, iter])
        #     if k == 0:
        #         CLASS_COUNT_W[0] += 1
        #     elif k == 1:
        #         CLASS_COUNT_W[1] += 1
        #     elif k == 2:
        #         CLASS_COUNT_W[2] += 1
        #     elif k == 3:
        #         CLASS_COUNT_W[3] += 1
        #     else:
        #         print('?? :D ??')
        #     iter += 1
        #
        # #pred voting
        # iter = 0
        # ALL_PREDS = np.array(ALL_PREDS)
        #
        # while iter < len(ALL_PREDS[0]):
        #     k = np.argmax(ALL_PREDS[:, iter])
        #     if k == 0:
        #         CLASS_COUNT_P[0] += 1
        #     elif k == 1:
        #         CLASS_COUNT_P[1] += 1
        #     elif k == 2:
        #         CLASS_COUNT_P[2] += 1
        #     elif k == 3:
        #         CLASS_COUNT_P[3] += 1
        #     else:
        #         print('?? :D ??')
        #     iter += 1
        #
        # vote_pred.append(np.argmax(CLASS_COUNT_P))
        # vote_weight.append(np.argmax(CLASS_COUNT_W))

    # vote_pred, vote_weight = to_categorical(vote_pred), to_categorical(vote_weight)
    # print(new_pred)

    return new_pred #, vote_weight, vote_pred

if __name__ == '__main__':
    # data
    subject = generate_subject([1, 2, 3, 4, 5, 6, 7, 8, 9], split_to_val=False)
    amount_of_models = [15]  #models
    first_list_subject = [9]  #subjects
    X_train, y_train = concat_data([subject[i - 1].X_train for i in first_list_subject]), \
                       concat_data([subject[i - 1].y_train for i in first_list_subject])  # 0 -> 8 correspond to subject 1 -> 9

    X_test, y_test = concat_data([subject[i - 1].X_test for i in first_list_subject]), \
                     concat_data([subject[i - 1].y_test for i in first_list_subject])
    print(X_train.shape)

    #data checking
    # sj = EEG_finetune_data.Load_data(subject_num=first_list_subject[0], decimate_factor=5, EOG_removal=True)
    # X_train, y_train = sj.X_train, sj.y_train
    # X_test, y_test = sj.X_test, sj.y_test

    # print("Xtrain", X_train)
    # print("Xtest", X_test)
    # print('minys', X_train - X_test)
    # print("ytrrain", y_train)
    # print("y_test", y_test)
    # print('minus', y_train - y_test)

    # model
    # MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 7-1 raw\subject %d' % first_list_subject[0]   # raw data
    MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 7-1\subject %d' % first_list_subject[0]
    # MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D\subject %d' % first_list_subject[0]

    # MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject EEGNet\subject %d' % first_list_subject[0]
    # MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject Shallow2D\subject %d' % first_list_subject[0]

    # # 5 - 3
    #                                            # best 70%                                  #worst45%
    # based_model = [[23456, 34567, 23459,   23489, 23789, 26789,   45678, 56789, 45789,   24567, 35792, 38694,   23689, 34579, 23456789],   # cross-sj  1
    #               [13456, 13469, 13567,   13569, 13678, 13679,   14567, 14579, 14589,   14679, 34567, 34789,   45678, 56789, 13456789],   # cross-sj  2
    #               [12456, 12468, 12489,   12567, 12689, 12789,   14568, 15678, 16789,   24578, 25679, 45678,   46789, 56789, 12456789],   # cross-sj  3
    #               [12356, 12569, 12679,   13568, 13579, 13679,   15689, 16789, 23567,   23568, 23579, 23589,   25689, 56789, 12356789],   # cross-sj  4
    #               [12346, 12389, 12478,   13467, 13468, 13469,   13678, 14689, 23478,   24679, 34679, 36789,   46789, 23789, 12346789],   # cross-sj  5
    #               [12345, 12349, 12378,   12457, 12479, 13457,   13589, 14789, 15789,   23478, 23579, 23589,   34578, 34789, 12345789],   # cross-sj  6
    #               [14562, 14683, 14832,   15632, 19452, 19456,   19482, 19483, 19568,   45683, 56832, 94568,   94583, 94682, 12345689],   # cross-sj  7
    #               [16723, 41672, 46723,   49172, 49173, 54167,   54623, 54913, 54916,   54923, 56723, 59167,   91623, 91673, 12345679],   # cross-sj  8
    #               [12367, 12385, 12857,   13564, 13874, 18567,   23567, 23674, 23867,   35674, 38567, 38574,   38674, 85674, 12345678]]   # cross-sj  9

    # 7 - 1
    based_model = [
        [2385674, 2385679, 2385649, 2385749, 2386749, 2356749, 2856749, 3856749],  # cross-sj  1
        [1385674, 1385679, 1385649, 1385749, 1386749, 1356749, 1856749, 3856749],  # cross-sj  2
        [1285674, 1285679, 1285649, 1285749, 1286749, 1256749, 1856749, 2856749],  # cross-sj  3
        [1285673, 1285679, 1285639, 1285739, 1286739, 1256739, 1856739, 2856739],  # cross-sj  4
        [1284673, 1284679, 1284639, 1284739, 1286739, 1246739, 1846739, 2846739],  # cross-sj  5
        [1284573, 1284579, 1284539, 1284739, 1285739, 1245739, 1845739, 2845739],  # cross-sj  6
        [1284563, 1284569, 1284539, 1284639, 1285639, 1245639, 1845639, 2845639],  # cross-sj  7
        [1274563, 1274569, 1274539, 1274639, 1275639, 1245639, 1745639, 2745639],  # cross-sj  8
        [1274563, 1274568, 1274538, 1274638, 1275638, 1245638, 1745638, 2745638]]  # cross-sj  9
    '''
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
            model_list = random_sample(based_model[first_list_subject[0] - 1], aom)   #change model list here

            # load model
            for loop in model_list:
                try:
                    md = load_model(os.path.join(MODEL_PATH, 'cnn_%d.h5' % (loop)))
                    models.append(md)
                except:
                    print('model bruh')
                    continue

    # multiple weight1

            mean_pred, mean_vote, w_vote, w_pos, ave_w_pred = [], [], [], [], []
            pcp, pme = PER_CLASS_PROBABILITY(models, data=X_test)

            intervals = np.arange(0.20, 0.4, 3)
            # print(pcp)
            for i in intervals:
                # confidenscore_testonly = [0.22472748, 0.17782664, 0.33618492, i]  # subject3 confidence score
                result_pred = min_weight_possible(models, data=X_test, train_data=X_train, train_label=y_train, per_class_probability= pcp)   #pme or pcp
    #w_pos,    w_vote ,      mean_vote

    # mean_vote.append(accuracy_score(np.argmax(result_pred1, axis=1), np.argmax(y_test, axis=1), normalize=True))
                w_pos.append(accuracy_score(np.argmin(result_pred, axis=1), np.argmax(y_test, axis=1), normalize=True)) # min not max
    # w_vote.append(accuracy_score(np.argmax(result_pred3, axis=1), np.argmax(y_test, axis=1), normalize=True))

    #average weighted
    # result_pred = average_prediction(models, data=X_test, weight=1)
    # ave_w_pred.append(accuracy_score(np.argmax(result_pred, axis=1), np.argmax(y_test, axis=1), normalize=True))

            mean_pred.append(accuracy_score(np.argmax(weight_calculate(models, data=X_test), axis=1), np.argmax(y_test, axis=1), normalize=True))
            result.append([np.amax(w_pos)*100, np.amax(mean_pred)*100])

            #plot for one time use
            # plt.hlines(mean_pred, 0, 1, label='mean pred', linestyles='dashed')
            # plt.plot(intervals, w_pos, 'o', label='weight possible')
            # plt.legend()
            # plt.show()

            # #confusion matrix
            #
            # cf_matrix = confusion_matrix(y_true=np.argmax(y_test, axis=1), y_pred=np.argmin(result_pred, axis=1))
            # disp = ConfusionMatrixDisplay(cf_matrix, display_labels=['left', 'right', 'foot', 'tongue'])
            #
            # disp.plot()
            # plt.title("MPW")
            # cf_matrix2 = confusion_matrix(y_true=np.argmax(y_test, axis=1), y_pred=np.argmax(weight_calculate(models, data=X_test), axis=1))
            # disp2 = ConfusionMatrixDisplay(cf_matrix2, display_labels=['left', 'right', 'foot', 'tongue'])
            # disp2.plot()
            # plt.title("ave")
            # plt.show()
            # del pcp, pme, result_pred, md, models, model_used, w_pos, mean_pred

    #write result into csv
        print(result)
        result = np.asarray(result)
        csv_rows = ["{:.3f},{:.3f}".format(w, p) for w, p in result]
        csv_text = "\n".join(csv_rows)

        # with open(r'C:Users\Pham Lam Dinh Quang\Desktop\result BCI IV 2a\cross_result_%s.csv' % str(aom), 'w') as f:
        # with open(r'C:Users\Pham Lam Dinh Quang\Desktop\result BCI IV 2a\cross_subject_Deep2D 7_1 raw LWO\sj%d\cross_result_%s.csv' % (first_list_subject[0], str(aom)), 'w') as f:
        with open(r'C:Users\Pham Lam Dinh Quang\Desktop\result BCI IV 2a\testvuivui\sj%d\cross_result_%s.csv' % (first_list_subject[0], str(aom)), 'w') as f:
            f.write(csv_text)
            f.close()
        del f, result, csv_text, csv_rows,

    # print(result)
    print('amount of models :', amount_of_models)
    print('subjects used: ', first_list_subject)
    '''
# -------------------------------

    #graph
    # plt.plot(intervals, w_vote, 'bo', label='weight vote')
    # plt.plot(intervals, mean_vote, label='mean vote')
    # plt.plot(intervals, ave_w_pred, label='weight prediction')
    # plt.hlines(mean_pred, 0, 1, label='mean pred', linestyles='dashed')
    # plt.plot(intervals, w_pos, 'o', label='weight possible')
    # plt.legend()
    # plt.show()

    #result print
    # print('weight possible:  %.3f ' % (np.amax(w_pos)*100))
    # print("normal weight cacluate method:  %.3f " % (np.amax(mean_pred)*100))

    # print("weight voting", np.amax(w_vote)*100)
    # print('mean voting', np.amax(mean_vote)*100)
    # print('average weighted prediciton', np.amax(ave_w_pred)*100)


    #base model accuracy check

    EVAL = []

    print("TEST")
    for loop in tqdm(based_model[first_list_subject[0] - 1]):
        md = load_model(os.path.join(MODEL_PATH, 'cnn_%d.h5' % (loop)))
        EVAL.append(md.evaluate(X_test, y_test))

    csv_rows = ["{:.3f},{:.3f}".format(loss, acc*100) for loss, acc in EVAL]
    csv_text = "\n".join(csv_rows)
    PATH = r'C:\Users\Pham Lam Dinh Quang\Desktop\result BCI IV 2a\testvuivui\sj%d' % (first_list_subject[0])
    if not os.path.exists(PATH):
        os.makedirs(PATH)
    else:
        with open(os.path.join(PATH, "base_acc_deep.csv"), 'w') as f:
            f.write('loss, acc\n')
            f.write(csv_text)
            f.close()


    #
    # print("TRAIN")
    # for md in models:
    #     md.evaluate(X_train, y_train)

#-------------------------------
    #write file to observe predictions
    # os.chdir(r"C:\ Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\predictions")
    # np.set_printoptions(threshold=sys.maxsize)
    # with open('train_label_subject2.txt', 'w') as f:
    #     f.write(str(y_test))
    #
    # for i in range(len(models)):
    #     with open('md%d_multi.txt'%(i+1), 'w') as f:
    #         f.write(str(models[i].predict(X_test)))

    # plt.plot(intervals, test_score)
    # plt.show()

    # # average prediction include SVM
    # K = 0.1# K is optimized weight must find
    # intervals = np.arange(0, 5, K)
    #
    # SVM_ac, test_ac = [], []
    # for j in intervals:
    #     TRAIN_acc, TEST_acc, SVM_acc = [], [], []
    #     ave_train = average_prediction(models, data=X_train, k=j)
    #     train_acc = accuracy_score(np.argmax(ave_train, axis=1), np.argmax(y_train, axis=1), normalize=True)
    #     for i in tqdm(intervals):
    #         #average prediction of models
    #         ave_test = average_prediction(models, data=X_test, k=i)
    #
    #         #the accuracy on each data set
    #         test_acc = accuracy_score(np.argmax(ave_test, axis=1), np.argmax(y_test, axis=1), normalize=True)
    #         svm_acc = SVM(train_data=ave_train, test_data=average_prediction(models, data=X_test, k=i), train_label=y_train, test_label=y_test)
    #
    #         TRAIN_acc.append(train_acc), TEST_acc.append(test_acc), SVM_acc.append(svm_acc)
    #         SVM_ac.append(svm_acc), test_ac.append(test_acc)
    #     K1, K2 = np.argmax(TEST_acc) * K, np.argmax(SVM_acc) * K
    #     print('max model value is', np.amax(TEST_acc), "max arg is", K1)
    #     print('max SVM value is', np.amax(SVM_acc), "max SVM is", K2)
    #     print('j value: ', j)
    #     # plt.plot(intervals, TEST_acc)
    #     # plt.plot(intervals, SVM_acc)
    #     #
    #     # plt.show()
    #     # plt.clf()
    #     del TRAIN_acc, TEST_acc, SVM_acc
    #
    #     print('test model ac:', np.amax(test_ac))
    #     print('svm ac:', np.amax(SVM_ac))

#-------------------------------
    # observe misclassified data
    # os.chdir(r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\misclassified')
    # np.set_printoptions(threshold=sys.maxsize)
    # for i in range(3):
    #     mis_data, idx = misclassified_data(X_train, y_train, models[i+1])
    #     with open('misclass_%d.txt'%(i+1), 'w') as f:
    #         f.write(str(models[i+1].predict(mis_data)))
    #         print(idx)
    #     print("number of misclassified trial for model %d is" % (i+1), mis_data.shape[0], 'trials')
    # print(np.argmax(y_test, axis=1))

# -------------------------------
    # single weight
    # lst_score = []
    # intervals = np.arange(0, 10, 0.1)
    # for i in tqdm(intervals):
    #     weights = [1, i, 1,  1, 1, 1, 1, 1]
    #     ave_test = average_prediction(models, data=X_test, weight=weights)
    #     test_score = accuracy_score(np.argmax(ave_test, axis=1), np.argmax(y_test, axis=1), normalize=True)
    #     lst_score.append(test_score)
    #
    # print(np.amax(lst_score), np.argmax(lst_score) * 0.1)
    # models[2].evaluate(X_test, y_test)
    # plt.plot(intervals, lst_score)
    # plt.show()


