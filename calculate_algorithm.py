import numpy as np
from itertools import combinations
import random
from math import comb
from scipy.stats import zscore



class minimum_possible_weight:
    def __init__(self, *preds, train_data=None, train_label=None, last_weight_only=False):
        self.predictions = list(preds[0])
        self.X_train = train_data
        self.y_train = train_label
        self.lwo = last_weight_only

    def generate_sublist(self):
        if self.lwo == False:
            sublists, i = [], 0
            C = len(self.predictions)
            while i <= len(self.predictions):
                temp = [list(x) for x in combinations(self.predictions, i)]
                sublists.extend(temp)
                i += 1


            # final_sublist = sublists[C + 1:]  # bthg
            final_sublist = sublists[-1:]  # lấy mỗi cuối

            # final_sublist = sublists[C + 1 : len(sublists) - C - 1 ] # lấy đoạn giữa
            # final_sublist = sublists[C + 1:-1]  # bỏ cuối

            # final_sublist = sublists[C + 1 + comb(C, 2): ]  # bỏ 2 phần tử
            # final_sublist = sublists[C + 1 + comb(C, 2) + comb(C, 3):]  # bỏ 3 phần tử
            # final_sublist = sublists[C + 1 : len(sublists) - comb(C, 5) - comb(C, 4) - 1]  # chỉ lấy 2,3 phần tử

            # normalize weights
            # LENGTH = 2
            # new_final_sublist = []
            # while LENGTH <= len(final_sublist[-1]):
            #     sub_lst = []
            #     for i in final_sublist:
            #         if len(i) == LENGTH:
            #             sub_lst.append(i)
            #     LENGTH += 1
            #     flat = sum(sub_lst, []) #the flattened array
            #     NORMALIZED_DATA = normalize([flat], norm='max')  #max norm
            #     new_final_sublist.append(NORMALIZED_DATA)

            return final_sublist
        else:
            return self.predictions #last weight only for faster algorithm

    def pred_voting(self):
        mean_pred = []
        for pred in self.generate_sublist():
            pred = np.array(pred)
            mean_pred.append(np.mean(pred))

        return mean_pred

    def find_max_ontrain(self):
        max_prob = []
        return max_prob

    #normalize weight use
    def break_list_into_unequal_chunks(self, data, unequal_size):
        it = iter(data)
        return [[next(it) for _ in range(size)] for size in unequal_size]

    def calculate_minimum_weight(self, k):
        WEIGHTS = []
        for i, pred in enumerate(self.generate_sublist()):
            # weight = k[i] * np.sum(pred) / np.sum(np.array(pred) ** 2)   # pme
            weight = k * np.sum(np.array(pred))/ np.sum(np.array(pred) ** 2)  # pcp
            # weight = k * 1 / np.sum(np.array(pred))  # test lung tung
            WEIGHTS.append(weight)

        # normalize weights
        C = len(self.predictions)

        if not self.lwo:
            weights = self.break_list_into_unequal_chunks(WEIGHTS, [comb(C, i) for i in range(2, C + 1)])
            return np.sum(weights)
        else:
            return np.sum(WEIGHTS), 0

def print_combination(model_list, k):
    import itertools as its
    ave = np.average(model_list)
    lst = []
    for i, c in enumerate(its.combinations(model_list, k)):
        d = ''.join(str(c) for c in list(c))
        lst.append(d)
        print(i, d, '  , ', list(filter(lambda a: a not in list(c), model_list)))

    print([int(i) for i in lst])

    #
    # for c in its.combinations(model_list, k):
    #     for i in c:
    #         print(i)


def random_sample(model_list, k, seed=None):
    random.seed(seed)
    return random.sample(model_list, k)


if __name__ == '__main__':
    # W = minimum_possible_weight(np.array([1, 2, 3, 4, 5]))
    # w_sum = W.calculate_minimum_weight(1)
    # print(w_sum)

    # print(W.generate_sublist())
    # k, s = W.calculate_minimum_weight(k=1)
    # print(s)
    # print(w)
    # print(mean_pred)

    # model_list =[23456, 34567, 23459,   23489, 23789, 26789,     45678, 56789, 45789,    24567, 35792, 38694,    23689, 23456789, 34579]
    # k = 3
    # for s in range(15):
    #     print(random_sample([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], k, seed=s))

    model_list = [1,2,3,4,6,7,8,9]
    print_combination(model_list, 7)