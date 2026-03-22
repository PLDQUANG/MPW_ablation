import numpy as np
import os
from scipy.io import loadmat, savemat
from scipy.stats import zscore
from scipy.signal import decimate, detrend
import matplotlib.pyplot as plt
from mne.baseline import rescale


class PREPROCESS_DATA:
    def __init__(self, data):
        self.data = data

    def baseline_correction(self): #detrend data
        new_data = detrend(self.data, axis=-1, type='linear')
        return new_data

    def Zscore(self):
        new_data = zscore(self.data, axis=-1)
        return new_data

    def down_sampling(self):
        new_data = decimate(self.data, axis=-1, q=5)
        return new_data

    def preprocess_data(self):
        new_data = detrend(self.data, axis=-1, type='linear')
        new_data = zscore(new_data, axis=-1)
        new_data = decimate(new_data, axis=-1, q=5)
        return new_data


def make_new_data(subject):
    new_data = PREPROCESS_DATA
    new_sj = {'X_train': new_data.preprocess_data(subject['X_train']),
              'X_test': new_data.preprocess_data(subject['X_test']),
              'y_train': subject['y_train'], 'y_test': subject['y_test'],
              'subject_num': subject['subject_num']}

    return new_sj

def plot_data(data, name):
    plt.plot(data)
    plt.title(name)
    plt.show()

if __name__ == '__main__':

    PATH = r"C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans"
    subject_num = 5
    #load raw file, data before preprocessing
    # sj = loadmat(os.path.join(PATH, "raw/subject%d_raw.mat"%subject_num)) #raw
    sj = loadmat(os.path.join(PATH, 'EOGremoval/subject%d_raw.mat'%subject_num))#EOG removal

    # plot_data(sj['X_train'][0, 0], "before data preprocessing")


    #preproces data
    new_sj = make_new_data(sj)
    print(sj['y_train'], '\n', sj['y_test'], sj['subject_num'])
    # plot_data(new_sj['X_train'][0, 0], "after data preprocessing")

    # savemat(os.path.join(PATH, "raw/subject%d.mat" % subject_num), new_sj)  #raw
    savemat(os.path.join(PATH, "prepro_eogremoval/subject%d.mat" % subject_num), new_sj)#EOG removal


