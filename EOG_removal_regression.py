import os
import mne
from scipy.io import loadmat
import numpy as np
from tqdm import tqdm

def EOG_removal(Data):
    data = dict(Data)
    eeg = data['s'] * 1e-6 # convert to volt
    info = mne.create_info(25, 250, ch_types=["eeg"] * 22 + ["eog"] * 3)
    print(data['s'].shape)
    #convert into mne RawArray
    raw = mne.io.RawArray(eeg.T, info)

    #Estimating regression coefficients

    bip = np.array([[1, -1, 0], [0, -1, 1]])  #convert 3 monopolar channel in to two bipolar channels
    raw_eog = bip @ raw[22:, :][0]
    raw_eeg = raw[:22, :][0]

    #calculate regression coefficient using moore-penrose inverse matrix
    b = np.linalg.inv(raw_eog @ raw_eog.T) @ raw_eog @ raw_eeg.T

    #removal of EOG
    eeg_corrected = (raw_eeg.T - raw_eog.T @ b).T # shape 22 x datpoints

    # #plot_data
    # raw.plot(n_channels=25, start=53, duration=5, block=True, title="Before")
    # raw_new = raw.copy()
    # raw_new._data[:22, :] = eeg_corrected
    #
    # raw_new.plot(n_channels=25, start=53, duration=5, block=True, title="After")
    data_tmp = dict(data)
    range_data = np.arange(0, data['s'].T.shape[0])

    for ch in tqdm(range(22)):
        np.put(data_tmp['s'].T[ch], range_data, eeg_corrected[ch])  #modify data

    return data_tmp

def make_data(path, filename, data):
    np.savez(os.path.join(path, filename), **data)


if __name__ == '__main__':
    PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans'
    subject_num = 9
    Train_data = np.load(os.path.join(PATH, 'raw/A0%dT.npz'%subject_num))
    Test_data = np.load(os.path.join(PATH, 'raw/A0%dE.npz'%subject_num))

    Train = EOG_removal(Train_data)
    Test = EOG_removal(Test_data)

    make_data(PATH, 'EOGremoval/A0%dT.npz'%subject_num, Train)
    make_data(PATH, 'EOGremoval/A0%dE.npz' % subject_num, Test)


