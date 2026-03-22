import os
import mne
from scipy.io import loadmat
import numpy as np

if __name__ == '__main__':
    PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans'
    # mat = loadmat(os.path.join(PATH, 'raw/subject3_raw.mat'))
    mat = np.load(os.path.join(PATH, 'raw/A01T.npz'))
    eeg = mat['s'] * 1e-6# convert to volt

    ch_names = ["Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz",
                "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4", "P1", "Pz",
                "P2", "POz", "EOG1", "EOG2", "EOG3"]

    info = mne.create_info(ch_names, 250, ch_types=["eeg"] * 22 + ["eog"] * 3)
    raw = mne.io.RawArray(eeg.T, info)
    raw.set_montage("standard_1020")

    # apply a high-pass filter
    raw_tmp = raw.copy()
    raw_tmp.filter(l_freq=1, h_freq=None)

    ica = mne.preprocessing.ICA(method="infomax",
                                fit_params={"extended": True},
                                random_state=1)

    ica.fit(raw_tmp)
    # ploting 22 indepentdent components
    ica.plot_components(inst=raw_tmp, picks=range(22))

    #plot the component time courses
    # ica.plot_sources(inst=raw_tmp)
    # print(raw._data)
    # print(raw_tmp._data)

    #Removing ocular components
    ica.exclude = [1]
    raw_corrected = raw.copy()

    new = ica.apply(raw_corrected)

    # print(new._data.shape)
    #visualizing result
    raw.plot(n_channels=25, start=53, duration=5, title="Before", block=True)
    raw_corrected.plot(n_channels=25, start=53, duration=5, title="After", block=True)