import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import scipy.io, os, sys
from tensorflow.keras.constraints import max_norm
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras import optimizers
from tensorflow.keras.regularizers import l2
from tensorflow.keras.models import Sequential, Model, load_model,save_model
from tensorflow.keras.initializers import LecunNormal
from tensorflow.keras.layers import MaxPooling1D, MaxPooling2D, Add, Activation, SeparableConv2D, SeparableConv1D, \
    LSTM, Input, BatchNormalization, LeakyReLU, Dense, Flatten, Dropout, GlobalAveragePooling1D, GaussianNoise, \
    Conv1D, Conv2D, GlobalAveragePooling2D, DepthwiseConv2D, AveragePooling2D, TimeDistributed, AveragePooling1D, SpatialDropout2D
from sklearn.model_selection import train_test_split
from tensorflow.keras import backend as K

def concat_data(*args):
    sj = []
    for a in args:
        sj = np.concatenate(a, axis=0)
    return sj

def generate_subject(*args, split_to_val):
    sys.path.append(r'Master\fine_tuning')
    from fine_tuning import EEG_finetune_data
    subject, subject_Number = [], *args
    for i in range(1, 10):
        # subject.append(EEG_finetune_data.Load_data(subject_num=i, decimate_factor=2, EOG_removal=True, tts=split_to_val))   #preprocessed data
        subject.append(EEG_finetune_data.Load_data(subject_num=i, decimate_factor=None, EOG_removal=False)) # raw data setting

    return subject

def plotfig(k, epochs):
    plt.figure()
    plt.subplot(2, 1, 1)
    plt.plot(range(epochs), k.history['loss'], '--')
    try:
        plt.plot(range(epochs), k.history['val_loss'], '--')
    except KeyError:
        pass
    #plt.title('Model Loss')
    plt.ylabel('Loss')
    #plt.xlabel('Epochs')
    plt.legend(["Train", "Val"], loc='best')
    plt.subplot(2, 1, 2)
    plt.plot(range(epochs), k.history['accuracy'], '--')
    try:
        plt.plot(range(epochs), k.history['val_accuracy'], '--')
        print("MAX ACC: ", max(k.history["val_accuracy"]))
        a = []
        for i in range(2):
            a.append(k.history["val_accuracy"][-i])
        print("average", np.mean(a))
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend(["train", "val"], loc='best')
        plt.show()
    except KeyError:
        pass

def conv2D(Type, X_train, y_train, n_filters, NAME, concatenated_layer=None, dropoutRate=0.5, nb_classes=4):
    if concatenated_layer == None:
        concatenated_layer = 0

    n_freqs, n_times, n_features, n_outputs = \
        X_train.shape[1], X_train.shape[2], X_train.shape[3], y_train.shape[1]
    if Type == "shallow":
        print("shallow conv2D")
        input_main = Input(X_train.shape[1:], name='input'+ NAME)
        block1 = Conv2D(40, (1, 13),
                        input_shape=(n_freqs, n_times, 1),
                        kernel_constraint=max_norm(2., axis=(0, 1, 2)))(input_main)
        block1 = Conv2D(40, (n_freqs, 1), use_bias=False,
                        kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block1)
        block1 = BatchNormalization(name='bn_1st' + NAME, epsilon=1e-05, momentum=0.9)(block1)
        block1 = Activation(square)(block1)
        block1 = AveragePooling2D(pool_size=(1, 35), strides=(1, 7))(block1)
        block1 = Activation(log)(block1)
        block1 = Dropout(dropoutRate)(block1)
        flatten = Flatten()(block1)
        dense = Dense(nb_classes, kernel_constraint=max_norm(0.5))(flatten)
        softmax = Activation('softmax')(dense)

        # block1 = Conv2D(F1, (1, 16), strides=(1, 1),
        #                 input_shape=(n_freqs, n_times, n_features), name='conv2D_1st' + NAME,
        #                 kernel_constraint=max_norm(2., axis=(0, 1, 2)))(input_main)
        #
        # block1 = Conv2D(F1, (X_train.shape[1], 1), use_bias=True,
        #                 kernel_constraint=max_norm(2., axis=(0, 1, 2)), name='conv2D_2nd' + NAME)(block1)
        #
        # block1 = BatchNormalization(epsilon=1e-05, momentum=0.1, name='bn_1st' + NAME)(block1)
        # block1 = Activation("relu", name='Act_1st' + NAME)(block1)
        #
        # block1 = AveragePooling2D(pool_size=(1, 13), strides=(1, 7), name='avrPool_1st' + NAME)(block1)
        # block1 = Activation("relu", name='Act_2nd' + NAME)(block1)
        # block1 = Dropout(0.2, name='dropout_1st' + NAME)(block1)
        #
        # block1 = BatchNormalization(name='bn_2nd' + NAME)(block1)
        # block1 = Activation('relu', name='Act_3rd' + NAME)(block1)
        #
        # flatten = Flatten(name='flatten' + NAME)(block1)
        #
        # dense = Dense(256, name="Dense_concat_use_%s" % str(concatenated_layer), activation="relu")(flatten)
        # dense = Dropout(0.5, name='dropout_2nd' + NAME)(dense)

        dense = Dense(n_outputs, kernel_constraint=max_norm(0.5), activation="softmax", name='DENSE'+ NAME)(softmax)

        ########## different input (288, 301, 22, 1)
        # input_main = Input(X_train.shape[1:])
        # block1 = Conv2D(F1, (16, 1), strides=(1, 1),
        #                 input_shape=(n_freqs, n_times, n_features),
        #                 kernel_constraint=max_norm(2., axis=(0, 1, 2)))(input_main)
        #
        # # block1 = Conv2D(F1, (X_train.shape[1], 1), use_bias=True,
        # #                 kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block1)
        #
        # block1 = DepthwiseConv2D(kernel_size=(3, X_train.shape[2]), depth_multiplier=D,
        #                          use_bias=False, depthwise_constraint=max_norm(1.))(block1) # Depthwise
        #
        # block1 = BatchNormalization(epsilon=1e-05, momentum=0.1)(block1)
        # block1 = Activation("relu")(block1)
        #
        # block1 = AveragePooling2D(pool_size=(11, 1), strides=(7, 1))(block1)
        # block1 = Activation("relu")(block1)
        # block1 = Dropout(0.2)(block1)
        #
        # block1 = SeparableConv2D(filters=F2, kernel_size=(16, 1), use_bias=False)(block1)
        #
        # block1 = BatchNormalization()(block1)
        # block1 = Activation('relu')(block1)
        #
        # flatten = Flatten()(block1)
        #
        # dense = Dense(256, name="Dense_concat_use_%s" % str(concatenated_layer), activation="relu")(flatten)
        # # dense = LeakyReLU(alpha=0.3)(dense)
        # dense = Dropout(0.5)(dense)
        #
        # dense = Dense(n_outputs, kernel_constraint=max_norm(0.5), activation="softmax")(dense)

        return Model(inputs=input_main, outputs=dense, name='output' + NAME)
    else:
        print("Deep conv2D")
        input_main = Input((n_freqs, n_times, n_features), name='input' + NAME)

        block1 = Conv2D(n_filters, (1, 5), name='input' + NAME,
                        input_shape=((n_freqs, n_times, n_features)),
                        kernel_constraint=max_norm(2., axis=(0, 1, 2)))(input_main)
        block1 = Conv2D(n_filters, (X_train.shape[1], 1),
                        kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block1)
        block1 = BatchNormalization(epsilon=1e-05, momentum=0.1)(block1)
        block1 = Activation('elu')(block1)
        block1 = MaxPooling2D(pool_size=(1, 2), strides=(1, 2))(block1)
        block1 = Dropout(0.5)(block1)

        block2 = Conv2D(n_filters*2, (1, 5),
                        kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block1)
        block2 = BatchNormalization(epsilon=1e-05, momentum=0.1)(block2)
        block2 = Activation('elu')(block2)
        block2 = MaxPooling2D(pool_size=(1, 2), strides=(1, 2))(block2)
        block2 = Dropout(0.5)(block2)

        block3 = Conv2D(n_filters*4, (1, 5),
                        kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block2)
        block3 = BatchNormalization(epsilon=1e-05, momentum=0.1)(block3)
        block3 = Activation('elu')(block3)
        block3 = MaxPooling2D(pool_size=(1, 2), strides=(1, 2))(block3)
        block3 = Dropout(0.5)(block3)

        block4 = Conv2D(n_filters*8, (1, 5),
                        kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block3)
        block4 = BatchNormalization(epsilon=1e-05, momentum=0.1)(block4)
        block4 = Activation('elu')(block4)
        block4 = MaxPooling2D(pool_size=(1, 2), strides=(1, 2))(block4)
        # block4 = Dropout(0.5)(block4)

        flatten = Flatten()(block4)

        flatten = Dropout(0.5)(flatten)
        dense = Dense(n_outputs, kernel_constraint=max_norm(0.5))(flatten)
        softmax = Activation('softmax')(dense)
        return Model(inputs=input_main, outputs=softmax)

def square(x):
    return K.square(x)

def log(x):
    return K.log(K.clip(x, min_value = 1e-7, max_value = 10000))

def EEGNet(nb_classes, NAME, Chans=64, Samples=128,
           dropoutRate=0.1, kernLength=64, F1=8,
           D=2, F2=16, norm_rate=0.25, dropoutType='Dropout'):

    if dropoutType == 'SpatialDropout2D':
        dropoutType = SpatialDropout2D
    elif dropoutType == 'Dropout':
        dropoutType = Dropout
    else:
        raise ValueError('dropoutType must be one of SpatialDropout2D '
                         'or Dropout, passed as a string.')

    input1 = Input(shape=(Chans, Samples, 1), name='input1' + NAME)
    ##################################################################

    block1 = Conv2D(F1, (1, kernLength), padding='same',
                    input_shape=(Chans, Samples, 1),
                    use_bias=False, name='conv2D_1st' + NAME)(input1)
    block1 = BatchNormalization(name='bn_1st' + NAME)(block1)
    block1 = DepthwiseConv2D((Chans, 1), use_bias=False,
                             depth_multiplier=D,
                             depthwise_constraint=max_norm(1.), name='Depthwise' + NAME)(block1)
    block1 = BatchNormalization(name='bn_2nd' + NAME)(block1)
    block1 = Activation('elu', name='Act_1st' + NAME)(block1)
    block1 = AveragePooling2D((1, 4), name='avrPool_1st' + NAME)(block1)
    block1 = dropoutType(dropoutRate, name='dropout_1st' + NAME)(block1)

    block2 = SeparableConv2D(F2, (1, 16),
                             use_bias=False, padding='same', name='Separable' + NAME)(block1)
    block2 = BatchNormalization(name='bn_3rd' + NAME)(block2)
    block2 = Activation('elu', name='Act_2nd' + NAME)(block2)
    block2 = AveragePooling2D((1, 8), name='avrPool_2nd' + NAME)(block2)
    block2 = dropoutType(dropoutRate, name='dropout' + NAME)(block2)

    flatten = Flatten(name='flatten' + NAME)(block2)

    dense = Dense(nb_classes, name='dense'+NAME,
                  kernel_constraint=max_norm(norm_rate))(flatten)
    softmax = Activation('softmax', name='softmax'+NAME)(dense)

    return Model(inputs=input1, outputs=softmax, name="EEGNet" + NAME)


def DeepConvNet(nb_classes,NAME, Chans, Samples, dropoutRate=0.25):
    input_main = Input((Chans, Samples, 1), name='input' + NAME)
    block1 = Conv2D(25, (1, 5), name='conv2D_1st' + NAME,
                    input_shape=(Chans, Samples, 1),
                    kernel_constraint=max_norm(2., axis=(0, 1, 2)))(input_main)
    block1 = Conv2D(25, (Chans, 1), name='conv2D_2nd' + NAME,
                    kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block1)
    block1 = BatchNormalization(epsilon=1e-05, momentum=0.9, name='bn_1st' + NAME)(block1)
    block1 = Activation('elu', name='Act_1st' + NAME)(block1)
    block1 = MaxPooling2D(pool_size=(1, 2), strides=(1, 2), name='MaxPool_1st' + NAME)(block1)
    block1 = Dropout(dropoutRate, name='dropout_1st')(block1)

    block2 = Conv2D(50, (1, 5), name='conv2D_3rd' + NAME,
                    kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block1)
    block2 = BatchNormalization(epsilon=1e-05, momentum=0.9, name='bn_2nd' + NAME)(block2)
    block2 = Activation('elu', name='Act_2nd' + NAME)(block2)
    block2 = MaxPooling2D(pool_size=(1, 2), strides=(1, 2), name='MaxPool_2nd' + NAME)(block2)
    block2 = Dropout(dropoutRate, name='dropout_2nd')(block2)

    block3 = Conv2D(100, (1, 5), name='conv2D_4th' + NAME,
                    kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block2)
    block3 = BatchNormalization(epsilon=1e-05, momentum=0.9, name='bn_3rd' + NAME)(block3)
    block3 = Activation('elu', name='Act_3rd' + NAME)(block3)
    block3 = MaxPooling2D(pool_size=(1, 2), strides=(1, 2), name='MaxPool_3rd' + NAME)(block3)
    block3 = Dropout(dropoutRate, name='dropout_3rd')(block3)

    block4 = Conv2D(200, (1, 5), name='conv2D_5th' + NAME,
                    kernel_constraint=max_norm(2., axis=(0, 1, 2)))(block3)
    block4 = BatchNormalization(epsilon=1e-05, momentum=0.9, name='bn_4th' + NAME)(block4)
    block4 = Activation('elu', name='Act_4th' + NAME)(block4)
    block4 = MaxPooling2D(pool_size=(1, 2), strides=(1, 2), name='MaxPool_4rd' + NAME)(block4)
    block4 = Dropout(dropoutRate, name='dropout_4th')(block4)

    flatten = Flatten()(block4)

    dense = Dense(nb_classes, kernel_constraint=max_norm(0.5))(flatten)
    softmax = Activation('softmax', name='Act_5th' + NAME)(dense)

    return Model(inputs=input_main, outputs=softmax)

def generate_sublist(model_list, k):
    import itertools as its
    for c in its.combinations(model_list, k):
        print( list(c), '  , ', list(filter(lambda a: a not in list(c), model_list)))

if __name__ == '__main__':
    #settings
    subject_Number = [1,2,3,4,5,6,7,8,9]
    subject = generate_subject(subject_Number, split_to_val=False)

    verbose, L2, decay, n_filters, num_classes, TYPE = \
        2,  0.0,   0.0,    32,    4,    "shallow"

    epoch_1st, batch_size_1 = 210, 128

    # 5 - 3
    based_model = [
        [23456, 34567, 23459, 23489, 23789, 26789, 45678, 56789, 45789, 24567, 35792, 38694, 23689, 34579, ],  # cross-sj  1
        [13456, 13469, 13567, 13569, 13678, 13679, 14567, 14579, 14589, 14679, 34567, 34789, 45678, 56789, ],  # cross-sj  2
        [12456, 12468, 12489, 12567, 12689, 12789, 14568, 15678, 16789, 24578, 25679, 45678, 46789, 56789, ],  # cross-sj  3
        [12356, 12569, 12679, 13568, 13579, 13679, 15689, 16789, 23567, 23568, 23579, 23589, 25689, 56789, ],  # cross-sj  4
        [12346, 12389, 12478, 13467, 13468, 13469, 13678, 14689, 23478, 24679, 34679, 36789, 46789, 23789, ],  # cross-sj  5
        [12345, 12349, 12378, 12457, 12479, 13457, 13589, 14789, 15789, 23478, 23579, 23589, 34578, 34789, ],  # cross-sj  6
        [14562, 14683, 14832, 15632, 19452, 19456, 19482, 19483, 19568, 45683, 56832, 94568, 94583, 94682, ],  # cross-sj  7
        [16723, 41672, 46723, 49172, 49173, 54167, 54623, 54913, 54916, 54923, 56723, 59167, 91623, 91673, ],  # cross-sj  8
        [12367, 12385, 12857, 13564, 13874, 18567, 23567, 23674, 23867, 35674, 38567, 38574, 38674, 85674, ]]  # cross-sj  9

    # 8 - 0
    # based_model = [
        # [23456789],  # cross-sj  1
        # [13456789],  # cross-sj  2
        # [12456789],  # cross-sj  3
        # [12356789],  # cross-sj  4
        # [12346789],  # cross-sj  5
        # [12345789],  # cross-sj  6
        # [12345689],  # cross-sj  7
        # [12345679],  # cross-sj  8
        # [12345678]]  # cross-sj  9

    # 8 - 0 and 80-20 mixtrain settings

    # # 7 - 1
    # based_model = [
    #     [],  # cross-sj  1
    #     [ ],  # cross-sj  2
    #     [],  # cross-sj  3
    #     [],  # cross-sj  4
    #     [1, 2, 3, 4, 6, 7, 8, 9, 12, 34, 67, 89, 13, 24, 68, 79, 14, 38, 27, 69],  # cross-sj  5
    #     [],  # cross-sj  6
    #     [],  # cross-sj  7
    #     [],  # cross-sj  8
    #     []]  # cross-sj  9

    #leave one out sj
    sj = 2

    if sj in subject_Number:
        del subject_Number[sj-1]

    sub_list_train, sub_list_val = [], []
    for d in [f for f in based_model[sj - 1]]:
        sub_list_train.append([int(n) for n in str(d)])

    print(sub_list_train)
    # for slt in sub_list_train:
    #     sub_list_val.append(list(filter(lambda a: a not in slt, subject_Number)))

    # 8 - 0 and 80-20 mixtrain settings
    sub_list_val = [
        [11, 12, 13, 14, 15, 16, 17, 18, 19, 110, 111],
        [21, 22, 23, 24, 25, 26, 27, 28, 29, 210, 211],
        [31, 32, 33, 34, 35, 36, 37, 38, 39, 310, 311],
        [41, 42, 43, 44, 45, 46, 47, 48, 49, 410, 411],
        [51, 52, 53, 54, 55, 56, 57, 58, 59, 510, 511],
        [61, 62, 63, 64, 65, 66, 67, 68, 69, 610, 611],
        [71, 72, 73, 74, 75, 76, 77, 78, 79, 710, 711],
        [81, 82, 83, 84, 85, 86, 87, 88, 89, 810, 811],
        [91, 92, 93, 94, 95, 96, 97, 98, 99, 910, 911]]

    #train model
    for s in sub_list_val[sj-1]:
        e=0

        opt = optimizers.Adam(learning_rate=1e-3, decay=decay)
        X_train, y_train = concat_data([subject[i - 1].X_train for i in sub_list_train[e]]),\
                            concat_data([subject[i - 1].y_train for i in sub_list_train[e]])

        #a-b validation
        # X_test, y_test = concat_data([subject[i - 1].X_train for i in sub_list_val[s]]), \
        #                  concat_data([subject[i - 1].y_train for i in sub_list_val[s]])

        #8-0 validation
        # X_test, y_test = concat_data([subject[i - 1].X_test for i in sub_list_train[s]]), \
        #                  concat_data([subject[i - 1].y_test for i in sub_list_train[s]])

        #random split
        X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.2)

        #raw_data
        # PATH = r"C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\raw" # new_data
        # PATH = r"C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\EOGremoval"  # eog_removaldata

        # sj = scipy.io.loadmat(os.path.join(PATH, "subject%d_raw.mat" % subject_num))

        # X_train, y_train = shuffle(X_train, y_train)
        # X_test, y_test = shuffle(X_test, y_test)

        #if val is use, enable this
        # X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25)

        model_1 = conv2D(Type=TYPE, X_train=X_train, y_train=y_train, n_filters=n_filters, NAME=str(s))
        # model_1 = EEGNet(nb_classes=y_train.shape[-1], Chans=X_train.shape[1], Samples=X_train.shape[2], NAME=str(s))
        # model_1 = DeepConvNet(nb_classes=4, Chans=22, Samples=X_train.shape[2], NAME=str(s))
        # model_1 = conv1D(X_train=X_train_1, y_train=y_train_1, n_filters=n_filters)

        #file name
        # strng = ''.join([str(k) for k in sub_list_train[s]])
        strng = str(s)

        # FILEPATH =r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject EEGNet\subject %d\cnn_%s.h5'%(sj, strng)
        # FILEPATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject Shallow2D\subject %d\cnn_%s.h5' % (sj, strng)
        FILEPATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject Deep2D\subject %d\cnn_%s.h5' % (sj, strng)

        # FILEPATH =r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 7-1\subject %d\cnn_%s.h5'%(sj, strng)
        # FILEPATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 7-1 raw\subject %d\cnn_%s.h5' % (sj, strng)
        # FILEPATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 7-1 raw 950\subject %d\cnn_%s.h5' % (sj, strng)
        # FILEPATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D random data\subject %d\cnn_%s.h5' % (sj, strng)
        # FILEPATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 8-0 raw\subject %d\cnn_%s.h5' % (sj, strng)
        # FILEPATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN\cross subject deep 2D 80-20 mixtrain\subject %d\cnn_%s.h5' % (sj, strng)
        print(strng)

        # compile
        checkpoint= ModelCheckpoint(
            filepath=FILEPATH,
            save_weights_only=False, monitor='val_accuracy', mode='max', save_best_only=True)
        model_1.compile(loss='categorical_crossentropy', optimizer=opt, metrics=['accuracy'])
        model_1.summary()
        md1 = model_1.fit(X_train, y_train,  validation_data=(X_test, y_test),
                          epochs=epoch_1st, batch_size=batch_size_1, verbose=verbose, shuffle=True)

        acc = model_1.evaluate(X_test, y_test)

        # print(np.argmax(y_test, axis=1))
        print(X_train.shape, X_test.shape)

        del model_1, md1, acc, checkpoint, opt

    print("subject train :", sub_list_train, '\n', 'subject val:', sub_list_val)