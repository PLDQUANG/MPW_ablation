import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
from sklearn.metrics import plot_confusion_matrix as CM
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

def plot_data(cor_cof):
    fig, ax = plt.subplots()
    k = ax.matshow(cor_cof, cmap='seismic')
    fig.colorbar(k)
    for (i, j), z in np.ndenumerate(cor_cof):
        ax.text(j, i, '{:0.4f}'.format(z), ha='center', va='center',
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='0.3'))

    plt.show()
if __name__ == '__main__':
    MODEL_PATH = r'C:\Users\Pham Lam Dinh Quang\PycharmProjects\Master\ensem_trans\normal_CNN'

    #load model
    model_1 = load_model(os.path.join(MODEL_PATH, 'cnn_1.h5'))
    model_2 = load_model(os.path.join(MODEL_PATH, 'cnn_2.h5'))
    model_3 = load_model(os.path.join(MODEL_PATH, 'cnn_3.h5'))
    model_4 = load_model(os.path.join(MODEL_PATH, 'cnn_4.h5'))
    model_5 = load_model(os.path.join(MODEL_PATH, 'cnn_5.h5'))
    model_6 = load_model(os.path.join(MODEL_PATH, 'cnn_6.h5'))
    model_7 = load_model(os.path.join(MODEL_PATH, 'cnn_7.h5'))
    model_8 = load_model(os.path.join(MODEL_PATH, 'cnn_8.h5'))
    model_9 = load_model(os.path.join(MODEL_PATH, 'cnn_9.h5'))

    model_1.summary()

    #model weight
    # weight = model_1.get_weights()
    # for i in range(len(weight)):
    #     print(weight[i].shape)

    #layer weight
    # layer = model_1.get_layer('separable_conv2d')
    # layer = model_1.get_layer('conv2d')
    # layer = model_1.get_layer('depthwise_conv2d')
    # layer = model_1.get_layer('Dense_concat_use_0')
    # layer = model_1.get_layer('dense')
    # weight = layer.get_weights()
    # print(weight[0])

    #obersever all trainable layer
    # for i in range(len(model_1.trainable_weights)):
    #     layer = model_1.trainable_weights[i]
    #     print(layer)
    LAYERS = [l.name for l in model_1.layers]
    layer_name = LAYERS[-3]
    weight_1 = model_1.get_layer(layer_name).get_weights()
    weight_2 = model_2.get_layer(layer_name).get_weights()
    weight_3 = model_3.get_layer(layer_name).get_weights()
    weight_4 = model_4.get_layer(layer_name).get_weights()
    weight_5 = model_5.get_layer(layer_name).get_weights()
    weight_6 = model_6.get_layer(layer_name).get_weights()
    weight_7 = model_7.get_layer(layer_name).get_weights()
    weight_8 = model_8.get_layer(layer_name).get_weights()
    weight_9 = model_9.get_layer(layer_name).get_weights()

    #0 = weight,  1 = bias
    idx = 0
    # lst = weight_1[idx].flatten(), weight_2[idx].flatten(), weight_3[idx].flatten(),\
    #       weight_4[idx].flatten(), weight_5[idx].flatten(), weight_6[idx].flatten(),\
    #       weight_7[idx].flatten(), weight_8[idx].flatten(), weight_9[idx].flatten()

    # cor_cof = np.corrcoef(lst)


    # observe every single neuron weight
    for i in range(weight_1[idx].shape[0]):
        lst = weight_1[idx][i], weight_2[idx][i], weight_3[idx][i],\
              weight_4[idx][i], weight_5[idx][i], weight_6[idx][i],\
              weight_7[idx][i], weight_8[idx][i], weight_9[idx][i]
        cor_cof = np.corrcoef(lst)
        print(weight_1[idx][i].shape)
    # plot data
        plot_data(cor_cof)
