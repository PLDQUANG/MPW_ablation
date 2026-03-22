import tensorflow as tf
import glob
import os
import numpy as np
import warnings
from sklearn.cluster import KMeans
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")

from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.io import loadmat
from tensorflow.keras.models import load_model
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering, DBSCAN

def average_prediction(models, data): # YES
    predicted_list = []
    for md in models:
        try:
            predicted_list.append(md.predict(data))
        except:  # avoid none model
            continue
    ave = np.mean(predicted_list, axis=0)
    return ave

# Define the conformal prediction function
def direct_clustering(models, data): # YES
    from sklearn.cluster import KMeans
    from scipy.cluster.hierarchy import linkage, fcluster
    from sklearn.metrics import pairwise_distances_argmin_min

    # predictions from all models
    predicted_list = []
    for md in models:
        try:
            predicted_list.append(md.predict(data))
        except:  # avoid none model
            continue

    # individual Clustering
    n_clusters = 4
    cluster_labels = []

    for output in predicted_list:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(output)
        cluster_labels.append(kmeans.labels_)
    cluster_labels = np.array(cluster_labels)

    # Transpose to get clusters for each sample across all models
    cluster_labels_T = cluster_labels.T

    # Perform hierarchical clustering on cluster labels
    Z = linkage(cluster_labels_T, method='average', metric='hamming')

    # Form flat clusters from the hierarchical clustering
    consensus_labels = fcluster(Z, t=n_clusters, criterion='maxclust')

    # For simplicity, let's use the first model's output for final prediction
    final_predictions = np.zeros((288, 4))

    for cluster in np.unique(consensus_labels):
        # Find the indices of samples in the cluster
        cluster_indices = np.where(consensus_labels == cluster)[0]

        cluster_predictions = np.mean([predicted_list[m][cluster_indices] for m in range(len(predicted_list))], axis=0)
        final_predictions[cluster_indices] = cluster_predictions

    # Convert final_predictions to class labels
    final_class_labels = np.argmax(final_predictions, axis=1)

    return final_class_labels

if __name__ == '__main__':
    # subject
    subject = 2

    # load models
    model_dir = "normal_CNN/cross subject deep 2D 7-1/subject %d" % subject
    model_path = glob.glob(os.path.join(model_dir, "*.h5"))
    models = [load_model(model) for model in model_path]

    # load data
    data_dir = "prepro"
    data = loadmat(os.path.join(data_dir, "subject%d.mat" % subject))

    X_train, y_train, X_test, y_test = data['X_train'], data['y_train'], data['X_test'], data['y_test']

    # averaging method
    Ave = average_prediction(models, X_test)

    # Consensus clustering method
    y_con = direct_clustering(models, X_test)

    ####################################################################################################################################################################################
    # accuracy
    y_true = np.argmax(y_test, axis=1)

    y_ave = np.argmax(Ave, axis=1)
    ave_acc = np.mean(y_ave == y_true)
    print("averaging method: %.4f" % ave_acc)

    con_acc = np.mean(y_con == y_true)
    print("clustering method: %.4f" % con_acc)

    # y_ens = np.mean(y_ens == y_true)
    # print("ensemble method: %.4f" % y_ens)

    # y_log = np.argmax(y_log, axis=1)
    # log_acc = np.mean(y_log == y_true)
    # print("Log_Odd method: %.4f" % log_acc)






