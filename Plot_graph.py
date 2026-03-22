import matplotlib.pyplot as plt
import numpy as np

def plot_methods(ax, methods, method_names=None):
    # Calculate average accuracies
    avgs = [np.mean(method) for method in methods]

    # Bar width
    bar_width = 1.1

    # Dot distance from the center of the bar
    dot_distance = 0.1

    # Method locations in the plot
    method_locations = np.arange(len(methods)) * (bar_width * 1.8)

    # Calculate the figsize based on the number of methods and bar_width
    figsize = (len(methods) * bar_width, 8)

    # Define a list of colors for each method
    colors = ['pink', 'red', 'purple', 'green', 'lightgreen', 'orange', 'blue', 'red', 'purple', 'pink', 'gray', 'brown', 'olive', 'cyan']

    # Plotting
    # Plot the bars for average accuracies
    ax.bar(method_locations, avgs, tick_label=[method for method in method_names], color=colors[:len(methods)], width=bar_width)

    # Plot individual data points as dots within the bars
    for i, method in enumerate(methods):
        x = np.linspace(method_locations[i] + 0.1 - bar_width/2, method_locations[i] - 0.1 + bar_width/2, len(method))
        y = method
        ax.scatter(x, y, color=colors[i], edgecolors='black', label=list(method_names)[i])

    # Add labels and titles
    ax.set_ylabel('Accuracy [%]')

    # Add legend
    # ax.legend()



if __name__ == '__main__':
    fig = plt.figure(figsize=(12, 6))

    # base_model()
    ax1 = fig.add_subplot(1, 2, 1)

    # 5_3
    base_model = {'DeepCNN': [60.21, 39.63, 71.30, 45.58, 46.57, 45.58, 61.50, 64.12, 52.06],
            'ShallowCNN': [47.87, 36.11, 60.97, 44.05, 47.31, 44.49, 53.45, 47.04, 47.87],
            'EEGNet': [59.98, 36.69, 68.54, 44.24, 43.47, 39.44, 56.92, 48.13, 47.87]}

    plot_methods(ax1, base_model.values(), base_model.keys())
    plt.ylim(35, 82)

    # max_model()
    ax2 = fig.add_subplot(1, 2, 2)
    plt.ylim(35, 82)


    # 5_3
    max_model ={'DeepCNN': [70.486, 43.056, 79.861, 54.514, 52.083, 52.431, 70.139, 74.306, 58.333],
            'ShallowCNN': [53.125, 41.319, 70.139, 48.958, 53.125, 50.694, 62.5, 54.167, 53.125],
            'EEGNet': [69.444, 44.444, 77.083, 48.958, 53.472, 42.361, 61.458, 53.472, 53.125]}

    plot_methods(ax2, max_model.values(), max_model.keys())
    plt.ylim(35, 82)

    # 7_1
    #
    # base_model = {'Mean': [63.715, 38.281, 77.691, 49.523, 47.396, 48.090, 66.363, 66.059, 54.861],
    #               'Max': [68.056, 43.056, 80.556, 53.472, 55.208, 52.083, 69.444, 71.181, 57.639]}
    # plot_methods(ax1, base_model.values(), base_model.keys())
    # plt.ylim(35, 82)

    # Show the plot
    plt.show()