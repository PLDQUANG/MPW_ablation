import matplotlib.pyplot as plt
import numpy as np

confusion_matrix = np.array([[59,5,5,3],
                             [11,53,6,2],
                             [1,3,63,5],
                             [5,3,2,62]])

labels = ["Left", "Right", "Foot", "Tongue"]

fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(confusion_matrix, cmap='Blues')

# Add colorbar
cbar = ax.figure.colorbar(im, ax=ax)

# Set tick labels
ax.set_xticks(np.arange(len(labels)))
ax.set_yticks(np.arange(len(labels)))
ax.set_xticklabels(labels)
ax.set_yticklabels(labels)

# Rotate the tick labels and set their alignment
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

# Loop over data dimensions and create text annotations
for i in range(len(labels)):
    for j in range(len(labels)):
        text = ax.text(j, i, confusion_matrix[i, j], ha="center", va="center", color="black", fontsize=18)

# Set axis labels and title
ax.set_xlabel('Predicted')
ax.set_ylabel('True')
ax.set_title('Confusion Matrix')

# Show the figure
plt.show()