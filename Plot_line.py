import matplotlib.pyplot as plt

# 5-3
model_amount = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
deep_mpw = [60.30, 62.02, 63.06, 63.32, 63.65, 63.87, 64.11, 64.25, 64.47, 64.52, 64.31, 64.40]
eeg_mpw = [58.27, 59.94, 60.68, 61.46, 61.76, 62.19, 62.40, 62.67, 62.76, 62.92, 62.61, 62.76]
shallow_mpw = [52.42, 54.48, 55.09, 55.83, 56.39, 56.68, 57.17, 57.23, 57.67, 57.92, 58.14, 58.36]

deep_ave = [56.91, 57.66, 58.43, 58.50, 58.78, 58.83, 59.16, 59.14, 59.13, 59.46, 59.36, 59.56]
eeg_ave = [54.15, 55.04, 55.64, 56.20, 56.69, 56.83, 56.93, 56.86, 57.14, 57.45, 57.32, 57.35]
shallow_ave = [51.44, 52.83, 53.39, 54.00, 54.36, 54.49, 54.79, 54.67, 55.10, 54.93, 55.14, 55.23]
data = {
    'model amount': [2, 3, 4, 5, 6, 7],
    'p': [62.68, 63.68, 64.04, 64.38, 64.67, 64.75],

}
plt.plot(model_amount, deep_mpw, 'o-', label='DEEP_MPW', color='green')
plt.plot(model_amount, eeg_mpw, 'o-', label='EEG_MPW', color='blue')
plt.plot(model_amount, shallow_mpw, 'o-', label='Shallow_MPW', color='orange')

plt.plot(model_amount, deep_ave, 'o--', label='DEEP_AVE', color='green')
plt.plot(model_amount, eeg_ave, 'o--', label='EEG_AVE', color='blue')
plt.plot(model_amount, shallow_ave, 'o--', label='Shallow_AVE', color='orange')

# # 7-1
# model_amount = [2, 3, 4, 5, 6, 7]
# deep_mpw = [62.68, 63.68, 64.04, 64.38, 64.67, 64.75]
# deep_ave = [58.32, 59.06, 59.39, 59.62, 59.96, 60.01]
# plt.figure(figsize=(12, 6))
# plt.plot(model_amount, deep_mpw, 'o-', label='MPW', color='green')
# plt.plot(model_amount, deep_ave, 'o--', label='AVE', color='green')

# show

plt.xlabel('Amount of models')
plt.ylabel('Accuracy [%]' )

plt.legend()

plt.show()