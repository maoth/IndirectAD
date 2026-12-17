import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# Function to calculate AUC and plot ROC curve
def plot_roc_curve(file_path):
    # Read the CSV file
    data = pd.read_csv(file_path, header=None, names=['id', 'value', 'label'])
    
    # Extract the true labels and predicted values
    y_true = data['label']
    y_scores = data['value']
    
    # Calculate the ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    
    # Calculate the AUC
    roc_auc = auc(fpr, tpr)
    
    # Plot the ROC curve
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig("./"+file_path[:-4]+".png")
    plt.show()
    
    return roc_auc

# Example usage:
files=["5c","5r","10c","10r"]
for f in files:
    auc_value = plot_roc_curve(f+".csv")
    print(f'AUC of settings{f}: {auc_value:.4f}')