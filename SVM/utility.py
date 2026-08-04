from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import os
from sklearn.impute import KNNImputer
import matplotlib.pyplot as plt

def load_data(path, file_name, n_neighbors=5):
    df = pd.read_csv(path + file_name)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    imputer = KNNImputer(n_neighbors=n_neighbors, weights='uniform')
    X = imputer.fit_transform(X)
    _, indices = np.unique(X, axis=0, return_index=True)
    indices = np.sort(indices)
    X = X[indices]
    y = y[indices]
    le = LabelEncoder()
    y = le.fit_transform(y)
    return X, y

def read_file_names(path):
    file_names=[f for f in os.listdir(path) if os.path.isfile(os.path.join(path,f))]
    return file_names;

def add_attribute_noise(X, noise_level=0.05, noise_std=1.0, random_state=None):
    rng = np.random.default_rng(random_state)
    X_noisy = X.copy()
    n_samples = X.shape[0]
    n_noisy = int(noise_level * n_samples)
    noisy_idx = rng.choice(n_samples, size=n_noisy, replace=False)
    X_noisy[noisy_idx] += rng.normal(loc=0, scale=noise_std, size=X_noisy[noisy_idx].shape)
    return X_noisy

def add_label_noise(X, y, noise_level=0.2, random_state=None):
    rng = np.random.default_rng(random_state)
    y_noisy = y.copy()
    classes = np.unique(y)
    n_samples = len(y)
    n_noisy = int(noise_level * n_samples)
    noisy_indices = rng.choice(n_samples, size=n_noisy, replace=False)
    for idx in noisy_indices:
        current_label = y[idx]
        candidate_labels = classes[classes != current_label]
        y_noisy[idx] = rng.choice(candidate_labels)
    return X, y_noisy

def save_results(dir_name, file_name, results):
    folder = os.path.join("Results", dir_name)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
    csv_path = os.path.join(folder, f"{file_name}.csv")
    if os.path.exists(csv_path):
        old_df = pd.read_csv(csv_path)
        results = pd.concat([old_df, results], ignore_index=True)
    results.to_csv(csv_path, index=False)

def print_results(model_name, df):
    best_row = df.loc[df["MA"].idxmax()]
    print(
        f"Dataset : {best_row['Dataset']}\n"
        f"Noise   : {best_row['NL']}\n"
        f"Model   : {model_name}\n"
        f"MA      : {best_row['MA']:.3f}\n"
        f"SD      : {best_row['SD']:.3f}\n"
        f"CR      : {best_row['CR']:.3f}\n"
        f"TT      : {best_row['TT']:.4f}\n"
        f"PT      : {best_row['PT']:.5f}\n"
        f"gamma   : {best_row['gamma']}\n"
        f"beta    : {best_row['beta']}\n"
        f"Model Gamma  : {best_row['model_gamma']}\n"
        f"Purity  : {best_row['purity']}\n"
        f"Min_S   : {best_row['min_samples']}\n"
    )
        
def create_random_dataset():
    np.random.seed(42)
    n_line = 500
    n_tri = 100
    delta = 0.05
    x = np.linspace(0,1,n_line)
    line0 = np.column_stack((x,np.zeros(n_line)))
    line1 = np.column_stack((x,np.ones(n_line)))
    x_tri = np.random.rand(n_tri)
    y_tri = np.random.rand(n_tri)*(1-delta)*x_tri
    triangle = np.column_stack((x_tri,y_tri))
    class0 = np.vstack((line0,triangle))
    class1 = line1
    X = np.vstack((class0,class1))
    y = np.hstack((np.zeros(class0.shape[0],dtype=int), np.ones(class1.shape[0],dtype=int)))
    return X, y;

def plot_dataset(X, y):
    plt.figure(figsize=(6,6))
    plt.scatter(X[y==0,0],X[y==0,1],s=15,label="Class 0")
    plt.scatter(X[y==1,0],X[y==1,1],s=15,label="Class 1")
    #plt.plot(x,(1-delta)*x,'k--',lw=1)
    plt.xlim(-0.05,1.05)
    plt.ylim(-0.05,1.1)
    plt.gca().set_aspect('equal')
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True)
    plt.legend()
    plt.show()

    print("X shape:", X.shape)
    print("y shape:", y.shape)
