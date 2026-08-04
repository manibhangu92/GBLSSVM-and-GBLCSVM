import os
os.environ["OMP_NUM_THREADS"] = "1"

import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

#PB = Pinn Ball
#GB = Brnular Ball
#LS = Least Square
#DW = Density Weighted
#DG = Density Guided
from SVM.GBLSSVM import GBLSSVM
from SVM.GBLCSVM import GBLCSVM
from Balls.AVG_Balls import AVG_Balls
from Balls.NN_Balls import NN_Balls

from SVM.utility import load_data, print_results, add_label_noise, save_results, read_file_names


os.environ["OMP_NUM_THREADS"] = "1"

def run_experiment(file_name, model_class, kernel_ = "rbf", 
                   gammas = 0.1,landmarks = 100,model_gamma = 5000, beta = 1.0, lambda_ = 1.0,  
                   noise=0.0, runs=10, min_sam = 3, purity = 1.0, ball_generator=None):
    X, y = load_data(".\\Datasets\\", file_name)
    results = []
    for gamma in gammas:
        print(f"running with gamma = {gamma}");
        accuracies = []
        compression_ratios = []
        train_times = []
        pred_times = []
        for run in range(runs):
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, stratify=y, shuffle=True, random_state=run)
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            if noise > 0:
                X_train, y_train = add_label_noise(X_train, y_train, noise_level=noise)
            if model_class == GBLSSVM:
                ball_generator = AVG_Balls(purity_threshold=purity, min_samples=min_sam);
                _, C, R, Y, N = (ball_generator.generate_balls(X_train, y_train))
                compression_ratios.append((len(X_train) - len(C)) / len(X_train))
                model = GBLSSVM(kernel=kernel_,kernel_gamma=gamma, gamma=model_gamma, beta=beta, lambda_n = lambda_)
                start = time.perf_counter()
                model.fit(C, Y, R, N)
                train_times.append(time.perf_counter() - start)
                start = time.perf_counter()
                acc = model.score(X_test, y_test)
                pred_times.append(time.perf_counter() - start)
            elif model_class == GBLCSVM:
                ball_generator = AVG_Balls(purity_threshold=purity, min_samples=min_sam);
                _, C, R, Y, N = (ball_generator.generate_balls(X_train, y_train))
                compression_ratios.append((len(X_train) - len(C)) / len(X_train))
                model = GBLCSVM(kernel=kernel_, gamma_kernel=gamma, gamma = model_gamma, beta=beta)
                start = time.perf_counter()
                model.fit(C, R, Y, N)
                train_times.append(time.perf_counter() - start)
                start = time.perf_counter()
                acc = model.score(X_test, y_test)
                pred_times.append(time.perf_counter() - start)
            accuracies.append(acc)
        results.append(
            (
                file_name,
                noise,
                np.round(np.mean(accuracies), 3),
                np.round(np.std(accuracies), 3),
                np.round(np.mean(compression_ratios), 3),
                np.round(np.mean(train_times), 4),
                np.round(np.mean(pred_times), 5),
                gamma,
                beta,
                purity, 
                min_sam,
                model_gamma,
            )
        )
    return results

def get_results(model, model_gamma, landmarks, min_sam, purity, beta, lambda_ = 1.0):
    file_names = read_file_names(".//Datasets//");
    kernel = "rbf"   
    gammas = [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 0.5, 1.0]
    
    for dataset in file_names:
        for noise in [0.0, 0.1, 0.2, 0.3]:
            results = run_experiment(file_name=dataset, model_class=model, 
                                         kernel_ = kernel, gammas=gammas, 
                                         model_gamma=model_gamma,
                                         beta = beta,min_sam=min_sam,
                                         purity=purity,  noise=noise,
                                         landmarks = landmarks, lambda_ = lambda_);
            columns = ["Dataset", "NL", "MA", "SD", "CR", "TT", "PT", 
                       "gamma", "beta", "purity", "min_samples", 
                       "model_gamma"]
            df = pd.DataFrame(results, columns=columns)
            save_results(f"n_{noise}%//{model.__name__}", dataset, df)
            print_results(f"{model.__name__}", df)

def main():
    model = GBLSSVM   #model    
    model_gamma = 5000;
    landmarks = 100
    beta = 1.0
    min_sam = 1 #minimum ball size
    purity = 0.95 #Ball Purity
    lambda_ = 0.0
    get_results(model, model_gamma, landmarks, min_sam, purity, beta, lambda_= lambda_);

if __name__ == "__main__":
    main()