import os
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from sklearn.preprocessing import StandardScaler
from SVM.GBLSSVM import GBLSSVM
from SVM.GBLCSVM import GBLCSVM
from Balls.AVG_Balls import AVG_Balls
from SVM.utility import load_data, create_random_dataset

 
def train_GBLSSVM(X, y, params):
    ball_generator = AVG_Balls(purity_threshold=1.0, min_samples=1)
    _, C, R, Y, N = ball_generator.generate_balls(X, y)
    model = GBLSSVM(
        kernel=params.get("kernel", "rbf"),
        gamma=5000,
        kernel_gamma = params.get("gamma", 1.0),
        degree = params.get("degree", 3)
    )
    model.fit(C, Y, R, N);
    model.plot_decision_boundary(X, y,C = C, R = R, L = Y, title = "GBLSSVM")


def train_GBLCSVM(X, y, params):
    ball_generator = AVG_Balls(purity_threshold=1.0, min_samples=1)
    _, C, R, Y, N = ball_generator.generate_balls(X, y)
    model = GBLCSVM(
        kernel=params.get("kernel", "rbf"),
        gamma=5000,
        gamma_kernel = params.get("gamma", 1.0),
        degree = params.get("degree", 3)
        )
    model.fit(C, R, Y, N);
    model.plot_decision_boundary(X, y,C = C, R = R, L = Y, title = "GBLCSVM")

def train(X, y, model_name = "SVM", params = None):
    if(model_name == "GBLSSVM"):
        return train_GBLSSVM(X, y, params);
    elif(model_name == "GBLCSVM"):
        return train_GBLCSVM(X, y, params);
    else:
        print("Unrecoginizable model");
        return None, 0.0;
        
def main():
    m_name = "GBLSSVM";
    params = {
        "kernel" : "linear",
        "gamma" : 0.0001,
        "min_ball_size" : 1,
        "purity" : 1.0
        };
    X, y = create_random_dataset();
    X = StandardScaler().fit_transform(X)
    train(X, y, m_name, params)
    
# Entry point
if __name__ == "__main__":
    main()