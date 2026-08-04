import numpy as np
from itertools import combinations
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel
import matplotlib.pyplot as plt
from scipy.optimize import minimize

class GBLCSVM:

    def __init__(self, kernel='rbf', gamma_kernel=1.0, degree=3, coef0=1.0, gamma=1.0, beta=1.0):
        self.kernel = kernel
        self.gamma_kernel = gamma_kernel
        self.degree = degree
        self.coef0 = coef0
        self.gamma = gamma
        self.beta = beta

    def _kernel(self, X1, X2):
        if self.kernel == "linear":
            return linear_kernel(X1, X2)
        elif self.kernel == "poly":
            return polynomial_kernel(X1, X2, degree=self.degree, gamma=self.gamma_kernel, coef0=self.coef0)
        elif self.kernel == "rbf":
            return rbf_kernel(X1, X2, gamma=self.gamma_kernel)
        elif self.kernel == "sigmoid":
            return sigmoid_kernel(X1, X2, gamma=self.gamma_kernel, coef0=self.coef0)
        else:
            raise ValueError("Unknown kernel")

    def fit_binary(self, centers, radii, labels, counts=None):
        self.centers = np.asarray(centers)
        self.radii = np.asarray(radii)
        self.radii = self.radii / (np.max(self.radii) + 1e-12)
        self.y = np.asarray(labels).astype(float)
        m = len(self.y)
        if counts is None:
            counts = np.ones(m)
        self.counts = counts
        K = self._kernel(self.centers, self.centers)
        Q = np.outer(self.y, self.y) * K
        
        def objective(theta):
            alpha = theta[:-1]
            b = theta[-1]
            scores = K @ (alpha * self.y) + b
            margin = self.y * (scores - self.y * self.beta * self.radii)
            e = 1.0 - margin
            reg = 0.5 * alpha @ Q @ alpha
            loss = np.sum(counts * (np.logaddexp(e, -e) - np.log(2.0)))
            return reg + self.gamma * loss
    
        def gradient(theta):
            alpha = theta[:-1]
            b = theta[-1]
            scores = K @ (alpha * self.y) + b
            margin = self.y * (scores - self.y * self.beta * self.radii)
            e = 1.0 - margin
            g = np.tanh(e)
            tmp = counts * g
            grad_alpha = Q @ alpha - self.gamma * (Q @ tmp)
            grad_b = -self.gamma * np.sum(tmp * self.y)
            return np.concatenate([grad_alpha, [grad_b]])
        
        theta0 = np.zeros(m + 1)
        result = minimize(objective, theta0, jac=gradient, method='L-BFGS-B')
        self.alpha = result.x[:-1]
        self.b = result.x[-1]
        return self

    def fit(self, centers, radii, labels, counts=None):
        centers = np.asarray(centers)
        radii = np.asarray(radii)
        labels = np.asarray(labels)
        
        if counts is None:
            counts = np.ones(len(labels))
        counts = np.asarray(counts)
        self.classes_ = np.unique(labels)
        if len(self.classes_) == 2:
            y_binary = np.where(labels == self.classes_[0], -1, 1)
            return self.fit_binary(centers, radii, y_binary, counts)
        self.models_ = []
        for c1, c2 in combinations(self.classes_, 2):
            mask = np.logical_or(labels == c1, labels == c2)
            X_pair = centers[mask]
            R_pair = radii[mask]
            N_pair = counts[mask]
            y_pair = labels[mask]
            y_binary = np.where(y_pair == c1, -1, 1)
            model = GBLCSVM(kernel=self.kernel, gamma_kernel=self.gamma_kernel, degree=self.degree,
                            coef0=self.coef0, gamma=self.gamma, beta=self.beta)
            model.fit_binary(X_pair, R_pair, y_binary, N_pair)
            self.models_.append((c1, c2, model))
        return self

    def decision_function(self, X):
        X = np.asarray(X)
        K = self._kernel(self.centers, X)
        return (self.alpha * self.y) @ K + self.b

    def predict_binary(self, X):
        scores = self.decision_function(X)
        return np.where(scores >= 0, 1, -1)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        # Binary classification
        if len(self.classes_) == 2:
            pred = self.predict_binary(X)
            c0, c1 = self.classes_
            return np.where(pred == -1, c0, c1)
        votes = np.zeros((X.shape[0], len(self.classes_)), dtype=int)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        for c1, c2, model in self.models_:
            pred = model.predict_binary(X)
            votes[:, class_to_idx[c1]] += (pred == -1)
            votes[:, class_to_idx[c2]] += (pred == 1)
        return self.classes_[np.argmax(votes, axis=1)]

    def score(self, X, y):
        pred = self.predict(X)
        return np.mean(pred == y)

    def plot_decision_boundary(self, X, y, C=np.array([]), R=np.array([]), L=np.array([]), dataset_name = "moons", title = "LSTSVM"):
        x_min = X[:, 0].min() - 1
        x_max = X[:, 0].max() + 1
        y_min = X[:, 1].min() - 1
        y_max = X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500), np.linspace(y_min, y_max, 500))
        grid = np.c_[xx.ravel(), yy.ravel()]
        Z = self.predict(grid)
        Z = Z.reshape(xx.shape)
        plt.figure(figsize=(8, 6))
        plt.contourf(xx, yy, Z, levels=np.arange(-0.5, 2), alpha=0.4)
        plt.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=1)
        if(len(C) != 0 and len(R) != 0 and len(L) != 0):
            for i, (c, r, l) in enumerate(zip(C, R, L)):
                if(l == 0):
                    color = "blue";
                else:
                    color = "red"; 
                circle = plt.Circle(c, r, fill=False, color=color, linewidth=1)
                plt.gca().add_patch(circle)
                plt.scatter(c[0], c[1], marker='o', s=5, color=color)
        else:
            plt.scatter(X[y == 0, 0], X[y == 0, 1], color='darkblue', s=1, label='Class -1')
            plt.scatter(X[y == 1, 0], X[y == 1, 1], color='darkred', s=1, label='Class +1')
        plt.legend()
        plt.axis("equal")
        plt.title(title);
        plt.savefig(".//Results//Plots//" + "GBLCSVM" + '.png', dpi=1000, bbox_inches='tight')
        plt.show()