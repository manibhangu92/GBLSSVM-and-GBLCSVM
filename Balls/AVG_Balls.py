import os
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

class AVG_Balls:
    def __init__(self, purity_threshold=1.0, min_samples=2, random_state=42):
        self.purity_threshold = purity_threshold
        self.min_samples = min_samples
        self.random_state = random_state
        self.balls = []

    def purity(self, labels):
        unique, counts = np.unique(labels, return_counts=True)
        return np.max(counts) / len(labels)

    def compute_ball(self, X, y, indices):
        X_cluster = X[indices]
        y_cluster = y[indices]
        centroid = np.mean(X_cluster, axis=0)
        distances = np.linalg.norm(X_cluster - centroid, axis=1)
        radius = np.mean(distances)
        purity = self.purity(y_cluster)
        shift = -np.min(y_cluster) if np.min(y_cluster) < 0 else 0
        majority_label = (np.bincount(y_cluster + shift).argmax() - shift)
        return {
            "centroid": centroid,
            "radius": float(radius),
            "indices": indices,
            "purity": float(purity),
            "label": int(majority_label)
        }

    def recursive_split(self, X, y, indices):
        ball = self.compute_ball(X, y, indices)
        if (ball["purity"] >= self.purity_threshold or len(indices) <= self.min_samples):
            self.balls.append(ball)
            return

        X_cluster = X[indices]
        kmeans = KMeans(n_clusters=2, random_state=self.random_state, n_init=10)
        split_labels = kmeans.fit_predict(X_cluster)
        left_indices = indices[split_labels == 0]
        right_indices = indices[split_labels == 1]
        if (len(left_indices) == 0 or len(right_indices) == 0):
            self.balls.append(ball)
            return
        self.recursive_split(X, y, left_indices)
        self.recursive_split(X, y, right_indices)

    def generate_balls(self, X, y):
        self.balls = []
        indices = np.arange(len(X))
        self.recursive_split(X, y, indices)
        C = np.array([ball["centroid"] for ball in self.balls])
        R = np.array([ball["radius"] for ball in self.balls])
        Y = np.array([ball["label"] for ball in self.balls])
        N = np.array([len(ball["indices"]) for ball in self.balls])
        return self.balls, C, R, Y, N;

    def plot_balls(self):
        plt.figure(figsize=(12, 9))
        for i, cluster in enumerate(self.balls):
            if(cluster["label"] == 0):
                color = "blue";
            else:
                color = "red";
                
            centroid = np.array(cluster["centroid"])
            radius = cluster["radius"]
            circle = plt.Circle(
                centroid, radius,
                fill=False, color=color, linewidth=2)
            plt.gca().add_patch(circle)
            
           
            plt.scatter(
                centroid[0], centroid[1],
                marker='X', s=50, color=color)
        
        plt.title("Refined Recursive Granular Clusters")