import os
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# =========================================================
# Recursive Granular Clustering
# =========================================================

class NN_Balls:
    def __init__(self, purity_threshold=1.0):
        self.purity_threshold = purity_threshold
        self.clusters = []
    
    def purity(self, labels):
        unique, counts = np.unique(labels, return_counts=True)
        return np.max(counts) / len(labels)
    
    def recursive_split(self, X, y, indices):
        X_cluster = X[indices]
        y_cluster = y[indices]
        centroid = np.mean(X_cluster, axis=0)
        distances = np.linalg.norm(X_cluster - centroid, axis=1)
        radius = np.max(distances)
        max_point = X_cluster[np.argmax(distances)]
        cluster_purity = self.purity(y_cluster)
        
        if cluster_purity >= self.purity_threshold or len(indices) <= 1:
            majority_label = np.bincount(y_cluster).argmax()
            self.clusters.append({
                "centroid": centroid.tolist(),
                "radius": float(radius),
                "indices": indices.tolist(),
                "purity": float(cluster_purity),
                "max_point": max_point.tolist(),
                "label": int(majority_label)
            })
            return;
        
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_cluster)
        left_indices = indices[labels == 0]
        right_indices = indices[labels == 1]
        
        if len(left_indices) == 0 or len(right_indices) == 0:
            majority_label = np.bincount(y_cluster).argmax()
            self.clusters.append({
                "centroid": centroid.tolist(),
                "radius": float(radius),
                "indices": indices.tolist(),
                "purity": float(cluster_purity),
                "max_point": max_point.tolist(),
                "label": int(majority_label)
            })
            return

        self.recursive_split(X, y, left_indices)
        self.recursive_split(X, y, right_indices)
    
    def generate_balls(self, X, y):
        self.clusters = []
        all_indices = np.arange(len(X))
        self.recursive_split(X, y, all_indices)
        self.refine_balls(X, y)
        
        X = np.array([d['centroid'] for d in self.clusters]);
        r = np.array([d['radius'] for d in self.clusters]);
        y = np.array([d['label'] for d in self.clusters]);
        return self.clusters, X, r, y;
    
    def remove_impure_clusters(self):
        pure_clusters = []
        for cluster in self.clusters:    
            if cluster["purity"] >= 1.0:
                pure_clusters.append(cluster)
        self.clusters = pure_clusters
    
    def refine_balls(self, X, y):
        self.remove_impure_clusters();
        all_indices = np.arange(len(X));
        refined_clusters = [];
        for cluster in self.clusters:
            centroid = np.array(cluster["centroid"])
            radius = cluster["radius"]
            cluster_indices = np.array(cluster["indices"])
            
            other_indices = np.setdiff1d(all_indices, cluster_indices)
            other_distances = np.linalg.norm(X[other_indices] - centroid, axis=1)
            min_other_distance = np.min(other_distances)

            new_cluster = {};
            new_cluster["radius"] = radius;
            new_cluster["indices"] = cluster_indices;
            new_cluster["centroid"] = centroid;
            new_cluster["label"] = cluster["label"];
            new_cluster["purity"] = cluster["purity"];
            if min_other_distance <= radius:
                inside_distances = np.linalg.norm(X[cluster_indices] - centroid,axis=1)
                valid_mask = (inside_distances < min_other_distance)
                valid_distances = inside_distances[valid_mask]
                # If no valid point exists
                new_radius = 0
                if len(valid_distances) != 0:
                    new_radius = np.max(valid_distances)
                final_mask = (inside_distances <= new_radius)
                updated_indices = cluster_indices[final_mask]        
                new_cluster["radius"] = float(new_radius)
                new_cluster["indices"] = updated_indices.tolist();
            refined_clusters.append(new_cluster);
        self.clusters = refined_clusters;
            
    
    def plot_balls(self):
        plt.figure(figsize=(12, 9))
        for i, cluster in enumerate(self.clusters):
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
        
        plt.title(
            "Refined Recursive Granular Clusters"
        )
        
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        
        plt.axis("equal")
        
        plt.show()


