import pickle
import numpy as np  # type: ignore
from sklearn.metrics import (# type: ignore
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    auc
)
import networkx as nx # type: ignore
import math
with open("prepared_datasets/link_prediction_data.pkl", "rb") as f:
    data = pickle.load(f)


def shortest_path_similarity(distances, u, v, N):
    if v in distances[u]:
        return -distances[u][v]
    else:
         return -(N + 1)
     
results={}

def apply():
    for dataset in data:
        G_train = data[dataset]["G_train"]
        pos_edges = data[dataset]["positive_edges"]
        neg_edges = data[dataset]["negative_edges"]

        y_true = []
        y_score = []

        
        N = G_train.number_of_nodes()
        distances = dict(nx.all_pairs_shortest_path_length(G_train))
        for u, v in pos_edges:
            y_true.append(1)
            y_score.append(shortest_path_similarity(distances, u, v, N))

        for u, v in neg_edges:
            y_true.append(0)
            y_score.append(shortest_path_similarity(distances, u, v, N))
            
        y_score = np.array(y_score, dtype=float)

        AUROC = roc_auc_score(y_true, y_score)

        precision, recall, _ = precision_recall_curve(y_true, y_score)
        AUPR = auc(recall, precision)

        AP = average_precision_score(y_true, y_score)

        pairs = list(zip(y_score, y_true))
        pairs.sort(reverse=True)

        K = len(pos_edges)

        top_k = pairs[:K]
        true_in_top_k = sum(label for _, label in top_k)

        recall_at_k = true_in_top_k / K

        results[dataset] = {
            "AUC": AUROC,
            "AUPR": AUPR,
            "Average Precision": AP,
            "Recall@k": recall_at_k
        }
    
if __name__ == "__main__":
    apply()
    
    for dataset, metrics in results.items():
        print(dataset)
        print(f"AUC: {metrics['AUC']:.4f}")
        print(f"AUPR: {metrics['AUPR']:.4f}")
        print(f"Average Precision: {metrics['Average Precision']:.4f}")
        print(f"Recall@k: {metrics['Recall@k']:.4f}")
  