import networkx as nx # type: ignore
import random
import pickle
import numpy as np # type: ignore
import math
from sklearn.metrics import ( # type: ignore
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    auc
)
from sklearn.linear_model import LogisticRegression # type: ignore
from sklearn.model_selection import train_test_split # type: ignore

with open("prepared_datasets/link_prediction_data.pkl", "rb") as f:
    data = pickle.load(f)
    
def KATZ(G, u, v, A_list, beta=0.005, max_len=6):
    score=0.0
    for l in range(1, max_len + 1):
        score += (beta ** l) * A_list[l-1][u, v]

    return score

def CN(G, u, v):
    return len(set(G.neighbors(u)) & set(G.neighbors(v)))

def AA(G, u, v):
    score = 0.0
    for z in set(G.neighbors(u)) & set(G.neighbors(v)):
        deg = G.degree(z)
        if deg > 1: 
            score += 1.0 / math.log(deg)
    return score

def RA(G, u, v):
    score = 0.0
    for z in set(G.neighbors(u)) & set(G.neighbors(v)):
        deg = G.degree(z)
        if deg > 0:
            score += 1.0 / deg
    return score

def JC(G, u, v):
    Nu = set(G.neighbors(u))
    Nv = set(G.neighbors(v))
    union = len(Nu | Nv)
    return len(Nu & Nv) / union if union > 0 else 0

def PA(G, u, v):
    return G.degree(u) * G.degree(v)

def LP(G, u, v, A_list,epsilon=0.01):
    score = 0.0
    
    score=A_list[1][u,v]+epsilon*A_list[2][u,v]

    return score

def shortest_path_similarity(distances, u, v, N):
    if v in distances[u]:
        return -distances[u][v]
    else:
        return -(N+1)
    
def feature_vector(G, u, v, A_list, node_to_idx, N, distances):
        return [
            CN(G, u, v),
            RA(G, u, v),
            AA(G, u, v),
            KATZ(G, node_to_idx[u], node_to_idx[v], A_list),
            JC(G, u, v),
            PA(G, u, v),
            LP(G, u, v, A_list),
            shortest_path_similarity(distances, u, v, N)
        ]
        
results={}

if __name__ == "__main__":
    for dataset in data:
        G_train = data[dataset]["G_train"]
        pos_edges = data[dataset]["positive_edges"]
        neg_edges = data[dataset]["negative_edges"]
        
        
        nodes = list(G_train.nodes())
        A = nx.to_numpy_array(G_train, nodelist=nodes)
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        N=A.shape[0]

        A_list = [A]
        for _ in range(5):
            A_list.append(A_list[-1] @ A)

        X = []
        y = []

        distances = dict(nx.all_pairs_shortest_path_length(G_train))

        for u, v in pos_edges:
            X.append(feature_vector(G_train, u, v, A_list, node_to_idx, N, distances))
            y.append(1)
        
        for u, v in neg_edges:
            X.append(feature_vector(G_train, u, v, A_list, node_to_idx, N, distances))
            y.append(0)
            
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=int)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )

        clf = LogisticRegression(max_iter=1000, class_weight='balanced')
        clf.fit(X_train, y_train)

        y_score = clf.predict_proba(X_test)[:, 1]

        AUROC = roc_auc_score(y_test, y_score)

        precision, recall, _ = precision_recall_curve(y_test, y_score)
        AUPR = auc(recall, precision)

        AP = average_precision_score(y_test, y_score)

        pairs = list(zip(y_score, y_test))
        pairs.sort(reverse=True)

        K = len(pos_edges)

        top_k = pairs[:K]
        true_in_top_k = sum(label for _, label in top_k)

        recall_at_k = true_in_top_k / K
        print(dataset)
        print(f"AUC: {AUROC:.4f}")
        print(f"AUPR: {AUPR:.4f}")
        print(f"Average Precision: {AP:.4f}")
        print(f"Recall@k: {recall_at_k:.4f}")