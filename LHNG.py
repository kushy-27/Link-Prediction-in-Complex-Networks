import pickle
import numpy as np # type: ignore
from sklearn.metrics import ( # type: ignore
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    auc
)
import networkx as nx #type: ignore

with open("prepared_datasets/link_prediction_data.pkl", "rb") as f:
    data = pickle.load(f)
    
def LHNG_matrix(G_train,beta=0.9,max_iter=100,):
    A=nx.to_numpy_array(G_train)
    n=A.shape[0]

    degrees = A.sum(axis=1)
    D_inv = np.diag(1.0 / np.where(degrees == 0, 1, degrees))
    
    lambda1 = np.max(np.linalg.eigvals(A).real)
    DSD=np.zeros((n,n))
    I=np.eye(n)
    factor=beta/lambda1

    for _ in range(max_iter):
        DSD=factor*(A@DSD)+I
        
    S=D_inv@DSD@D_inv
    return S

results={}
def apply():
    for dataset in data:
        G_train = data[dataset]["G_train"]
        pos_edges = data[dataset]["positive_edges"]
        neg_edges = data[dataset]["negative_edges"]
            
        S=LHNG_matrix(G_train,beta=0.9)

        y_true = []
        y_score = []

        for u, v in pos_edges:
            y_true.append(1)
            y_score.append(S[u][v])
        
        for u, v in neg_edges:
            y_true.append(0)
            y_score.append(S[u][v])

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

 