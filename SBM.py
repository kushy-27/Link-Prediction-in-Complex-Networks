import pickle
import math
import random
import numpy as np # type: ignore
from sklearn.metrics import ( # type: ignore
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    auc,
)
import networkx as nx #type: ignore
from collections import defaultdict

from scipy.special import gammaln # type: ignore

with open("prepared_datasets/link_prediction_data.pkl", "rb") as f:
    data = pickle.load(f)
    
def initialize_partition(G):
    N = G.number_of_nodes()
    K = int(np.sqrt(N))
    sigma = {v: random.randint(0, K-1) for v in G.nodes()}
    return sigma

def neighbors_per_block(adj_list, v, sigma):
    cnt = defaultdict(int)
    for u in adj_list[v]:
        cnt[sigma[u]] += 1
    return cnt

MAX_VAL = 1000000 
LOG_GAMMA = gammaln(np.arange(MAX_VAL + 1))

def h(l, r):
    if r < l or r <= 0: return 0.0
    return math.log(r + 1) + (LOG_GAMMA[int(r) + 1] - LOG_GAMMA[int(l) + 1] - LOG_GAMMA[int(r - l) + 1])

def compute_delta_H(v, b_old, b_new, sigma, size, L, adj_list):
    deg = neighbors_per_block(adj_list, v, sigma)
    h_diff = 0.0
    
    affected_blocks = set(deg.keys()) | {b_old, b_new}
    
    for g in affected_blocks:
        if g == "NEW": continue
        
        l_old = L[b_old, g]
        r_old = size[b_old] * size[g] if b_old != g else size[b_old]*(size[b_old]-1)//2
        
        l_new_bg = L[b_new, g]
        r_new_bg = size[b_new] * size[g] if b_new != g else size[b_new]*(size[b_new]-1)//2
        
        h_diff -= (h(l_old, r_old) + h(l_new_bg, r_new_bg))
        
        c = deg.get(g, 0)
        l_next_old = l_old - c
        l_next_new = l_new_bg + c
        
        s_old = size[b_old] - 1
        s_new = size[b_new] + 1
        
        r_next_old = s_old * size[g] if b_old != g else s_old*(s_old-1)//2
        r_next_new = s_new * size[g] if b_new != g else s_new*(s_new-1)//2
        
        h_diff += (h(l_next_old, r_next_old) + h(l_next_new, r_next_new))
        
    return h_diff

def metropolis_move(N, adj_list, sigma, size, L, blocks, next_block_id):
    v = random.randint(0, N - 1)
    b_old = sigma[v]
    
    candidates = list(blocks)
    choice = random.choice(candidates + ["NEW"])
    
    if choice == "NEW":
        b_new = next_block_id
    else:
        b_new = choice
        
    if b_new == b_old: return next_block_id

    delta_H = compute_delta_H(v, b_old, b_new, sigma, size, L, adj_list)

    if math.log(random.random()) <= -delta_H:
        deg = neighbors_per_block(adj_list, v, sigma)
        
        if b_new == next_block_id:
            blocks.add(b_new)
            next_block_id += 1
            size[b_new] = 0

        for g, c in deg.items():
            L[b_old, g] -= c
            L[g, b_old] -= c
            L[b_new, g] += c
            L[g, b_new] += c
            
        size[b_old] -= 1
        size[b_new] += 1
        sigma[v] = b_new
        
        if size[b_old] == 0:
            blocks.remove(b_old)
            
    return next_block_id

def record_partition(sigma, L, size, candidate_links, R):
    for (x, y) in candidate_links:
        a = sigma[x]
        b = sigma[y]

        if a == b:
            r_ab = size[a] * (size[a] - 1) // 2
        else:
            r_ab = size[a] * size[b]

        edge_count = L.get((a, b), 0)
        
        edge = tuple(sorted((x, y)))
        R[edge] += (edge_count + 1) / (r_ab + 2)

def run_mcmc_sampling(N, adj_list, candidate_links, sigma, size, L, blocks, next_block_id, num_samples=1000):
    burn_in = int(10 * N * math.log(N))
    thin = N
    R = defaultdict(float)
    step = 0
    collected = 0

    total_steps = burn_in + (num_samples * thin)

    while collected < num_samples:
        next_block_id = metropolis_move(
            N, adj_list, sigma, size, L, blocks, next_block_id
        )

        step += 1
        if step <= burn_in:
            continue

        if (step - burn_in) % thin == 0:
            record_partition(sigma, L, size, candidate_links, R)
            collected += 1

    for k in R:
        R[k] /= num_samples

    return R

results={}
if __name__ == "__main__" : 
    for dataset in data:
        G_train = data[dataset]["G_train"]
        pos_edges = data[dataset]["positive_edges"]
        neg_edges = data[dataset]["negative_edges"]
        
        N = G_train.number_of_nodes()
        adj_list = {node: list(neighbors) for node, neighbors in G_train.adjacency()}
        candidate_links = pos_edges + neg_edges
        
        sigma = initialize_partition(G_train)
        blocks = set(sigma.values())
        next_block_id = max(blocks) + 1
        
        size = defaultdict(int)
        L = defaultdict(int)
        
        for v in G_train.nodes():
            size[sigma[v]] += 1
        
        for u, v in G_train.edges():
            b_u, b_v = sigma[u], sigma[v]
            L[(b_u, b_v)] += 1
            L[(b_v, b_u)] += 1

        R = run_mcmc_sampling(N, adj_list, candidate_links, sigma, size, L, blocks, next_block_id)
        
        y_test = []
        y_score = []
        
        for (u, v) in pos_edges:
            y_test.append(1)
            y_score.append(R.get(tuple(sorted((u, v))), 0.0))
        
        for (u, v) in neg_edges:
            y_test.append(0)
            y_score.append(R.get(tuple(sorted((u, v))), 0.0))
        
        y_test = np.array(y_test)
        y_score = np.array(y_score)
        
        AUROC = roc_auc_score(y_test, y_score)
        
        precision, recall,_ = precision_recall_curve(y_test, y_score)
        AUPR = auc(recall, precision)
        
        AP = average_precision_score(y_test, y_score)

        pairs = list(zip(y_score, y_test))
        pairs.sort(reverse=True)

        K = len(pos_edges)

        top_k = pairs[:K]
        true_in_top_k = sum(label for _, label in top_k)

        recall_at_k = true_in_top_k / K
        ranked_missing = sorted(
            R.items(),
            key=lambda item: item[1],
            reverse=True
        )
        ranked_spurious = sorted(
            R.items(),
            key=lambda item: item[1]
        )
        
        print(dataset)
        print(f"AUC: {AUROC:.4f}")
        print(f"AUPR: {AUPR:.4f}")
        print(f"Average Precision: {AP:.4f}")
        print(f"Recall@k: {recall_at_k:.4f}")
        print("\nTop predicted missing links:")
        for edge, score in ranked_missing[:10]:
            print(edge, round(score, 4))
        print("\nMost likely spurious links:")
        for edge, score in ranked_spurious[:10]:
            print(edge, round(score, 4))