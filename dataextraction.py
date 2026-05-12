import networkx as nx # type: ignore
import random
import pickle
from pathlib import Path

DATASET_FILES = {
    "karate": "raw_datasets/karate.gml",
    "dolphins": "raw_datasets/dolphins.gml",
    "football": "raw_datasets/football.gml",
    "lesmis": "raw_datasets/lesmis.gml",
    "netscience": "raw_datasets/netscience.gml",
    "power": "raw_datasets/power.gml",
    "adjnoun": "raw_datasets/adjnoun.gml",
}

TEST_FRAC = 0.10
SEED = 42
OUTPUT_DIR = "prepared_datasets"

random.seed(SEED)

def train_test_split_edges(G, test_frac=0.1):
    G_train = G.copy()
    edges = list(G.edges())
    random.shuffle(edges)

    target = int(len(edges) * test_frac)
    test_edges = []

    bridges = set(nx.bridges(G_train))

    for (u, v) in edges:
        if len(test_edges) >= target:
            break
        
        if (u, v) in bridges or (v, u) in bridges:
            continue

        G_train.remove_edge(u, v)
        test_edges.append((u, v))
        
        if len(test_edges) % 50 == 0: 
            bridges = set(nx.bridges(G_train))

    non_edges = list(nx.non_edges(G))
    random.shuffle(non_edges)
    neg_edges = non_edges

    return G_train, test_edges, neg_edges

def prepare_all_datasets():
    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    all_data = {}

    for name, file in DATASET_FILES.items():
        print(f"Processing {name}...")

        G = nx.read_gml(file, label="id")
        G = nx.convert_node_labels_to_integers(G)
        G.remove_edges_from(nx.selfloop_edges(G))

        G_train, pos_edges, neg_edges = train_test_split_edges(G, TEST_FRAC)

        all_data[name] = {
            "G_full": G,
            "G_train": G_train,
            "positive_edges": pos_edges,
            "negative_edges": neg_edges
        }

        print(
            f"  Nodes: {G.number_of_nodes()}, "
            f"Edges: {G.number_of_edges()}, "
            f"Test edges: {len(pos_edges)},"
            f"Neg edges: {len(neg_edges)}"
        )

    with open(Path(OUTPUT_DIR) / "link_prediction_data.pkl", "wb") as f:
        pickle.dump(all_data, f)

    print("\nAll datasets prepared and saved.")

if __name__ == "__main__":
    prepare_all_datasets()
