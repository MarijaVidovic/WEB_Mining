import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr
import numpy as np
import time
from networkx.algorithms.community import greedy_modularity_communities
from networkx.algorithms.community.quality import modularity

#učitavanje grafa 
def load_graph(file_path):
    print("Učitavanje grafa...")
    G = nx.read_edgelist(file_path, create_using=nx.DiGraph())
    print("\nGraf je uspešno učitan")
    return G

def create_subgraph(G, n_nodes = 5000):
    print(f"Kreiranje podgrafa sa prvih {n_nodes} čvorova...")
    nodes_subset = list(G.nodes())[:n_nodes]
    subG = G.subgraph(nodes_subset).copy()
    return subG

#strukturna analiza
def structural_analysis(G):
    print("\n --- STRUKTURNA ANALIZA ---")
    print("Broj čvorova: ", G.number_of_nodes())
    print("Broj ivica: ", G.number_of_edges())
    print("Gustina grafa: ", nx.density(G))
    print("Broj slabih komponenti: ", nx.number_weakly_connected_components(G))
    print("Broj jakih komponenti: ", nx.number_strongly_connected_components(G))

    if nx.is_weakly_connected(G):
        print("Prosečna dužina puta:", nx.average_shortest_path_length(G.to_undirected()))
    
    print("Prosečni clustering koeficijent: ", nx.average_clustering(G.to_undirected()))

def degree_distribution(G):
    in_degrees = [d for n, d in G.in_degree()]
    out_degrees = [d for n, d in G.out_degree()]

    plt.figure()
    plt.hist(in_degrees, bins = 50)
    plt.title("Distribucija ulaznog stepena")
    plt.xlabel("Ulazni stepen")
    plt.ylabel("Broj čvorova")
    plt.show()

    plt.figure()
    plt.hist(out_degrees, bins = 50)
    plt.title("Distribucija izlaznog stepena")
    plt.xlabel("Izlazni stepen")
    plt.ylabel("Broj čvorova")
    plt.show()

    plt.figure()
    plt.hist(in_degrees, bins = 50, log = True)
    plt.xscale("log")
    plt.yscale("log")
    plt.title("Log-Log distribucija ulaznog stepena")
    plt.show()

#PAGERANK
def run_pagerank(G, alpha = 0.85):
    print("\n---PAGERANK---")
    start = time.time()
    pr_scores = nx.pagerank(G, alpha = alpha)
    end = time.time()
    print("Vreme izvršenja: ", round(end - start, 3), "sekundi")

    top_pr = sorted(pr_scores.items(), key = lambda x : x[1], reverse = True)[:10]
    print("\nTop 10 PageRank čvorova:")
    for node, score in top_pr:
        print(node, score)
    
    return pr_scores


#HITS
def run_hits(G):
    print("\n--- HITS ---")
    start = time.time()
    hubs, authorities = nx.hits(G, max_iter = 100)
    end = time.time()
    print("Vreme izvršenja:", round(end - start, 3), "sekundi")

    top_auth = sorted(authorities.items(), key = lambda x: x[1], reverse=True)[:10]
    top_hubs = sorted(hubs.items(), key = lambda x : x[1], reverse=True)[:10]

    print("\nTop 10 Authority čvorova: ")
    for node, score in top_auth:
        print(node, score)

    print("\nTop 10 Hub čvorova:")
    for node, score in top_hubs:
        print(node, score)

    #DISTRIBUCIJE
    authority_values = list(authorities.values())
    plt.figure()
    plt.hist(authority_values, bins = 50)
    plt.title("Distribucija Authority vrednosti")
    plt.xlabel("Authority score")
    plt.ylabel("Broj čvorova")
    plt.show()

    hub_values = list(hubs.values())
    plt.figure()
    plt.hist(hub_values, bins = 50)
    plt.title("Distribucija Hub vrednosti")
    plt.xlabel("Hub score")
    plt.ylabel("Broj čvorova")
    plt.show()

    #STABILNOST
    hubs_1, auth_1 = nx.hits(G, max_iter = 50)
    hubs_2, auth_2 = nx.hits(G, max_iter = 150)
    df_hits = pd.DataFrame({
        "auth_50": list(auth_1.values()),
        "auth_150": list(auth_2.values())
    })

    print("\nKorelacija authority vrednosti (50 vs 150 iteracija):")
    print(df_hits.corr())

    #UKLNJANJE TOP AUTHORITY
    top_auth_nodes = [node for node, _ in top_auth]
    G_removed = G.copy()
    G_removed.remove_nodes_from(top_auth_nodes)
    hubs_removed, auth_removed = nx.hits(G_removed)
    print("\nTop authority nakon uklanjanja: ")
    print(sorted(auth_removed.items(), key = lambda x : x[1], reverse=True)[:5])

    return hubs, authorities

#KVANTITATIVNO POREĐENJE
def compare_algorithms(pr_scores, authorities):
    print("\n--- POREĐENJE ALGORITAMA ---")
    df_compare = pd.DataFrame({
    "PageRank": pd.Series(pr_scores),
    "Authority": pd.Series(authorities)
    })

    print("\nPearson korelacija: ")
    print(df_compare.corr())

    spearmanr_corr,_ = spearmanr(df_compare["PageRank"], df_compare["Authority"])
    print("\nSpearman korelacija: ", spearmanr_corr)

    #Preklpanje top 20
    top_pr_20 = [node for node, _ in sorted(pr_scores.items(), key=lambda x: x[1], reverse=True)[:20]]
    top_auth_20 = [node for node, _ in sorted(authorities.items(), key=lambda x: x[1], reverse=True)[:20]]

    overlap = set(top_pr_20).intersection(set(top_auth_20))
    print("\nBroj zajedničkih čvorova u Top 20: ", len(overlap))
    print("\nZajednički čvorovi: ", overlap)

    plt.scatter(df_compare["PageRank"], df_compare["Authority"], alpha = 0.5)
    plt.xlabel("PageRank")
    plt.ylabel("Authority")
    plt.title("Poređenje PageRank i Authority vrednosti")
    plt.show()


def compute_structural_popularity(pr_scores, authorities, w1 = 0.5, w2 = 0.5):
    print("\n--- STRUKTURNA POPULARNOST ---")
    df_pop = pd.DataFrame({
        "PageRank":pr_scores,
        "Authority": authorities

    })

    #normalizacija
    df_pop["PR_norm"] = (df_pop["PageRank"] - df_pop["PageRank"].min()) / (df_pop["PageRank"].max() - df_pop["PageRank"].min())
    df_pop["Auth_norm"] = (df_pop["Authority"] - df_pop["Authority"].min()) / (df_pop["Authority"].max() - df_pop["Authority"].min())

    df_pop["Structural_Popularity"] = w1 * df_pop["PR_norm"] + w2 * df_pop["Auth_norm"]

    top_pop = df_pop["Structural_Popularity"].sort_values(ascending=False).head(10)

    print("\nTop 10 proizvoda prema strukturnoj popularnosti:")
    print(top_pop)

    plt.figure()
    top_pop.plot(kind = "bar")
    plt.title("Top 10 proizvoda prema strukturnoj popularnosti")
    plt.ylabel("Score")
    plt.show()

    return df_pop


def gini_coefficient(values):
    array = np.array(values)
    array = np.sort(array)
    n = len(array)
    if np.sum(array) == 0:
        return 0
    index = np.arange(1, n + 1)
    return (np.sum((2 * index - n - 1) * array)) / (n * np.sum(array))


def plot_lorenz_curve(values):
    values = np.array(values)
    values = np.sort(values)
    cumulative = np.cumsum(values)
    cumulative = np.insert(cumulative, 0, 0)
    cumulative = cumulative / cumulative[-1]
    x = np.linspace(0, 1, len(cumulative))

    plt.figure()
    plt.plot(x, cumulative, label = "Lorenz kriva")
    plt.plot([0, 1], [0, 1], linestyle = "--", label = "Idealna raspodela")
    plt.title("Lorenz kriva strukturne popularnosti")
    plt.xlabel("Udeo proizvoda")
    plt.ylabel("Kumulativni udeo popularnosti")
    plt.legend()
    plt.show()


def robustness_analysis(G, pr_scores):
    print("\n--- ROBUSNOST MREŽE ---")
    sorted_nodes = sorted(pr_scores.items(), key = lambda x : x[1], reverse = True)
    top_1_percent = int(0.01 * len(sorted_nodes))
    nodes_to_remove = [node for node, _ in sorted_nodes[:top_1_percent]]
    G_removed = G.copy()
    G_removed.remove_nodes_from(nodes_to_remove)

    print("Broj komponenti nakon uklanjanja:", nx.number_weakly_connected_components(G_removed))

    largest_cc = max(nx.weakly_connected_components(G_removed), key = len)
    print ("Veličina najveće komponente: ", len(largest_cc))

def compare_with_random(G):
    print("\n--- POREĐENJE SA RANDOM GRAFOM ---")
    random_graph = nx.gnm_random_graph(
        G.number_of_nodes(),
        G.number_of_edges(),
        directed = True
    )

    #gustina
    print("Gustina originalnog:", nx.density(G))
    print("Gustina random:", nx.density(random_graph))

    #clustering
    C_real = nx.average_clustering(G.to_undirected())
    C_rand = nx.average_clustering(random_graph.to_undirected())
    print("Clustering original:", C_real)
    print("Clustering random:", C_rand)

    #prosečna dužina puta (samo ako je povezani)
    # realni graf
    largest_cc_real = max(nx.weakly_connected_components(G), key=len)
    G_lcc = G.subgraph(largest_cc_real).to_undirected()

# random graf
    largest_cc_rand = max(nx.weakly_connected_components(random_graph), key=len)
    R_lcc = random_graph.subgraph(largest_cc_rand).to_undirected()

    L_real = nx.average_shortest_path_length(G_lcc)
    L_rand = nx.average_shortest_path_length(R_lcc)

    print("Path length original (LCC):", L_real)
    print("Path length random (LCC):", L_rand)

    sigma = (C_real / C_rand) / (L_real / L_rand)
    print("Small-world koeficijent sigma:", sigma)


def scale_free_test(G):    
     print("\n--- SCALE-FREE ANALIZA ---")
     degrees = [d for n, d in G.in_degree() if d > 0]
     plt.figure()
     plt.hist(degrees, bins = 50) 
     plt.xscale("log")
     plt.yscale("log")
     plt.title("Power-law test (log-log)")
     plt.xlabel("Stepen")
     plt.ylabel("Frekvencija")
     plt.show()


def detect_communities(G):
    print("\n--- DETEKCIJA ZAJEDNICA ---")
    communities = greedy_modularity_communities(G.to_undirected())
    print("Broj detektovanih zajednica:", len(communities))

    sizes = [len(c) for c in communities]

    mod_value = modularity(G.to_undirected(), communities)
    print("Vrednost modularnosti:", round(mod_value, 4))

    print("Veličina prvih 5 zajednica", sizes[:5])

    plt.figure()
    plt.hist(sizes, bins=20)
    plt.title("Distribucija veličina zajednica")
    plt.xlabel("Veličina zajednice")
    plt.ylabel("Broj zajednica")
    plt.show()

    return communities

def visualize_graph(G, authorities):
    plt.figure(figsize=(8, 6))
    
    pos = nx.spring_layout(G, k=0.15)
    
    node_colors = [authorities[node] for node in G.nodes()]
    
    nodes = nx.draw_networkx_nodes(
        G,
        pos,
        node_size=50,
        node_color=node_colors,
        cmap=plt.cm.viridis
    )
    
    nx.draw_networkx_edges(G, pos, alpha=0.3)
    
    plt.colorbar(nodes, label="Authority vrednost")
    plt.title("Vizuelizacija grafa (obojeno prema Authority vrednosti)")
    plt.axis("off")
    plt.show()


#GLAVNI TOK
def main():
    G = load_graph("Amazon0302.txt")
    G = create_subgraph(G, 5000)

    structural_analysis(G)
    degree_distribution(G)

    #pageRank sa standardnim dumping faktorom
    pr_scores = run_pagerank(G, alpha = 0.85)

    #test robusnosti damping faktora
    pr_95 = run_pagerank(G, alpha = 0.95)

    df_damping = pd.DataFrame({
        "PR_85": pr_scores,
        "PR_95": pr_95
    })

    print("\nKorelacija PageRank (0.85 vs 0.95):")
    print(df_damping.corr())

    hubs, authorities = run_hits(G)

    authority_values = list(authorities.values())
    hub_values = list(hubs.values())

    gini_auth = gini_coefficient(authority_values)
    gini_hub = gini_coefficient(hub_values)
    print("\n")
    print("Gini authority:", round(gini_auth,4))
    print("Gini hub:", round(gini_hub,4))


    compare_algorithms(pr_scores, authorities)
    df_popularity = compute_structural_popularity(pr_scores, authorities)

    gini = gini_coefficient(df_popularity["Structural_Popularity"])
    print("\nGini koeficijent strukturne popularnosti: ", round(gini, 4))

    plot_lorenz_curve(df_popularity["Structural_Popularity"])

    robustness_analysis(G, pr_scores)

    compare_with_random(G)

    scale_free_test(G)

    communities = detect_communities(G)

    #vizuelzacija manjeg podgrafa 
    top_nodes = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:200]
    nodes = [n for n, d in top_nodes]

    small_G = G.subgraph(nodes).copy()
    visualize_graph(small_G, authorities)

    

if __name__ == "__main__":
    main()
























