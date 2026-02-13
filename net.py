#!/usr/bin/env python3

"""
The core for generating network graphs and common graph functions needed for the agent logic.
"""

__author__ = "Jakub Telcer"
__license__ = "GPL"
__version__ = "1.0.0"
__maintainer__ = "Jakub Telcer"
__status__ = "Development"


from collections import deque
import networkx as nx
from settings import seed, gen_tries
import matplotlib.pyplot as plt
import networkx.drawing.nx_pylab
import numpy as np


def generate_lognormal_margin_matrix_int32(N, mu=0.0, sigma=1.0, seed=None, tol=1e-10, max_iters=10000):
    """
    GPT5-mini used in this section

    Generate an N x N nonnegative matrix whose row-sums and column-sums are lognormal random variables
    with given log-mean `mu` and log-stddev `sigma`.
    
    Parameters
    ----------
    N : int
        Matrix dimension.
    mu : float
        Mean of the underlying normal for the lognormal margins (i.e., if Y~N(mu,sigma^2) then margin=exp(Y)).
    sigma : float
        Stddev of the underlying normal for the lognormal margins.
    seed : int or None
        RNG seed for reproducibility.
    tol : float
        Tolerance for convergence of IPF (maximum absolute margin error).
    max_iters : int
        Maximum number of IPF iterations.
    
    Returns
    -------
    X : ndarray, shape (N,N)
        Nonnegative matrix whose row sums and column sums match the generated lognormal margins.
    rows : ndarray, shape (N,)
        Generated row-sum margins (lognormal).
    cols : ndarray, shape (N,)
        Generated column-sum margins (lognormal), rescaled so sum(cols)=sum(rows).
    """
    rng = np.random.default_rng(seed)
    # draw lognormal margins
    rows = rng.lognormal(mean=mu, sigma=sigma, size=N)
    cols = rng.lognormal(mean=mu, sigma=sigma, size=N)
    # make total mass equal
    cols = cols * (rows.sum() / cols.sum())
    
    # initialize positive matrix (avoid zeros)
    X = rng.lognormal(mean=0.0, sigma=1.0, size=(N, N))
    # iterative proportional fitting (IPF / RAS)
    for it in range(max_iters):
        # scale rows
        row_sums = X.sum(axis=1)
        # avoid division by zero
        row_factors = np.where(row_sums == 0, 0.0, rows / row_sums)
        X = (X.T * row_factors).T
        # scale columns
        col_sums = X.sum(axis=0)
        col_factors = np.where(col_sums == 0, 0.0, cols / col_sums)
        X = X * col_factors
        # check convergence
        err = max(np.max(np.abs(X.sum(axis=1) - rows)), np.max(np.abs(X.sum(axis=0) - cols)))
        if err <= tol:
            break
    else:
        # not converged within max_iters; still return current X
        pass
    return np.int32(X) # , rows, cols


def generate_capacities_lognormal_int32(N, mu, sigma, seed=None):
    rng = np.random.default_rng(seed)
    return rng.lognormal(mean=mu, sigma=sigma, size=N)

def capacities_as_geometric_mean_of_populations(graph: nx.Graph, directions, k) -> np.typing.NDArray[np.int32]:
    sizes = np.sum(directions, axis=1)
    capacities = []
    for e in graph.edges:
        capacities.append(np.sqrt(sizes[e[0]] * sizes[e[1]]) / k) # geometric mean scaled by k
    return np.int32(capacities)

def sample_gamma_int32(N, alpha, scale=1.0, seed=None):
    """
    Return a NumPy array of length N sampled from a Gamma distribution.

    Parameters
    ----------
    N : int
        Number of samples to draw.
    alpha : float
        Shape parameter (alpha) > 0.
    scale : float, optional
        Scale parameter (theta) > 0. Default 1.0.
    seed : int or None, optional
        RNG seed for reproducibility.

    Returns
    -------
    samples : ndarray, shape (N,)
        Gamma-distributed random samples.
    """
    rng = np.random.default_rng(seed)
    return np.int32(rng.gamma(shape=alpha, scale=scale, size=N))


def traffic_to_rgb_list(traffic, capacities, clip_ratio=3.0):
    """
    Map traffic/capacity -> RGB.
    - ratio = traffic / capacity (capacity==0 handled)
    - ratio <= 1 -> interpolate from green (ratio small) to black (ratio==1)
    - ratio > 1 -> interpolate from black (ratio==1) to red (ratio >= clip_ratio)
    clip_ratio: ratio at which color is full red.
    """
    # avoid divide-by-zero: if capacity==0 treat ratio as large when traffic>0, else 0
    # capacities = np.asarray(capacities, dtype=float)
    # traffic = np.asarray(traffic, dtype=float)
    ratio = np.zeros_like(traffic, dtype=float)
    nonzero = capacities != 0
    ratio[nonzero] = traffic[nonzero] / capacities[nonzero]
    ratio[~nonzero] = np.where(traffic[~nonzero] > 0, clip_ratio, 0.0)

    # clamp ratio for mapping
    ratio_clamped = np.clip(ratio, 0.0, clip_ratio)

    # prepare arrays
    rgb = np.zeros((len(ratio_clamped), 3), dtype=float)  # floats 0..1

    # For ratio <= 1: map from green to black.
    # Use t = ratio (0 -> bright green, 1 -> black)
    le_mask = ratio_clamped <= 1.0
    t_le = ratio_clamped[le_mask]  # 0..1
    # green (0,1,0) -> black (0,0,0): G component scales by (1-t)
    rgb[le_mask, 0] = 0.0            # R
    rgb[le_mask, 1] = 1.0 - t_le    # G
    rgb[le_mask, 2] = 0.0            # B

    # For ratio > 1: map from black to red.
    # Use t = (ratio - 1) / (clip_ratio - 1) -> 0..1
    gt_mask = ratio_clamped > 1.0
    if clip_ratio > 1.0:
        t_gt = (ratio_clamped[gt_mask] - 1.0) / (clip_ratio - 1.0)
    else:
        t_gt = np.ones(np.count_nonzero(gt_mask))
    # black (0,0,0) -> red (1,0,0): R component scales by t
    rgb[gt_mask, 0] = t_gt
    rgb[gt_mask, 1] = 0.0
    rgb[gt_mask, 2] = 0.0

    # optional: make very-low-traffic slightly brighter green by applying gamma or min
    # convert to 0..255 ints
    # rgb_255 = (np.clip(rgb, 0.0, 1.0) * 255).astype(int)
    # return [tuple(rgb_255[i]) for i in range(len(rgb_255))]

    return np.clip(rgb, 0.0, 1.0) # return as floats 0..1 for matplotlib

class RoadNetwork:

    def __init__(self, n_nodes, k_neightbours, p_probability, population_mean, population_sigma, distance_scale, distance_alpha):
        
        global seed, gen_tries
        while True:
            self.g = nx.connected_watts_strogatz_graph(n_nodes, k_neightbours, p_probability, tries=gen_tries, seed=seed)
            if nx.edge_connectivity(self.g) >= 2:
                break
        # print("Connectivity:",nx.edge_connectivity(self.g))
        self.directions = generate_lognormal_margin_matrix_int32(n_nodes, population_mean, population_sigma, seed)
        self.capacities = capacities_as_geometric_mean_of_populations(self.g, self.directions, k=k_neightbours)
        self.lengths = sample_gamma_int32(self.g.number_of_edges(), distance_alpha, distance_scale, seed)
        self.build_edge_index()

        self.edge_agents = [deque() for _ in range(self.g.number_of_edges())]

        self.pos = nx.spring_layout(self.g)
        
        # print(self.directions)
        # print(self.capacities)
        # print(self.lengths)

    def build_edge_index(self):
        """
        Docstring for build_edge_index
        
        :param self: Builds a hashmap pointing edge to its index in the capacities and lengths
        """
        self.edge_index = {}
        i = 0
        for e in self.g.edges:
            self.edge_index[e] = i
            i += 1

    def get_current_traffic_on_edge(self, edge):
        """
        Docstring for get_current_traffic_on_edge
        
        :param self: Returns the number of agents currently on the given edge
        :param edge: The edge to check traffic on
        """
        
        return len(self.edge_agents[self.edge_index[edge]])

    def get_travel_time_on_edge(self, edge):
        """
        Docstring for get_travel_time_on_edge
        
        :param self: Returns the current travel time on the given edge based on its length, capacity and current traffic
        :param edge: The edge to check travel time on
        """

        if edge not in self.edge_index:
            return float('inf')  # or raise an exception, depending on how you want to handle this case
            # raise ValueError(f"Edge {edge} not found in graph.")
        
        traffic = self.get_current_traffic_on_edge(edge)
        capacity = self.capacities[self.edge_index[edge]]
        length = self.lengths[self.edge_index[edge]]
        if traffic <= capacity:
            return length
        else:
            return int(length * (1 + (traffic - capacity) / (capacity + 1))) # linear increase + overhead
        

    def calculate_shortest_path(self):
        """Calculate shortest paths between all pairs of nodes based on current travel times on edges."""
        paths = {}
        path_data = dict(nx.all_pairs_bellman_ford_path(self.g, weight=lambda u, v, d: self.get_travel_time_on_edge((u,v))))

        # for source in path_data:
        #     for length in path_data[source]:
        #         paths[source] = {}
        #         for target in path_data[source][length]:
        #             paths[source][target] = length
        # print(paths)
        # return paths
        return path_data

    def deploy_agent(self, edge, agent):
        """Place an agent on the given edge."""
        if edge not in self.edge_index:
            raise ValueError(f"Edge {edge} not found in graph.")
        self.edge_agents[self.edge_index[edge]].append(agent)

    def update_agent_arrival(self, edge, arrival_time):
        """Update the arrival time of the first agent on the given edge."""
        if edge not in self.edge_index:
            raise ValueError(f"Edge {edge} not found in graph.")
        if not self.edge_agents[self.edge_index[edge]]:
            raise ValueError(f"No agents on edge {edge} to update.")
        agent = self.edge_agents[self.edge_index[edge]][0]  # peek at the first agent
        agent.arrival_time = arrival_time

    def update_all_new_agent_arrival(self, edge, arrival_time):
        """Update the arrival time of all agents on the given edge."""
        if edge not in self.edge_index:
            raise ValueError(f"Edge {edge} not found in graph.")
        for agent in self.edge_agents[self.edge_index[edge]]:
            if agent.arrival_time == None:  # only update agents that haven't been updated yet
                agent.arrival_time = arrival_time

    def remove_random_edge(self):
        """Remove a random edge from the graph."""
        if self.g.number_of_edges() == 0:
            raise ValueError("No edges to remove.")
        edge = list(self.g.edges)[np.random.randint(0, self.g.number_of_edges())]
        self.g.remove_edge(*edge)
        # also need to remove the corresponding capacity and length, and update edge_index
        idx = self.edge_index.pop(edge)
        self.capacities = np.delete(self.capacities, idx)
        self.lengths = np.delete(self.lengths, idx)
        # rebuild edge_index for remaining edges
        self.build_edge_index()

    def draw(self):
        # nx.draw(self.g, self.pos, with_labels=False, node_size=np.sum(self.directions, axis=1)/np.max(np.sum(self.directions, axis=1))*600, node_color='lightblue')

        nx.draw_networkx_nodes(self.g, self.pos, node_size=np.sum(self.directions, axis=1)/np.max(np.sum(self.directions, axis=1))*600, node_color='lightblue')
        
        edge_colors = []
        traffic = np.array([self.get_current_traffic_on_edge(e) for e in self.g.edges])
        edge_colors = traffic_to_rgb_list(traffic, self.capacities)

        nx.draw_networkx_edges(self.g, self.pos, edge_color=edge_colors, width=self.capacities/np.average(self.capacities) * 2)
        # nx.draw_networkx_labels(self.g, self.pos)
        nx.draw_networkx_edge_labels(self.g, self.pos, edge_labels={(u,v): f"{self.get_current_traffic_on_edge((u,v))}/{self.capacities[self.edge_index[(u,v)]]}" for u,v in self.g.edges}, font_color='gray')


if __name__ == "__main__":
    print("Test drawing a random road network")
    plt.figure()
    plt.title("Test drawing a random road network")
    subax1 = plt.subplot(111)
    RoadNetwork(50, 4, 0.1, 5, 1, 100, 2).draw()
    plt.show()