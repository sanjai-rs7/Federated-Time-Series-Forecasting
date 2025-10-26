# """
# Aggregation functions.
# """

# import copy
# import math
# from typing import List, Tuple
# from functools import reduce

# import numpy as np

# def _flatten_model(model: List[np.ndarray]) -> np.ndarray:
#     """Flattens a list of numpy arrays into a single 1D array."""
#     return np.concatenate([arr.flatten() for arr in model])

# def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
#     """Computes cosine similarity between two 1D vectors."""
#     dot_product = np.dot(vec1, vec2)
#     norm_prod = np.linalg.norm(vec1) * np.linalg.norm(vec2)
#     if norm_prod == 0:
#         return 0.0
#     return dot_product / norm_prod

# def simple_aggregate(results: List[Tuple[List[np.ndarray], int]]) -> np.ndarray:
#     weights = [[layer for layer in weights] for weights, _ in results]
#     weights_prime: np.ndarray = [reduce(np.add, layer_updates) / len(weights) for layer_updates in zip(*weights)]
#     return weights_prime

# def median_aggregate(results: List[Tuple[List[np.ndarray], int]]) -> np.ndarray:
#     weights = [[layer for layer in weights] for weights, _ in results]
#     weights_prime: np.ndarray = [np.median(layer_updates, axis=0) for layer_updates in zip(*weights)]
#     return weights_prime

# def fedavg_aggregate(results: List[Tuple[List[np.ndarray], int]]) -> np.ndarray:
#     if not results: return []
#     num_examples_total = sum([num_examples for _, num_examples in results])
#     if num_examples_total == 0: return [np.zeros_like(w) for w in results[0][0]]
#     weighted_weights = [[layer * num_examples for layer in weights] for weights, num_examples in results]
#     weights_prime: np.ndarray = [reduce(np.add, layer_updates) / num_examples_total for layer_updates in zip(*weighted_weights)]
#     return weights_prime


# def fednova_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], rho: float = 0.) -> List[np.ndarray]:
#     num_examples = [num_examples for _, num_examples in results]
#     num_examples_total = sum(num_examples)
#     weights = [[layer for layer in weights] for weights, _ in results]
#     taus = copy.deepcopy(num_examples)
#     if rho == 0:
#         alphas = taus
#     else:
#         alphas = [t - rho * (1 - math.pow(rho, t)) / (1 - rho) / (1 - rho) for t in taus]
#     diffs = copy.deepcopy(weights)
#     for i in range(len(weights)):
#         for j in range(len(weights[i])):
#             diffs[i][j] = (previous_model[j] - weights[i][j]) / alphas[i]
#     d_total_round = [np.zeros_like(layer) for layer in previous_model]
#     for i in range(len(diffs)):
#         for j in range(len(diffs[i])):
#             d_total_round[j] += diffs[i][j] * num_examples[i] / num_examples_total
#     coeff = sum(alpha * num / num_examples_total for alpha, num in zip(alphas, num_examples))
#     weights_prime: List[np.ndarray] = [prev - coeff * d for prev, d in zip(previous_model, d_total_round)]
#     return weights_prime


# def fedadagrad_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray],
#                          m_t: List[np.ndarray] = None, v_t: List[np.ndarray] = None,
#                          beta_1: float = 0., eta: float = 0.1,
#                          tau: float = 1e-2) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
#     """Computed weighted average according to FedAdagrad."""
#     fedavg_aggregated = fedavg_aggregate(results)

#     delta_t: List[np.ndarray] = [
#         x - y for x, y in zip(fedavg_aggregated, previous_model)
#     ]

#     if not m_t:
#         m_t = [np.zeros_like(x) for x in delta_t]
#     m_t = [np.multiply(beta_1, x) + (1 - beta_1) * y for x, y in zip(m_t, delta_t)]

#     if not v_t:
#         v_t = [np.zeros_like(x) for x in delta_t]
#     v_t = [x + np.multiply(y, y) for x, y in zip(v_t, delta_t)]

#     new_weights = [
#         x + eta * y / (np.sqrt(z) + tau)
#         for x, y, z in zip(previous_model, m_t, v_t)
#     ]
#     return new_weights, m_t, v_t


# def fedyogi_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray],
#                       m_t: List[np.ndarray] = None, v_t: List[np.ndarray] = None,
#                       beta_1: float = 0.9, beta_2: float = 0.99,
#                       eta: float = 0.01,
#                       tau: float = 1e-3) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
#     """Compute weighted average according to FedYogi."""
#     fedavg_aggregated = fedavg_aggregate(results)

#     delta_t: List[np.ndarray] = [
#         x - y for x, y in zip(fedavg_aggregated, previous_model)
#     ]

#     if not m_t:
#         m_t = [np.zeros_like(x) for x in delta_t]
#     m_t = [np.multiply(beta_1, x) + (1 - beta_1) * y for x, y in zip(m_t, delta_t)]

#     if not v_t:
#         v_t = [np.zeros_like(x) for x in delta_t]
#     v_t = [x - (1.0 - beta_2) * np.multiply(y, y) * np.sign(x - np.multiply(y, y))
#            for x, y in zip(v_t, delta_t)]

#     new_weights = [
#         x + eta * y / (np.sqrt(z) + tau)
#         for x, y, z in zip(previous_model, m_t, v_t)
#     ]
#     return new_weights, m_t, v_t


# def fedadam_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray],
#                       m_t: List[np.ndarray] = None, v_t: List[np.ndarray] = None,
#                       beta_1: float = 0.9, beta_2: float = 0.99,
#                       eta: float = 0.01,
#                       tau: float = 1e-3) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
#     """Compute weighted average according to FedAdam."""
#     fedavg_aggregated = fedavg_aggregate(results)

#     delta_t: List[np.ndarray] = [
#         x - y for x, y in zip(fedavg_aggregated, previous_model)
#     ]

#     if not m_t:
#         m_t = [np.zeros_like(x) for x in delta_t]
#     m_t = [np.multiply(beta_1, x) + (1 - beta_1) * y for x, y in zip(m_t, delta_t)]

#     if not v_t:
#         v_t = [np.zeros_like(x) for x in delta_t]
#     v_t = [beta_2 * x + (1 - beta_2) * np.multiply(y, y)
#            for x, y in zip(v_t, delta_t)]

#     new_weights = [
#         x + eta * y / (np.sqrt(z) + tau)
#         for x, y, z in zip(previous_model, m_t, v_t)
#     ]
#     return new_weights, m_t, v_t


# def fedavgm_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray],
#                       server_momentum: float = 0., momentum_vector: List[np.ndarray] = None,
#                       server_lr: float = 1.) -> Tuple[List[np.ndarray], List[np.ndarray]]:
#     """Compute weighted average according to FedAvgM."""
#     fedavg_aggregated = fedavg_aggregate(results)

#     pseudo_gradient: List[np.ndarray] = [
#         x - y for x, y in zip(previous_model, fedavg_aggregated)
#     ]
#     if server_momentum > 0.0:   
#         if momentum_vector is not None:
#             momentum_vector = [
#                 server_momentum * x + y
#                 for x, y in zip(momentum_vector, pseudo_gradient)
#             ]
#         else:
#             momentum_vector = pseudo_gradient
#         pseudo_gradient = copy.deepcopy(momentum_vector)

#     new_weights = [
#         x - server_lr * y
#         for x, y in zip(previous_model, pseudo_gradient)
#     ]

#     return new_weights, pseudo_gradient


# def fedinertia_aggregate(results: List[Tuple[List[np.ndarray], int]], 
#                          previous_model: List[np.ndarray],
#                          m_t: List[np.ndarray], v_t: List[np.ndarray],
#                          t: int,
#                          beta_1: float = 0.9, beta_2: float = 0.999,
#                          eta: float = 0.01, tau: float = 1e-3
#                          ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
#     """
#     Applies an Adam-like update on the server's pseudo-gradient.
    
#     Args:
#         m_t, v_t: First and second moment vectors from the previous round.
#         t: The current round number (starting from 1).
#     """
#     # 1. Calculate pseudo-gradient
#     fedavg_aggregated = fedavg_aggregate(results)
#     pseudo_gradient = [
#         prev_layer - avg_layer 
#         for prev_layer, avg_layer in zip(previous_model, fedavg_aggregated)
#     ]

#     # Initialize moments if first round
#     if m_t is None:
#         m_t = [np.zeros_like(g) for g in pseudo_gradient]
#     if v_t is None:
#         v_t = [np.zeros_like(g) for g in pseudo_gradient]

#     # 2. Update moments
#     m_t_new = [beta_1 * m + (1 - beta_1) * g for m, g in zip(m_t, pseudo_gradient)]
#     v_t_new = [beta_2 * v + (1 - beta_2) * np.square(g) for v, g in zip(v_t, pseudo_gradient)]

#     # 3. Bias correction
#     m_hat = [m / (1 - beta_1**t) for m in m_t_new]
#     v_hat = [v / (1 - beta_2**t) for v in v_t_new]

#     # 4. Apply final update
#     new_weights = [
#         prev_layer - eta * m / (np.sqrt(v) + tau)
#         for prev_layer, m, v in zip(previous_model, m_hat, v_hat)
#     ]

#     return new_weights, m_t_new, v_t_new


# def fedstaleness_aggregate(results_with_staleness: List[Tuple[List[np.ndarray], int, int]],
#                            alpha: float = 0.9) -> List[np.ndarray]:
#     """
#     Computes a weighted average, where weights are a product of data size
#     and a staleness decay factor.
    
#     Args:
#         results_with_staleness: A list of tuples, where each tuple is
#                                 (model_weights, num_examples, staleness).
#                                 staleness=0 means a fresh model.
#         alpha: The decay rate for staleness (e.g., 0.9).
#     """
#     if not results_with_staleness:
#         return []

#     num_examples_total = sum([num_examples for _, num_examples, _ in results_with_staleness])
    
#     # Calculate combined weights with staleness decay
#     combined_weights = []
#     total_combined_weight = 0.0
#     for _, num_examples, staleness in results_with_staleness:
#         fedavg_weight = num_examples / num_examples_total
#         staleness_decay = alpha ** staleness
#         combined_weight = fedavg_weight * staleness_decay
#         combined_weights.append(combined_weight)
#         total_combined_weight += combined_weight

#     # Normalize the combined weights
#     if total_combined_weight == 0:
#         normalized_weights = [1.0 / len(results_with_staleness)] * len(results_with_staleness)
#     else:
#         normalized_weights = [w / total_combined_weight for w in combined_weights]

#     # Apply the weights to the models
#     weighted_models = [
#         [layer * norm_w for layer in weights] 
#         for (weights, _, _), norm_w in zip(results_with_staleness, normalized_weights)
#     ]

#     # Compute the final aggregated model
#     aggregated_model = [
#         reduce(np.add, layer_updates)
#         for layer_updates in zip(*weighted_models)
#     ]
    
#     return aggregated_model


# import numpy as np
# from functools import reduce

# def fedagreement_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray]) -> List[np.ndarray]:
#     if not results: return previous_model
#     local_updates = [([w - pw for w, pw in zip(weights, previous_model)], num_examples) for weights, num_examples in results]
#     num_examples_total = sum(num for _, num in local_updates)
#     weighted_deltas = [[layer * num for layer in delta] for delta, num in local_updates]
#     consensus_delta = [reduce(np.add, layer_updates) / num_examples_total for layer_updates in zip(*weighted_deltas)]
#     flat_consensus_delta = _flatten_model(consensus_delta)
#     new_weights = []
#     total_new_weight = 0.0
#     for delta, num_examples in local_updates:
#         agreement_score = max(0, _cosine_similarity(_flatten_model(delta), flat_consensus_delta))
#         combined_weight = (num_examples / num_examples_total) * agreement_score
#         new_weights.append(combined_weight)
#         total_new_weight += combined_weight
#     normalized_weights = [w / total_new_weight for w in new_weights] if total_new_weight > 0 else [1.0 / len(results)] * len(results)
#     final_aggregated_delta = [np.zeros_like(layer) for layer in previous_model]
#     for i, (delta, _) in enumerate(local_updates):
#         for j, layer_delta in enumerate(delta):
#             final_aggregated_delta[j] += layer_delta * normalized_weights[i]
#     new_model = [prev + delta for prev, delta in zip(previous_model, final_aggregated_delta)]
#     return new_model
    
# from sklearn.cluster import KMeans

# def clustered_fednova_aggregate(results: List[Tuple[List[np.ndarray], int]], 
#                                 previous_model: List[np.ndarray],
#                                 num_clusters: int = 2,
#                                 rho: float = 0.) -> Tuple[List[np.ndarray], List[List[np.ndarray]]]:
#     """
#     Clusters client updates and then applies FedNova within each cluster.
    
#     Returns:
#         - A final global model (average of cluster models).
#         - A list of the specialized cluster models.
#     """
#     if len(results) < num_clusters:
#         # Not enough clients to cluster, fall back to standard FedNova
#         return fednova_aggregate(results, previous_model, rho), []

#     # 1. Calculate and flatten local updates for clustering
#     client_updates = []
#     flat_updates = []
#     for weights, num_examples in results:
#         delta = [w - pw for w, pw in zip(weights, previous_model)]
#         client_updates.append((delta, num_examples))
#         flat_updates.append(_flatten_model(delta))
    
#     # 2. Cluster the updates
#     kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
#     cluster_labels = kmeans.fit_predict(np.array(flat_updates))

#     # 3. Perform Intra-Cluster Aggregation with FedNova
#     cluster_models = []
#     for i in range(num_clusters):
#         # Gather clients belonging to the current cluster
#         cluster_client_indices = [idx for idx, label in enumerate(cluster_labels) if label == i]
        
#         if not cluster_client_indices:
#             continue

#         cluster_results = [results[j] for j in cluster_client_indices]
        
#         # Apply FedNova to this cluster
#         cluster_model = fednova_aggregate(cluster_results, previous_model, rho)
#         cluster_models.append(cluster_model)

#     if not cluster_models: # Handle case where clustering fails or yields empty clusters
#         return fednova_aggregate(results, previous_model, rho), []

#     # 4. Global aggregation: average the cluster models
#     final_global_model = [
#         np.mean(np.array(layers), axis=0)
#         for layers in zip(*cluster_models)
#     ]
    
#     return final_global_model, cluster_models

# # --- 2. Add the new aggregation function ---
# def fedadproxdyn_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], mu_base: float = 0.1, gamma: float = 2.0) -> Tuple[List[np.ndarray], float]:
#     if not results: return previous_model, mu_base
#     local_updates = [([w - pw for w, pw in zip(weights, previous_model)], num_examples) for weights, num_examples in results]
#     num_examples_total = sum(num for _, num in local_updates)
#     weighted_deltas = [[layer * num for layer in delta] for delta, num in local_updates]
#     # --- BUG FIX WAS HERE ---
#     consensus_delta = [reduce(np.add, layer_updates) / num_examples_total for layer_updates in zip(*weighted_deltas)]
#     flat_consensus_delta = _flatten_model(consensus_delta)
#     agreement_scores = [_cosine_similarity(_flatten_model(delta), flat_consensus_delta) for delta, _ in local_updates]
#     avg_agreement = np.mean(agreement_scores)
#     mu_next = mu_base * ((1 - avg_agreement) ** gamma)
#     new_global_model = fedavg_aggregate(results)
#     return new_global_model, mu_next

#                            previous_model: List[np.ndarray],
#                            mu_base: float = 0.1,
#                            gamma: float = 2.0
#                            ) -> Tuple[List[np.ndarray], float]:
#     """
#     Performs FedAvg aggregation and dynamically computes the mu for the *next* round
#     based on client update agreement.

#     Returns:
#         - The new global model (from FedAvg).
#         - The new mu value to be used in the next round.
#     """
#     if not results:
#         return previous_model, mu_base

#     # a. Calculate local updates (deltas)
#     local_updates = [
#         ([w - pw for w, pw in zip(weights, previous_model)], num_examples)
#         for weights, num_examples in results
#     ]

#     # b. Calculate the consensus update direction (using FedAvg on deltas)
#     num_examples_total = sum(num for _, num in local_updates)
#     weighted_deltas = [
#         [layer * num for layer in delta] for delta, num in local_updates
#     ]
#     consensus_delta = [
#         reduce(np.add, layer_updates) / num_examples_total
#         # for layer_updates in zip(*[d for d, _ in weighted_deltas])
#         for layer_updates in zip(*weighted_deltas)
#     ]
#     flat_consensus_delta = _flatten_model(consensus_delta)
    
#     # c. Measure the average agreement score
#     agreement_scores = []
#     for delta, _ in local_updates:
#         flat_delta = _flatten_model(delta)
#         score = _cosine_similarity(flat_delta, flat_consensus_delta)
#         agreement_scores.append(score)
    
#     avg_agreement = np.mean(agreement_scores)

#     # d. Update mu for the next round
#     # High agreement (close to 1) -> low mu. Low agreement (close to 0) -> high mu.
#     mu_next = mu_base * ((1 - avg_agreement) ** gamma)

#     # e. Aggregate the model using standard FedAvg
#     new_global_model = fedavg_aggregate(results)

#     return new_global_model, mu_next


"""
Aggregation functions.
"""

import copy
import math
from typing import List, Tuple
from functools import reduce
import numpy as np
from sklearn.cluster import KMeans # Make sure this import is here

# --- Helper Functions ---
def _flatten_model(model: List[np.ndarray]) -> np.ndarray:
    """Flattens a list of numpy arrays into a single 1D array."""
    return np.concatenate([arr.flatten() for arr in model])

def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Computes cosine similarity between two 1D vectors."""
    dot_product = np.dot(vec1, vec2)
    norm_prod = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    if norm_prod == 0:
        return 0.0
    return dot_product / norm_prod

# --- Standard Aggregation Functions ---
def simple_aggregate(results: List[Tuple[List[np.ndarray], int]]) -> np.ndarray:
    weights = [[layer for layer in weights] for weights, _ in results]
    weights_prime: np.ndarray = [reduce(np.add, layer_updates) / len(weights) for layer_updates in zip(*weights)]
    return weights_prime

def median_aggregate(results: List[Tuple[List[np.ndarray], int]]) -> np.ndarray:
    weights = [[layer for layer in weights] for weights, _ in results]
    weights_prime: np.ndarray = [np.median(layer_updates, axis=0) for layer_updates in zip(*weights)]
    return weights_prime

def fedavg_aggregate(results: List[Tuple[List[np.ndarray], int]]) -> np.ndarray:
    if not results: return []
    num_examples_total = sum([num_examples for _, num_examples in results])
    if num_examples_total == 0: return [np.zeros_like(w) for w in results[0][0]]
    weighted_weights = [[layer * num_examples for layer in weights] for weights, num_examples in results]
    weights_prime: np.ndarray = [reduce(np.add, layer_updates) / num_examples_total for layer_updates in zip(*weighted_weights)]
    return weights_prime

# --- Advanced and Novel Aggregation Functions ---
def fednova_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], rho: float = 0.) -> List[np.ndarray]:
    num_examples = [num_examples for _, num_examples in results]
    num_examples_total = sum(num_examples)
    weights = [[layer for layer in weights] for weights, _ in results]
    taus = copy.deepcopy(num_examples)
    if rho == 0:
        alphas = taus
    else:
        alphas = [t - rho * (1 - math.pow(rho, t)) / (1 - rho) / (1 - rho) if t > 0 and rho != 1 else t for t in taus]
    diffs = copy.deepcopy(weights)
    for i in range(len(weights)):
        if alphas[i] == 0: continue
        for j in range(len(weights[i])):
            diffs[i][j] = (previous_model[j] - weights[i][j]) / alphas[i]
    d_total_round = [np.zeros_like(layer) for layer in previous_model]
    for i in range(len(diffs)):
        for j in range(len(diffs[i])):
            d_total_round[j] += diffs[i][j] * num_examples[i] / num_examples_total
    coeff = sum(alpha * num / num_examples_total for alpha, num in zip(alphas, num_examples)) if num_examples_total > 0 else 0
    weights_prime: List[np.ndarray] = [prev - coeff * d for prev, d in zip(previous_model, d_total_round)]
    return weights_prime

def fedadagrad_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], m_t: List[np.ndarray] = None, v_t: List[np.ndarray] = None, beta_1: float = 0., eta: float = 0.1, tau: float = 1e-2) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    fedavg_aggregated = fedavg_aggregate(results)
    delta_t: List[np.ndarray] = [x - y for x, y in zip(fedavg_aggregated, previous_model)]
    if not m_t: m_t = [np.zeros_like(x) for x in delta_t]
    m_t = [np.multiply(beta_1, x) + (1 - beta_1) * y for x, y in zip(m_t, delta_t)]
    if not v_t: v_t = [np.zeros_like(x) for x in delta_t]
    v_t = [x + np.multiply(y, y) for x, y in zip(v_t, delta_t)]
    new_weights = [x + eta * y / (np.sqrt(z) + tau) for x, y, z in zip(previous_model, m_t, v_t)]
    return new_weights, m_t, v_t

def fedyogi_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], m_t: List[np.ndarray] = None, v_t: List[np.ndarray] = None, beta_1: float = 0.9, beta_2: float = 0.99, eta: float = 0.01, tau: float = 1e-3) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    fedavg_aggregated = fedavg_aggregate(results)
    delta_t: List[np.ndarray] = [x - y for x, y in zip(fedavg_aggregated, previous_model)]
    if not m_t: m_t = [np.zeros_like(x) for x in delta_t]
    m_t = [np.multiply(beta_1, x) + (1 - beta_1) * y for x, y in zip(m_t, delta_t)]
    if not v_t: v_t = [np.zeros_like(x) for x in delta_t]
    v_t = [x - (1.0 - beta_2) * np.multiply(y, y) * np.sign(x - np.multiply(y, y)) for x, y in zip(v_t, delta_t)]
    new_weights = [x + eta * y / (np.sqrt(z) + tau) for x, y, z in zip(previous_model, m_t, v_t)]
    return new_weights, m_t, v_t

def fedadam_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], m_t: List[np.ndarray] = None, v_t: List[np.ndarray] = None, beta_1: float = 0.9, beta_2: float = 0.99, eta: float = 0.01, tau: float = 1e-3) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    fedavg_aggregated = fedavg_aggregate(results)
    delta_t: List[np.ndarray] = [x - y for x, y in zip(fedavg_aggregated, previous_model)]
    if not m_t: m_t = [np.zeros_like(x) for x in delta_t]
    m_t = [np.multiply(beta_1, x) + (1 - beta_1) * y for x, y in zip(m_t, delta_t)]
    if not v_t: v_t = [np.zeros_like(x) for x in delta_t]
    v_t = [beta_2 * x + (1 - beta_2) * np.multiply(y, y) for x, y in zip(v_t, delta_t)]
    new_weights = [x + eta * y / (np.sqrt(z) + tau) for x, y, z in zip(previous_model, m_t, v_t)]
    return new_weights, m_t, v_t

def fedavgm_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], server_momentum: float = 0., momentum_vector: List[np.ndarray] = None, server_lr: float = 1.) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    fedavg_aggregated = fedavg_aggregate(results)
    pseudo_gradient: List[np.ndarray] = [x - y for x, y in zip(previous_model, fedavg_aggregated)]
    if server_momentum > 0.0:
        if momentum_vector is not None:
            momentum_vector = [server_momentum * x + y for x, y in zip(momentum_vector, pseudo_gradient)]
        else:
            momentum_vector = pseudo_gradient
        pseudo_gradient = copy.deepcopy(momentum_vector)
    new_weights = [x - server_lr * y for x, y in zip(previous_model, pseudo_gradient)]
    return new_weights, pseudo_gradient

def fedinertia_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], m_t: List[np.ndarray], v_t: List[np.ndarray], t: int, beta_1: float = 0.9, beta_2: float = 0.999, eta: float = 0.01, tau: float = 1e-3) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    fedavg_aggregated = fedavg_aggregate(results)
    pseudo_gradient = [prev_layer - avg_layer for prev_layer, avg_layer in zip(previous_model, fedavg_aggregated)]
    if m_t is None: m_t = [np.zeros_like(g) for g in pseudo_gradient]
    if v_t is None: v_t = [np.zeros_like(g) for g in pseudo_gradient]
    m_t_new = [beta_1 * m + (1 - beta_1) * g for m, g in zip(m_t, pseudo_gradient)]
    v_t_new = [beta_2 * v + (1 - beta_2) * np.square(g) for v, g in zip(v_t, pseudo_gradient)]
    m_hat = [m / (1 - beta_1**t) for m in m_t_new]
    v_hat = [v / (1 - beta_2**t) for v in v_t_new]
    new_weights = [prev_layer - eta * m / (np.sqrt(v) + tau) for prev_layer, m, v in zip(previous_model, m_hat, v_hat)]
    return new_weights, m_t_new, v_t_new

def fedstaleness_aggregate(results_with_staleness: List[Tuple[List[np.ndarray], int, int]], alpha: float = 0.9) -> List[np.ndarray]:
    if not results_with_staleness: return []
    num_examples_total = sum([num_examples for _, num_examples, _ in results_with_staleness])
    if num_examples_total == 0: return [np.zeros_like(w) for w in results_with_staleness[0][0]]
    combined_weights = []
    total_combined_weight = 0.0
    for _, num_examples, staleness in results_with_staleness:
        fedavg_weight = num_examples / num_examples_total
        staleness_decay = alpha ** staleness
        combined_weight = fedavg_weight * staleness_decay
        combined_weights.append(combined_weight)
        total_combined_weight += combined_weight
    normalized_weights = [w / total_combined_weight for w in combined_weights] if total_combined_weight > 0 else [1.0 / len(results_with_staleness)] * len(results_with_staleness)
    weighted_models = [[layer * norm_w for layer in weights] for (weights, _, _), norm_w in zip(results_with_staleness, normalized_weights)]
    aggregated_model = [reduce(np.add, layer_updates) for layer_updates in zip(*weighted_models)]
    return aggregated_model

def fedagreement_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray]) -> List[np.ndarray]:
    if not results: return previous_model
    local_updates = [([w - pw for w, pw in zip(weights, previous_model)], num_examples) for weights, num_examples in results]
    num_examples_total = sum(num for _, num in local_updates)
    if num_examples_total == 0: return previous_model
    weighted_deltas = [[layer * num for layer in delta] for delta, num in local_updates]
    consensus_delta = [reduce(np.add, layer_updates) / num_examples_total for layer_updates in zip(*weighted_deltas)]
    flat_consensus_delta = _flatten_model(consensus_delta)
    new_weights = []
    total_new_weight = 0.0
    for delta, num_examples in local_updates:
        agreement_score = max(0, _cosine_similarity(_flatten_model(delta), flat_consensus_delta))
        combined_weight = (num_examples / num_examples_total) * agreement_score
        new_weights.append(combined_weight)
        total_new_weight += combined_weight
    normalized_weights = [w / total_new_weight for w in new_weights] if total_new_weight > 0 else [1.0 / len(results)] * len(results)
    final_aggregated_delta = [np.zeros_like(layer) for layer in previous_model]
    for i, (delta, _) in enumerate(local_updates):
        for j, layer_delta in enumerate(delta):
            final_aggregated_delta[j] += layer_delta * normalized_weights[i]
    new_model = [prev + delta for prev, delta in zip(previous_model, final_aggregated_delta)]
    return new_model
    
def clustered_fednova_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], num_clusters: int = 2, rho: float = 0.) -> Tuple[List[np.ndarray], List[List[np.ndarray]]]:
    if len(results) < num_clusters:
        return fednova_aggregate(results, previous_model, rho), []
    client_updates = []
    flat_updates = []
    for weights, num_examples in results:
        delta = [w - pw for w, pw in zip(weights, previous_model)]
        client_updates.append((delta, num_examples))
        flat_updates.append(_flatten_model(delta))
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init='auto')
    cluster_labels = kmeans.fit_predict(np.array(flat_updates))
    cluster_models = []
    for i in range(num_clusters):
        cluster_client_indices = [idx for idx, label in enumerate(cluster_labels) if label == i]
        if not cluster_client_indices: continue
        cluster_results = [results[j] for j in cluster_client_indices]
        cluster_model = fednova_aggregate(cluster_results, previous_model, rho)
        cluster_models.append(cluster_model)
    if not cluster_models:
        return fednova_aggregate(results, previous_model, rho), []
    final_global_model = [np.mean(np.array(layers), axis=0) for layers in zip(*cluster_models)]
    return final_global_model, cluster_models

def fedadproxdyn_aggregate(results: List[Tuple[List[np.ndarray], int]], previous_model: List[np.ndarray], mu_base: float = 0.1, gamma: float = 2.0) -> Tuple[List[np.ndarray], float]:
    if not results: return previous_model, mu_base
    local_updates = [([w - pw for w, pw in zip(weights, previous_model)], num_examples) for weights, num_examples in results]
    num_examples_total = sum(num for _, num in local_updates)
    if num_examples_total == 0: return previous_model, mu_base
    weighted_deltas = [[layer * num for layer in delta] for delta, num in local_updates]
    consensus_delta = [reduce(np.add, layer_updates) / num_examples_total for layer_updates in zip(*weighted_deltas)]
    flat_consensus_delta = _flatten_model(consensus_delta)
    agreement_scores = [_cosine_similarity(_flatten_model(delta), flat_consensus_delta) for delta, _ in local_updates]
    avg_agreement = np.mean(agreement_scores)
    mu_next = mu_base * ((1 - avg_agreement) ** gamma)
    new_global_model = fedavg_aggregate(results)
    return new_global_model, mu_next