# import sys
# from pathlib import Path

# parent = Path(__file__).resolve().parents[4]
# if parent not in sys.path:
#     sys.path.insert(0, str(parent))

# from typing import Tuple, List
# import numpy as np

# # --- 1. Import all the new aggregation functions ---
# from ml.fl.server.aggregation.aggregate import (
#     fedavg_aggregate, median_aggregate, fednova_aggregate,
#     fedadagrad_aggregate, simple_aggregate, fedyogi_aggregate, 
#     fedadam_aggregate, fedavgm_aggregate,
#     fedagreement_aggregate, fedstaleness_aggregate, 
#     fedinertia_aggregate, clustered_fednova_aggregate
# )


# class Aggregator:
#     def __init__(self, aggregation_alg, params):
#         self.alg = aggregation_alg
#         if params is Non    e:
#             params = get_params(aggregation_alg)
#         self.params = params
        
#         # State for adaptive algorithms
#         self.v_t = None
#         self.m_t = None
#         self.momentum_vector = None
#         self.round_t = 0 # for Fed-Inertia bias correction

#     def __repr__(self):
#         # ... (previous algorithms are unchanged) ...
#         if self.alg == "fedavg":
#             rep = f"FedAvg()"
#         elif self.alg == "avg":
#             rep = f"SimpleAvg()"
#         elif self.alg == "medianavg":
#             rep = f"MedianAvg()"
#         elif self.alg == "fedprox":
#             self.mu = self.params["mu"]
#             rep = f"FedProx(mu={self.mu})"
#         elif self.alg == "fednova":
#             self.rho = self.params["rho"]
#             rep = f"FedNova(rho={self.rho})"
#         elif self.alg == "fedadagrad":
#             self.beta_1 = self.params["beta_1"]
#             self.eta = self.params["eta"]
#             self.tau = self.params["tau"]
#             rep = f"FedAdagrad(beta_1={self.beta_1}, eta={self.eta}, tau={self.tau})"
#         elif self.alg == "fedyogi":
#             self.beta_1 = self.params["beta_1"]
#             self.beta_2 = self.params["beta_2"]
#             self.eta = self.params["eta"]
#             self.tau = self.params["tau"]
#             rep = f"FedYogi(beta_1={self.beta_1}, beta_2={self.beta_2}, eta={self.eta}, tau={self.tau})"
#         elif self.alg == "fedadam":
#             self.beta_1 = self.params["beta_1"]
#             self.beta_2 = self.params["beta_2"]
#             self.eta = self.params["eta"]
#             self.tau = self.params["tau"]
#             rep = f"FedAdam(beta_1={self.beta_1}, beta_2={self.beta_2}, eta={self.eta}, tau={self.tau})"
#         elif self.alg == "fedavgm":
#             self.server_momentum = self.params["server_momentum"]
#             self.server_lr = self.params["server_lr"]
#             rep = f"FedAvgM(server_momentum={self.server_momentum}, server_lr={self.server_lr})"
        
#         # --- 2. Add __repr__ for new algorithms ---
#         elif self.alg == "fedagreement":
#             rep = f"FedAgreement()"
#         elif self.alg == "fedstaleness":
#             self.alpha = self.params["alpha"]
#             rep = f"FedStaleness(alpha={self.alpha})"
#         elif self.alg == "fedinertia":
#             self.beta_1 = self.params["beta_1"]
#             self.beta_2 = self.params["beta_2"]
#             self.eta = self.params["eta"]
#             self.tau = self.params["tau"]
#             rep = f"FedInertia(beta_1={self.beta_1}, beta_2={self.beta_2}, eta={self.eta}, tau={self.tau})"
#         elif self.alg == "clusteredfednova":
#             self.num_clusters = self.params["num_clusters"]
#             self.rho = self.params["rho"]
#             rep = f"ClusteredFedNova(num_clusters={self.num_clusters}, rho={self.rho})"
#         else:
#             print("hey, broooo!")
#             # raise NotImplementedError
#         return rep

#     def aggregate(self, local_weights: List[Tuple[List[np.ndarray], int]],
#                   current_model: List[np.ndarray]) -> List[np.ndarray]:
        
#         self.round_t += 1 # Increment round counter for stateful algorithms
#         aggregated = []
        
#         # ... (previous algorithms are unchanged) ...
#         if self.alg == "fedavg" or self.alg == "fedprox":
#             aggregated = fedavg_aggregate(local_weights)
#         elif self.alg == "avg":
#             aggregated = simple_aggregate(local_weights)
#         elif self.alg == "medianavg":
#             aggregated = median_aggregate(local_weights)
#         elif self.alg == "fednova":
#             aggregated = fednova_aggregate(local_weights, current_model, rho=self.rho)
#         elif self.alg == "fedadagrad":
#             aggregated, m_t, v_t = fedadagrad_aggregate(local_weights, current_model,
#                                                         m_t=self.m_t, v_t=self.v_t, beta_1=self.beta_1,
#                                                         eta=self.eta, tau=self.tau)
#             self.m_t = m_t
#             self.v_t = v_t
#         elif self.alg == "fedyogi":
#             aggregated, m_t, v_t = fedyogi_aggregate(local_weights, current_model,
#                                                      m_t=self.m_t, v_t=self.v_t,
#                                                      beta_1=self.beta_1, beta_2=self.beta_2,
#                                                      eta=self.eta, tau=self.tau)
#             self.m_t = m_t
#             self.v_t = v_t
#         elif self.alg == "fedadam":
#             aggregated, m_t, v_t = fedadam_aggregate(local_weights, current_model,
#                                                      m_t=self.m_t, v_t=self.v_t,
#                                                      beta_1=self.beta_1, beta_2=self.beta_2,
#                                                      eta=self.eta, tau=self.tau)
#             self.m_t = m_t
#             self.v_t = v_t
#         elif self.alg == "fedavgm":
#             aggregated, momentum_vector = fedavgm_aggregate(local_weights, current_model,
#                                                             server_momentum=self.server_momentum,
#                                                             momentum_vector=self.momentum_vector,
#                                                             server_lr=self.server_lr)
#             self.momentum_vector = momentum_vector
            
#         # --- 3. Add aggregate calls for new algorithms ---
#         elif self.alg == "fedagreement":
#             aggregated = fedagreement_aggregate(local_weights, current_model)
            
#         elif self.alg == "fedstaleness":
#             # IMPORTANT: For this to work, 'local_weights' must be a list of tuples like:
#             # [(weights, num_examples, staleness), ...]
#             # You must modify your server logic to provide this extra staleness info.
#             aggregated = fedstaleness_aggregate(local_weights, alpha=self.alpha)
            
#         elif self.alg == "fedinertia":
#             aggregated, m_t, v_t = fedinertia_aggregate(local_weights, current_model,
#                                                         m_t=self.m_t, v_t=self.v_t, t=self.round_t,
#                                                         beta_1=self.beta_1, beta_2=self.beta_2,
#                                                         eta=self.eta, tau=self.tau)
#             self.m_t = m_t
#             self.v_t = v_t
            
#         elif self.alg == "clusteredfednova":
#             # Note: This returns the global model and a list of cluster-specific models.
#             # For now, we only use the main global model.
#             # This also requires scikit-learn to be installed.
#             aggregated, cluster_models = clustered_fednova_aggregate(local_weights, current_model,
#                                                                     num_clusters=self.num_clusters,
#                                                                     rho=self.rho)

#         return aggregated


# def get_params(alg):
#     # ... (previous algorithms are unchanged) ...
#     if alg == "fedprox":
#         return {"mu": 0.01}
#     elif alg == "fednova":
#         return {"rho": 0.}
#     elif alg == "fedadagrad":
#         return {"beta_1": 0., "eta": 0.1, "tau": 1e-2}
#     elif alg == "fedyogi":
#         return {"beta_1": 0.9, "beta_2": 0.99, "eta": 0.01, "tau": 1e-3}
#     elif alg == "fedadam":
#         return {"beta_1": 0.9, "beta_2": 0.99, "eta": 0.01, "tau": 1e-3}
#     elif alg == "fedavgm":
#         return {"server_momentum": 0., "server_lr": 1.}
        
#     # --- 4. Add default params for new algorithms ---
#     elif alg == "fedagreement":
#         return None # No specific parameters needed
#     elif alg == "fedstaleness":
#         return {"alpha": 0.9}
#     elif alg == "fedinertia":
#         return {"beta_1": 0.9, "beta_2": 0.999, "eta": 0.01, "tau": 1e-3}
#     elif alg == "clusteredfednova":
#         return {"num_clusters": 2, "rho": 0.}
#     else:
#         return None 


import sys
from pathlib import Path

parent = Path(__file__).resolve().parents[4]
if parent not in sys.path:
    sys.path.insert(0, str(parent))

from typing import Tuple, List
import numpy as np

# --- Import all aggregation functions ---
from ml.fl.server.aggregation.aggregate import (
    fedavg_aggregate, median_aggregate, fednova_aggregate,
    fedadagrad_aggregate, simple_aggregate, fedyogi_aggregate, 
    fedadam_aggregate, fedavgm_aggregate,
    fedagreement_aggregate, fedstaleness_aggregate, 
    fedinertia_aggregate, clustered_fednova_aggregate,
    fedadproxdyn_aggregate
)


class Aggregator:
    def __init__(self, aggregation_alg, params):
        self.alg = aggregation_alg
        
        if params is None:
            params = get_params(aggregation_alg)
        self.params = params if params is not None else {}
        
        # State for adaptive algorithms
        self.v_t = None
        self.m_t = None
        self.momentum_vector = None
        self.round_t = 0
        
        # Initialize mu_t for FedAdProxDyn
        if self.alg == "fedadproxdyn":
             self.mu_t = self.params.get("mu_base", 0.1)
        else:
             self.mu_t = 0.0

    def __repr__(self):
        rep = ""
        try:
            if self.alg == "fedavg":
                rep = f"FedAvg()"
            elif self.alg == "avg":
                rep = f"SimpleAvg()"
            elif self.alg == "medianavg":
                rep = f"MedianAvg()"
            elif self.alg == "fedprox":
                rep = f"FedProx(mu={self.params['mu']})"
            elif self.alg == "fednova":
                rep = f"FedNova(rho={self.params['rho']})"
            elif self.alg in ["fedadagrad", "fedyogi", "fedadam", "fedinertia"]:
                self.beta_1 = self.params.get("beta_1", 0.9)
                self.beta_2 = self.params.get("beta_2", 0.99)
                self.eta = self.params.get("eta", 0.01)
                self.tau = self.params.get("tau", 1e-3)
                if self.alg == "fedadagrad":
                    rep = f"FedAdagrad(beta_1={self.beta_1}, eta={self.eta}, tau={self.tau})"
                elif self.alg == "fedyogi":
                    rep = f"FedYogi(beta_1={self.beta_1}, beta_2={self.beta_2}, eta={self.eta}, tau={self.tau})"
                elif self.alg == "fedadam":
                    rep = f"FedAdam(beta_1={self.beta_1}, beta_2={self.beta_2}, eta={self.eta}, tau={self.tau})"
                elif self.alg == "fedinertia":
                     rep = f"FedInertia(beta_1={self.beta_1}, beta_2={self.beta_2}, eta={self.eta}, tau={self.tau})"
            elif self.alg == "fedavgm":
                rep = f"FedAvgM(server_momentum={self.params['server_momentum']}, server_lr={self.params['server_lr']})"
            elif self.alg == "fedagreement":
                rep = f"FedAgreement()"
            elif self.alg == "fedstaleness":
                rep = f"FedStaleness(alpha={self.params['alpha']})"
            elif self.alg == "clusteredfednova":
                rep = f"ClusteredFedNova(num_clusters={self.params['num_clusters']}, rho={self.params['rho']})"
            elif self.alg == "fedadproxdyn":
                rep = f"FedAdProxDyn(mu_base={self.params['mu_base']}, gamma={self.params['gamma']})"
            else:
                raise NotImplementedError(f"__repr__ for algorithm '{self.alg}' is not implemented.")
        except KeyError as e:
            raise KeyError(f"Parameter {e} not found for algorithm '{self.alg}'. Please check get_params.") from e
        return rep

    def aggregate(self, local_weights: List[Tuple[List[np.ndarray], int]],
                  current_model: List[np.ndarray]) -> Tuple[List[np.ndarray], dict]:
        
        self.round_t += 1
        aggregated = []
        metadata = {}

        if self.alg == "fedavg" or self.alg == "fedprox":
            aggregated = fedavg_aggregate(local_weights)
        elif self.alg == "avg":
            aggregated = simple_aggregate(local_weights)
        elif self.alg == "medianavg":
            aggregated = median_aggregate(local_weights)
        elif self.alg == "fednova":
            aggregated = fednova_aggregate(local_weights, current_model, rho=self.params.get("rho", 0.))
        elif self.alg in ["fedadagrad", "fedyogi", "fedadam", "fedinertia"]:
            beta_1=self.params.get("beta_1", 0.9)
            beta_2=self.params.get("beta_2", 0.99)
            eta=self.params.get("eta", 0.01)
            tau=self.params.get("tau", 1e-3)
            if self.alg == "fedadagrad":
                aggregated, m_t, v_t = fedadagrad_aggregate(local_weights, current_model, self.m_t, self.v_t, beta_1, eta, tau)
            elif self.alg == "fedyogi":
                aggregated, m_t, v_t = fedyogi_aggregate(local_weights, current_model, self.m_t, self.v_t, beta_1, beta_2, eta, tau)
            elif self.alg == "fedadam":
                aggregated, m_t, v_t = fedadam_aggregate(local_weights, current_model, self.m_t, self.v_t, beta_1, beta_2, eta, tau)
            elif self.alg == "fedinertia":
                 aggregated, m_t, v_t = fedinertia_aggregate(local_weights, current_model, self.m_t, self.v_t, self.round_t, beta_1, beta_2, eta, tau)
            self.m_t, self.v_t = m_t, v_t
        elif self.alg == "fedavgm":
            aggregated, momentum_vector = fedavgm_aggregate(local_weights, current_model, self.params.get("server_momentum", 0.), self.momentum_vector, self.params.get("server_lr", 1.))
            self.momentum_vector = momentum_vector
        elif self.alg == "fedagreement":
            aggregated = fedagreement_aggregate(local_weights, current_model)
        elif self.alg == "fedstaleness":
            aggregated = fedstaleness_aggregate(local_weights, alpha=self.params.get("alpha", 0.9))
        elif self.alg == "clusteredfednova":
            aggregated, _ = clustered_fednova_aggregate(local_weights, current_model, self.params.get("num_clusters", 2), self.params.get("rho", 0.))
        elif self.alg == "fedadproxdyn":
            aggregated, mu_next = fedadproxdyn_aggregate(local_weights, current_model, self.params.get("mu_base", 0.1), self.params.get("gamma", 2.0))
            self.mu_t = mu_next 
            metadata['fedprox_mu'] = self.mu_t
        else:
             raise NotImplementedError(f"Aggregation logic for algorithm '{self.alg}' is not implemented.")

        return aggregated, metadata

def get_params(alg):
    if alg == "fedprox": return {"mu": 0.01}
    elif alg == "fednova": return {"rho": 0.}
    elif alg == "fedadagrad": return {"beta_1": 0., "eta": 0.1, "tau": 1e-2}
    elif alg == "fedyogi": return {"beta_1": 0.9, "beta_2": 0.99, "eta": 0.01, "tau": 1e-3}
    elif alg == "fedadam": return {"beta_1": 0.9, "beta_2": 0.99, "eta": 0.01, "tau": 1e-3}
    elif alg == "fedavgm": return {"server_momentum": 0., "server_lr": 1.}
    elif alg == "fedagreement": return None
    elif alg == "fedstaleness": return {"alpha": 0.9}
    elif alg == "fedinertia": return {"beta_1": 0.9, "beta_2": 0.999, "eta": 0.01, "tau": 1e-3}
    elif alg == "clusteredfednova": return {"num_clusters": 2, "rho": 0.}
    elif alg == "fedadproxdyn": return {"mu_base": 0.1, "gamma": 2.0}
    else: return None