import numpy as np


def client_selection(num_clients, client_selection_frac, client_selection_strategy, other_info=None):
    np.random.seed(other_info)
    if client_selection_strategy == "random":
        num_selected = max(int(client_selection_frac * num_clients), 1)
        selected_clients_set = set(np.random.choice(np.arange(num_clients), num_selected, replace=False))
    if client_selection_strategy == "loss_update":#首先近端项正则，正则化有参考性
        num_selected = max(int(client_selection_frac * num_clients), 1)
    return selected_clients_set
