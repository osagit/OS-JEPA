"""OS-JEPA : modèle du monde JEPA compact + graphe de sous-buts (S2) + réflexes ACS2 figés (S1).

Port propre et reproductible du code de l'expérience E12 (voir experiments/E12_spatial_minigrid/).
"""

import os
import random

import numpy as np
import torch


def get_device(name=None):
    """CPU par défaut : réseaux minuscules, et calcul déterministe (MPS ne l'est pas)."""
    name = name or os.environ.get("OSJEPA_DEVICE", "cpu")
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


DEVICE = get_device()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
