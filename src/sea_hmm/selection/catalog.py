from copy import deepcopy
from pathlib import Path

import torch

from ..config import _read_experiment, _read_yaml
from ..hmm._process import _stationary_distribution


GROUPS = ("anchored-discrete", "anchored-continuous", "static-discrete", "static-continuous")


def noisy_head(size: int) -> list[list[float]]:
    return [[0.85 if i == j else 0.15 / (size - 1) for j in range(size)] for i in range(size)]


def _mess3(sharpness, switching):
    return {
        "type": "discrete", "num_states": 3,
        "transition_probs": [[1 - 2 * switching if i == j else switching for j in range(3)] for i in range(3)],
        "emissions": [[sharpness if i == j else (1 - sharpness) / 2 for j in range(3)] for i in range(3)],
    }


def _cpg_components(base):
    transition = torch.tensor(base["transition_probs"], dtype=torch.float64)
    transition /= transition.sum(dim=1, keepdim=True)
    stationary = _stationary_distribution(transition)
    flows = stationary[:, None] * transition
    # Balance the perturbation in stationary flow space, retaining every state marginal.
    cycle = torch.zeros_like(flows)
    cycle[5, 6] = cycle[4, 4] = 1
    cycle[5, 4] = cycle[4, 6] = -1
    step = float(flows[cycle != 0].min()) / 2
    return [
        {**base, "name": f"CpG island variant {direction:+d}", "initial_probs": stationary.tolist(),
         "transition_probs": ((flows + direction * step * cycle) / stationary[:, None]).tolist()}
        for direction in (-1, 0, 1)
    ]


def _gaussian(offset, stay):
    return {
        "type": "continuous", "num_states": 2,
        "transition_probs": [[stay, 1 - stay], [1 - stay, stay]],
        "emissions": {"means": [[-1, offset], [1, offset]], "stds": [[1, 1], [1, 1]]},
    }


def _static(components):
    size = len(components)
    return {"type": "static", "components": components, "prior": [1 / size] * size,
            "target_probs": noisy_head(size)}


def load_catalog(path: Path, profile: str):
    spec = _read_yaml(path)
    base = path.parent
    mess3 = [_mess3(*pair) for pair in spec["mess3_parameters"]]
    cpg_base = _read_yaml(base / spec["cpg"])
    cpg = _cpg_components(cpg_base)
    padded = deepcopy(mess3[0])
    padded["emissions"] = [row + [0] for row in padded["emissions"]]
    candidates = {
        "a-mess3": _read_experiment(base / spec["anchored"]["mess3"]),
        "a-cpg": {"type": "anchored", "hmm": cpg_base, "target_probs": noisy_head(cpg_base["num_states"])},
        "a-gaussian": _read_experiment(base / spec["anchored"]["gaussian"]),
        "b1-mess3": _static(mess3),
        "b2-cpg": _static(cpg),
        "b3-cross-topology": _static([padded, cpg[0], cpg[-1]]),
        "b5-dynamics": _static([_gaussian(0, stay) for stay in spec["gaussian_stickiness"]]),
    }
    for separation in spec["gaussian_separations"]:
        candidates[f"b4-separation-{separation:g}"] = _static(
            [_gaussian(offset, 0.95) for offset in (-separation, 0, separation)]
        )
    if profile == "smoke":
        candidates = {name: candidates[name] for name in ("a-mess3", "a-gaussian", "b1-mess3", "b5-dynamics")}
    for candidate in candidates.values():
        candidate.pop("anchor", None)
    return spec[profile], candidates


def group_for(spec):
    process = spec["hmm"] if spec["type"] == "anchored" else spec["components"][0]
    return f"{spec['type']}-{process['type']}"
