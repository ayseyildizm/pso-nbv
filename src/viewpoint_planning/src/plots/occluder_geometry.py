OCCLUDERS = {
    "none": [],
}


def _load_pso_scenarios():
    """PSO scenes: read the manifests that MoveIt and the F1 evaluation use
    (written by simulation_environment/make_pso_scenarios.py)."""
    import json
    import os
    env_dir = os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "simulation_environment"))
    for name in ("simple", "complex"):
        path = os.path.join(env_dir, f"pso_occluders_{name}.json")
        if os.path.exists(path):
            with open(path) as f:
                panels = json.load(f).get("panels", [])
            OCCLUDERS[f"pso_{name}"] = [(p["center"], tuple(p["half"])) for p in panels]


_load_pso_scenarios()


def get_occluders(scenario):
    """Return the (center, half_extent) list for a scenario, or [] if unknown."""
    return OCCLUDERS.get(scenario, [])
