import numpy as np
import json
import os


def compute_all_metrics(coverages, recalls, precisions, distances, times,
                        ray_calls, method_name, occlusion_type, params,
                        target_voxels=None, mesh_coordinates=None, max_achievable_coverage=100.0,
                        voxels_seen=None, voxels_total=None, move_successes=None):
    """
    Compute all evaluation metrics from raw per-iteration arrays.
    """
    n = len(coverages)


    # F1-scores from precision and recall
    f1_scores = []
    for r, p in zip(recalls, precisions):
        if p + r > 0:
            f1_scores.append(round(2 * p * r / (p + r), 4))
        else:
            f1_scores.append(0.0)


    # Coverage AUC
    coverage_auc = round(float(np.trapz(coverages, dx=1) / max(n - 1, 1)), 2)


    # Hausdorff and Chamfer distance
    hausdorff_dist = None
    chamfer_dist = None
    if target_voxels is not None and mesh_coordinates is not None:
        if len(target_voxels) > 0 and len(mesh_coordinates) > 0:
            from scipy.spatial import KDTree
            mesh_tree = KDTree(mesh_coordinates)
            voxel_tree = KDTree(target_voxels)
            fwd_dists, _ = mesh_tree.query(target_voxels)
            bwd_dists, _ = voxel_tree.query(mesh_coordinates)

            hausdorff_dist = round(float(max(np.max(fwd_dists), np.max(bwd_dists))), 6)
            chamfer_dist = round(float((np.mean(fwd_dists) + np.mean(bwd_dists)) / 2), 6)

   
   
    # Cov. eff
    final_dist = distances[-1] if distances[-1] > 0 else 0.001
    coverage_efficiency = round(coverages[-1] / final_dist, 2)

   
   
   
   

    # Stagnation count: iterations where coverage didn't increase
    stagnation_count = 0
    for i in range(1, n):
        if abs(coverages[i] - coverages[i - 1]) < 0.01:
            stagnation_count += 1

    # first iteration with coverage > 0.1
    first_detection = n
    for i in range(n):
        if coverages[i] > 0.1:
            first_detection = i
            break

    # viewpoints needed to reach coverage thresholds
    thresholds = [25, 50, 75]
    views_to_threshold = {}
    for thresh in thresholds:
        reached = None
        for i in range(n):
            if coverages[i] >= thresh:
                reached = i
                break
        views_to_threshold[f"views_to_{thresh}pct"] = reached  # None = never reached

    # Views to F1 threshold
    f1_threshold = 0.1  # 10% F1
    views_to_f1 = None
    for i in range(n):
        if f1_scores[i] >= f1_threshold:
            views_to_f1 = i
            break

    # Coverage at key iterations
    key_iters = [0, 3, 6, 9, min(12, n - 1)]
    coverage_at_key = {str(k): round(coverages[min(k, n - 1)], 2) for k in key_iters}


    # Move failures
    if move_successes is not None:
        total_moves = len(move_successes)
        failed_moves = int(sum(1 for s in move_successes if not s))
        move_success_rate = (round(100.0 * (total_moves - failed_moves) / total_moves, 1)
                             if total_moves else None)
    else:
        total_moves = failed_moves = move_success_rate = None


    # Visibility efficiency
    visibility_efficiency = round(coverages[-1] / max_achievable_coverage * 100, 1)


    results = {
        "method": method_name,
        "occlusion": occlusion_type,
        "params": params,
        "num_iters": n - 1,

        # Per-iteration arrays
        "coverages": [round(c, 2) for c in coverages],
        "voxels_seen": [int(v) for v in voxels_seen] if voxels_seen is not None else None,
        "voxels_total": int(voxels_total[-1]) if voxels_total is not None and len(voxels_total) > 0 else None,
        "f1_scores": f1_scores,
        "recalls": [round(r, 4) for r in recalls],
        "precisions": [round(p, 4) for p in precisions],
        "distances": [round(d, 4) for d in distances],
        "times": [round(t, 1) for t in times],
        "ray_tracing_calls": ray_calls,


        "final_coverage": round(coverages[-1], 2),
        "final_f1": f1_scores[-1],
        "final_distance": round(distances[-1], 4),
        "total_time": round(times[-1], 1),
        "total_ray_calls": ray_calls[-1],
        
        "visibility_efficiency": visibility_efficiency,

        "coverage_auc": coverage_auc,
        "hausdorff_distance": hausdorff_dist,
        "chamfer_distance": chamfer_dist,

        "coverage_efficiency": coverage_efficiency,

        # Move reliability
        "total_moves": total_moves,
        "failed_moves": failed_moves,
        "move_success_rate": move_success_rate,
        "move_successes": ([bool(s) for s in move_successes]
                           if move_successes is not None else None),


        "stagnation_count": stagnation_count,
        "first_detection_iter": first_detection,
        "views_to_threshold": views_to_threshold,
        "views_to_f1_threshold": views_to_f1,
        "coverage_at_key_iters": coverage_at_key,
    }
    return results


def detect_occlusion_type():
    """Scenario name from the OCC environment variable ("unknown" if it is not set)."""
    occ = os.environ.get("OCC")
    return occ.lower() if occ else "unknown"


def save_and_print(results, prefix="results", experiment="D"):
    """Print the results table and save the results as JSON."""
    method  = results["method"]
    occ     = results["occlusion"]
    n       = results["num_iters"]

    covs      = results["coverages"]
    f1s       = [v * 100 for v in results["f1_scores"]]
    ray_calls = results["ray_tracing_calls"]
    dists     = results["distances"]
    sigmas    = results.get("sigma_series", None)

    if n <= 5:
        col_indices = list(range(n + 1))
    else:
        step = n // 5
        col_indices = sorted(set([0] + list(range(step, n, step)) + [n]))
        col_indices = col_indices[:7]

    col_w  = 9
    lbl_w  = 42
    sep    = "=" * (lbl_w + col_w * len(col_indices) + 2)
    dash   = "-" * (lbl_w + col_w * len(col_indices) + 2)

    def _header():
        h = f"  {'# Viewpoints':<{lbl_w}}"
        for i in col_indices:
            h += f"{i:>{col_w}}"
        return h

    def _float_row(label, values, fmt=".1f", bold_last=True):
        row = f"  {label:<{lbl_w}}"
        for k, i in enumerate(col_indices):
            v = values[i] if i < len(values) else None
            if v is None:
                row += f"{'  -':>{col_w}}"
            else:
                cell = f"{v:{col_w}{fmt}}"
                # mark the final value with *
                if bold_last and k == len(col_indices) - 1:
                    cell = f"{v:{col_w-1}{fmt}}*"
                row += cell
        return row

    def _int_row(label, values, bold_last=True):
        row = f"  {label:<{lbl_w}}"
        for k, i in enumerate(col_indices):
            v = values[i] if i < len(values) else None
            if v is None:
                row += f"{'  -':>{col_w}}"
            else:
                cell = f"{v:{col_w}d}"
                if bold_last and k == len(col_indices) - 1:
                    cell = f"{v:{col_w-1}d}*"
                row += cell
        return row

    def _dash_row(label):
        return f"  {label:<{lbl_w}}" + f"{'  -':>{col_w}}" * len(col_indices)

    print(f"\n{sep}")
    print(f"  TABLE: {method}  |  Occlusion: {occ}  |  {n} iterations")
    print(f"  (* = final value)")
    print(sep)
    print(_header())
    print(dash)

    # ROI Coverage
    print(_float_row("ROI coverage (%)", covs, fmt=".1f"))
    print(dash)

    # F1
    if experiment == "D":
        print(_float_row("F1-score 3D reconstruction (%)", f1s, fmt=".1f"))
        print(dash)

    # Ray-tracing calls
    print(_int_row("Ray-tracing calls (#)", ray_calls))
    print(dash)

    # Trajectory distance
    print(_float_row("Trajectory distance (m)", dists, fmt=".3f"))
    print(dash)

    # Recall occluded
    occ_recalls = results.get("occluded_recall_series", None)
    if occ_recalls is not None:
        occ_pct = [round(v * 100, 1) for v in occ_recalls]
        print(_float_row("Recall occluded node (%)", occ_pct, fmt=".1f"))
    else:
        print(_dash_row("Recall occluded node (%)"))
    print(dash)
 
    # Sigma
    if sigmas is not None:
        sigmas_cm = [round(s * 100, 2) for s in sigmas]
        print(_float_row("sigma 3D node pos", sigmas_cm, fmt=".2f"))
    else:
        print(_dash_row("sigma 3D node pos"))
 
    print(sep)



    print(f"\n  SUPPORTING METRICS")
    print(dash)
    print(f"  {'Recall (full mesh, %)':<{lbl_w}} {results['recalls'][-1]*100:>{col_w}.1f}")
    print(f"  {'Precision (full mesh, %)':<{lbl_w}} {results['precisions'][-1]*100:>{col_w}.1f}")
    
    ve = results.get('visibility_efficiency', None)
    if ve is not None:
        print(f"  {'Visibility efficiency (%)':<{lbl_w}} {ve:>{col_w}.1f}")

    print(f"  {'Coverage AUC':<{lbl_w}} {results['coverage_auc']:>{col_w}.1f}")
    print(f"  {'Computation time (s)':<{lbl_w}} {results['total_time']:>{col_w}.1f}")
    fm = results.get("failed_moves", None)
    if fm is not None:
        tm = results.get("total_moves", 0)
        msr = results.get("move_success_rate", None)
        rate = f"   ({msr:.1f}% success)" if msr is not None else ""
        print(f"  {'Failed moves / IK failures (#)':<{lbl_w}} "
              f"{fm:>{col_w}d}   of {tm}{rate}")
    if results['hausdorff_distance'] is not None:
        print(f"  {'Hausdorff distance (m)':<{lbl_w}} {results['hausdorff_distance']:>{col_w}.6f}")
        print(f"  {'Chamfer distance (m)':<{lbl_w}} {results['chamfer_distance']:>{col_w}.6f}")
    print(dash)

    # Save JSON
    fname = f"{prefix}_{method.lower().replace('-','_')}_{occ}.json"
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    with open(fname, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved -> {fname}\n")

    return fname
