from __future__ import annotations
import argparse
import csv
import json
import random
from collections import Counter
from fractions import Fraction
from bisect import bisect_right
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Dict, Tuple

import networkx as nx
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from csp_solver import GraphColoringCSPSolver, validate_coloring

ROOT = Path(__file__).resolve().parent
DEFAULT_INSTANCES = 15000
BASE_INSTANCES = 10000
MAX_RANDOM_VERTICES = 70
LABELS = ["Easy", "Medium", "Hard", "Very Hard"]
EFFORT_NAMES = ["num_vertices", "backtracks_per_vertex"]
WEIGHTS = np.array([0.5, 0.5])
LEVELS_PER_CLUSTER = 6
TOTAL_LEVELS = len(LABELS) * LEVELS_PER_CLUSTER
SCORE_SCALE = 10**12
MIN_DEGREE_GAP = 0.05
MAX_MEDIUM_VERTICES = 30
MIN_HARD_VERTICES = 31
MAX_HARD_VERTICES = 50
MIN_VERY_HARD_VERTICES = 51
ADVANCED_DEGREE_GAP = 0.075
EFFORT_GAP_FRACTION = 0.70
CALIBRATION_INSTANCES = 5000
FIXED_SCALER_MEAN = np.array([2.8557091331540634, 0.015710908057233918])
FIXED_SCALER_SCALE = np.array([0.4244176719628434, 0.08065376113598909])
FIXED_CENTERS = np.array([[-1.073436230713802, -0.19479448739834518], [0.5849126374026338, -0.18521543871191845], [1.0611420648116703, 7.761785643596523], [1.0231104167626865, 2.8047955376653646]])
FIXED_INERTIA = 2098.3309257395185

def _connect_planted_components(
    graph: nx.Graph,
    planted_colors: Dict[int, int],
    rng: random.Random,
) -> None:

    while graph.number_of_nodes() > 0 and not nx.is_connected(graph):
        components = list(nx.connected_components(graph))

        first = list(components[0])
        rest = list(set().union(*components[1:]))

        legal_bridges = [
            (u, v)
            for u in first
            for v in rest
            if planted_colors[u] != planted_colors[v]
        ]

        if not legal_bridges:
            return

        graph.add_edge(*rng.choice(legal_bridges))


def generate_planted_colorable_graph(
    num_vertices: int,
    num_colors: int,
    target_density: float,
    rng: random.Random,
) -> Tuple[nx.Graph, Dict[int, int]]:

    if num_vertices < 1:
        raise ValueError("num_vertices must be at least 1")
    if num_colors < 1:
        raise ValueError("num_colors must be at least 1")

    graph = nx.Graph()
    graph.add_nodes_from(range(num_vertices))

    color_values = [rng.randrange(num_colors) for _ in range(num_vertices)]

    for color in range(min(num_colors, num_vertices)):
        color_values[color] = color

    rng.shuffle(color_values)

    planted_colors = {
        vertex: color_values[vertex] for vertex in range(num_vertices)
    }

    legal_edges = [
        (u, v)
        for u in range(num_vertices)
        for v in range(u + 1, num_vertices)
        if planted_colors[u] != planted_colors[v]
    ]

    rng.shuffle(legal_edges)

    all_possible_edges = num_vertices * (num_vertices - 1) / 2

    target_edge_count = int(round(target_density * all_possible_edges))
    target_edge_count = min(target_edge_count, len(legal_edges))

    if num_vertices > 1:
        target_edge_count = max(target_edge_count, num_vertices - 1)
        target_edge_count = min(target_edge_count, len(legal_edges))

    graph.add_edges_from(legal_edges[:target_edge_count])

    _connect_planted_components(graph, planted_colors, rng)

    return graph, planted_colors


def generate_random_near_threshold_graph(
    num_vertices: int,
    average_degree: float,
    rng: random.Random,
) -> nx.Graph:

    if num_vertices <= 1:
        graph = nx.Graph()
        graph.add_nodes_from(range(max(num_vertices, 0)))
        return graph

    probability = average_degree / (num_vertices - 1)
    probability = max(0.0, min(1.0, probability))

    seed = rng.randint(0, 2**31 - 1)

    return nx.gnp_random_graph(num_vertices, probability, seed=seed)


def sample_training_candidate(
    rng: random.Random, threshold_probability: float = 0.70,
) -> Tuple[nx.Graph, int, dict]:

    use_threshold_family = threshold_probability == 1.0 or rng.random() < threshold_probability

    if use_threshold_family:
        num_vertices = rng.randint(12, 40)
        num_colors = 3
        average_degree = rng.uniform(2.6, 5.2)
        graph = generate_random_near_threshold_graph(
            num_vertices,
            average_degree,
            rng,
        )
        metadata = {
            "family": "random_threshold",
            "requested_average_degree": average_degree,
        }
        return graph, num_colors, metadata

    num_vertices = rng.randint(6, 24)
    num_colors = rng.choice([3, 3, 4])
    target_density = rng.uniform(0.12, 0.55)
    graph, _ = generate_planted_colorable_graph(
        num_vertices,
        num_colors,
        target_density,
        rng,
    )
    metadata = {
        "family": "planted",
        "requested_density": target_density,
    }
    return graph, num_colors, metadata


FEATURE_NAMES = [
    "num_vertices",
    "num_edges",
    "density",
    "num_colors",
    "avg_degree",
    "max_degree",
    "min_degree",
    "degree_std",
    "avg_clustering",
    "num_triangles",
    "num_components",
    "color_pressure",
    "edge_vertex_ratio",
]


def extract_graph_features(graph: nx.Graph, num_colors: int) -> dict:

    num_vertices = graph.number_of_nodes()

    num_edges = graph.number_of_edges()

    density = nx.density(graph) if num_vertices > 1 else 0.0

    degrees = [degree for _, degree in graph.degree()]

    if degrees:
        avg_degree = mean(degrees)
        max_degree = max(degrees)
        min_degree = min(degrees)
        degree_std = pstdev(degrees) if len(degrees) > 1 else 0.0
    else:
        avg_degree = 0.0
        max_degree = 0
        min_degree = 0
        degree_std = 0.0

    avg_clustering = nx.average_clustering(graph) if num_vertices else 0.0

    num_triangles = sum(nx.triangles(graph).values()) / 3 if num_vertices else 0.0

    num_components = nx.number_connected_components(graph) if num_vertices else 0

    color_pressure = avg_degree / max(num_colors, 1)

    edge_vertex_ratio = num_edges / max(num_vertices, 1)

    return {
        "num_vertices": float(num_vertices),
        "num_edges": float(num_edges),
        "density": float(density),
        "num_colors": float(num_colors),
        "avg_degree": float(avg_degree),
        "max_degree": float(max_degree),
        "min_degree": float(min_degree),
        "degree_std": float(degree_std),
        "avg_clustering": float(avg_clustering),
        "num_triangles": float(num_triangles),
        "num_components": float(num_components),
        "color_pressure": float(color_pressure),
        "edge_vertex_ratio": float(edge_vertex_ratio),
    }


def generate_records(count: int, seed: int, threshold_probability: float = 0.70, sampler=None) -> tuple[list[dict], dict, int]:
    rng = random.Random(seed)
    solver = GraphColoringCSPSolver()
    records = []
    seen = set()
    rejected = Counter()
    for attempt in range(1, max(1000, count * 30) + 1):
        graph, k, metadata = sampler(rng) if sampler is not None else sample_training_candidate(rng, threshold_probability)
        if not nx.is_connected(graph):
            rejected["disconnected"] += 1
            continue
        vertices = sorted(graph.nodes)
        edges = sorted(tuple(sorted(e)) for e in graph.edges)
        fingerprint = (k, tuple(vertices), tuple(edges))
        if fingerprint in seen:
            rejected["duplicate"] += 1
            continue
        solution, metrics = solver.solve(graph, k, max_assignments=200_000,
                                         time_limit_ms=2500)
        if metrics.aborted:
            rejected["aborted"] += 1
            continue
        if solution is None:
            rejected["unsatisfiable"] += 1
            continue
        valid, message = validate_coloring(graph, solution, k)
        if not valid:
            raise RuntimeError(message)
        times = [metrics.time_ms]
        for _ in range(4):
            repeat_solution, repeat_metrics = solver.solve(
                graph, k, max_assignments=200_000, time_limit_ms=2500)
            if repeat_solution is not None and not repeat_metrics.aborted:
                times.append(repeat_metrics.time_ms)
        if len(times) != 5:
            rejected["unstable_timing"] += 1
            continue
        seen.add(fingerprint)
        records.append({
            "graph_id": f"G{len(records)+1:05d}",
            "vertices": vertices, "edges": edges,
            **extract_graph_features(graph, k),
            "num_colors": k,
            "backtracks": metrics.backtracks,
            "assignments": metrics.assignments,
            "time_ms": median(times),
            "recursive_calls": metrics.recursive_calls,
            "generator_family": metadata["family"],
            "solution": {str(v): solution[v] for v in vertices},
        })
        if len(records) % 250 == 0 or len(records) == count:
            print(f"Collected {len(records)}/{count} after {attempt} candidates.", flush=True)
        if len(records) == count:
            return records, dict(rejected), attempt
    raise RuntimeError(f"Collected only {len(records)}/{count} puzzles.")


def generate_base_mix(seed: int = 42) -> tuple[list[dict], dict]:
    initial, rejected, attempts = generate_records(10000, seed, 0.70)
    randoms = [r for r in initial if r["generator_family"] == "random_threshold"]
    planted = [r for r in initial if r["generator_family"] == "planted"][:3000]
    if len(planted) != 3000:
        raise RuntimeError("Not enough planted graphs in initial batch.")
    selected = randoms[:7000] + planted
    def fingerprint(r):
        return (r["num_colors"], tuple(r["vertices"]), tuple(tuple(e) for e in r["edges"]))
    seen = {fingerprint(r) for r in selected}
    deficit = 10000 - len(selected)
    topup_attempts, topup_rejected = 0, {}
    if deficit:
        extra, topup_rejected, topup_attempts = generate_records(deficit + 80, seed + 1, 1.0)
        for r in extra:
            key = fingerprint(r)
            if key not in seen:
                seen.add(key)
                selected.append(r)
                if len(selected) == 10000:
                    break
    if len(selected) != 10000:
        raise RuntimeError("Insufficient distinct puzzles in random-only top-up.")
    for i, r in enumerate(selected, 1):
        r["graph_id"] = f"G{i:05d}"
    return selected, {
        "initial_candidate_attempts": attempts,
        "initial_rejections": rejected,
        "initial_accepted_counts": dict(Counter(r["generator_family"] for r in initial)),
        "topup_candidate_attempts": topup_attempts,
        "topup_rejections": topup_rejected,
        "candidate_attempts": attempts + topup_attempts,
        "generator_counts": dict(Counter(r["generator_family"] for r in selected)),
    }


def generate_exact_mix(seed: int = 42) -> tuple[list[dict], dict]:
    base, report = generate_base_mix(seed)

    def fingerprint(r):
        return (r["num_colors"], tuple(r["vertices"]), tuple(tuple(e) for e in r["edges"]))

    def sample_large(rng):
        n = rng.randint(41, MAX_RANDOM_VERTICES)
        degree = rng.uniform(2.6, 5.2)
        return generate_random_near_threshold_graph(n, degree, rng), 3, {"family": "random_threshold"}

    def sample_planted(rng):
        n = rng.randint(6, 24)
        k = rng.choice([3, 3, 4])
        graph, _ = generate_planted_colorable_graph(n, k, rng.uniform(0.12, 0.55), rng)
        return graph, k, {"family": "planted"}

    seen = {fingerprint(r) for r in base}
    supplemental = []
    supplemental_attempts = 0
    supplemental_rejections = Counter()
    offset = seed-42
    for sampler, start, jobs, batch, required in [(sample_planted,8000,3,520,1500),
                                                    (sample_large,7000,7,500,3500)]:
        accepted = []
        job = 0
        while len(accepted) < required:
            if job >= jobs+10:
                raise RuntimeError("Insufficient unique supplemental instances.")
            rows, rejected, attempts = generate_records(batch, start+offset+job, sampler=sampler)
            supplemental_attempts += attempts
            supplemental_rejections.update(rejected)
            for r in rows:
                key = fingerprint(r)
                if key in seen:
                    continue
                seen.add(key)
                accepted.append(r)
                if len(accepted) == required:
                    break
            job += 1
        supplemental.extend(accepted)
    for i,r in enumerate(supplemental,1):
        r["graph_id"] = f"N{i:05d}"
    records = base+supplemental
    if len(records) != DEFAULT_INSTANCES:
        raise RuntimeError("Incorrect expanded dataset size.")
    report["base_generator_counts"] = report["generator_counts"]
    report["supplemental_candidate_attempts"] = supplemental_attempts
    report["supplemental_rejections"] = dict(supplemental_rejections)
    report["candidate_attempts"] += supplemental_attempts
    report["generator_counts"] = dict(Counter(r["generator_family"] for r in records))
    return records, report


def fit_reference_calibration():
    reference, _, _ = generate_records(CALIBRATION_INSTANCES, 42, 0.60)
    effort = np.array([[r["num_vertices"], r["backtracks"]/r["num_vertices"]] for r in reference])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(np.log1p(effort))
    km = KMeans(n_clusters=4, n_init=20, random_state=42).fit(scaled)
    from itertools import permutations
    order = min(permutations(range(4)),
                key=lambda perm: np.sum((km.cluster_centers_[list(perm)]-FIXED_CENTERS)**2))
    centers = km.cluster_centers_[list(order)]
    return scaler.mean_, scaler.scale_, centers, float(km.inertia_)


def spread_scores(scores, counts, stages=LEVELS_PER_CLUSTER):
    if stages < 2 or len(scores) < stages:
        raise ValueError("Not enough distinct scores for the requested stages.")

    def feasible(gap):
        last, count = scores[0], 1
        for score in scores[1:]:
            if score - last >= gap:
                last, count = score, count + 1
                if count == stages:
                    return True
        return False

    low, high = 0, (scores[-1] - scores[0]) // (stages-1) + 1
    while low + 1 < high:
        mid = (low + high) // 2
        if feasible(mid):
            low = mid
        else:
            high = mid
    if low <= 0:
        raise RuntimeError("Could not find strictly separated scores.")

    n = len(scores)
    dp = [-1] * n
    dp[0] = counts[0]
    history = []
    for stage in range(1, stages):
        nxt, pred = [-1]*n, [-1]*n
        for j in range(1, n):
            if stage == stages-1 and j != n-1:
                continue
            valid = [i for i in range(j)
                     if dp[i] >= 0 and scores[j]-scores[i] >= low]
            if valid:
                i = max(valid, key=lambda i: (dp[i], -i))
                nxt[j], pred[j] = dp[i]+counts[j], i
        history.append(pred)
        dp = nxt
    if dp[-1] < 0:
        raise RuntimeError("Optimal gap could not be reconstructed.")
    chosen = [n-1]
    for pred in reversed(history):
        chosen.append(pred[chosen[-1]])
    return [scores[i] for i in reversed(chosen)], low


def assign_effort_only_levels(records: list[dict], total_levels: int = TOTAL_LEVELS) -> dict:
    if total_levels < 2*len(LABELS) or total_levels % len(LABELS):
        raise ValueError("Use an equal number of stages per cluster.")
    stages = total_levels // len(LABELS)
    groups = {label: {} for label in LABELS}
    for record in records:
        record["level"] = 0
        key = round(float(record["effort_score"])*SCORE_SCALE)
        groups[record["verified_difficulty"]].setdefault(key, []).append(record)

    bands, track_reports = [], {}
    previous_max = None
    previous_gap = None
    for label in LABELS:
        grouped = groups[label]
        scores = sorted(score for score in grouped
                        if previous_max is None or score > previous_max)
        if len(scores) < stages:
            raise RuntimeError(f"Not enough strictly higher distinct scores in {label}.")
        anchors = ([previous_max] if previous_max is not None else []) + scores
        weights = ([0] if previous_max is not None else []) + [len(grouped[x]) for x in scores]
        path, optimal_gap = spread_scores(anchors, weights, stages + int(previous_max is not None))
        if previous_gap is not None and optimal_gap <= previous_gap:
            raise RuntimeError(f"Cannot increase the guaranteed gap in {label} with this bank.")
        chosen = path[-stages:]
        incoming_gap = None if previous_max is None else (chosen[0]-previous_max)/SCORE_SCALE
        previous_max, previous_gap = chosen[-1], optimal_gap
        gaps = [(b-a)/SCORE_SCALE for a,b in zip(chosen, chosen[1:])]
        track_reports[label] = {"minimum_gap": optimal_gap/SCORE_SCALE,
                                "minimum_internal_gap": min(gaps),
                                "maximum_internal_gap": max(gaps), "gaps": gaps,
                                "incoming_gap": incoming_gap,
                                "playable": sum(len(grouped[x]) for x in chosen)}
        for stage, score in enumerate(chosen, 1):
            level = len(bands)+1
            rows = grouped[score]
            for record in rows:
                record["level"] = level
            bands.append({"level": level, "cluster": label, "stage": stage,
                          "count": len(rows), "distinct_scores": 1,
                          "min_score": score/SCORE_SCALE, "max_score": score/SCORE_SCALE,
                          "mean_backtracks": mean(float(r["backtracks"]) for r in rows),
                          "cluster_counts": {label: len(rows)}})
    if any(b["min_score"] <= a["max_score"] for a,b in zip(bands,bands[1:])):
        raise RuntimeError("Global stage ordering failed.")
    return {"level_bands": bands, "pool_counts": dict(Counter(r["level"] for r in records)),
            "unassigned_graphs": sum(r["level"] == 0 for r in records),
            "levels_per_cluster": stages,
            "gap_scope": "maximize the minimum gap including the incoming cluster transition",
            "level_policy": "maximize minimum gap over the incoming transition and internal stages; end at current cluster maximum; require increasing guaranteed gaps",
            "cluster_progression": track_reports,
            "gameplay_levels": f"Level 1–{total_levels} ({stages} per cluster)",
            "very_hard_distinct_scores": len({r["effort_score"] for r in records
                                              if r["verified_difficulty"] == "Very Hard"})}


def assign_base_levels(records: list[dict], total_levels: int = TOTAL_LEVELS) -> dict:
    baseline = assign_effort_only_levels(records, total_levels)
    old_bands = baseline["level_bands"]
    score_gaps = [round((b["min_score"]-a["max_score"])*SCORE_SCALE)
                  for a, b in zip(old_bands, old_bands[1:])]
    fraction_scale = 10**6
    minimum_fraction = round(EFFORT_GAP_FRACTION*fraction_scale)

    def gaps_for_fraction(fraction):
        return [(fraction*gap+fraction_scale-1)//fraction_scale for gap in score_gaps]

    targets = gaps_for_fraction(minimum_fraction)
    stages = total_levels // len(LABELS)
    labels = [label for label in LABELS for _ in range(stages)]
    groups = {label: [] for label in LABELS}
    for r in records:
        r["level"] = 0
        groups[r["verified_difficulty"]].append(
            (round(float(r["effort_score"])*SCORE_SCALE), float(r["avg_degree"]), r["graph_id"]))
    for group in groups.values():
        group.sort()

    def find_sequence(gaps):
        previous = [(point, [point]) for point in groups[labels[0]]]
        for label, gap in zip(labels[1:], gaps):
            index, best, current = 0, None, []
            for point in groups[label]:
                while index < len(previous) and previous[index][0][0] <= point[0]-gap:
                    candidate = previous[index]
                    if best is None or candidate[0][1] < best[0][1]:
                        best = candidate
                    index += 1
                if best is not None and best[0][1] + MIN_DEGREE_GAP <= point[1] + 1e-12:
                    current.append((point, best[1]+[point]))
            if not current:
                return None
            previous = current
        return max(previous, key=lambda item: item[0][0])[1]

    anchors = find_sequence(targets)
    if anchors is None:
        raise RuntimeError("No level sequence satisfies the effort and average-degree gaps.")
    low, high = minimum_fraction, fraction_scale+1
    while low+1 < high:
        mid = (low+high)//2
        candidate = find_sequence(gaps_for_fraction(mid))
        if candidate is None:
            high = mid
        else:
            low, anchors = mid, candidate

    pools = []
    for i, (score, degree, _) in enumerate(anchors):
        low_score = (score+anchors[i-1][0]+targets[i-1]+1)//2 if i else -float("inf")
        high_score = (score+anchors[i+1][0]-targets[i])//2 if i+1 < total_levels else float("inf")
        low_degree = (degree+anchors[i-1][1]+MIN_DEGREE_GAP)/2 if i else -float("inf")
        high_degree = (degree+anchors[i+1][1]-MIN_DEGREE_GAP)/2 if i+1 < total_levels else float("inf")
        pool = {gid for s, d, gid in groups[labels[i]]
                if low_score <= s <= high_score and low_degree-1e-12 <= d <= high_degree+1e-12}
        if not pool:
            raise RuntimeError(f"Empty level pool: {i+1}")
        pools.append(pool)

    by_id = {r["graph_id"]: r for r in records}

    def score_for(gid):
        return round(float(by_id[gid]["effort_score"])*SCORE_SCALE)

    original_pool_gaps = [min(map(score_for, b))-max(map(score_for, a))
                          for a,b in zip(pools,pools[1:])]
    retention = min(Fraction(gap, original) for gap,original in zip(original_pool_gaps, score_gaps))
    vh_start = total_levels-stages
    vh_targets = [(retention.numerator*gap+retention.denominator-1)//retention.denominator
                  for gap in score_gaps[vh_start-1:]]
    preceding_score = max(map(score_for, pools[vh_start-1]))
    preceding_degree = max(float(by_id[gid]["avg_degree"]) for gid in pools[vh_start-1])
    candidates = [(score, degree, int(float(by_id[gid]["num_vertices"])), gid)
                  for score,degree,gid in groups[LABELS[-1]]]

    def rank(sequence):
        return (sum(point[2] for point in sequence), sum(point[1] for point in sequence),
                sum(point[0] for point in sequence))

    paths = {i: [point] for i,point in enumerate(candidates)
             if point[0]-preceding_score >= vh_targets[0]
             and point[1]-preceding_degree >= MIN_DEGREE_GAP-1e-12}
    for gap in vh_targets[1:]:
        next_paths = {}
        for j,point in enumerate(candidates):
            compatible = [sequence+[point] for i,sequence in paths.items()
                          if i < j and point[0]-candidates[i][0] >= gap
                          and point[1]-candidates[i][1] >= MIN_DEGREE_GAP-1e-12]
            if compatible:
                next_paths[j] = max(compatible, key=rank)
        paths = next_paths
    if not paths:
        raise RuntimeError("No fixed Very Hard sequence satisfies the progression constraints.")
    final_sequence = max(paths.values(), key=rank)
    pools[vh_start:] = [{point[3]} for point in final_sequence]
    middle_start, middle_stop = stages, vh_start
    if any(float(by_id[gid]["num_vertices"]) > MAX_MEDIUM_VERTICES
           for pool in pools[middle_start:middle_start+stages] for gid in pool):
        start_score = max(map(score_for, pools[middle_start-1]))
        start_degree = max(float(by_id[gid]["avg_degree"]) for gid in pools[middle_start-1])
        end_score = min(map(score_for, pools[middle_stop]))
        end_degree = min(float(by_id[gid]["avg_degree"]) for gid in pools[middle_stop])
        middle_labels = labels[middle_start:middle_stop]
        eligible = {"Medium": [point for point in groups["Medium"]
                               if float(by_id[point[2]]["num_vertices"]) <= MAX_MEDIUM_VERTICES],
                    "Hard": groups["Hard"]}

        def find_middle_sequence(gaps):
            previous = [((start_score, start_degree, ""), [])]
            for i, label in enumerate(middle_labels, middle_start):
                gap = max(1, gaps[i-1])
                index, best, current = 0, None, []
                for point in eligible[label]:
                    while index < len(previous) and previous[index][0][0] <= point[0]-gap:
                        candidate = previous[index]
                        if best is None or candidate[0][1] < best[0][1]:
                            best = candidate
                        index += 1
                    if best is not None and best[0][1]+MIN_DEGREE_GAP <= point[1]+1e-12:
                        current.append((point, best[1]+[point]))
                if not current:
                    return None
                previous = current
            feasible = [entry for entry in previous if end_score-entry[0][0] >= max(1,gaps[middle_stop-1])
                        and end_degree-entry[0][1] >= MIN_DEGREE_GAP-1e-12]
            return max(feasible, key=lambda entry: entry[0][0])[1] if feasible else None

        fixed_indices = list(range(middle_start-1))+list(range(middle_stop,total_levels-1))
        fixed_retention = min(Fraction(min(map(score_for,pools[i+1]))-max(map(score_for,pools[i])), score_gaps[i])
                              for i in fixed_indices)
        low, high = 0, min(fraction_scale, int(fixed_retention*fraction_scale))+1
        middle_anchors = find_middle_sequence(gaps_for_fraction(low))
        if middle_anchors is None:
            raise RuntimeError("No level sequence satisfies the Medium vertex cap.")
        while low+1 < high:
            mid = (low+high)//2
            candidate = find_middle_sequence(gaps_for_fraction(mid))
            if candidate is None:
                high = mid
            else:
                low, middle_anchors = mid, candidate
        targets = [max(1, gap) for gap in gaps_for_fraction(low)]
        extended = [(start_score,start_degree,"")]+middle_anchors+[(end_score,end_degree,"")]
        for j, (score,degree,gid) in enumerate(middle_anchors):
            i = middle_start+j
            low_score = (score+extended[j][0]+targets[i-1]+1)//2
            high_score = (score+extended[j+2][0]-targets[i])//2
            low_degree = (degree+extended[j][1]+MIN_DEGREE_GAP)/2
            high_degree = (degree+extended[j+2][1]-MIN_DEGREE_GAP)/2
            pools[i] = {gid for s,d,gid in eligible[labels[i]]
                        if low_score <= s <= high_score and low_degree-1e-12 <= d <= high_degree+1e-12}
            if not pools[i]:
                raise RuntimeError(f"Empty level pool: {i+1}")
        actual_pool_gaps = [min(map(score_for, b))-max(map(score_for, a))
                            for a,b in zip(pools,pools[1:])]
        retention = min(Fraction(gap, original) for gap,original in zip(actual_pool_gaps, score_gaps))

    if any(float(by_id[gid]["num_vertices"]) > MAX_MEDIUM_VERTICES
           for pool in pools[middle_start:middle_start+stages] for gid in pool):
        raise RuntimeError("Medium vertex cap failed.")
    hard_start = 2*stages
    if any(float(by_id[gid]["num_vertices"]) < MIN_HARD_VERTICES
           for pool in pools[hard_start:] for gid in pool):
        hard_targets = [(retention.numerator*gap+retention.denominator-1)//retention.denominator
                        for gap in score_gaps]
        start_score = max(map(score_for, pools[hard_start-1]))
        start_degree = max(float(by_id[gid]["avg_degree"]) for gid in pools[hard_start-1])
        eligible = {label: [(score,degree,int(float(by_id[gid]["num_vertices"])),gid)
                            for score,degree,gid in groups[label]
                            if float(by_id[gid]["num_vertices"]) >= MIN_HARD_VERTICES]
                    for label in ("Hard", "Very Hard")}
        previous = [((start_score,start_degree,0,""), [])]
        for i in range(hard_start, vh_start):
            index, best, current = 0, None, []
            for point in eligible["Hard"]:
                while index < len(previous) and previous[index][0][0] <= point[0]-hard_targets[i-1]:
                    candidate = previous[index]
                    if best is None or candidate[0][1] < best[0][1]:
                        best = candidate
                    index += 1
                if best is not None and point[1]-best[0][1] >= MIN_DEGREE_GAP-1e-12:
                    current.append((point,best[1]+[point]))
            previous = current
        for i in range(vh_start, total_levels):
            current = []
            for point in eligible["Very Hard"]:
                compatible = [sequence+[point] for last,sequence in previous
                              if point[0]-last[0] >= hard_targets[i-1]
                              and point[1]-last[1] >= MIN_DEGREE_GAP-1e-12]
                if compatible:
                    current.append((point,max(compatible,key=lambda seq: rank(seq[stages:]))))
            previous = current
        if not previous:
            raise RuntimeError("No Hard and Very Hard sequence satisfies the minimum vertex count.")
        hard_sequence = max(previous,key=lambda entry: rank(entry[1][stages:]))[1]
        final_sequence = hard_sequence[stages:]
        extended = [(start_score,start_degree,0,"")]+hard_sequence
        for j, (score,degree,_,gid) in enumerate(hard_sequence[:stages]):
            i = hard_start+j
            low_score = (score+extended[j][0]+hard_targets[i-1]+1)//2
            high_score = (score+extended[j+2][0]-hard_targets[i])//2
            low_degree = (degree+extended[j][1]+MIN_DEGREE_GAP)/2
            high_degree = (degree+extended[j+2][1]-MIN_DEGREE_GAP)/2
            pools[i] = {gid for s,d,_,gid in eligible["Hard"]
                        if low_score <= s <= high_score and low_degree-1e-12 <= d <= high_degree+1e-12}
            if not pools[i]:
                raise RuntimeError(f"Empty level pool: {i+1}")
        pools[vh_start:] = [{point[3]} for point in final_sequence]
    if any(float(by_id[gid]["num_vertices"]) < MIN_HARD_VERTICES
           for pool in pools[hard_start:] for gid in pool):
        raise RuntimeError("Hard and Very Hard minimum vertex count failed.")
    bands = []
    for i, pool in enumerate(pools):
        rows = [by_id[gid] for gid in sorted(pool)]
        for r in rows:
            if r["level"]:
                raise RuntimeError("Graph assigned to multiple levels.")
            r["level"] = i+1
        scores = [round(float(r["effort_score"])*SCORE_SCALE) for r in rows]
        degrees = [float(r["avg_degree"]) for r in rows]
        bands.append({"level": i+1, "cluster": labels[i], "stage": i%stages+1,
                      "count": len(rows), "distinct_scores": len(set(scores)),
                      "min_score": min(scores)/SCORE_SCALE, "max_score": max(scores)/SCORE_SCALE,
                      "min_avg_degree": min(degrees), "max_avg_degree": max(degrees),
                      "mean_backtracks": mean(float(r["backtracks"]) for r in rows),
                      "cluster_counts": {labels[i]: len(rows)}})
    actual_score_gaps = [round((b["min_score"]-a["max_score"])*SCORE_SCALE)
                         for a,b in zip(bands,bands[1:])]
    actual_degree_gaps = [b["min_avg_degree"]-a["max_avg_degree"] for a,b in zip(bands,bands[1:])]
    if min(Fraction(gap, original) for gap,original in zip(actual_score_gaps, score_gaps)) < retention:
        raise RuntimeError("Original effort gap retention failed.")
    if any(gap < target for gap,target in zip(actual_score_gaps, targets)):
        raise RuntimeError("Effort gap guarantee failed.")
    if any(gap < MIN_DEGREE_GAP-1e-12 for gap in actual_degree_gaps):
        raise RuntimeError("Average-degree gap guarantee failed.")
    tracks = {}
    previous_gap = 0
    for c, label in enumerate(LABELS):
        start, stop = c*stages, (c+1)*stages
        gaps = actual_score_gaps[max(0,start-1):stop-1]
        internal = actual_score_gaps[start:stop-1]
        minimum = min(gaps)
        if minimum <= previous_gap:
            raise RuntimeError(f"Guaranteed effort gaps do not increase in {label}.")
        previous_gap = minimum
        tracks[label] = {"minimum_gap": minimum/SCORE_SCALE,
                         "minimum_internal_gap": min(internal)/SCORE_SCALE,
                         "maximum_internal_gap": max(internal)/SCORE_SCALE,
                         "gaps": [g/SCORE_SCALE for g in internal],
                         "incoming_gap": actual_score_gaps[start-1]/SCORE_SCALE if start else None,
                         "playable": sum(b["count"] for b in bands[start:stop])}
    return {"level_bands": bands, "pool_counts": dict(Counter(r["level"] for r in records)),
            "unassigned_graphs": sum(r["level"] == 0 for r in records),
            "levels_per_cluster": stages,
            "minimum_average_degree_gap": MIN_DEGREE_GAP,
            "actual_minimum_average_degree_gap": min(actual_degree_gaps),
            "effort_gap_fraction": low/fraction_scale,
            "maximum_medium_vertices": MAX_MEDIUM_VERTICES,
            "minimum_hard_vertices": MIN_HARD_VERTICES,
            "anchor_gap_fraction": low/fraction_scale,
            "preserved_gap_fraction": float(retention),
            "very_hard_fixed_graphs": [point[3] for point in final_sequence],
            "very_hard_vertex_total": sum(point[2] for point in final_sequence),
            "baseline_effort_gaps": [g/SCORE_SCALE for g in score_gaps],
            "actual_effort_gaps": [g/SCORE_SCALE for g in actual_score_gaps],
            "level_policy": "select ordered pools with increasing effort and average degree; cap playable Medium graphs at 30 vertices; require at least 31 vertices in Hard and Very Hard; maximize total vertices in the six fixed Very Hard graphs",
            "cluster_progression": tracks,
            "gameplay_levels": f"Level 1–{total_levels} ({stages} per cluster)",
            "very_hard_distinct_scores": len({r["effort_score"] for r in records
                                              if r["verified_difficulty"] == "Very Hard"})}


def assign_levels(records: list[dict], total_levels: int = TOTAL_LEVELS) -> dict:
    base = [r for r in records if r["graph_id"].startswith("G")]
    if len(base) != BASE_INSTANCES or len(records) != DEFAULT_INSTANCES:
        raise RuntimeError("Expected the original 10000 graphs and 5000 supplemental graphs.")
    if total_levels != TOTAL_LEVELS:
        raise ValueError("The expanded progression uses 24 levels.")
    baseline = assign_base_levels(base, total_levels)
    stages = LEVELS_PER_CLUSTER
    advanced_start = 2*stages
    start_rows = [r for r in base if r["level"] == advanced_start]
    start_score = max(round(float(r["effort_score"])*SCORE_SCALE) for r in start_rows)
    start_degree = max(float(r["avg_degree"]) for r in start_rows)
    old_hard_gap = round(baseline["cluster_progression"]["Hard"]["minimum_gap"]*SCORE_SCALE)
    old_vh_gap = round(baseline["cluster_progression"]["Very Hard"]["minimum_gap"]*SCORE_SCALE)
    groups = {"Hard": [], "Very Hard": []}
    for r in records:
        if r.get("level", 0) >= advanced_start+1 or not r["graph_id"].startswith("G"):
            r["level"] = 0
        c, n = r["verified_difficulty"], int(float(r["num_vertices"]))
        if (c == "Hard" and MIN_HARD_VERTICES <= n <= MAX_HARD_VERTICES
                or c == "Very Hard" and MIN_VERY_HARD_VERTICES <= n <= MAX_RANDOM_VERTICES):
            groups[c].append((round(float(r["effort_score"])*SCORE_SCALE), float(r["avg_degree"]), n, r["graph_id"]))
    for points in groups.values():
        points.sort()

    def rank(sequence):
        return (sum(x[2] for x in sequence[stages:]), sum(x[1] for x in sequence[stages:]),
                sum(x[0] for x in sequence[stages:]))

    def find_sequence(hard_gap, vh_gap, optimize=False):
        previous = [((start_score,start_degree,0,""), [])]
        for i in range(2*stages):
            label = "Hard" if i < stages else "Very Hard"
            gap = hard_gap if i < stages else vh_gap
            current = []
            if optimize and i >= stages:
                for point in groups[label]:
                    compatible = [sequence+[point] for last,sequence in previous
                                  if point[0]-last[0] >= gap
                                  and point[1]-last[1] >= ADVANCED_DEGREE_GAP-1e-12]
                    if compatible:
                        current.append((point,max(compatible,key=rank)))
            else:
                index, best = 0, None
                for point in groups[label]:
                    while index < len(previous) and previous[index][0][0] <= point[0]-gap:
                        entry = previous[index]
                        if best is None or entry[0][1] < best[0][1]:
                            best = entry
                        index += 1
                    if best is not None and point[1]-best[0][1] >= ADVANCED_DEGREE_GAP-1e-12:
                        current.append((point,best[1]+[point]))
            if not current:
                return None
            previous = current
        return max(previous,key=(lambda entry: rank(entry[1])) if optimize else lambda entry: entry[0][0])[1]

    scale = 10**6

    def required_gaps(multiplier):
        return ((old_hard_gap*multiplier+scale-1)//scale,
                (old_vh_gap*multiplier+scale-1)//scale)

    low, high = scale, 10*scale+1
    if find_sequence(*required_gaps(low)) is None:
        raise RuntimeError("The larger graph bank does not support the required progression.")
    while low+1 < high:
        mid = (low+high)//2
        if find_sequence(*required_gaps(mid)) is None:
            high = mid
        else:
            low = mid
    sequence = find_sequence(*required_gaps(low), optimize=True)
    if sequence is None:
        raise RuntimeError("Could not reconstruct the optimized progression.")
    by_id = {r["graph_id"]: r for r in records}
    for level,point in enumerate(sequence,advanced_start+1):
        by_id[point[3]]["level"] = level

    bands = []
    for level in range(1,total_levels+1):
        rows = [r for r in records if r["level"] == level]
        if not rows:
            raise RuntimeError(f"Empty level pool: {level}")
        label = LABELS[(level-1)//stages]
        if any(r["verified_difficulty"] != label for r in rows):
            raise RuntimeError(f"Invalid cluster at level {level}")
        scores = [round(float(r["effort_score"])*SCORE_SCALE) for r in rows]
        degrees = [float(r["avg_degree"]) for r in rows]
        vertices = [int(float(r["num_vertices"])) for r in rows]
        if (label == "Medium" and max(vertices) > MAX_MEDIUM_VERTICES
                or label == "Hard" and (min(vertices) < MIN_HARD_VERTICES or max(vertices) > MAX_HARD_VERTICES)
                or label == "Very Hard" and (min(vertices) < MIN_VERY_HARD_VERTICES or max(vertices) > MAX_RANDOM_VERTICES)):
            raise RuntimeError(f"Invalid vertex count at level {level}")
        bands.append({"level": level, "cluster": label, "stage": (level-1)%stages+1,
                      "count": len(rows), "distinct_scores": len(set(scores)),
                      "min_score": min(scores)/SCORE_SCALE, "max_score": max(scores)/SCORE_SCALE,
                      "min_avg_degree": min(degrees), "max_avg_degree": max(degrees),
                      "min_vertices": min(vertices), "max_vertices": max(vertices),
                      "mean_backtracks": mean(float(r["backtracks"]) for r in rows),
                      "cluster_counts": {label: len(rows)}})
    gaps = [round((b["min_score"]-a["max_score"])*SCORE_SCALE) for a,b in zip(bands,bands[1:])]
    degrees = [b["min_avg_degree"]-a["max_avg_degree"] for a,b in zip(bands,bands[1:])]
    if any(gap <= 0 for gap in gaps):
        raise RuntimeError("Effort ordering failed.")
    if any(gap < (ADVANCED_DEGREE_GAP if i >= advanced_start-1 else MIN_DEGREE_GAP)-1e-12
           for i,gap in enumerate(degrees)):
        raise RuntimeError("Average-degree ordering failed.")
    tracks = {}
    previous_gap = 0
    for c,label in enumerate(LABELS):
        start,stop = c*stages,(c+1)*stages
        minimum = min(gaps[max(0,start-1):stop-1])
        internal = gaps[start:stop-1]
        if minimum <= previous_gap:
            raise RuntimeError(f"Guaranteed effort gaps do not increase in {label}.")
        previous_gap = minimum
        tracks[label] = {"minimum_gap": minimum/SCORE_SCALE,
                         "minimum_internal_gap": min(internal)/SCORE_SCALE,
                         "maximum_internal_gap": max(internal)/SCORE_SCALE,
                         "gaps": [g/SCORE_SCALE for g in internal],
                         "incoming_gap": gaps[start-1]/SCORE_SCALE if start else None,
                         "playable": sum(b["count"] for b in bands[start:stop])}
    return {"level_bands": bands, "pool_counts": dict(Counter(r["level"] for r in records)),
            "unassigned_graphs": sum(r["level"] == 0 for r in records),
            "levels_per_cluster": stages, "minimum_average_degree_gap": MIN_DEGREE_GAP,
            "advanced_average_degree_gap": ADVANCED_DEGREE_GAP,
            "actual_minimum_advanced_degree_gap": min(degrees[advanced_start-1:]),
            "advanced_effort_gap_multiplier": low/scale,
            "base_bank_graphs": BASE_INSTANCES, "maximum_random_vertices": MAX_RANDOM_VERTICES,
            "maximum_medium_vertices": MAX_MEDIUM_VERTICES,
            "hard_vertex_range": [MIN_HARD_VERTICES,MAX_HARD_VERTICES],
            "very_hard_vertex_range": [MIN_VERY_HARD_VERTICES,MAX_RANDOM_VERTICES],
            "hard_fixed_graphs": [point[3] for point in sequence[:stages]],
            "very_hard_fixed_graphs": [point[3] for point in sequence[stages:]],
            "very_hard_vertex_total": sum(point[2] for point in sequence[stages:]),
            "actual_effort_gaps": [gap/SCORE_SCALE for gap in gaps],
            "level_policy": "preserve the first 12 levels; optimize effort gaps and select 12 fixed advanced graphs with larger average-degree gaps and separate vertex-count bands",
            "cluster_progression": tracks,
            "gameplay_levels": f"Level 1–{total_levels} ({stages} per cluster)"}


def calibrate(records: list[dict], seed: int, reference=None) -> dict:
    for r in records:
        r["backtracks_per_vertex"] = r["backtracks"] / r["num_vertices"]
    effort = np.array([[r[f] for f in EFFORT_NAMES] for r in records], dtype=float)
    scaler_mean, scaler_scale, centers, inertia = (
        reference if reference is not None else
        (FIXED_SCALER_MEAN, FIXED_SCALER_SCALE, FIXED_CENTERS, FIXED_INERTIA))
    scaled = (np.log1p(effort)-scaler_mean)/scaler_scale
    clusters = ((scaled[:, None, :]-centers[None, :, :])**2).sum(axis=2).argmin(axis=1)
    scores = centers @ WEIGHTS
    mapping = {int(c): LABELS[i] for i, c in enumerate(np.argsort(scores))}
    for record, cluster, point in zip(records, clusters, scaled):
        record["effort_cluster"] = int(cluster)
        record["verified_difficulty"] = mapping[int(cluster)]
        record["effort_score"] = round(float(point @ WEIGHTS), 12)
    groups = {label: [r for r in records if r["verified_difficulty"] == label] for label in LABELS}
    level_report = assign_levels(records)
    return {
        "num_instances": len(records), "seed": seed,
        "calibration_instances": CALIBRATION_INSTANCES,
        "calibration_seed": 42,
        "calibration_source": "Independent validated 5000-graph reference population",
        "classified_instances": len(records),
        "levels": TOTAL_LEVELS,
        "accepted_mix": [0.70, 0.30],
        "method": "Experiment D: log1p + StandardScaler + K-means",
        "time_measurement": "median of 5 completed CSP solves; diagnostic only",
        "effort_features": EFFORT_NAMES, "ranking_weights": WEIGHTS.tolist(),
        "kmeans_n_init": 20,
        "scaler_mean": scaler_mean.tolist(), "scaler_scale": scaler_scale.tolist(),
        "cluster_centers_standardized": centers.tolist(),
        "cluster_to_label": mapping,
        "cluster_effort_scores": {int(i): float(s) for i, s in enumerate(scores)},
        "difficulty_counts": {l: len(rows) for l, rows in groups.items()},
        "effort_summary": {l: {f"mean_{f}": mean(r[f] for r in rows)
                              for f in ["num_vertices", "backtracks", "assignments",
                                        "backtracks_per_vertex", "time_ms"]}
                           for l, rows in groups.items()},
        **level_report,
        "calibration_kmeans_inertia": float(inertia),
    }


def save_bank(records: list[dict], report: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["graph_id", "vertices", "edges", *FEATURE_NAMES, "backtracks",
              "assignments", "time_ms", "recursive_calls", "generator_family",
              "backtracks_per_vertex", "effort_cluster", "verified_difficulty",
              "effort_score", "level", "solution"]
    with (output_dir / "puzzle_bank.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in records:
            writer.writerow({**r, **{key: json.dumps(r[key], separators=(",", ":"))
                                    for key in ("vertices", "edges", "solution")}})
    (output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Generate, verify, calibrate and save graph-coloring instances.")
    parser.add_argument("--instances", type=int, choices=[DEFAULT_INSTANCES], default=DEFAULT_INSTANCES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--refit-calibration", action="store_true",
                        help="Reproduce the separate 5000-graph K-means reference fit.")
    args = parser.parse_args()
    reference = fit_reference_calibration() if args.refit_calibration else None
    records, generation = generate_exact_mix(args.seed)
    report = calibrate(records, args.seed, reference)
    report.update(generation)
    save_bank(records, report, args.output)
    print("Difficulty counts:", report["difficulty_counts"])

if __name__ == "__main__":
    main()
