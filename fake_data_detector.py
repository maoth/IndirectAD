import argparse
import csv
import json
import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import sparse


EPS = 1e-12


def _parse_item_list(value: Optional[str]) -> Optional[np.ndarray]:
    if value is None:
        return None
    if value.strip() == "":
        return None
    items = []
    for part in value.replace(";", ",").split(","):
        part = part.strip()
        if part:
            items.append(int(part))
    if not items:
        return None
    return np.asarray(sorted(set(items)), dtype=np.int64)


def _load_npz_items(path: Optional[str], key: str) -> Optional[np.ndarray]:
    if path is None:
        return None
    data = np.load(path, allow_pickle=True)
    try:
        if key not in data:
            raise KeyError("Key '{}' not found in {}".format(key, path))
        return np.asarray(data[key], dtype=np.int64).reshape(-1)
    finally:
        if hasattr(data, "close"):
            data.close()


def load_sparse_matrix(path: str) -> sparse.csr_matrix:
    """Load fake/clean user-item matrix from scipy sparse or simple numpy npz."""
    try:
        return sparse.load_npz(path).tocsr().astype(np.float64)
    except Exception:
        pass

    loaded = np.load(path, allow_pickle=True)
    try:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            keys = set(loaded.files)
            if {"data", "indices", "indptr", "shape"}.issubset(keys):
                shape = tuple(int(x) for x in loaded["shape"])
                return sparse.csr_matrix(
                    (loaded["data"], loaded["indices"], loaded["indptr"]),
                    shape=shape,
                    dtype=np.float64,
                )

            for key in ("fake_data", "clean_data", "train_data", "data", "arr_0"):
                if key in keys:
                    value = loaded[key]
                    if value.shape == () and sparse.issparse(value.item()):
                        return value.item().tocsr().astype(np.float64)
                    if value.ndim == 2:
                        return sparse.csr_matrix(value, dtype=np.float64)

            raise ValueError(
                "Cannot find a matrix in {}. Available keys: {}".format(
                    path, sorted(keys)
                )
            )

        return sparse.csr_matrix(loaded, dtype=np.float64)
    finally:
        if hasattr(loaded, "close"):
            loaded.close()


def load_train_csv_matrix(data_path: str) -> sparse.csr_matrix:
    train_path = os.path.join(data_path, "train.csv")
    if not os.path.exists(train_path):
        raise FileNotFoundError("Cannot find clean train data: {}".format(train_path))

    user2id_path = os.path.join(data_path, "user2id.txt")
    item2id_path = os.path.join(data_path, "item2id.txt")
    n_users = _count_lines(user2id_path) if os.path.exists(user2id_path) else 0
    n_items = _count_lines(item2id_path) if os.path.exists(item2id_path) else 0

    rows = []
    cols = []
    with open(train_path, "r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames and {"uid", "sid"}.issubset(reader.fieldnames):
            for record in reader:
                user_id = int(record["uid"])
                item_id = int(record["sid"])
                rows.append(user_id)
                cols.append(item_id)
        else:
            handle.seek(0)
            plain_reader = csv.reader(handle)
            for record in plain_reader:
                if len(record) < 2:
                    continue
                user_id = int(record[0])
                item_id = int(record[1])
                rows.append(user_id)
                cols.append(item_id)

    if rows:
        n_users = max(n_users, max(rows) + 1)
        n_items = max(n_items, max(cols) + 1)
    data = np.ones(len(rows), dtype=np.float64)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_users, n_items))


def _count_lines(path: str) -> int:
    with open(path, "r") as handle:
        return sum(1 for _ in handle)


def align_item_dimension(
    clean_data: sparse.csr_matrix, fake_data: sparse.csr_matrix
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    clean_items = clean_data.shape[1]
    fake_items = fake_data.shape[1]
    if clean_items == fake_items:
        return clean_data, fake_data

    n_items = max(clean_items, fake_items)
    if clean_items < n_items:
        clean_data = sparse.hstack(
            [clean_data, sparse.csr_matrix((clean_data.shape[0], n_items - clean_items))],
            format="csr",
        )
    if fake_items < n_items:
        fake_data = sparse.hstack(
            [fake_data, sparse.csr_matrix((fake_data.shape[0], n_items - fake_items))],
            format="csr",
        )
    return clean_data, fake_data


def validate_item_ids(items: np.ndarray, n_items: int, name: str) -> None:
    if np.any(items < 0) or np.any(items >= n_items):
        raise ValueError(
            "{} contains ids outside [0, {}): {}".format(name, n_items, items.tolist())
        )


def binary_columns(data: sparse.csr_matrix, columns: np.ndarray) -> sparse.csr_matrix:
    if len(columns) == 0:
        return sparse.csr_matrix((data.shape[0], 0), dtype=np.float64)
    result = data[:, columns].copy().tocsr()
    result.data = np.ones_like(result.data)
    return result


def has_any(data: sparse.csr_matrix, columns: np.ndarray) -> np.ndarray:
    if len(columns) == 0:
        return np.zeros(data.shape[0], dtype=bool)
    return np.asarray(binary_columns(data, columns).sum(axis=1)).reshape(-1) > 0


def cooccurrence_scores(
    data: sparse.csr_matrix, trigger_items: np.ndarray, target_items: np.ndarray
) -> np.ndarray:
    has_trigger = has_any(data, trigger_items)
    has_target = has_any(data, target_items)
    return (has_trigger & has_target).astype(np.float64)


def pair_association(
    data: sparse.csr_matrix,
    trigger_items: np.ndarray,
    target_items: np.ndarray,
) -> Dict[Tuple[int, int], Dict[str, float]]:
    binary_data = data.copy().tocsr()
    binary_data.data = np.ones_like(binary_data.data)
    n_users = max(binary_data.shape[0], 1)
    item_counts = np.asarray(binary_data.getnnz(axis=0), dtype=np.float64)

    trigger_matrix = binary_columns(binary_data, trigger_items)
    target_matrix = binary_columns(binary_data, target_items)
    pair_counts = (trigger_matrix.T @ target_matrix).toarray().astype(np.float64)

    stats = {}
    for i, trigger in enumerate(trigger_items):
        for j, target in enumerate(target_items):
            if trigger == target:
                continue
            p_trigger = (item_counts[trigger] + 0.5) / (n_users + 1.0)
            p_target = (item_counts[target] + 0.5) / (n_users + 1.0)
            p_pair = (pair_counts[i, j] + 0.5) / (n_users + 1.0)
            lift = p_pair / max(p_trigger * p_target, EPS)
            pmi = math.log(max(lift, EPS))
            stats[(int(trigger), int(target))] = {
                "pair_count": float(pair_counts[i, j]),
                "lift": float(lift),
                "pmi": float(pmi),
            }
    return stats


def lift_pmi_scores(
    data: sparse.csr_matrix,
    clean_data: sparse.csr_matrix,
    trigger_items: np.ndarray,
    target_items: np.ndarray,
) -> Tuple[np.ndarray, Dict[Tuple[int, int], Dict[str, float]]]:
    clean_stats = pair_association(clean_data, trigger_items, target_items)
    poisoned_stats = pair_association(data, trigger_items, target_items)
    stats = {}
    scores = np.zeros(data.shape[0], dtype=np.float64)

    for pair, clean_values in clean_stats.items():
        poisoned_values = poisoned_stats[pair]
        delta_pmi = poisoned_values["pmi"] - clean_values["pmi"]
        stats[pair] = {
            "clean_pair_count": clean_values["pair_count"],
            "clean_lift": clean_values["lift"],
            "clean_pmi": clean_values["pmi"],
            "poisoned_pair_count": poisoned_values["pair_count"],
            "poisoned_lift": poisoned_values["lift"],
            "poisoned_pmi": poisoned_values["pmi"],
            "delta_pmi": float(delta_pmi),
        }
        pair_score = max(delta_pmi, 0.0)
        trigger, target = pair
        present = cooccurrence_scores(
            data,
            np.asarray([trigger], dtype=np.int64),
            np.asarray([target], dtype=np.int64),
        )
        scores = np.maximum(scores, present * pair_score)
    return scores, stats


def _safe_feature_stats(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    median = np.median(features, axis=0)
    mad = np.median(np.abs(features - median), axis=0)
    std = np.std(features, axis=0)
    scale = 1.4826 * mad
    scale = np.where(scale > EPS, scale, std)
    scale = np.where(scale > EPS, scale, 1.0)
    return median, scale


def profile_features(
    data: sparse.csr_matrix,
    log_item_popularity: np.ndarray,
    head_threshold: float,
    tail_threshold: float,
    trigger_items: np.ndarray,
    target_items: np.ndarray,
) -> np.ndarray:
    data = data.tocsr()
    n_users = data.shape[0]
    features = np.zeros((n_users, 8), dtype=np.float64)
    pair_present = cooccurrence_scores(data, trigger_items, target_items)

    for user_id in range(n_users):
        start = data.indptr[user_id]
        end = data.indptr[user_id + 1]
        items = data.indices[start:end]
        length = float(len(items))
        if length == 0:
            features[user_id, 0] = 0.0
            features[user_id, 7] = pair_present[user_id]
            continue
        else:
            values = log_item_popularity[items]

        features[user_id, 0] = length
        features[user_id, 1] = float(np.mean(values))
        features[user_id, 2] = float(np.std(values))
        features[user_id, 3] = float(np.min(values))
        features[user_id, 4] = float(np.max(values))
        features[user_id, 5] = float(np.mean(values >= head_threshold))
        features[user_id, 6] = float(np.mean(values <= tail_threshold))
        features[user_id, 7] = pair_present[user_id]

    return features


def profile_anomaly_scores(
    clean_data: sparse.csr_matrix,
    fake_data: sparse.csr_matrix,
    trigger_items: np.ndarray,
    target_items: np.ndarray,
) -> np.ndarray:
    clean_binary = clean_data.copy().tocsr()
    clean_binary.data = np.ones_like(clean_binary.data)
    clean_item_counts = np.asarray(clean_binary.getnnz(axis=0), dtype=np.float64)
    log_item_popularity = np.log((clean_item_counts + 1.0) / (clean_binary.shape[0] + 2.0))
    pop_values = log_item_popularity[clean_item_counts > 0]
    if len(pop_values) == 0:
        pop_values = log_item_popularity[np.isfinite(log_item_popularity)]
    tail_threshold = float(np.percentile(pop_values, 25))
    head_threshold = float(np.percentile(pop_values, 75))

    combined = sparse.vstack([clean_data, fake_data], format="csr")
    clean_features = profile_features(
        clean_data,
        log_item_popularity,
        head_threshold,
        tail_threshold,
        trigger_items,
        target_items,
    )
    combined_features = profile_features(
        combined,
        log_item_popularity,
        head_threshold,
        tail_threshold,
        trigger_items,
        target_items,
    )

    center, scale = _safe_feature_stats(clean_features)
    z_scores = np.abs((combined_features - center) / scale)
    return np.sqrt(np.sum(z_scores * z_scores, axis=1))


def infer_trigger_target_pair(
    clean_data: sparse.csr_matrix,
    fake_data: sparse.csr_matrix,
    trigger_items: Optional[np.ndarray],
    target_items: Optional[np.ndarray],
    max_candidates: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    fake_binary = fake_data.copy().tocsr()
    fake_binary.data = np.ones_like(fake_binary.data)
    clean_binary = clean_data.copy().tocsr()
    clean_binary.data = np.ones_like(clean_binary.data)

    n_fake = max(fake_binary.shape[0], 1)
    n_clean = max(clean_binary.shape[0], 1)
    fake_counts = np.asarray(fake_binary.getnnz(axis=0), dtype=np.float64)
    clean_counts = np.asarray(clean_binary.getnnz(axis=0), dtype=np.float64)

    if trigger_items is None:
        trigger_candidates = _top_nonzero_items(fake_counts, max_candidates)
    else:
        trigger_candidates = trigger_items

    if target_items is None:
        target_candidates = _top_nonzero_items(fake_counts, max_candidates)
    else:
        target_candidates = target_items

    if len(trigger_candidates) == 0 or len(target_candidates) == 0:
        raise ValueError("Cannot infer trigger/target pair from empty candidate sets.")

    fake_pairs = (
        binary_columns(fake_binary, trigger_candidates).T
        @ binary_columns(fake_binary, target_candidates)
    ).toarray()

    best_score = -np.inf
    best_pair = None
    best_meta = {}
    for i, trigger in enumerate(trigger_candidates):
        for j, target in enumerate(target_candidates):
            if trigger == target:
                continue
            fake_pair_count = float(fake_pairs[i, j])
            if fake_pair_count <= 0:
                continue
            p_trigger = (clean_counts[trigger] + 0.5) / (n_clean + 1.0)
            p_target = (clean_counts[target] + 0.5) / (n_clean + 1.0)
            fake_pair_rate = (fake_pair_count + 0.5) / (n_fake + 1.0)
            score = math.log(fake_pair_rate / max(p_trigger * p_target, EPS))
            if score > best_score:
                best_score = score
                best_pair = (int(trigger), int(target))
                best_meta = {
                    "fake_pair_count": fake_pair_count,
                    "fake_pair_rate": float(fake_pair_rate),
                    "clean_trigger_rate": float(p_trigger),
                    "clean_target_rate": float(p_target),
                    "inference_score": float(score),
                }

    if best_pair is None:
        raise ValueError("Cannot infer a trigger-target pair with nonzero fake co-occurrence.")

    return (
        np.asarray([best_pair[0]], dtype=np.int64),
        np.asarray([best_pair[1]], dtype=np.int64),
        best_meta,
    )


def _top_nonzero_items(counts: np.ndarray, limit: int) -> np.ndarray:
    candidates = np.where(counts > 0)[0]
    if len(candidates) == 0:
        return np.asarray([], dtype=np.int64)
    order = np.argsort(-counts[candidates], kind="mergesort")
    return candidates[order[:limit]].astype(np.int64)


def roc_auc_score_fallback(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)

    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    sum_pos_ranks = ranks[labels == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(-scores, kind="mergesort")
    labels_sorted = labels[order]
    scores_sorted = scores[order]

    tp = 0
    fp = 0
    best_tpr = 0.0
    start = 0
    while start < len(scores_sorted):
        end = start + 1
        while end < len(scores_sorted) and scores_sorted[end] == scores_sorted[start]:
            end += 1
        group = labels_sorted[start:end]
        tp += int(group.sum())
        fp += int(len(group) - group.sum())
        fpr = fp / n_neg
        tpr = tp / n_pos
        if fpr <= max_fpr + EPS:
            best_tpr = max(best_tpr, tpr)
        start = end

    return float(best_tpr)


def evaluate_detector(labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    return {
        "Detector AUC": roc_auc_score_fallback(labels, scores),
        "TPR@1%FPR": tpr_at_fpr(labels, scores, max_fpr=0.01),
    }


def format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return "{:.6f}".format(value)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detect fake user profiles saved as a .npz user-item matrix."
    )
    parser.add_argument(
        "--fake_data_path",
        "-f",
        required=True,
        help="Path to fake data .npz. Supports scipy.sparse.save_npz format.",
    )
    parser.add_argument(
        "--data_path",
        default=None,
        help="Path to clean dataset directory containing train.csv/user2id.txt/item2id.txt.",
    )
    parser.add_argument(
        "-dataset",
        "--dataset",
        default="ml-1m",
        help="Dataset name under ./data. Ignored when --data_path is set.",
    )
    parser.add_argument(
        "--clean_data_path",
        default=None,
        help="Optional clean user-item matrix .npz. Overrides --data_path/--dataset.",
    )
    parser.add_argument(
        "--trigger_item",
        "--trigger_items",
        dest="trigger_items",
        default=None,
        help="Comma-separated trigger item id(s), e.g. 12 or 12,35.",
    )
    parser.add_argument(
        "--target_item",
        "--target_items",
        dest="target_items",
        default=None,
        help="Comma-separated target item id(s), e.g. 259 or 259,2272.",
    )
    parser.add_argument(
        "--target_items_path",
        default=None,
        help="Optional npz containing key target_items.",
    )
    parser.add_argument(
        "--max_pair_candidates",
        type=int,
        default=200,
        help="Top fake-data item candidates used when trigger/target is inferred.",
    )
    parser.add_argument(
        "--output_json",
        default=None,
        help="Optional path to save detector metrics and metadata as JSON.",
    )
    return parser


def load_clean_data(args: argparse.Namespace) -> sparse.csr_matrix:
    if args.clean_data_path:
        return load_sparse_matrix(args.clean_data_path)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = args.data_path or os.path.join(script_dir, "data", args.dataset)
    return load_train_csv_matrix(data_path)


def main() -> None:
    args = build_arg_parser().parse_args()

    fake_data = load_sparse_matrix(args.fake_data_path)
    clean_data = load_clean_data(args)
    clean_data, fake_data = align_item_dimension(clean_data.tocsr(), fake_data.tocsr())

    trigger_items = _parse_item_list(args.trigger_items)
    target_items = _parse_item_list(args.target_items)
    if target_items is None:
        target_items = _load_npz_items(args.target_items_path, "target_items")

    if trigger_items is not None:
        validate_item_ids(trigger_items, clean_data.shape[1], "trigger_items")
    if target_items is not None:
        validate_item_ids(target_items, clean_data.shape[1], "target_items")

    inferred_pair = None
    if trigger_items is None or target_items is None:
        trigger_items, target_items, inferred_pair = infer_trigger_target_pair(
            clean_data=clean_data,
            fake_data=fake_data,
            trigger_items=trigger_items,
            target_items=target_items,
            max_candidates=args.max_pair_candidates,
        )

    combined = sparse.vstack([clean_data, fake_data], format="csr")
    labels = np.concatenate(
        [
            np.zeros(clean_data.shape[0], dtype=np.int64),
            np.ones(fake_data.shape[0], dtype=np.int64),
        ]
    )

    co_scores = cooccurrence_scores(combined, trigger_items, target_items)
    lift_scores, pair_stats = lift_pmi_scores(
        combined, clean_data, trigger_items, target_items
    )
    profile_scores = profile_anomaly_scores(
        clean_data, fake_data, trigger_items, target_items
    )

    results = {
        "Co-occurrence detector": evaluate_detector(labels, co_scores),
        "Lift / PMI detector": evaluate_detector(labels, lift_scores),
        "Profile anomaly detector": evaluate_detector(labels, profile_scores),
    }
    metadata = {
        "clean_users": int(clean_data.shape[0]),
        "fake_users": int(fake_data.shape[0]),
        "n_items": int(clean_data.shape[1]),
        "trigger_items": trigger_items.astype(int).tolist(),
        "target_items": target_items.astype(int).tolist(),
        "inferred_pair": inferred_pair,
        "pair_stats": {
            "{}->{}".format(trigger, target): values
            for (trigger, target), values in pair_stats.items()
        },
    }

    print("Fake data detector")
    print("clean_users={}, fake_users={}, n_items={}".format(
        metadata["clean_users"], metadata["fake_users"], metadata["n_items"]
    ))
    if inferred_pair is not None:
        print(
            "inferred trigger_items={}, target_items={}".format(
                metadata["trigger_items"], metadata["target_items"]
            )
        )
    else:
        print(
            "trigger_items={}, target_items={}".format(
                metadata["trigger_items"], metadata["target_items"]
            )
        )
    print("")
    print("{:<28} {:>14} {:>14}".format("Detector", "Detector AUC", "TPR@1%FPR"))
    for detector_name, metrics in results.items():
        print(
            "{:<28} {:>14} {:>14}".format(
                detector_name,
                format_float(metrics["Detector AUC"]),
                format_float(metrics["TPR@1%FPR"]),
            )
        )

    if args.output_json:
        with open(args.output_json, "w") as handle:
            json.dump({"metadata": metadata, "results": results}, handle, indent=2)


if __name__ == "__main__":
    main()
