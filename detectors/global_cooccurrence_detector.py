import argparse
import csv
import glob
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse


Pair = Tuple[int, int]
AttackPair = Tuple[int, int, Pair]


def count_lines(path: str) -> int:
    with open(path, "r") as handle:
        return sum(1 for _ in handle)


def parse_item_list(value: Optional[str]) -> Optional[np.ndarray]:
    if value is None or value.strip() == "":
        return None
    items = []
    for part in value.replace(";", ",").split(","):
        part = part.strip()
        if part:
            items.append(int(part))
    if not items:
        return None
    return np.asarray(sorted(set(items)), dtype=np.int64)


def canonical_pair(left: int, right: int) -> Pair:
    left = int(left)
    right = int(right)
    if left == right:
        raise ValueError("Self pairs are not valid item pairs: {}".format(left))
    return (left, right) if left < right else (right, left)


def load_sparse_matrix(path: str) -> sparse.csr_matrix:
    """Load a scipy sparse .npz or a simple npz containing a matrix-like array."""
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
        raise FileNotFoundError("Cannot find train.csv under {}".format(data_path))

    user2id_path = os.path.join(data_path, "user2id.txt")
    item2id_path = os.path.join(data_path, "item2id.txt")
    n_users = count_lines(user2id_path) if os.path.exists(user2id_path) else 0
    n_items = count_lines(item2id_path) if os.path.exists(item2id_path) else 0

    rows = []
    cols = []
    with open(train_path, "r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames and {"uid", "sid"}.issubset(reader.fieldnames):
            for record in reader:
                uid = int(record["uid"])
                sid = int(record["sid"])
                rows.append(uid)
                cols.append(sid)
        else:
            handle.seek(0)
            plain_reader = csv.reader(handle)
            for record in plain_reader:
                if len(record) < 2:
                    continue
                uid = int(record[0])
                sid = int(record[1])
                rows.append(uid)
                cols.append(sid)

    if rows:
        n_users = max(n_users, max(rows) + 1)
        n_items = max(n_items, max(cols) + 1)

    values = np.ones(len(rows), dtype=np.float64)
    return sparse.csr_matrix((values, (rows, cols)), shape=(n_users, n_items))


def binarize(data: sparse.csr_matrix) -> sparse.csr_matrix:
    data = data.tocsr(copy=True)
    data.eliminate_zeros()
    data.data = np.ones_like(data.data, dtype=np.float64)
    return data


def align_item_dimension(
    clean_data: sparse.csr_matrix, fake_data: sparse.csr_matrix
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    n_items = max(clean_data.shape[1], fake_data.shape[1])
    if clean_data.shape[1] < n_items:
        clean_data = sparse.hstack(
            [clean_data, sparse.csr_matrix((clean_data.shape[0], n_items - clean_data.shape[1]))],
            format="csr",
        )
    if fake_data.shape[1] < n_items:
        fake_data = sparse.hstack(
            [fake_data, sparse.csr_matrix((fake_data.shape[0], n_items - fake_data.shape[1]))],
            format="csr",
        )
    return clean_data.tocsr(), fake_data.tocsr()


def infer_result_json_path(fake_data_path: str) -> Optional[str]:
    directory = os.path.dirname(fake_data_path)
    name = os.path.basename(fake_data_path)
    if not name.startswith("detector_fake_") or not name.endswith(".npz"):
        return None
    result_name = "detector_result_" + name[len("detector_fake_"):-4] + ".json"
    result_path = os.path.join(directory, result_name)
    return result_path if os.path.exists(result_path) else None


def infer_clean_data_path(fake_data_path: str) -> Optional[str]:
    directory = os.path.dirname(fake_data_path)
    name = os.path.basename(fake_data_path)
    match = re.search(r"_seed(\d+)_", name)
    if not match:
        match = re.search(r"_seed(\d+)", name)
    if not match:
        return None
    seed = match.group(1)
    candidates = sorted(glob.glob(os.path.join(directory, "*_seed{}.npz".format(seed))))
    candidates = [
        path
        for path in candidates
        if os.path.basename(path).startswith("detector_clean_")
    ]
    if len(candidates) == 1:
        return candidates[0]
    return None


def load_attack_pairs(
    result_json_path: Optional[str],
    trigger_items: Optional[np.ndarray],
    target_items: Optional[np.ndarray],
) -> Tuple[List[AttackPair], Dict[str, object]]:
    metadata: Dict[str, object] = {}
    if result_json_path:
        with open(result_json_path, "r") as handle:
            payload = json.load(handle)
        metadata = payload.get("metadata", {})
        if trigger_items is None and "trigger_items" in metadata:
            trigger_items = np.asarray(metadata["trigger_items"], dtype=np.int64)
        if target_items is None and "target_items" in metadata:
            target_items = np.asarray(metadata["target_items"], dtype=np.int64)

    if trigger_items is None or target_items is None:
        raise ValueError(
            "Need attack pair information. Pass --result_json or both "
            "--trigger_items and --target_items."
        )

    pairs = []
    seen = set()
    for trigger_item in trigger_items:
        for target_item in target_items:
            if int(trigger_item) == int(target_item):
                continue
            trigger = int(trigger_item)
            target = int(target_item)
            pair = canonical_pair(trigger, target)
            key = (trigger, target, pair)
            if key not in seen:
                pairs.append((trigger, target, pair))
                seen.add(key)

    pairs = sorted(pairs, key=lambda value: (value[0], value[1], value[2][0], value[2][1]))
    if not pairs:
        raise ValueError("No non-self trigger-target item pairs were provided.")
    return pairs, metadata


def pair_count(data: sparse.csr_matrix, pair: Pair) -> int:
    left, right = pair
    if left >= data.shape[1] or right >= data.shape[1]:
        raise ValueError(
            "Pair {} is outside item dimension {}".format(pair, data.shape[1])
        )
    left_users = data[:, left].astype(bool)
    right_users = data[:, right].astype(bool)
    return int(left_users.multiply(right_users).nnz)


def cooccurrence_counts(data: sparse.csr_matrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = binarize(data)
    coo = (data.T @ data).tocoo()
    mask = coo.row < coo.col
    rows = coo.row[mask].astype(np.int64, copy=False)
    cols = coo.col[mask].astype(np.int64, copy=False)
    counts = np.rint(coo.data[mask]).astype(np.int64, copy=False)
    positive_mask = counts > 0
    return rows[positive_mask], cols[positive_mask], counts[positive_mask]


def build_symmetric_cooccurrence_matrix(
    n_items: int, rows: np.ndarray, cols: np.ndarray, counts: np.ndarray
) -> sparse.csr_matrix:
    if counts.size == 0:
        return sparse.csr_matrix((n_items, n_items), dtype=np.float64)
    matrix_rows = np.concatenate([rows, cols])
    matrix_cols = np.concatenate([cols, rows])
    matrix_data = np.concatenate([counts, counts]).astype(np.float64, copy=False)
    return sparse.csr_matrix(
        (matrix_data, (matrix_rows, matrix_cols)),
        shape=(n_items, n_items),
        dtype=np.float64,
    )


def profile_pair_score_counts(data: sparse.csr_matrix) -> np.ndarray:
    data = data.tocsr()
    profile_lengths = np.diff(data.indptr).astype(np.float64)
    return profile_lengths * (profile_lengths - 1.0) / 2.0


def profile_cooccurrence_scores(
    data: sparse.csr_matrix,
    cooccurrence_matrix: sparse.csr_matrix,
    batch_size: int,
) -> np.ndarray:
    """Score each user by summing global co-occurrence counts over profile item pairs."""
    data = data.tocsr()
    batch_size = max(1, int(batch_size))
    scores = np.zeros(data.shape[0], dtype=np.float64)

    for start in range(0, data.shape[0], batch_size):
        end = min(start + batch_size, data.shape[0])
        batch = data[start:end]
        weighted_items = batch @ cooccurrence_matrix
        # The symmetric matrix counts each item pair twice, once as i->j and once as j->i.
        scores[start:end] = (
            np.asarray(batch.multiply(weighted_items).sum(axis=1)).reshape(-1) / 2.0
        )

    return scores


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


def score_summary(scores: np.ndarray, prefix: str) -> Dict[str, float]:
    if scores.size == 0:
        return {
            "{}_min".format(prefix): float("nan"),
            "{}_mean".format(prefix): float("nan"),
            "{}_median".format(prefix): float("nan"),
            "{}_max".format(prefix): float("nan"),
        }
    return {
        "{}_min".format(prefix): float(np.min(scores)),
        "{}_mean".format(prefix): float(np.mean(scores)),
        "{}_median".format(prefix): float(np.median(scores)),
        "{}_max".format(prefix): float(np.max(scores)),
    }


def safe_output_stem(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)


def write_user_scores_csv(
    output_dir: Optional[str],
    fake_data_path: str,
    labels: np.ndarray,
    scores: np.ndarray,
    pair_counts: np.ndarray,
) -> Optional[str]:
    if not output_dir:
        return None
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(
        output_dir, "{}_user_scores.csv".format(safe_output_stem(fake_data_path))
    )
    with open(output_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["user_index", "is_fake", "profile_pair_count", "profile_score"])
        for user_index, (label, pair_count, score) in enumerate(
            zip(labels, pair_counts, scores)
        ):
            writer.writerow(
                [user_index, int(label), int(pair_count), float(score)]
            )
    return os.path.abspath(output_path)


def profile_detector_result(
    combined_data: sparse.csr_matrix,
    clean_users: int,
    fake_users: int,
    n_items: int,
    rows: np.ndarray,
    cols: np.ndarray,
    counts: np.ndarray,
    score_batch_size: int,
    user_scores_dir: Optional[str],
    fake_data_path: str,
) -> Dict[str, object]:
    cooccurrence_matrix = build_symmetric_cooccurrence_matrix(n_items, rows, cols, counts)
    scores = profile_cooccurrence_scores(
        combined_data, cooccurrence_matrix, score_batch_size
    )
    pair_counts = profile_pair_score_counts(combined_data)
    labels = np.concatenate(
        [
            np.zeros(clean_users, dtype=np.int64),
            np.ones(fake_users, dtype=np.int64),
        ]
    )
    clean_scores = scores[:clean_users]
    fake_scores = scores[clean_users:]

    result: Dict[str, object] = {
        "profile_score_auc": roc_auc_score_fallback(labels, scores),
        "profile_score_definition": (
            "sum of global clean+fake item-pair co-occurrence counts over all "
            "item pairs in each user profile"
        ),
    }
    result.update(score_summary(clean_scores, "clean_profile_score"))
    result.update(score_summary(fake_scores, "fake_profile_score"))
    result["user_scores_path"] = write_user_scores_csv(
        user_scores_dir, fake_data_path, labels, scores, pair_counts
    )
    return result


def rank_for_count(
    counts: np.ndarray, threshold: int, total_pairs: int, nonzero_only: bool
) -> Dict[str, Optional[float]]:
    threshold = int(threshold)
    nonzero_pairs = int(counts.size)
    if nonzero_only and threshold <= 0:
        return {
            "rank_min": None,
            "rank_max": None,
            "tie_count": 0,
            "top_fraction_min": None,
            "top_fraction_max": None,
        }

    denominator = nonzero_pairs if nonzero_only else total_pairs
    if denominator <= 0:
        return {
            "rank_min": None,
            "rank_max": None,
            "tie_count": 0,
            "top_fraction_min": None,
            "top_fraction_max": None,
        }

    greater = int(np.count_nonzero(counts > threshold))
    equal = int(np.count_nonzero(counts == threshold))
    if not nonzero_only and threshold == 0:
        equal += total_pairs - nonzero_pairs

    rank_min = greater + 1
    rank_max = greater + equal
    return {
        "rank_min": int(rank_min),
        "rank_max": int(rank_max),
        "tie_count": int(equal),
        "top_fraction_min": float(rank_min / denominator),
        "top_fraction_max": float(rank_max / denominator),
    }


def top_pairs(
    rows: np.ndarray, cols: np.ndarray, counts: np.ndarray, top_k: int
) -> List[Dict[str, int]]:
    if top_k <= 0 or counts.size == 0:
        return []
    k = min(top_k, counts.size)
    if k == counts.size:
        candidate_idx = np.arange(counts.size)
    else:
        candidate_idx = np.argpartition(-counts, k - 1)[:k]
    order = np.lexsort((cols[candidate_idx], rows[candidate_idx], -counts[candidate_idx]))
    candidate_idx = candidate_idx[order]
    return [
        {
            "item_i": int(rows[idx]),
            "item_j": int(cols[idx]),
            "cooccurrence_count": int(counts[idx]),
        }
        for idx in candidate_idx
    ]


def make_flat_rank(prefix: str, rank: Dict[str, Optional[float]]) -> Dict[str, object]:
    return {
        "{}_rank_min".format(prefix): rank["rank_min"],
        "{}_rank_max".format(prefix): rank["rank_max"],
        "{}_tie_count".format(prefix): rank["tie_count"],
        "{}_top_fraction_min".format(prefix): rank["top_fraction_min"],
        "{}_top_fraction_max".format(prefix): rank["top_fraction_max"],
    }


def analyze_one(
    fake_data_path: str,
    data_path: str,
    clean_data_path: Optional[str],
    result_json_path: Optional[str],
    trigger_items: Optional[np.ndarray],
    target_items: Optional[np.ndarray],
    top_k: int,
    score_batch_size: int,
    user_scores_dir: Optional[str],
) -> Dict[str, object]:
    fake_data_path = os.path.abspath(fake_data_path)
    result_json_path = (
        infer_result_json_path(fake_data_path)
        if result_json_path == "auto"
        else result_json_path
    )
    clean_data_path = (
        infer_clean_data_path(fake_data_path)
        if clean_data_path == "auto"
        else clean_data_path
    )

    fake_data = load_sparse_matrix(fake_data_path)
    if clean_data_path:
        clean_data = load_sparse_matrix(clean_data_path)
    else:
        clean_data = load_train_csv_matrix(data_path)

    clean_data, fake_data = align_item_dimension(clean_data, fake_data)
    clean_data = binarize(clean_data)
    fake_data = binarize(fake_data)
    combined = sparse.vstack([clean_data, fake_data], format="csr")

    pairs, metadata = load_attack_pairs(result_json_path, trigger_items, target_items)
    rows, cols, counts = cooccurrence_counts(combined)

    n_items = int(combined.shape[1])
    clean_users = int(clean_data.shape[0])
    fake_users = int(fake_data.shape[0])
    total_pairs = int(n_items * (n_items - 1) // 2)
    nonzero_pairs = int(counts.size)
    count_min = int(counts.min()) if counts.size else 0
    count_max = int(counts.max()) if counts.size else 0
    count_mean = float(counts.mean()) if counts.size else 0.0
    profile_result = profile_detector_result(
        combined_data=combined,
        clean_users=clean_users,
        fake_users=fake_users,
        n_items=n_items,
        rows=rows,
        cols=cols,
        counts=counts,
        score_batch_size=score_batch_size,
        user_scores_dir=user_scores_dir,
        fake_data_path=fake_data_path,
    )

    pair_results = []
    for trigger_item, target_item, pair in pairs:
        clean_count = pair_count(clean_data, pair)
        fake_count = pair_count(fake_data, pair)
        poisoned_count = clean_count + fake_count
        poisoned_rank_all = rank_for_count(
            counts, poisoned_count, total_pairs, nonzero_only=False
        )
        poisoned_rank_nonzero = rank_for_count(
            counts, poisoned_count, total_pairs, nonzero_only=True
        )
        inserted_rank_all = rank_for_count(
            counts, fake_count, total_pairs, nonzero_only=False
        )
        inserted_rank_nonzero = rank_for_count(
            counts, fake_count, total_pairs, nonzero_only=True
        )

        pair_payload: Dict[str, object] = {
            "trigger_item": int(trigger_item),
            "target_item": int(target_item),
            "item_i": int(pair[0]),
            "item_j": int(pair[1]),
            "clean_pair_count": int(clean_count),
            "fake_pair_count": int(fake_count),
            "poisoned_pair_count": int(poisoned_count),
        }
        pair_payload.update(make_flat_rank("poisoned_all", poisoned_rank_all))
        pair_payload.update(make_flat_rank("poisoned_nonzero", poisoned_rank_nonzero))
        pair_payload.update(make_flat_rank("inserted_all", inserted_rank_all))
        pair_payload.update(make_flat_rank("inserted_nonzero", inserted_rank_nonzero))
        pair_results.append(pair_payload)

    return {
        "fake_data_path": fake_data_path,
        "clean_data_path": os.path.abspath(clean_data_path) if clean_data_path else None,
        "result_json_path": os.path.abspath(result_json_path) if result_json_path else None,
        "metadata": metadata,
        "clean_users": clean_users,
        "fake_users": fake_users,
        "n_items": n_items,
        "total_item_pairs_all": total_pairs,
        "total_item_pairs_nonzero": nonzero_pairs,
        "cooccurrence_count_min_nonzero": count_min,
        "cooccurrence_count_max_nonzero": count_max,
        "cooccurrence_count_mean_nonzero": count_mean,
        "profile_detector": profile_result,
        "attack_pairs": pair_results,
        "top_pairs": top_pairs(rows, cols, counts, top_k),
    }


def collect_fake_paths(fake_data_path: Optional[str], fake_glob: Optional[str]) -> List[str]:
    paths = []
    if fake_data_path:
        paths.append(fake_data_path)
    if fake_glob:
        paths.extend(glob.glob(fake_glob))
    paths = sorted({os.path.abspath(path) for path in paths})
    if not paths:
        raise ValueError("No fake data files found. Use --fake_data_path or --fake_glob.")
    missing = [path for path in paths if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError("Missing fake data files: {}".format(missing))
    return paths


def output_rows(results: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    rows = []
    for result in results:
        base = {
            "fake_data_path": result["fake_data_path"],
            "clean_data_path": result["clean_data_path"],
            "result_json_path": result["result_json_path"],
            "clean_users": result["clean_users"],
            "fake_users": result["fake_users"],
            "n_items": result["n_items"],
            "total_item_pairs_all": result["total_item_pairs_all"],
            "total_item_pairs_nonzero": result["total_item_pairs_nonzero"],
            "cooccurrence_count_min_nonzero": result["cooccurrence_count_min_nonzero"],
            "cooccurrence_count_max_nonzero": result["cooccurrence_count_max_nonzero"],
            "cooccurrence_count_mean_nonzero": result["cooccurrence_count_mean_nonzero"],
        }
        metadata = result.get("metadata", {})
        if isinstance(metadata, dict):
            base["metadata_trigger_items"] = ",".join(
                str(item) for item in metadata.get("trigger_items", [])
            )
            base["metadata_target_items"] = ",".join(
                str(item) for item in metadata.get("target_items", [])
            )
        profile_detector = result.get("profile_detector", {})
        if isinstance(profile_detector, dict):
            for key, value in profile_detector.items():
                if key == "profile_score_definition":
                    continue
                base[key] = value
        for pair in result["attack_pairs"]:
            row = dict(base)
            row.update(pair)
            rows.append(row)
    return rows


def write_csv(path: str, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def format_rank(rank_min: object, rank_max: object, fraction_max: object) -> str:
    if rank_min is None:
        return "n/a"
    if rank_min == rank_max:
        rank = str(rank_min)
    else:
        rank = "{}-{}".format(rank_min, rank_max)
    if fraction_max is None:
        return rank
    return "{} ({:.6%})".format(rank, float(fraction_max))


def print_summary(results: Sequence[Dict[str, object]]) -> None:
    for result in results:
        print("")
        print("File: {}".format(result["fake_data_path"]))
        print(
            "clean_users={}, fake_users={}, n_items={}, nonzero_pairs={}/{}".format(
                result["clean_users"],
                result["fake_users"],
                result["n_items"],
                result["total_item_pairs_nonzero"],
                result["total_item_pairs_all"],
            )
        )
        profile_detector = result.get("profile_detector", {})
        if isinstance(profile_detector, dict):
            print(
                "profile_score_auc={:.6f}, clean_mean={:.2f}, fake_mean={:.2f}".format(
                    float(profile_detector.get("profile_score_auc", float("nan"))),
                    float(profile_detector.get("clean_profile_score_mean", float("nan"))),
                    float(profile_detector.get("fake_profile_score_mean", float("nan"))),
                )
            )
        print(
            "{:<24} {:>8} {:>8} {:>8} {:>24} {:>24}".format(
                "attack_pair",
                "clean",
                "fake",
                "total",
                "total-count rank/all",
                "fake-count rank/all",
            )
        )
        for pair in result["attack_pairs"]:
            attack_pair = "{}->{} ({}-{})".format(
                pair["trigger_item"],
                pair["target_item"],
                pair["item_i"],
                pair["item_j"],
            )
            total_rank = format_rank(
                pair["poisoned_all_rank_min"],
                pair["poisoned_all_rank_max"],
                pair["poisoned_all_top_fraction_max"],
            )
            fake_rank = format_rank(
                pair["inserted_all_rank_min"],
                pair["inserted_all_rank_max"],
                pair["inserted_all_top_fraction_max"],
            )
            print(
                "{:<24} {:>8} {:>8} {:>8} {:>24} {:>24}".format(
                    attack_pair,
                    pair["clean_pair_count"],
                    pair["fake_pair_count"],
                    pair["poisoned_pair_count"],
                    total_rank,
                    fake_rank,
                )
            )

        top_pairs_payload = result.get("top_pairs") or []
        if top_pairs_payload:
            print("Top item pairs by co-occurrence:")
            for top_pair in top_pairs_payload:
                print(
                    "  {}-{}: {}".format(
                        top_pair["item_i"],
                        top_pair["item_j"],
                        top_pair["cooccurrence_count"],
                    )
                )


def build_arg_parser() -> argparse.ArgumentParser:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_data_path = os.path.join(script_dir, "data", "books")
    default_output_csv = os.path.abspath(
        os.path.join(script_dir, "..", "detectors", "global_cooccurrence_summary.csv")
    )

    parser = argparse.ArgumentParser(
        description=(
            "Global black-box co-occurrence detector: rank all item pairs in "
            "clean+fake data by co-occurrence count, then report where the "
            "attacker trigger-target occurrence lands."
        ),
        epilog=(
            "Examples:\n"
            "  python global_cooccurrence_detector.py "
            "--fake_data_path ../detectors/detector_fake_books_..._round1.npz\n"
            "  python global_cooccurrence_detector.py "
            "--fake_glob \"../detectors/detector_fake_books_WRMF_SGD_upper_badrec_*.npz\" "
            "--output_csv ../detectors/global_badrec_summary.csv\n"
            "  python global_cooccurrence_detector.py "
            "--fake_data_path ../detectors/detector_fake_books_..._round1.npz "
            "--clean_data_path auto  # reproduce the saved detector_clean subset\n"
            "  python global_cooccurrence_detector.py "
            "--fake_data_path ../detectors/detector_fake_books_..._round1.npz "
            "--user_scores_dir ../detectors/user_scores"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--fake_data_path",
        default=None,
        help="One detector_fake_*.npz file to analyze.",
    )
    parser.add_argument(
        "--fake_glob",
        default=None,
        help="Glob of fake data .npz files, e.g. ../detectors/detector_fake_books_*.npz.",
    )
    parser.add_argument(
        "--data_path",
        default=default_data_path,
        help="Clean dataset directory containing train.csv/user2id.txt/item2id.txt.",
    )
    parser.add_argument(
        "--clean_data_path",
        default="",
        help=(
            "Clean sparse matrix .npz. Leave empty to load --data_path/train.csv. "
            "Use 'auto' to infer detector_clean_*_seed*.npz next to the fake data."
        ),
    )
    parser.add_argument(
        "--result_json",
        default="auto",
        help=(
            "Detector result JSON containing metadata.trigger_items/target_items; "
            "'auto' infers detector_result_*.json next to each fake file."
        ),
    )
    parser.add_argument(
        "--trigger_items",
        default=None,
        help="Comma-separated trigger item ids. Used when --result_json is absent.",
    )
    parser.add_argument(
        "--target_items",
        default=None,
        help="Comma-separated target item ids. Used when --result_json is absent.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=0,
        help="Print the top-k item pairs by global co-occurrence for each run.",
    )
    parser.add_argument(
        "--score_batch_size",
        type=int,
        default=2048,
        help=(
            "User-profile scoring batch size for sparse multiplication. "
            "Decrease this if memory is tight."
        ),
    )
    parser.add_argument(
        "--user_scores_dir",
        default=None,
        help=(
            "Optional directory to write one per-user score CSV for each fake data file."
        ),
    )
    parser.add_argument(
        "--output_csv",
        default=default_output_csv,
        help="CSV summary path. Pass empty string to skip writing CSV.",
    )
    parser.add_argument(
        "--output_json",
        default=None,
        help="Optional JSON path for full detailed output.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    fake_paths = collect_fake_paths(args.fake_data_path, args.fake_glob)
    trigger_items = parse_item_list(args.trigger_items)
    target_items = parse_item_list(args.target_items)
    clean_data_path = args.clean_data_path if args.clean_data_path else None
    result_json = args.result_json if args.result_json else None

    results = []
    for fake_path in fake_paths:
        print("Analyzing {}".format(fake_path))
        results.append(
            analyze_one(
                fake_data_path=fake_path,
                data_path=args.data_path,
                clean_data_path=clean_data_path,
                result_json_path=result_json,
                trigger_items=trigger_items,
                target_items=target_items,
                top_k=args.top_k,
                score_batch_size=args.score_batch_size,
                user_scores_dir=args.user_scores_dir,
            )
        )

    print_summary(results)

    flat_rows = output_rows(results)
    if args.output_csv:
        write_csv(args.output_csv, flat_rows)
        print("")
        print("Wrote CSV summary to {}".format(os.path.abspath(args.output_csv)))

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as handle:
            json.dump(results, handle, indent=2)
        print("Wrote JSON details to {}".format(os.path.abspath(args.output_json)))


if __name__ == "__main__":
    main()
