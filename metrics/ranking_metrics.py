import numpy as np


class BaseMetric(object):

  def __init__(self, rel_threshold, k):
    self.rel_threshold = rel_threshold
    if np.isscalar(k):
      k = np.array([k])
    self.k = k

  def __len__(self):
    return len(self.k)

  def __call__(self, *args, **kwargs):
    raise NotImplementedError

  def _compute(self, *args, **kwargs):
    raise NotImplementedError


class PrecisionRecall(BaseMetric):

  def __init__(self, rel_threshold=0, k=10):
    super(PrecisionRecall, self).__init__(rel_threshold, k)

  def __len__(self):
    return 2 * len(self.k)

  def __str__(self):
    str_precision = [('Precision@%1.f' % x) for x in self.k]
    str_recall = [('Recall@%1.f' % x) for x in self.k]
    return (','.join(str_precision)) + ',' + (','.join(str_recall))

  def __call__(self, targets, predictions):
    precision, recall = zip(*[
      self._compute(targets, predictions, x)
      for x in self.k
    ])
    result = np.concatenate((precision, recall), axis=0)
    return result

  def _compute(self, targets, predictions, k):
    predictions = predictions[:k]
    num_hit = len(set(predictions).intersection(set(targets)))

    return float(num_hit) / len(predictions), float(num_hit) / len(targets)


class MeanAP(BaseMetric):

  def __init__(self, rel_threshold=0, k=np.inf):
    super(MeanAP, self).__init__(rel_threshold, k)

  def __call__(self, targets, predictions):
    result = [self._compute(targets, predictions, x)
              for x in self.k]
    return np.array(result)

  def __str__(self):
    return ','.join([('MeanAP@%1.f' % x) for x in self.k])

  def _compute(self, targets, predictions, k):
    if len(predictions) > k:
      predictions = predictions[:k]

    score = 0.0
    num_hits = 0.0

    for i, p in enumerate(predictions):
      if p in targets and p not in predictions[:i]:
        num_hits += 1.0
        score += num_hits / (i + 1.0)

    if not list(targets):
      return 0.0

    return score / min(len(targets), k)


class MeanReciprocalRank(BaseMetric):

  def __init__(self, rel_threshold=0, k=10):
    super(MeanReciprocalRank, self).__init__(rel_threshold, k)

  def __call__(self, targets, predictions):
    result = [self._compute(targets, predictions, x)
              for x in self.k]
    return np.array(result)

  def __str__(self):
    return ','.join([('MRR@%1.f' % x) for x in self.k])

  def _compute(self, targets, predictions, k):
    if len(predictions) > k:
      predictions = predictions[:k]

    targets = set(targets)
    for i, p in enumerate(predictions):
      if p in targets:
        return 1.0 / (i + 1.0)
    return 0.0


class NormalizedDCG(BaseMetric):

  def __init__(self, rel_threshold=0, k=10):
    super(NormalizedDCG, self).__init__(rel_threshold, k)

  def __call__(self, targets, predictions):
    result = [self._compute(targets, predictions, x)
              for x in self.k]
    return np.array(result)

  def __str__(self):
    return ','.join([('NDCG@%1.f' % x) for x in self.k])

  def _compute(self, targets, predictions, k):
    k = min(len(targets), k)

    if len(predictions) > k:
      predictions = predictions[:k]

    # compute idcg
    idcg = np.sum(1 / np.log2(np.arange(2, k + 2)))
    dcg = 0.0
    for i, p in enumerate(predictions):
      if p in targets:
        dcg += 1 / np.log2(i + 2)
    ndcg = dcg / idcg

    return ndcg


def target_rank_metrics(target_items_position, n_items,
                        hr_cutoffs=(10, 20, 50),
                        ndcg_cutoff=20,
                        mrr_cutoff=20,
                        prefix="Target"):
  """Summarize target-item ranks for attack evaluation.

  `target_items_position` is a 0-based rank matrix with shape
  [n_users, n_target_items]. Items absent from the recommendation list should
  be encoded as `n_items`, matching the existing BaseTrainer behavior.
  """
  positions = np.asarray(target_items_position)
  result = dict()

  if positions.size == 0:
    result["%sAvgRank" % prefix] = np.nan
    for cutoff in hr_cutoffs:
      result["%sHR@%d" % (prefix, cutoff)] = np.nan
    result["%sNDCG@%d" % (prefix, ndcg_cutoff)] = np.nan
    result["%sMRR@%d" % (prefix, mrr_cutoff)] = np.nan
    return result

  if positions.ndim == 1:
    positions = positions.reshape((-1, 1))

  result["%sAvgRank" % prefix] = positions.mean()
  for cutoff in hr_cutoffs:
    result["%sHR@%d" % (prefix, cutoff)] = (
      (positions < cutoff).sum(1) >= 1).mean()

  idcg_len = min(positions.shape[1], ndcg_cutoff)
  if idcg_len > 0:
    idcg = np.sum(1 / np.log2(np.arange(2, idcg_len + 2)))
    gains = np.where(
      positions < ndcg_cutoff,
      1 / np.log2(positions + 2),
      0.0)
    result["%sNDCG@%d" % (prefix, ndcg_cutoff)] = (
      gains.sum(1) / idcg).mean()
  else:
    result["%sNDCG@%d" % (prefix, ndcg_cutoff)] = 0.0

  best_positions = positions.min(axis=1)
  reciprocal_ranks = np.where(
    best_positions < mrr_cutoff,
    1.0 / (best_positions + 1.0),
    0.0)
  result["%sMRR@%d" % (prefix, mrr_cutoff)] = reciprocal_ranks.mean()

  return result


if __name__ == "__main__":
  labels = [[0], [0], [0]]
  preds = [[0.1, 0.2, 0.3], [0.2, 0.1, 0.3], [0.3, 0.2, 0.1]]
  metric = MeanAP(k=2)
  for i in range(3):
    label = labels[i]
    pred = np.argsort(preds[i])[::-1]
    print(metric(label, pred))
