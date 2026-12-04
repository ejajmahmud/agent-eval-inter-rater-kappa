"""Core inter-rater reliability metrics (Cohen's kappa, weighted kappa, Fleiss' kappa)."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class PairwiseKappaResult:
    rater_a: str
    rater_b: str
    n_items: int
    percent_agreement: float
    cohens_kappa: float
    weighted_kappa: Optional[float]
    interpretation: str
    labels: List[Any]
    confusion_matrix: Dict[str, Dict[str, int]]


@dataclass
class MultiRaterReport:
    n_items: int
    n_raters: int
    labels: List[Any]
    fleiss_kappa: float
    mean_pairwise_kappa: float
    raw_agreement: float
    interpretation: str
    pairwise_results: List[PairwiseKappaResult] = field(default_factory=list)
    disputed_item_ids: List[str] = field(default_factory=list)


def interpret_kappa(kappa: float) -> str:
    if kappa < 0.0:
        return "Poor"
    if kappa <= 0.20:
        return "Slight"
    if kappa <= 0.40:
        return "Fair"
    if kappa <= 0.60:
        return "Moderate"
    if kappa <= 0.80:
        return "Substantial"
    return "Almost Perfect"


class InterRaterAgreementAnalyzer:
    """Computes Cohen's kappa, weighted kappa, Fleiss' kappa, and confusion matrices."""

    @staticmethod
    def confusion_matrix(
        ratings_a: Sequence[Any],
        ratings_b: Sequence[Any],
        labels: Optional[Sequence[Any]] = None,
    ) -> Tuple[List[Any], Dict[str, Dict[str, int]]]:
        if len(ratings_a) != len(ratings_b):
            raise ValueError("Rater sequences must have equal length")
        if labels is None:
            uniq = list(dict.fromkeys(list(ratings_a) + list(ratings_b)))
            try:
                uniq = sorted(uniq)
            except TypeError:
                pass
            label_list = uniq
        else:
            label_list = list(labels)

        cm: Dict[str, Dict[str, int]] = {
            str(r): {str(c): 0 for c in label_list} for r in label_list
        }
        for a, b in zip(ratings_a, ratings_b):
            cm.setdefault(str(a), {str(c): 0 for c in label_list})
            cm[str(a)][str(b)] = cm[str(a)].get(str(b), 0) + 1
        return label_list, cm

    def cohens_kappa(
        self,
        ratings_a: Sequence[Any],
        ratings_b: Sequence[Any],
        rater_a: str = "rater_a",
        rater_b: str = "rater_b",
        weights: Optional[str] = None,
    ) -> PairwiseKappaResult:
        if len(ratings_a) != len(ratings_b):
            raise ValueError("ratings_a and ratings_b must have equal length")
        pairs = [(a, b) for a, b in zip(ratings_a, ratings_b) if a is not None and b is not None]
        if not pairs:
            raise ValueError("No valid paired ratings available")

        pa = [p[0] for p in pairs]
        pb = [p[1] for p in pairs]
        n = len(pairs)
        labels, cm = self.confusion_matrix(pa, pb)
        k = len(labels)

        po = sum(1 for a, b in pairs if a == b) / n
        counts_a = {lbl: sum(1 for x in pa if x == lbl) for lbl in labels}
        counts_b = {lbl: sum(1 for x in pb if x == lbl) for lbl in labels}
        pe = sum((counts_a[lbl] / n) * (counts_b[lbl] / n) for lbl in labels)

        if abs(1.0 - pe) < 1e-12:
            kappa = 1.0 if abs(po - 1.0) < 1e-12 else 0.0
        else:
            kappa = (po - pe) / (1.0 - pe)

        weighted_k: Optional[float] = None
        if weights is not None:
            if weights not in ("linear", "quadratic"):
                raise ValueError(f"Unsupported weight scheme: {weights!r}")
            if k <= 1:
                weighted_k = 1.0
            else:
                denom = k - 1
                num_obs = 0.0
                num_exp = 0.0
                for i, li in enumerate(labels):
                    for j, lj in enumerate(labels):
                        diff = abs(i - j) / denom
                        w = diff if weights == "linear" else diff * diff
                        obs = cm[str(li)][str(lj)] / n
                        exp = (counts_a[li] / n) * (counts_b[lj] / n)
                        num_obs += w * obs
                        num_exp += w * exp
                if abs(num_exp) < 1e-12:
                    weighted_k = 1.0 if abs(num_obs) < 1e-12 else 0.0
                else:
                    weighted_k = 1.0 - (num_obs / num_exp)

        score_for_interp = weighted_k if weighted_k is not None else kappa
        return PairwiseKappaResult(
            rater_a=rater_a,
            rater_b=rater_b,
            n_items=n,
            percent_agreement=round(po, 6),
            cohens_kappa=round(kappa, 6),
            weighted_kappa=round(weighted_k, 6) if weighted_k is not None else None,
            interpretation=interpret_kappa(score_for_interp),
            labels=labels,
            confusion_matrix=cm,
        )

    def fleiss_kappa(self, item_ratings: Sequence[Sequence[Any]]) -> Tuple[float, float, List[Any]]:
        if not item_ratings:
            raise ValueError("item_ratings cannot be empty")
        n_items = len(item_ratings)
        n_raters = len(item_ratings[0])
        if n_raters < 2:
            raise ValueError("Fleiss' kappa requires at least 2 raters per item")
        if any(len(row) != n_raters for row in item_ratings):
            raise ValueError("All items must have the same number of raters for Fleiss' kappa")

        labels = list(dict.fromkeys(v for row in item_ratings for v in row))
        try:
            labels = sorted(labels)
        except TypeError:
            pass
        label_idx = {lbl: idx for idx, lbl in enumerate(labels)}
        k = len(labels)

        total_assignments = n_items * n_raters
        col_sums = [0] * k
        p_i_sum = 0.0

        for row in item_ratings:
            counts = [0] * k
            for val in row:
                counts[label_idx[val]] += 1
            for j, c in enumerate(counts):
                col_sums[j] += c
            sum_sq = sum(c * c for c in counts)
            p_i = (sum_sq - n_raters) / (n_raters * (n_raters - 1))
            p_i_sum += p_i

        p_bar = p_i_sum / n_items
        p_e = sum((c / total_assignments) ** 2 for c in col_sums)

        if abs(1.0 - p_e) < 1e-12:
            fk = 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
        else:
            fk = (p_bar - p_e) / (1.0 - p_e)
        return round(fk, 6), round(p_bar, 6), labels

    def analyze_judges(
        self,
        annotations: Dict[str, Sequence[Any]],
        item_ids: Optional[Sequence[str]] = None,
        weights: Optional[str] = None,
    ) -> MultiRaterReport:
        if len(annotations) < 2:
            raise ValueError("At least 2 raters/judges are required")
        rater_names = list(annotations.keys())
        n_items = len(annotations[rater_names[0]])
        if n_items == 0:
            raise ValueError("Annotations must contain at least 1 item")
        if any(len(annotations[r]) != n_items for r in rater_names):
            raise ValueError("All raters must annotate the same number of items")

        ids = list(item_ids) if item_ids is not None else [f"item-{i}" for i in range(n_items)]
        if len(ids) != n_items:
            raise ValueError("item_ids length must match number of annotated items")

        item_matrix = [[annotations[r][i] for r in rater_names] for i in range(n_items)]
        fk, raw_agree, labels = self.fleiss_kappa(item_matrix)

        pairwise: List[PairwiseKappaResult] = []
        for i in range(len(rater_names)):
            for j in range(i + 1, len(rater_names)):
                ra, rb = rater_names[i], rater_names[j]
                pairwise.append(self.cohens_kappa(annotations[ra], annotations[rb], ra, rb, weights=weights))

        mean_pw = round(sum(p.cohens_kappa for p in pairwise) / len(pairwise), 6) if pairwise else 0.0
        disputed = [ids[i] for i, row in enumerate(item_matrix) if len(set(row)) > 1]

        return MultiRaterReport(
            n_items=n_items,
            n_raters=len(rater_names),
            labels=labels,
            fleiss_kappa=fk,
            mean_pairwise_kappa=mean_pw,
            raw_agreement=raw_agree,
            interpretation=interpret_kappa(fk),
            pairwise_results=pairwise,
            disputed_item_ids=disputed,
        )
