
from modules.edit_ops import ADD, DELETE, EDIT, GRID, finalize, thr_for


#scorers
def bleu4(gts, res):
    from pycocoevalcap.bleu.bleu import Bleu
    score, _ = Bleu(4).compute_score({i: [g] for i, g in enumerate(gts)}, {i: [r] for i, r in enumerate(res)}, verbose=0)
    return score[3]

def cider(gts, res):
    from pycocoevalcap.cider.cider import Cider
    score, _ = Cider().compute_score({i: [g] for i, g in enumerate(gts)}, {i: [r] for i, r in enumerate(res)})
    return score


class GateObjective(object):
    PENALTY = 10.0

    def __init__(self, gts, drafts, cider_weight=0.5, cider_tol=0.0, bleu_fn=bleu4, cider_fn=cider):
        self.weight = float(cider_weight)
        self.tol = None if cider_tol is None or cider_tol < 0 else float(cider_tol)
        self.bleu_fn, self.cider_fn = bleu_fn, cider_fn
        self.floor = None
        if self.tol is not None:
            self.floor = cider_fn(gts, drafts) - self.tol

    def __call__(self, gts, res):
        score = self.bleu_fn(gts, res)
        if self.weight > 0 or self.floor is not None:
            c = self.cider_fn(gts, res)
            score += self.weight * c
            if self.floor is not None and c < self.floor:
                score -= self.PENALTY + (self.floor - c)
        return score
#add cap
def finalize_capped(draft_sents, draft_text, cands, invalid=0, min_conf=float('-inf'), max_delete_frac=1.0, max_add=None):

    dropped = 0
    if max_add:
        passing = [k for k, c in enumerate(cands) if c[0] == ADD and c[3] >= thr_for(min_conf, ADD)]
        if len(passing) > max_add:
            drop = set(sorted(passing, key=lambda k: -cands[k][3])[max_add:])    # sorted() is stable: ties keep the earlier add
            cands = [c for k, c in enumerate(cands) if k not in drop]
            dropped = len(drop)
    final, stats = finalize(draft_sents, draft_text, cands, invalid, min_conf, max_delete_frac)
    stats['gated'] += dropped
    return final, stats


# calibration
def calibrate_capped(gts, items, score_fn, max_delete_frac=1.0, max_add=None, grid=GRID):

    scores = {}
    for thr in grid:
        res = [finalize_capped(s, t, c, i, thr, max_delete_frac, max_add)[0] for s, t, c, i in items]
        scores[thr] = score_fn(gts, res)
    return max(grid, key=lambda t: (scores[t], t)), scores


def calibrate_per_op_capped(gts, items, score_fn, max_delete_frac=1.0, max_add=None, grid=GRID, passes=2):

    thr = {EDIT: float('inf'), DELETE: float('inf'), ADD: float('inf')}
    best = None
    for _ in range(passes):
        for op in (DELETE, EDIT, ADD):
            scored = {}
            for g in grid:
                cur = dict(thr, **{op: g})
                res = [finalize_capped(s, t, c, i, cur, max_delete_frac, max_add)[0] for s, t, c, i in items]
                scored[g] = score_fn(gts, res)
            thr[op] = max(grid, key=lambda t: (scored[t], t))
            best = scored[thr[op]]
    return thr, best
