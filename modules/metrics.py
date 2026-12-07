import re
import warnings

import numpy as np
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from sklearn.metrics import f1_score, precision_score, recall_score


def compute_scores(gts, res, meteor=True):

    eval_res = {}

    score, _ = Bleu(4).compute_score(gts, res, verbose=0)
    for name, sc in zip(["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"], score):
        eval_res[name] = sc

    if meteor:
        try:
            scorer = Meteor()
            eval_res["METEOR"], _ = scorer.compute_score(gts, res)
            del scorer
        except Exception as e:
            warnings.warn(f"METEOR skipped ({type(e).__name__}: {e})")
            eval_res["METEOR"] = 0.0

    eval_res["ROUGE_L"], _ = Rouge().compute_score(gts, res)
    eval_res["CIDEr"], _ = Cider().compute_score(gts, res)
    return eval_res



from modules.findings import (CE_LABEL_KEYWORDS, CE_LABEL_NAMES, extract_ce_labels)  # noqa: E402,F401


def compute_ce_metrics(gts_texts, res_texts, label_names=None):
    label_names = label_names or CE_LABEL_NAMES
    gt_mat = np.stack([extract_ce_labels(t, label_names) for t in gts_texts])
    res_mat = np.stack([extract_ce_labels(t, label_names) for t in res_texts])
    return {
        'CE_PRECISION_MICRO': precision_score(gt_mat, res_mat, average='micro', zero_division=0),
        'CE_RECALL_MICRO':    recall_score(gt_mat, res_mat, average='micro', zero_division=0),
        'CE_F1_MICRO':        f1_score(gt_mat, res_mat, average='micro', zero_division=0),
        'CE_PRECISION_MACRO': precision_score(gt_mat, res_mat, average='macro', zero_division=0),
        'CE_RECALL_MACRO':    recall_score(gt_mat, res_mat, average='macro', zero_division=0),
        'CE_F1_MACRO':        f1_score(gt_mat, res_mat, average='macro', zero_division=0),
    }
