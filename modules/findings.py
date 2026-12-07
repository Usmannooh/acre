
import re

import numpy as np

# Keyword based clinical-efficacy check. It is a cheap early signal only and is
# NOT a replacement for CheXbert-F1 / RadGraph-F1. Enabled with --ce_metrics.
CE_LABEL_KEYWORDS = {
    'Cardiomegaly':               ['cardiomegaly', 'enlarged heart', 'heart is enlarged', 'cardiac enlargement'],
    'Enlarged Cardiomediastinum': ['widened mediastinum', 'mediastinal widening', 'enlarged mediastinum'],
    'Lung Opacity':               ['opacity', 'opacities', 'opacification'],
    'Lung Lesion':                ['lesion', 'nodule', 'mass'],
    'Edema':                      ['edema', 'vascular congestion', 'pulmonary congestion'],
    'Consolidation':              ['consolidation', 'airspace disease'],
    'Pneumonia':                  ['pneumonia'],
    'Atelectasis':                ['atelectasis', 'atelectatic', 'volume loss'],
    'Pneumothorax':               ['pneumothorax'],
    'Pleural Effusion':           ['effusion'],
    'Pleural Other':              ['pleural thickening', 'pleural scarring'],
    'Fracture':                   ['fracture'],
    'Support Devices':            ['catheter', 'pacemaker', 'picc line', 'hardware', 'sternotomy wire'],
}
CE_LABEL_NAMES = list(CE_LABEL_KEYWORDS.keys())

_NEGATION_CUES = [
    'no ', 'not ', 'without ', 'no evidence of', 'free of', 'negative for',
    'rule out', 'ruled out', 'resolved', 'clear of', 'absence of',
]


def _is_negated(text, match_start):
    """Negation cue inside the SAME sentence (bounded by the previous '.')."""
    sentence_start = text.rfind('.', 0, match_start) + 1
    window = text[sentence_start:match_start]
    return any(cue in window for cue in _NEGATION_CUES)


def extract_ce_labels(text, label_names=None):
    label_names = label_names or CE_LABEL_NAMES
    text = str(text).lower()
    vec = np.zeros(len(label_names), dtype=int)
    for i, label in enumerate(label_names):
        for kw in CE_LABEL_KEYWORDS[label]:
            if any(not _is_negated(text, m.start()) for m in re.finditer(re.escape(kw), text)):
                vec[i] = 1
                break
    return vec



# words of findings that are rare but matter (also used to keep their sentences in the editor targets, see prune_script)
EXTRA_FINDING_WORDS = ['emphysema', 'granuloma', 'granulomatous', 'scoliosis', 'hernia', 'osteophyte', 'degenerative',
                       'calcified', 'calcification', 'infiltrate', 'tortuous', 'hyperinflat', 'kyphosis', 'deformity',
                       'thickening', 'scarring', 'nodular', 'rib fracture', 'cardiomegaly']
FINDING_WORDS = sorted({kw for kws in CE_LABEL_KEYWORDS.values() for kw in kws} | set(EXTRA_FINDING_WORDS))


def mentions_finding(text):

    t = str(text).lower()
    return any(w in t for w in FINDING_WORDS)


def finding_table(gts, drafts, finals, label_names=None):

    label_names = label_names or CE_LABEL_NAMES
    g = np.stack([extract_ce_labels(t, label_names) for t in gts])
    mats = {'draft': np.stack([extract_ce_labels(t, label_names) for t in drafts]),
            'final': np.stack([extract_ce_labels(t, label_names) for t in finals])}

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else float('nan')
        r = tp / (tp + fn) if tp + fn else float('nan')
        f = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float('nan')
        return p, r, f

    rows = []
    for i, name in enumerate(list(label_names) + ['micro']):
        row = {'finding': name}
        sel = slice(None) if name == 'micro' else slice(i, i + 1)
        gi = g[:, sel]
        row['n_gt'] = int(gi.sum())
        for kind, m in mats.items():
            mi = m[:, sel]
            tp, fp, fn = int((gi * mi).sum()), int(((1 - gi) * mi).sum()), int((gi * (1 - mi)).sum())
            row[kind + '_precision'], row[kind + '_recall'], row[kind + '_f1'] = prf(tp, fp, fn)
        rows.append(row)
    return rows
