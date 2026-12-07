
import random
import re
from collections import Counter

KEEP, EDIT, DELETE, ADD = 'keep', 'edit', 'delete', 'add'
OPS = (KEEP, EDIT, DELETE, ADD)
MASK = 'xxxx'      # IU-Xray anonymisation token: never used in targets, never accepted from the editor
_OP_RE = re.compile(r'^(keep|edit|delete|add)\s+(\d+)\s*(?::\s*(.*))?$')


# sentences
def split_sentences(text):
    """'a b . c d .' -> ['a b', 'c d']"""
    return [s.strip() for s in str(text).split('.') if s.strip()]

def join_sentences(sentences):
    return ' . '.join(sentences) + ' .' if sentences else ''


def drop_masked(sentences):
    out = []
    for s in sentences:
        t = ' '.join(w for w in s.split() if w != MASK)
        if t:
            out.append(t)
    return out
def numbered_draft(sentences, tags=None):
    if tags is None:
        return ' '.join('{} {} .'.format(i + 1, s) for i, s in enumerate(sentences))
    return ' '.join('{} [{}] {} .'.format(i + 1, t, s) for i, (s, t) in enumerate(zip(sentences, tags)))


def sentence_similarity(a, b):

    ta, tb = a.split(), b.split()
    if not ta or not tb:
        return 0.0
    overlap = sum((Counter(ta) & Counter(tb)).values())
    if overlap == 0:
        return 0.0
    p, r = overlap / len(ta), overlap / len(tb)
    return 2 * p * r / (p + r)


# training target
def align_sentences(draft, gt, min_sim=0.3):
    """Order preserving matching that maximises the summed similarity. Returns ([(i, j)], sim matrix)."""
    n, m = len(draft), len(gt)
    sim = [[sentence_similarity(d, g) for g in gt] for d in draft]
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(score[i - 1][j], score[i][j - 1])
            if sim[i - 1][j - 1] >= min_sim:
                best = max(best, score[i - 1][j - 1] + sim[i - 1][j - 1])
            score[i][j] = best
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if sim[i - 1][j - 1] >= min_sim and score[i][j] == score[i - 1][j - 1] + sim[i - 1][j - 1]:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif score[i][j] == score[i - 1][j]:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs, sim


def build_script(draft, gt, keep_sim=0.7, min_sim=0.4):

    pairs, sim = align_sentences(draft, gt, min_sim)
    gt_of_draft = dict(pairs)
    draft_of_gt = {j: i for i, j in pairs}

    adds, anchor = {}, 0
    for j, sentence in enumerate(gt):
        if j in draft_of_gt:
            anchor = draft_of_gt[j] + 1
        else:
            adds.setdefault(anchor, []).append(sentence)

    ops = [(ADD, 0, t) for t in adds.get(0, [])]
    for i in range(len(draft)):
        if i in gt_of_draft:
            j = gt_of_draft[i]
            ops.append((KEEP, i + 1, None) if sim[i][j] >= keep_sim else (EDIT, i + 1, gt[j]))
        else:
            ops.append((DELETE, i + 1, None))
        ops.extend((ADD, i + 1, t) for t in adds.get(i + 1, []))
    return ops


def format_script(ops):
    parts = []
    for op, idx, text in ops:
        parts.append('{} {} : {}'.format(op, idx, text) if op in (EDIT, ADD) else '{} {}'.format(op, idx))
    return ' ; '.join(parts)


#  applying a script
def parse_script(text):

    ops, invalid = [], 0
    for part in str(text).split(';'):
        part = part.strip()
        if not part:
            continue
        m = _OP_RE.match(part)
        if m is None:
            invalid += 1
            continue
        op, idx, body = m.group(1), int(m.group(2)), (m.group(3) or '').strip()
        if op in (EDIT, ADD) and not body:
            invalid += 1
            continue
        ops.append((op, idx, body if op in (EDIT, ADD) else None))
    return ops, invalid


def apply_script(draft, ops, invalid=0, max_delete_frac=1.0):

    n = len(draft)
    max_delete = n if max_delete_frac >= 1.0 else int(max_delete_frac * n)
    replace, deleted, adds, blocked = {}, set(), {}, 0
    for op, idx, text in ops:
        if op in (EDIT, ADD) and MASK in text.split():
            invalid += 1
        elif op == ADD:
            adds.setdefault(min(idx, n), []).append(text)
        elif not 1 <= idx <= n:
            invalid += 1
        elif op == DELETE:
            if idx in deleted:
                continue
            if len(deleted) < max_delete:
                deleted.add(idx)
            else:
                blocked += 1
        elif op == EDIT:
            replace[idx] = text
    for idx in deleted:
        replace.pop(idx, None)

    final = list(adds.get(0, []))
    for i in range(1, n + 1):
        if i not in deleted:
            final.append(replace.get(i, draft[i - 1]))
        final.extend(adds.get(i, []))

    stats = {KEEP: n - len(replace) - len(deleted), EDIT: len(replace), DELETE: len(deleted),
             ADD: sum(len(v) for v in adds.values()), 'invalid': invalid, 'blocked': blocked, 'fallback': 0}
    if not final:
        final, stats['fallback'] = list(draft), 1
    return final, stats


#  noisy drafts
def corrupt_draft(sentences, drop_prob=0.15, swap_prob=0.15, rng=random):

    s = list(sentences)
    if drop_prob > 0 and len(s) > 1:
        kept = [x for x in s if rng.random() >= drop_prob]
        s = kept or [rng.choice(s)]
    if swap_prob > 0:
        i = 0
        while i < len(s) - 1:
            if rng.random() < swap_prob:
                s[i], s[i + 1] = s[i + 1], s[i]
                i += 2
            else:
                i += 1
    return s


#  gain based targets
def report_f1(sentences, gt_sentences):

    a, b = ' '.join(sentences).split(), ' '.join(gt_sentences).split()
    scores = []
    for n in (1, 2):
        ca = Counter(zip(*[a[i:] for i in range(n)]))
        cb = Counter(zip(*[b[i:] for i in range(n)]))
        overlap = sum((ca & cb).values())
        if not ca or not cb or overlap == 0:
            scores.append(0.0)
        else:
            p, r = overlap / sum(ca.values()), overlap / sum(cb.values())
            scores.append(2 * p * r / (p + r))
    return sum(scores) / 2


def prune_script(draft, gt, ops, min_gain=0.01, protect=None):

    accepted, kept = [], []
    current = report_f1(draft, gt)
    for op, idx, text in ops:
        if op == KEEP:
            kept.append((op, idx, text))
            continue
        final, _ = apply_script(draft, accepted + [(op, idx, text)])
        score = report_f1(final, gt)
        if score - current >= min_gain or (protect is not None and op in (EDIT, ADD) and protect(text)):
            accepted.append((op, idx, text))
            kept.append((op, idx, text))
            current = score
        elif op != ADD:
            kept.append((KEEP, idx, None))
    return kept


# confidence gate

GRID = [float('-inf'), -3.0, -2.0, -1.5, -1.0, -0.7, -0.5, -0.3, -0.2, -0.1, -0.05, float('inf')]


def cands_from_segments(segments):
    cands, invalid = [], 0
    for text, conf in segments:
        ops, bad = parse_script(text)
        invalid += bad
        cands.extend((op, idx, body, conf) for op, idx, body in ops)
    return cands, invalid


def thr_for(min_conf, op):
    return min_conf.get(op, float('-inf')) if isinstance(min_conf, dict) else min_conf


def finalize(draft_sents, draft_text, cands, invalid=0, min_conf=float('-inf'), max_delete_frac=1.0):

    ops = [(op, idx, text) for op, idx, text, conf in cands if op == KEEP or conf >= thr_for(min_conf, op)]
    final, stats = apply_script(draft_sents, ops, invalid, max_delete_frac)
    stats['gated'] = len(cands) - len(ops)
    changed = stats[EDIT] + stats[DELETE] + stats[ADD] > 0
    return (join_sentences(final) if changed else draft_text), stats


def calibrate(gts, items, bleu_fn, max_delete_frac=1.0, grid=GRID):

    scores = {}
    for thr in grid:
        res = [finalize(s, t, c, i, thr, max_delete_frac)[0] for s, t, c, i in items]
        scores[thr] = bleu_fn(gts, res)
    return max(grid, key=lambda t: (scores[t], t)), scores


# teacher uncertainty

TAGS = ('high', 'mid', 'low')


def sentence_confidences(words, probs):
    """Mean teacher probability per sentence, aligned with split_sentences(' '.join(words)).
    words: draft tokens (with '.' tokens), probs: teacher probability of every token. Returns None if they do not fit."""
    if len(words) != len(probs):
        return None
    out, cur_w, cur = [], 0, []
    for w, p in zip(words, probs):
        cur.append(p)
        if w == '.':
            if cur_w:
                out.append(sum(cur) / len(cur))
            cur_w, cur = 0, []
        else:
            cur_w += 1
    if cur_w:
        out.append(sum(cur) / len(cur))
    return out


def conf_tag(conf, high=0.8, low=0.5):
    return 'high' if conf >= high else ('low' if conf < low else 'mid')


def restrict_script(ops, tags):
    """Training target: edit / delete of a sentence that is not tagged 'low' becomes keep."""
    out = []
    for op, idx, text in ops:
        if op in (EDIT, DELETE) and 1 <= idx <= len(tags) and tags[idx - 1] != 'low':
            out.append((KEEP, idx, None))
        else:
            out.append((op, idx, text))
    return out


def drop_protected(cands, tags):

    kept = [c for c in cands if not (c[0] in (EDIT, DELETE) and 1 <= c[1] <= len(tags) and tags[c[1] - 1] != 'low')]
    return kept, len(cands) - len(kept)


def op_evidence(items, tags, gts, min_conf=float('-inf'), max_delete_frac=1.0):

    stat = {t: [0, 0] for t in TAGS}
    for (sents, _, cands, _), tg, gt in zip(items, tags, gts):
        if tg is None:
            continue
        gs = split_sentences(gt)
        base = report_f1(sents, gs)
        for op, idx, body, conf in cands:
            if op not in (EDIT, DELETE) or conf < thr_for(min_conf, op) or not 1 <= idx <= len(sents):
                continue
            if body and MASK in body.split():
                continue
            final, _ = apply_script(sents, [(op, idx, body)], 0, max_delete_frac)
            stat[tg[idx - 1]][0] += 1
            stat[tg[idx - 1]][1] += int(report_f1(final, gs) > base)
    return stat


def sentence_rows(items, tags, confs, gts, ids, min_conf=float('-inf'), max_delete_frac=1.0):
    """One row per draft sentence, for the figures: image_id, sent (1-based), conf (teacher probability), tag, sim_gt (best token F1
    against any ground-truth sentence = was the sentence right?), op (keep / edit / delete as applied after the confidence gate),
    gain (report F1 change when that edit / delete is applied alone, empty for keep)."""
    rows = []
    for (sents, _, cands, _), tg, cf, gt, iid in zip(items, tags, confs, gts, ids):
        if tg is None or cf is None:
            continue
        gs = split_sentences(gt)
        base = report_f1(sents, gs)
        applied = {}
        for op, idx, body, conf in cands:
            if op in (EDIT, DELETE) and conf >= thr_for(min_conf, op) and 1 <= idx <= len(sents) and not (body and MASK in body.split()):
                applied[idx] = (op, body)
        for i, s in enumerate(sents, 1):
            op, gain = KEEP, ''
            if i in applied:
                op = applied[i][0]
                final, _ = apply_script(sents, [(op, i, applied[i][1])], 0, max_delete_frac)
                gain = report_f1(final, gs) - base
            rows.append({'image_id': iid, 'sent': i, 'conf': cf[i - 1], 'tag': tg[i - 1],
                         'sim_gt': max([sentence_similarity(s, g) for g in gs] or [0.0]), 'op': op, 'gain': gain})
    return rows


def calibrate_per_op(gts, items, bleu_fn, max_delete_frac=1.0, grid=GRID, passes=2):

    thr = {EDIT: float('inf'), DELETE: float('inf'), ADD: float('inf')}
    best = None
    for _ in range(passes):
        for op in (DELETE, EDIT, ADD):
            scored = {}
            for g in grid:
                cur = dict(thr, **{op: g})
                res = [finalize(s, t, c, i, cur, max_delete_frac)[0] for s, t, c, i in items]
                scored[g] = bleu_fn(gts, res)
            thr[op] = max(grid, key=lambda t: (scored[t], t))
            best = scored[thr[op]]
    return thr, best
