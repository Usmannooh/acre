import contextlib
import random

import torch
import torch.nn as nn

from modules.anatomical_guided import AnatomicalGuidedModule
from modules.aapr import AnatomyAnchoredPrototypeRouting
from modules.base_cmn import BaseCMN
from modules.visual_extractor import RVFE
from modules.edit_ops import (OPS, TAGS, build_script, cands_from_segments, conf_tag, corrupt_draft, drop_masked,
                              drop_protected, format_script, prune_script, restrict_script,
                              sentence_confidences, split_sentences)
from modules.findings import mentions_finding
from modules.edit_gate import finalize_capped
from modules.llm_editor import LLMEditor


class acre(nn.Module):


    def __init__(self, args, tokenizer):
        super().__init__()
        self.args = args
        self.tokenizer = tokenizer
        self.is_iu_xray = args.dataset_name == 'iu_xray'
        self.decoder = args.decoder

        self.visual_extractor = RVFE(args)
        self.encoder_decoder = BaseCMN(args, tokenizer)

        self.anat_weight = args.anat_weight
        num_views = 2 if self.is_iu_xray else 1
        if not args.use_anatomical_guided:
            self.anat_guided = None
        elif args.use_aapr:
            self.anat_guided = AnatomyAnchoredPrototypeRouting(args, num_views=num_views)
        else:
            self.anat_guided = AnatomicalGuidedModule(args, num_views=num_views)


        self.has_editor = self.decoder in ('llm_editor', 'llm_decoder')
        self.use_region_tokens = self.has_editor and bool(args.editor_region_tokens)
        if self.use_region_tokens and not isinstance(self.anat_guided, AnatomyAnchoredPrototypeRouting):
            raise ValueError("--editor_region_tokens true needs --use_aapr (region tokens are the AAPR tokens)")


        self.editor = LLMEditor(args, self.use_region_tokens) if self.has_editor else None

        self.warmup_epochs = args.warmup_epochs
        self.region_control = args.region_control
        self.noisy_drafts = args.draft_source == 'noisy'
        self.draft_beam = args.draft_beam
        self.draft_temperature = args.draft_temperature
        self.draft_drop_prob = args.draft_drop_prob
        self.draft_swap_prob = args.draft_swap_prob
        self.keep_sim = args.edit_keep_sim
        self.min_sim = args.edit_min_sim
        self.max_delete_frac = args.max_delete_frac
        self.min_gain = args.edit_min_gain
        # confidence gate: 'auto' = threshold chosen on the validation set every epoch (stored in the checkpoint)
        self.edit_gate_auto = args.edit_min_conf == 'auto'
        self.edit_fixed_conf = None if self.edit_gate_auto else float(args.edit_min_conf)
        if self.editor is not None:
            self.register_buffer('edit_thr', torch.tensor(float('-inf')))
            self.register_buffer('edit_thr_op', torch.full((3,), float('-inf')))
        self.edit_gate_per_op = bool(args.edit_gate_per_op)
        self.keep_findings = bool(args.edit_keep_findings)
        self.base_conf = bool(args.base_conf)
        self.edit_only_low = bool(args.edit_only_low)
        self.conf_high, self.conf_low = args.conf_high, args.conf_low
        self.conf_bucket = args.conf_bucket
        self.conf_low_q, self.conf_high_q = args.conf_low_q, args.conf_high_q
        self.conf_control = args.conf_control
        self.conf_shuffle_skipped = 0
        self.conf_pool_size = 5000
        self._conf_pool = []
        if self.editor is not None:
            self.register_buffer('conf_cuts', torch.tensor([args.conf_low, args.conf_high]))
        self.tag_counts = dict.fromkeys(TAGS, 0)      # tags seen in the last evaluation
        self.protected = 0
        self.edit_active = False
        self.shuffle_skipped = 0        # batches of size 1, where region tokens cannot be shuffled
        self.max_add = int(getattr(args, 'max_add_per_report', 0)) or None
        self.freeze_base = False

    # two-stage: base model from a stage-1 checkpoint
    _BASE_PREFIXES = ('visual_extractor.', 'encoder_decoder.', 'anat_guided.')

    def _base_modules(self):
        return [m for m in (self.visual_extractor, self.encoder_decoder, self.anat_guided) if m is not None]

    def load_base(self, path):
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        state = ckpt.get('state_dict', ckpt)
        sub = {k: v for k, v in state.items() if k.startswith(self._BASE_PREFIXES)}
        own = {k for k in self.state_dict() if k.startswith(self._BASE_PREFIXES)}
        missing, unexpected = sorted(own - set(sub)), sorted(set(sub) - own)
        if missing or unexpected:
            raise RuntimeError('base checkpoint {} does not match this model (stage 1 and stage 2 need the same '
                               '--use_aapr / --d_model / vocabulary flags). missing: {} unexpected: {}'.format(
                                   path, missing[:5], unexpected[:5]))
        self.load_state_dict(sub, strict=False)
        print('base model loaded from {} (epoch {}, {} tensors)'.format(path, ckpt.get('epoch', '?'), len(sub)))
        if getattr(self.args, 'freeze_base', False):
            self.freeze_base = True
            for m in self._base_modules():
                for p in m.parameters():
                    p.requires_grad_(False)
                m.eval()
            print('base model frozen: only the LLM is trained')

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, 'freeze_base', False):
            for m in self._base_modules():
                m.eval()
        return self

    #  helpers
    def set_epoch(self, epoch):
        self.edit_active = self.decoder == 'llm_editor' and epoch > self.warmup_epochs

    def current_min_conf(self):
        if not self.edit_gate_auto:
            return self.edit_fixed_conf
        if self.edit_gate_per_op:
            return dict(zip(('edit', 'delete', 'add'), self.edit_thr_op.tolist()))
        return float(self.edit_thr)

    def llm_parameters(self):
        if self.editor is None:
            return []
        return [p for p in self.editor.parameters() if p.requires_grad]

    def checkpoint_state_dict(self):
        sd = self.state_dict()
        if self.editor is not None:
            sd = {k: v for k, v in sd.items()
                  if not k.startswith('editor.') or 'lora_' in k or 'region_proj' in k}
        return sd

    def _extract_visual(self, images):
        if self.is_iu_xray:
            att_0, fc_0 = self.visual_extractor(images[:, 0])
            att_1, fc_1 = self.visual_extractor(images[:, 1])
            return torch.cat((att_0, att_1), dim=1), torch.cat((fc_0, fc_1), dim=1)     # [B, 98, d_vf]
        return self.visual_extractor(images)                                           # [B, 49, d_vf]

    def _region_module(self, att_feats):
        if self.anat_guided is None:
            return att_feats, None, None
        if self.use_region_tokens:
            return self.anat_guided(att_feats, return_tokens=True)
        att_feats, anat_loss = self.anat_guided(att_feats)
        return att_feats, anat_loss, None

    def _prefix(self, region_tokens):
        if not self.use_region_tokens:
            return None
        tokens = region_tokens.detach()
        if self.region_control == 'shuffle':
            B = tokens.size(0)
            if B > 1:
                tokens = torch.roll(tokens, shifts=random.randint(1, B - 1), dims=0)   # nobody keeps its own tokens
            else:
                self.shuffle_skipped += 1
        return self.editor.region_proj(tokens)

    @torch.no_grad()
    def _score_draft(self, fc_feats, att_feats, tokens):
        ed = self.encoder_decoder
        was_training = ed.training
        ed.eval()
        seq = torch.cat([tokens.new_zeros(tokens.size(0), 1), tokens], dim=1)        # BOS (0) + draft
        logp = ed(fc_feats, att_feats, seq, mode='forward')                          # [B, T, V+1]
        ed.train(was_training)
        return logp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).exp()

    def _drafts_with_conf(self, tokens, probs):
        """tokens [B, T], probs [B, T] (or None) -> (texts, sentences, sentence confidences or None) per report."""
        texts = self.tokenizer.decode_batch(tokens.cpu().numpy())
        sents = [split_sentences(t) for t in texts]
        if probs is None:
            return texts, sents, [None] * len(sents)
        probs = probs.cpu().tolist()
        confs = []
        for text, p, s in zip(texts, probs, sents):
            words = text.split()
            c = sentence_confidences(words, p[:len(words)])
            confs.append(c if c is not None and len(c) == len(s) else [None] * len(s))
        return texts, sents, confs

    def _cuts(self, train):
        if self.conf_bucket == 'raw':
            return self.conf_low, self.conf_high
        if train:
            if not self._conf_pool:
                return self.conf_low, self.conf_high
            q = torch.quantile(torch.tensor(self._conf_pool), torch.tensor([self.conf_low_q, self.conf_high_q]))
            return float(q[0]), float(q[1])
        lo, hi = self.conf_cuts.tolist()
        return lo, hi

    def fit_conf_cuts(self, confs):
        """confs: sentence confidences of a whole split (validation). Sets the evaluation cuts."""
        flat = [c for r in confs if r for c in r if c is not None]
        if flat:
            q = torch.quantile(torch.tensor(flat), torch.tensor([self.conf_low_q, self.conf_high_q]))
            self.conf_cuts.copy_(q)

    def _tag(self, confs, train):
        if confs is None or any(c is None for c in confs):
            return None if confs is None else ['mid'] * len(confs)
        lo, hi = self._cuts(train)
        return [conf_tag(c, hi, lo) for c in confs]

    def _shuffle_tags(self, tags):
        if self.conf_control != 'shuffle' or tags is None:
            return tags
        if len(tags) < 2:
            self.conf_shuffle_skipped += 1
            return tags
        tags = list(tags)
        random.shuffle(tags)
        return tags

    @torch.no_grad()
    def _training_drafts(self, fc_feats, att_feats):
        ed = self.encoder_decoder
        was_training = ed.training
        if self.noisy_drafts:
            ed.train()
            if self.draft_temperature > 0:
                opts = {'beam_size': 1, 'sample_n': 1, 'sample_method': 'sample', 'temperature': self.draft_temperature}
            else:       # dropout only: errors like the ones the base model makes on unseen images
                opts = {'beam_size': 1, 'sample_n': 1, 'sample_method': 'greedy'}
        else:
            ed.eval()
            opts = {'beam_size': self.draft_beam, 'sample_n': 1,
                    'sample_method': 'greedy' if self.draft_beam == 1 else 'beam_search'}
        try:
            try:
                tokens, _ = ed(fc_feats, att_feats, mode='sample', update_opts=opts)
            except AssertionError:      # NaN log-probabilities in the beam search: greedy fallback for this batch
                tokens, _ = ed(fc_feats, att_feats, mode='sample',
                               update_opts={'beam_size': 1, 'sample_n': 1, 'sample_method': 'greedy'})
        finally:
            ed.train(was_training)
        probs = self._score_draft(fc_feats, att_feats, tokens) if self.base_conf else None
        _, sentences, confs = self._drafts_with_conf(tokens, probs)
        if self.base_conf:
            self._conf_pool = (self._conf_pool + [c for r in confs for c in r if c is not None])[-self.conf_pool_size:]
        tags = [self._tag(c, train=True) for c in confs]
        if self.noisy_drafts:        # the tag travels with its sentence
            pairs = [corrupt_draft(list(zip(s, t if t is not None else [None] * len(s))),
                                   self.draft_drop_prob, self.draft_swap_prob) for s, t in zip(sentences, tags)]
            sentences = [[x for x, _ in p] for p in pairs]
            tags = [[y for _, y in p] if t is not None else None for p, t in zip(pairs, tags)]
        tags = [self._shuffle_tags(t) for t in tags]
        return sentences, tags

    def _editor_terms(self, fc_feats, att_feats, region_tokens, captions):
        """Editor loss for one training batch."""
        B = captions.size(0)
        gt_texts = self.tokenizer.decode_batch(captions[:, 1:].cpu().numpy())
        prefix = self._prefix(region_tokens)
        terms = {}

        if not self.edit_active:                       # warm-up: write the ground-truth report
            contexts = [self.editor.warmup_context()] * B
            targets = gt_texts
        else:
            drafts, draft_tags = self._training_drafts(fc_feats, att_feats)
            contexts, targets = [], []
            counts = dict.fromkeys(OPS, 0)
            low = n_tags = 0
            for draft, tags, gt in zip(drafts, draft_tags, gt_texts):
                gt_sents = drop_masked(split_sentences(gt))
                ops = build_script(draft, gt_sents, self.keep_sim, self.min_sim)
                if self.min_gain > 0:       # train to change the draft only where the change pays off
                    ops = prune_script(draft, gt_sents, ops, self.min_gain,
                                       protect=mentions_finding if self.keep_findings else None)
                if tags is not None:
                    if self.edit_only_low:      # train to leave confident sentences alone
                        ops = restrict_script(ops, tags)
                    low += tags.count('low')
                    n_tags += len(tags)
                for op, _, _ in ops:
                    counts[op] += 1
                contexts.append(self.editor.edit_context(draft, tags))
                targets.append(format_script(ops))
            for op in OPS:
                terms['editor_target_' + op] = torch.tensor(counts[op] / B)
            if n_tags:
                terms['editor_draft_low_frac'] = torch.tensor(low / n_tags)

        terms['editor_loss'] = self.editor.loss(prefix, contexts, targets)
        return terms

    @torch.no_grad()
    def _edit(self, fc_feats, att_feats, region_tokens, update_opts=None):
        """Evaluation: base-model draft -> edit script written by the editor -> final report."""
        tokens, _ = self.encoder_decoder(fc_feats, att_feats, mode='sample', update_opts=update_opts or {})
        probs = self._score_draft(fc_feats, att_feats, tokens) if self.base_conf else None
        draft_texts, draft_sents, confs = self._drafts_with_conf(tokens, probs)
        draft_tags = [self._shuffle_tags(self._tag(c, train=False)) for c in confs]

        prefix = self._prefix(region_tokens)
        scripts, segments = self.editor.generate(
            prefix, [self.editor.edit_context(s, t) for s, t in zip(draft_sents, draft_tags)], with_conf=True)

        # every operation keeps its confidence, so the threshold can be chosen afterwards (trainer: on the val set)
        items = []
        for text, sents, tags, seg in zip(draft_texts, draft_sents, draft_tags, segments):
            cands, invalid = cands_from_segments(seg)
            if tags is not None:
                for t in tags:
                    self.tag_counts[t] += 1
                if self.edit_only_low:      # only low-confidence sentences may be edited / deleted
                    cands, removed = drop_protected(cands, tags)
                    self.protected += removed
            items.append((sents, text, cands, invalid))
        min_conf = self.current_min_conf()
        finals, stats = [], []
        for sents, text, cands, invalid in items:
            final, st = finalize_capped(sents, text, cands, invalid, min_conf, self.max_delete_frac, self.max_add)
            finals.append(final)
            stats.append(st)
        return finals, {'draft': draft_texts, 'script': scripts, 'stats': stats, 'items': items, 'tags': draft_tags, 'confs': confs}

    #  forward
    def forward(self, images, captions=None, mode='train', update_opts=None):

        # frozen base model: no graph through the visual extractor / region module
        with (torch.no_grad() if self.freeze_base else contextlib.nullcontext()):
            att_feats, fc_feats = self._extract_visual(images)
            att_feats, anat_loss, region_tokens = self._region_module(att_feats)

        if mode == 'train':
            if self.freeze_base:     # stage 2: only the editor learns, no base-model forward pass / loss
                return None, self._editor_terms(fc_feats, att_feats, region_tokens, captions)
            output = self.encoder_decoder(fc_feats, att_feats, captions, mode='forward')

            aux_losses = {}
            if anat_loss is not None:
                aux_losses['anat'] = self.anat_weight * anat_loss
            if self.editor is not None:
                aux_losses.update(self._editor_terms(fc_feats, att_feats, region_tokens, captions))
            return output, aux_losses

        if mode == 'sample':
            output_tokens, output_probs = self.encoder_decoder(
                fc_feats, att_feats, mode='sample', update_opts=update_opts or {})
            return self.tokenizer.decode_batch(output_tokens.cpu().numpy()), output_probs

        if mode == 'confs':
            tokens, _ = self.encoder_decoder(fc_feats, att_feats, mode='sample', update_opts=update_opts or {})
            return self._drafts_with_conf(tokens, self._score_draft(fc_feats, att_feats, tokens))[2]

        if mode == 'llm_decoder':      
            if self.decoder != 'llm_decoder':
                raise ValueError("mode='llm_decoder' needs --decoder llm_decoder")
            prefix = self._prefix(region_tokens)
            return self.editor.generate(prefix, [self.editor.warmup_context()] * att_feats.size(0)), None

        if mode == 'edit':
            if self.editor is None:
                raise ValueError("mode='edit' needs --decoder llm_editor")
            return self._edit(fc_feats, att_feats, region_tokens, update_opts)

        raise ValueError("mode must be 'train', 'sample', 'edit', 'confs' or 'llm_decoder'")
