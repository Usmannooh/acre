import contextlib
import random

import torch
import torch.nn as nn

from modules.anatomical_guided import AnatomicalGuidedModule
from modules.aapr import AnatomyAnchoredPrototypeRouting
from modules.base_cmn import BaseCMN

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

       
    #  forward
    def forward(self, images, captions=None, mode='train', update_opts=None):

       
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

