
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.edit_ops import numbered_draft

_DTYPES = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}
_LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
DRAFT_HEAD, SCRIPT_TAIL = 'draft :', 'script :'


class LLMEditor(nn.Module):
    def __init__(self, args, use_region_tokens):
        super().__init__()
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import LoraConfig, get_peft_model
        except ImportError as e:
            raise ImportError("--decoder editor needs `pip install transformers peft`") from e

        self.max_new_tokens = args.editor_max_new_tokens
        self.max_target_tokens = args.editor_max_new_tokens
        self.num_beams = args.editor_beam_size
        self.no_repeat_ngram = args.editor_no_repeat_ngram
        self.warmup_prompt = args.llm_prompt
        dtype = _DTYPES[args.llm_dtype]
        local = args.llm_local_only

        self.tok = AutoTokenizer.from_pretrained(args.llm_name, local_files_only=local)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.eos_id = self.tok.eos_token_id
        self.pad_id = self.tok.pad_token_id

        try:
            base = AutoModelForCausalLM.from_pretrained(args.llm_name, dtype=dtype, local_files_only=local)
        except (TypeError, ValueError):   # older transformers
            base = AutoModelForCausalLM.from_pretrained(args.llm_name, torch_dtype=dtype, local_files_only=local)

        hidden = base.config.hidden_size
        if hidden != args.llm_hidden_size:
            raise ValueError(
                f"--llm_hidden_size {args.llm_hidden_size} does not match {args.llm_name} "
                f"(hidden_size={hidden}); set --llm_hidden_size {hidden}")

        lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                              target_modules=_LORA_TARGETS, task_type='CAUSAL_LM')
        self.llm = get_peft_model(base, lora_cfg)
        self.embed = self.llm.get_input_embeddings()
        self.dtype = dtype
        self.hidden = hidden

        self.region_proj = None
        if use_region_tokens:
            self.region_proj = nn.Sequential(nn.Linear(args.aapr_hidden_dim, hidden), nn.LayerNorm(hidden))

    # contexts
    def warmup_context(self):
        return self.warmup_prompt

    @staticmethod
    def edit_context(draft_sentences, tags=None):
        return ' '.join(p for p in (DRAFT_HEAD, numbered_draft(draft_sentences, tags), SCRIPT_TAIL) if p)

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    # loss
    def loss(self, prefix, contexts, targets):

        B = len(contexts)
        device = self.embed.weight.device
        seqs, labels = [], []
        for c, t in zip(contexts, targets):
            c_ids = self._ids(c)
            t_ids = self._ids(t)[:self.max_target_tokens] + [self.eos_id]
            seqs.append(c_ids + t_ids)
            labels.append([-100] * len(c_ids) + t_ids)
        width = max(len(s) for s in seqs)
        ids = torch.full((B, width), self.pad_id, dtype=torch.long)
        lab = torch.full((B, width), -100, dtype=torch.long)
        mask = torch.zeros((B, width), dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, labels)):
            ids[i, :len(s)] = torch.tensor(s)
            lab[i, :len(l)] = torch.tensor(l)
            mask[i, :len(s)] = 1
        ids, lab, mask = ids.to(device), lab.to(device), mask.to(device)

        emb = self.embed(ids)
        if prefix is not None:
            K = prefix.size(1)
            emb = torch.cat([prefix.to(emb.dtype), emb], dim=1)
            mask = torch.cat([torch.ones(B, K, dtype=torch.long, device=device), mask], dim=1)
            lab = torch.cat([torch.full((B, K), -100, dtype=torch.long, device=device), lab], dim=1)

        logits = self.llm(inputs_embeds=emb, attention_mask=mask).logits
        pred = logits[:, :-1].float()
        return F.cross_entropy(pred.reshape(-1, pred.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)

    # generation
    @torch.no_grad()
    def generate(self, prefix, contexts, with_conf=False):

        B = len(contexts)
        device = self.embed.weight.device
        ids = [self._ids(c) for c in contexts]
        K = 0 if prefix is None else prefix.size(1)
        length = K + max(len(x) for x in ids)
        emb = torch.zeros(B, length, self.hidden, dtype=self.dtype, device=device)
        mask = torch.zeros(B, length, dtype=torch.long, device=device)
        for i, x in enumerate(ids):
            e = self.embed(torch.tensor(x, dtype=torch.long, device=device))
            if K:
                e = torch.cat([prefix[i].to(e.dtype), e], dim=0)
            emb[i, length - e.size(0):] = e
            mask[i, length - e.size(0):] = 1

        out = self.llm.generate(
            inputs_embeds=emb, attention_mask=mask,
            max_new_tokens=self.max_new_tokens, num_beams=self.num_beams, do_sample=False,
            no_repeat_ngram_size=self.no_repeat_ngram,
            eos_token_id=self.eos_id, pad_token_id=self.pad_id)
        texts = self.tok.batch_decode(out, skip_special_tokens=True)
        scripts = [' '.join(t.lower().split()) for t in texts]
        if not with_conf:
            return scripts
        return scripts, self._script_confidence(emb, mask, out)

    @torch.no_grad()
    def _script_confidence(self, emb, mask, out):

        B, T = out.shape
        if T == 0:
            return [[] for _ in range(B)]
        valid = (out == self.eos_id).long().cumsum(dim=1) == 0           # tokens before the first eos
        full_emb = torch.cat([emb, self.embed(out)], dim=1)
        full_mask = torch.cat([mask, valid.long()], dim=1)
        position_ids = (full_mask.cumsum(dim=1) - 1).clamp(min=0)
        try:                                                              # only the last T + 1 positions are needed
            logits = self.llm(inputs_embeds=full_emb, attention_mask=full_mask, position_ids=position_ids,
                              logits_to_keep=T + 1).logits
        except TypeError:                                                 # older transformers
            logits = self.llm(inputs_embeds=full_emb, attention_mask=full_mask, position_ids=position_ids).logits
        logits = logits[:, -(T + 1):][:, :T].float()                      # position j predicts token j
        logp = logits.gather(-1, out.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)   # [B, T]

        result = []
        for b in range(B):
            parts, cur_ids, cur_lp = [], [], []
            n_valid = int(valid[b].sum())
            for t in range(n_valid):
                tid = int(out[b, t])
                if ';' in self.tok.decode([tid]):
                    if cur_ids:
                        parts.append((cur_ids, cur_lp))
                    cur_ids, cur_lp = [], []
                else:
                    cur_ids.append(tid)
                    cur_lp.append(float(logp[b, t]))
            if cur_ids:
                parts.append((cur_ids, cur_lp))
            result.append([(' '.join(self.tok.decode(i, skip_special_tokens=True).lower().split()), sum(l) / len(l))
                           for i, l in parts])
        return result
