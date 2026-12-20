import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import argparse
import json
import random
import sys

import numpy as np
import torch

from models.acre import acre
from modules.loss import compute_loss
from modules.metrics import compute_scores
from modules.my_dataloaders import R2DataLoader
from modules.optimizers import build_optimizer, build_lr_scheduler
from modules.tokenizers import Tokenizer
from modules.trainer import Trainer


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


_DECODER_ALIASES = {'teacher': 'base', 'editor': 'llm_editor', 'student': 'llm_decoder'}


def decoder_name(value):
    """--decoder: the old names teacher / editor / student are accepted as aliases of base / llm_editor / llm_decoder."""
    return _DECODER_ALIASES.get(value, value)


def save_config(args, argv):
    """All arguments of the run -> <record_dir>/config.json (config_2.json, ... if the folder already holds one)."""
    os.makedirs(args.record_dir, exist_ok=True)
    path, n = os.path.join(args.record_dir, 'config.json'), 1
    while os.path.exists(path):
        n += 1
        path = os.path.join(args.record_dir, 'config_{}.json'.format(n))
    config = dict(vars(args))
    config['_command_line'] = list(argv)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, sort_keys=True, default=str)
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser()

    # MIMIC-CXR PATHS
    # parser.add_argument('--embedding_path', type=str, default='./data/embedding/embeddings.txt')
    # parser.add_argument('--image_dir', type=str, default=r'/root/autodl-tmp/data/mimic_cxr/images')
    # parser.add_argument('--ann_path', type=str,   default=r'./data/mimic_cxr/annotationChex_mi.json')
    # parser.add_argument('--vocab_path', type=str, default=r'./data/vocabmimic.pkl')
    # parser.add_argument('--save_dir', type=str,   default=r'./records_mi/1.fullmodel,help='checkpoints and csv outputs')
    # parser.add_argument('--record_dir', type=str, default=r'./records_mi/1.fullmodel, help='logs, results csv, captions')

    # ========= DATA =========
    parser.add_argument('--image_dir', type=str, default=r'E:\usman\DATA_SETS\data\iu_xray\images', help='folder with the IU-Xray images')
    parser.add_argument('--ann_path', type=str, default='./data/iu_xray/annotation.json')
    parser.add_argument('--embedding_path', type=str, default='./data/embedding/embeddings.txt', help='pretrained word embeddings')
    parser.add_argument('--dataset_name', type=str, default='iu_xray', choices=['iu_xray', 'mimic_cxr'])
    parser.add_argument('--threshold', type=int, default=3, help='min word count for the vocabulary')
    parser.add_argument('--num_workers', type=int, default=0, help='dataloader workers (keep 0 on Windows)')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--max_seq_length', type=int, default=50, help='max report length in tokens')

    # ========= OUTPUT =========
    parser.add_argument('--save_dir', type=str, default=r'D:\acre\iu\ccbin', help='checkpoints and csv outputs') #D:\r2lm\2.llm_editor\llm_editor\clean
    parser.add_argument('--record_dir', type=str, default=r'D:\acre\iu\ccbin', help='logs, results csv, captions')

    # ========= TWO-STAGE: frozen base model + LLM editor / LLM decoder =========
    parser.add_argument('--decoder', type=decoder_name, default='llm_editor', choices=['base', 'llm_editor', 'llm_decoder'], help="base: ")
    parser.add_argument('--base_ckpt', '--teacher_ckpt', dest='base_ckpt', type=str, default=r'D:\acre\iu\4.PTH\iu\2.AAPR_BASE_521-195.pth', help='stage 2: checkpoint of a finished ') # r'D:\acre\iu\4.PTH\iu\2.AAPR_BASE_521-195.pth'
    parser.add_argument('--freeze_base', '--freeze_teacher', dest='freeze_base', type=str2bool, nargs='?', const=True,default=True, help='stage 2: the loaded base model is frozen , only the LLM is trained. Needs --decoder llm_editor or llm_decoder and --base_ckpt')

    parser.add_argument('--gate_cider_weight', type=float, default=0.5, help='objective of the confidence gate on the val set: BLEU_4 + weight * CIDEr. 0 = BLEU_4 only ')
    parser.add_argument('--max_add_per_report', type=int, default=0, help="evaluation: at most this many 'add' operations per report (the most confident ones stay). 0 = no limit")
    parser.add_argument('--gate_cider_tol', type=float, default=0.0, help='gate floor on the val set: CIDEr of the final report must not fall below CIDEr of the base-model draft '
                             'minus this value (0 = never worse than the draft). -1 = no floor')

    # ========= REGION MODULE (AAPR / AGM) =========
    parser.add_argument('--no_anatomical_guided', '--use_anatomical_guided', dest='use_anatomical_guided', action='store_false', help='OFF = store_true. Flag aate hi value False ho jati hai')
    parser.add_argument('--use_aapr', type=str2bool, nargs='?', const=True, default=True, help='use AAPR (anatomy anchored prototypes, needs --anatomy_prior_path) instead of the AGM '
                             '(--use_aapr or --use_aapr true/false); ignored when the region module is switched off ''with --no_anatomical_guided. It does NOT switch the editor region tokens ')
    parser.add_argument('--anat_weight', type=float, default=4, help='weight of the AGM auxiliary loss,NOT efect on AAPR')
    parser.add_argument('--num_anat_proto', type=int, default=7, help='number of anatomy prototypes')
    parser.add_argument('--anat_heads', type=int, default=4, help='attention heads inside the AGM')
    parser.add_argument('--anat_hidden_dim', type=int, default=512, help='hidden size inside the AGM')

    parser.add_argument('--anatomy_prior_path', type=str, default='./configs/anatomy_regions.json', help='soft anatomical priors used by AAPR')
    parser.add_argument('--num_anatomical_regions', type=int, default=7, help='regions of AAPR (the JSON defines 7)')
    parser.add_argument('--aapr_hidden_dim', type=int, default=128, help='hidden size inside AAPR (~0.6M parameters)')
    parser.add_argument('--no_hflip', action='store_true', help='turn off horizontal flip augmentation (always off when --use_aapr, so baselines can match it)')

    # ========= BASE MODEL + LLM EDITOR (BaseCMN writes the draft, the LLM editor writes an edit script) =========

    parser.add_argument('--warmup_epochs', type=int, default=1, help="llm_editor: in these epochs the LLM learns to write the ground-truth report")
    parser.add_argument('--editor_region_tokens', type=str2bool, default=None, help="editor reads the AAPR region tokens (true) or the text only (false). true needs --use_aapr "
                             "and --decoder llm_editor or llm_decoder")
    parser.add_argument('--region_control', type=str, default='none', choices=['none', 'shuffle'], help="shuffle: region tokens are permuted inside the batch (train and eval). If the editor really ")
    parser.add_argument('--draft_source', type=str, default='clean', choices=['noisy', 'clean'], help="drafts the editor is trained on. clean: the base model's own report (it has seen the training "
                             "reports, so there may be little to edit). noisy: base-model sampling with dropout plus random " "sentence drop / swap. Evaluation always uses the base model's own report") # clean
    parser.add_argument('--draft_beam', type=int, default=3, help='clean drafts: beam size of the base model (1 = greedy)')
    parser.add_argument('--draft_temperature', type=float, default=0.0, help='noisy drafts: sampling temperature; 0 = greedy with base-model dropout (no sampling)')
    parser.add_argument('--draft_drop_prob', type=float, default=0.05, help='noisy drafts: chance to drop a sentence')
    parser.add_argument('--draft_swap_prob', type=float, default=0.05, help='noisy drafts: chance to swap two neighbours')

    parser.add_argument('--edit_keep_sim', type=float, default=0.9, help='target script: a draft sentence with token-F1 >= this against its ground-truth sentence is keep') #0.7
    parser.add_argument('--edit_min_gain', type=float, default=0.003,help='target script: an operation stays only if it raises the report F1 (unigram + bigram) against ''the ground truth by at least this much, otherwise it becomes keep. 0 = off')  # 0.01
    parser.add_argument('--edit_min_sim', type=float, default=0.4,  help='target script: lowest token-F1 for a draft / ground-truth sentence pair (below: delete + add)')

    parser.add_argument('--edit_min_conf', type=str, default='auto', help="evaluation: operations of the script whose confidence (mean token log-prob) is below this are "
                             "not applied. 'auto' = threshold chosen on the validation set every epoch (never on test); ""a number = fixed (-inf = apply everything)")
    parser.add_argument('--edit_gate_per_op', type=str2bool, nargs='?', const=True, default=True, help="auto gate: one threshold per operation type (edit / delete / add) instead of one for all; long "
                             "adds / edits have a lower mean log-prob than short deletes")
    parser.add_argument('--edit_keep_findings', type=str2bool, nargs='?', const=True, default=True,
                        help="target script: an edit / add that names a finding (fracture, pneumonia, effusion, nodule ...) is ""never removed by the F1 gain rule, so rare findings are learned")
    parser.add_argument('--max_delete_frac', type=float, default=0.3, help='evaluation: the editor may delete at most this share of the draft sentences (1.0 = no limit)')

    parser.add_argument('--base_conf', '--teacher_conf', dest='base_conf', type=str2bool, nargs='?', const=True, default=True, help="editor prompt: every draft sentence gets the base model's own confidence tag [high]/[mid]/[low] ") # False Ablation
    parser.add_argument('--conf_control', type=str, default='none', choices=['none', 'shuffle'],help='shuffle: the confidence tags are permuted inside every report (train and eval) - control that '
                             'shows whether the editor really uses the base-model confidence')  # Shuffle for Ablation
    parser.add_argument('--edit_only_low', type=str2bool, nargs='?', const=True, default=True,help='editor may edit / delete only [low] sentences (training targets and evaluation); add stays free. '
                             'Needs --base_conf')
    parser.add_argument('--conf_high', type=float, default=0.8, help='sentence confidence >= this -> [high]')
    parser.add_argument('--conf_low', type=float, default=0.3, help='raw buckets: sentence confidence < this -> [low]')
    parser.add_argument('--conf_bucket', type=str, default='quantile', choices=['quantile', 'raw'], help='quantile (default): [low] = lowest --conf_low_q of the sentences, [high] = top 1 - --conf_high_q; '
                             'training: recent training sentences, evaluation: the validation set. raw: --conf_low / --conf_high')
    parser.add_argument('--conf_low_q', type=float, default=0.3)
    parser.add_argument('--conf_high_q', type=float, default=0.7)

    parser.add_argument('--llm_name', type=str, default='Qwen/Qwen2.5-1.5B', help='HuggingFace id or local folder')
    parser.add_argument('--llm_local_only', type=str2bool, default=False, help='do not contact HuggingFace')
    parser.add_argument('--llm_hidden_size', type=int, default=1536, help='hidden size of the LLM (Qwen2.5-0.5B = 896)')
    parser.add_argument('--llm_dtype', type=str, default='bfloat16', choices=['float32', 'bfloat16', 'float16'])
    parser.add_argument('--llm_prompt', type=str, default='findings :', help='warm-up prompt in front of the report')
    parser.add_argument('--lora_r', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=32)
    parser.add_argument('--lora_dropout', type=float, default=0.05)
    parser.add_argument('--lr_llm', type=float, default=5e-5, help='lr of the editor (LoRA + region projection)')#2e-4
    parser.add_argument('--editor_beam_size', type=int, default=3, help='beam size of the editor at evaluation')
    parser.add_argument('--editor_max_new_tokens', type=int, default=120, help='max LLM tokens of a script / report') #120
    parser.add_argument('--editor_no_repeat_ngram', type=int, default=0, help='0 = off (keep it off for edit scripts)')

    # ========= VISUAL EXTRACTOR =========
    parser.add_argument('--visual_extractor', type=str, default='resnet101')
    parser.add_argument('--visual_extractor_pretrained', type=str2bool, default=True)
    parser.add_argument('--use_se', type=str2bool, default=False, help='SE channel recalibration') #469-157
    parser.add_argument('--use_ecsa', type=str2bool, default=False, help='ECSA spatial attention') #448-160

    # ========= BaseCMN =========
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--d_ff', type=int, default=512)
    parser.add_argument('--d_vf', type=int, default=2048, help='visual feature size from RVFE')
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--drop_prob_lm', type=float, default=0.3)
    parser.add_argument('--use_bn', type=int, default=0)
    parser.add_argument('--bos_idx', type=int, default=0)
    parser.add_argument('--eos_idx', type=int, default=0)
    parser.add_argument('--pad_idx', type=int, default=0)
    parser.add_argument('--topk', type=int, default=32, help='memory slots read per query')
    parser.add_argument('--cmm_size', type=int, default=2048, help='memory matrix slots')
    parser.add_argument('--cmm_dim', type=int, default=512, help='memory matrix dimension')

    # ========= SAMPLING / BEAM SEARCH =========
    parser.add_argument('--sample_method', type=str, default='beam_search')
    parser.add_argument('--beam_size', type=int, default=5)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--sample_n', type=int, default=1)
    parser.add_argument('--group_size', type=int, default=1)
    parser.add_argument('--output_logsoftmax', type=int, default=1)
    parser.add_argument('--decoding_constraint', type=int, default=0)
    parser.add_argument('--block_trigrams', type=int, default=1)

    # ========= TRAINING =========
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--early_stop', type=int, default=20, help='early stop patience (epochs)')
    parser.add_argument('--save_period', type=int, default=1)
    parser.add_argument('--log_period', type=int, default=200)
    parser.add_argument('--monitor_mode', type=str, default='max', choices=['min', 'max'])
    parser.add_argument('--monitor_metric', type=str, default='BLEU_4')
    parser.add_argument('--use_grad_accum', type=str2bool, default=False, help='gradient accumulation (base model / LLM editor), active from step one')
    parser.add_argument('--grad_accum_steps', type=int, default=2, help='mini-batches per optimizer step')
    parser.add_argument('--grad_clip_all', type=float, default=0.0, help=' 0 (default) = no clipping,  5.0 = clip at norm 5 (changes the results). A NaN / inf gradient skips the step either way')

    # ========= OPTIMIZER =========
    parser.add_argument('--optim', type=str, default='Adam')
    parser.add_argument('--lr_ve', type=float, default=5e-5, help='lr of the visual extractor')
    parser.add_argument('--lr_ed', type=float, default=7e-4, help='lr of everything else')
    parser.add_argument('--weight_decay', type=float, default=0.00005)
    parser.add_argument('--adam_betas', type=float, nargs=2, default=[0.9, 0.98])
    parser.add_argument('--adam_eps', type=float, default=1e-9)
    parser.add_argument('--amsgrad', type=str2bool, default=True)
    parser.add_argument('--lr_scheduler', type=str, default='StepLR')
    parser.add_argument('--step_size', type=int, default=20)
    parser.add_argument('--gamma', type=float, default=0.5)

    # ========= REPRODUCIBILITY =========
    parser.add_argument('--seed', type=int, default=23)
    parser.add_argument('--resume', type=str, default=None, help='checkpoint to resume from')

    args = parser.parse_args(argv)
    if args.use_aapr and not args.use_anatomical_guided:
        print('[warning] region module is OFF (--no_anatomical_guided given): --use_aapr is ignored')
        args.use_aapr = False
    if args.decoder == 'base':
        if args.editor_region_tokens:
            parser.error('--editor_region_tokens true needs --decoder llm_editor or llm_decoder')
        args.editor_region_tokens = False
    elif args.editor_region_tokens is None:
        args.editor_region_tokens = args.use_aapr
    elif args.editor_region_tokens and not args.use_aapr:
        parser.error('--editor_region_tokens true needs --use_aapr (the region tokens are the AAPR tokens)')
    if args.decoder == 'llm_decoder' and not args.editor_region_tokens:
        parser.error('--decoder llm_decoder needs --editor_region_tokens true (and --use_aapr): without a draft the LLM can only '
                     'read the image tokens')
    if args.region_control == 'shuffle' and not args.editor_region_tokens:
        parser.error('--region_control shuffle needs --editor_region_tokens true')
    if args.edit_min_conf != 'auto':
        try:
            float(args.edit_min_conf)
        except ValueError:
            parser.error("--edit_min_conf must be 'auto' or a number")
    if args.edit_only_low and not args.base_conf:
        parser.error('--edit_only_low needs --base_conf true')
    if args.conf_control == 'shuffle' and not args.base_conf:
        parser.error('--conf_control shuffle needs --base_conf true')
    if not 0 <= args.conf_low_q <= args.conf_high_q <= 1:
        parser.error('need 0 <= --conf_low_q <= --conf_high_q <= 1')
    if not 0 <= args.conf_low <= args.conf_high <= 1:
        parser.error('need 0 <= --conf_low <= --conf_high <= 1')
    if args.grad_accum_steps < 1:
        parser.error('--grad_accum_steps must be >= 1')
    if args.freeze_base and args.decoder not in ('llm_editor', 'llm_decoder'):
        parser.error('--freeze_base needs --decoder llm_editor or llm_decoder')
    if args.freeze_base and not args.base_ckpt:
        parser.error('--freeze_base needs --base_ckpt (the stage-1 model_best.pth)')
    if args.base_ckpt and args.decoder not in ('llm_editor', 'llm_decoder'):
        parser.error('--base_ckpt is for --decoder llm_editor or llm_decoder (stage 2)')
    if args.base_ckpt and not os.path.isfile(args.base_ckpt):
        parser.error('--base_ckpt file not found: {}'.format(args.base_ckpt))
    if args.gate_cider_weight < 0:
        parser.error('--gate_cider_weight must be >= 0')
    if args.max_add_per_report < 0:
        parser.error('--max_add_per_report must be >= 0')
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        torch.use_deterministic_algorithms(False)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def main(argv=None):
    args = parse_args(argv)
    print('[config] saved to', save_config(args, sys.argv[1:] if argv is None else argv))
    seed_everything(args.seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    tokenizer = Tokenizer(args, device=device)

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_dataloader = R2DataLoader(args, tokenizer, split='train', shuffle=True,
                                    generator=g, worker_init_fn=seed_worker)
    val_dataloader = R2DataLoader(args, tokenizer, split='val', shuffle=False,
                                  generator=g, worker_init_fn=seed_worker)
    test_dataloader = R2DataLoader(args, tokenizer, split='test', shuffle=False,
                                   generator=g, worker_init_fn=seed_worker)

    model = acre(args, tokenizer)
    if args.base_ckpt:
        model.load_base(args.base_ckpt)     # stage 2: base model from stage 1 (frozen if --freeze_base)
    optimizer = build_optimizer(args, model)
    lr_scheduler = build_lr_scheduler(args, optimizer)

    trainer = Trainer(model, compute_loss, compute_scores, optimizer, args, lr_scheduler,
                      train_dataloader, val_dataloader, test_dataloader)
    trainer.train()


if __name__ == '__main__':
    main()
