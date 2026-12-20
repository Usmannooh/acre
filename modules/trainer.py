import logging
import os
import time
from abc import abstractmethod

import pandas as pd
import torch
from numpy import inf

from modules.edit_gate import GateObjective, calibrate_capped, calibrate_per_op_capped, finalize_capped
from modules.edit_ops import numbered_draft, op_evidence, sentence_rows


class BaseTrainer(object):
    def __init__(self, model, criterion, metric_ftns, optimizer, args, lr_scheduler):
        self.args = args

        logging.basicConfig(format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
                            datefmt='%m/%d/%Y %H:%M:%S', level=logging.INFO)
        self.logger = logging.getLogger(__name__)

        self._setup_log_file()

        if os.environ.get('R2LM_FUSED_SDPA') != '1':
            try:
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
            except Exception:
                pass
        self.device, device_ids = self._prepare_device(args.n_gpu)
        self.model = model.to(self.device)
        if len(device_ids) > 1:
            self.model = torch.nn.DataParallel(model, device_ids=device_ids)

        self.criterion = criterion
        self.metric_ftns = metric_ftns
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

        self.epochs = self.args.epochs
        self.save_period = self.args.save_period

        self.mnt_mode = args.monitor_mode

        self.select_on = str(os.environ.get('R2LM_SELECT') or getattr(args, 'select_on', 'val')).lower()
        if self.select_on not in ('val', 'test'):
            self.select_on = 'test'
        self.val_metric = 'val_' + args.monitor_metric
        self.mnt_metric_test = 'test_' + args.monitor_metric
        self.mnt_metric = self.val_metric if self.select_on == 'val' else self.mnt_metric_test
        assert self.mnt_mode in ['min', 'max']

        self.mnt_best = inf if self.mnt_mode == 'min' else -inf
        self.early_stop = getattr(self.args, 'early_stop', inf)

        self.start_epoch = 1
        self.checkpoint_dir = args.save_dir
        self.record_dir = args.record_dir

        self._last_test = None      # (ids, gts, res, drafts) of the test set in the epoch just evaluated
        self._sel = {'val': (self.mnt_best, 0, None), 'test': (self.mnt_best, 0, None)}
        self.best_recorder = {'val': {self.val_metric: self.mnt_best},
                              'test': {self.mnt_metric_test: self.mnt_best}}

        if not os.path.exists(self.checkpoint_dir):
            os.makedirs(self.checkpoint_dir)

        if args.resume is not None:
            self._resume_checkpoint(args.resume)

    @abstractmethod
    def _train_epoch(self, epoch):
        raise NotImplementedError

    # log / csv / captions files
    def _setup_log_file(self):
        os.makedirs(self.args.record_dir, exist_ok=True)
        log_path = os.path.abspath(os.path.join(self.args.record_dir, 'training_log_acre.txt'))
        for h in self.logger.handlers:
            if isinstance(h, logging.FileHandler) and h.baseFilename == log_path:
                return
        file_handler = logging.FileHandler(log_path, encoding='utf-8')
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(name)s - %(message)s'))
        self.logger.addHandler(file_handler)

    def _save_csv(self, df):

        os.makedirs(self.record_dir, exist_ok=True)
        df.to_csv(os.path.join(self.record_dir, 'acre.csv'), index=False)
        cols = [c for c in df.columns if (c == 'epoch' or c == 'eval_decoder' or c.startswith(('val_', 'test_')))
                and not c.endswith('_beam_fallback')]
        df[cols].to_csv(os.path.join(self.record_dir, 'acre_val_test.csv'), index=False)

    def _save_captions(self, epoch, split, image_ids, ground_truths, predictions, decoder, drafts=None, scripts=None,
                       tagged=None):
        caption_dir = os.path.join(self.record_dir, 'captions')
        os.makedirs(caption_dir, exist_ok=True)
        path = os.path.join(caption_dir, 'captions_epoch_{}_{}.txt'.format(epoch, split))
        with open(path, 'w', encoding='utf-8') as f:
            f.write('=== Epoch {} - {} set - decoder: {} ===\n'.format(epoch, split.upper(), decoder))
            f.write('Generated at: {}\n'.format(time.ctime()))
            f.write('Total samples: {}\n\n'.format(len(predictions)))
            for idx, (img_id, gt, pred) in enumerate(zip(image_ids, ground_truths, predictions)):
                f.write('Sample {}\nImage ID: {}\nGround Truth: {}\n'.format(idx + 1, img_id, gt))
                if drafts is not None:
                    f.write('Draft: {}\n'.format(drafts[idx]))
                if tagged is not None:
                    f.write('Tagged Draft (what the editor reads): {}\n'.format(tagged[idx]))
                if scripts is not None:
                    f.write('Edit Script: {}\n'.format(scripts[idx]))
                f.write('Prediction: {}\n'.format(pred))
                f.write('-' * 80 + '\n\n')
        self.logger.info('Saved {} captions: {}'.format(split, path))

    def _write_final(self, data, suffix=''):
        ids, gts, res, drafts = data
        pd.DataFrame({'image_id': ids, 'report': gts}).to_csv(
            os.path.join(self.record_dir, 'final_gts{}.csv'.format(suffix)), index=False)
        pd.DataFrame({'image_id': ids, 'report': res}).to_csv(
            os.path.join(self.record_dir, 'final_res{}.csv'.format(suffix)), index=False)
        if drafts is not None:
            pd.DataFrame({'image_id': ids, 'report': drafts}).to_csv(
                os.path.join(self.record_dir, 'final_draft{}.csv'.format(suffix)), index=False)

    def _save_final_reports(self):
        os.makedirs(self.record_dir, exist_ok=True)
        wrote = []
        for which in ('val', 'test'):
            value, epoch, data = self._sel[which]
            if data is None:
                continue
            self._write_final(data, '_by_' + which)
            wrote.append('best by {}: epoch {} ({}={:.4f})'.format(which, epoch, which + '_' + self.args.monitor_metric,
                                                                  value))
            if which == self.select_on:
                self._write_final(data)
        if not wrote and self._last_test is not None:
            self._write_final(self._last_test)
        self.logger.info('Saved final_*.csv (test set; epoch selected on {}) in {} | {}'.format(
            self.select_on, self.record_dir, ' | '.join(wrote)))

    def _update_selectors(self, epoch, log):
        """Remembers the test-set reports of the best epoch by validation and of the best epoch by test."""
        for which in ('val', 'test'):
            value = log.get(which + '_' + self.args.monitor_metric)
            if value is None:
                continue
            cur = self._sel[which][0]
            if (self.mnt_mode == 'min' and value <= cur) or (self.mnt_mode == 'max' and value >= cur):
                self._sel[which] = (value, epoch, self._last_test)

    @staticmethod
    def _silent(key, value):

        return key.endswith('_beam_fallback') and not value

    def _is_tracked_epoch(self, epoch):
        return not (self.args.decoder == 'llm_editor' and epoch <= self.args.warmup_epochs)

    def train(self):
        if os.environ.get('R2LM_ANOMALY') == '1':

            torch.autograd.set_detect_anomaly(True)
            print('[debug] autograd anomaly detection ON')
        not_improved_count = 0
        best_epoch = 0
        df = None
        if not os.path.exists(self.record_dir):
            os.makedirs(self.record_dir)
        for epoch in range(self.start_epoch, self.epochs + 1):
            result = self._train_epoch(epoch)

            log = {'epoch': epoch}
            log.update(result)
            if df is None:
                df = pd.DataFrame.from_dict(log, orient='index').T
            else:
                df = pd.concat([df, pd.DataFrame.from_records([log])], ignore_index=True)

            self._save_csv(df)
            tracked = self._is_tracked_epoch(epoch)
            if tracked:
                self._record_best(log)
                self._update_selectors(epoch, log)

            for key, value in log.items():
                if self._silent(key, value):
                    continue
                self.logger.info('\t{:15s}: {}'.format(str(key), value))

            best = False
            if self.mnt_mode != 'off' and tracked:
                try:
                    improved = (self.mnt_mode == 'min' and log[self.mnt_metric] <= self.mnt_best) or \
                               (self.mnt_mode == 'max' and log[self.mnt_metric] >= self.mnt_best)
                except KeyError:
                    self.logger.warning(
                        "Warning: Metric '{}' is not found. " "Model performance monitoring is disabled.".format(
                            self.mnt_metric))
                    self.mnt_mode = 'off'
                    improved = False

                if improved:
                    self.mnt_best = log[self.mnt_metric]
                    not_improved_count = 0
                    best = True
                    best_epoch = epoch
                else:
                    not_improved_count += 1

                if not_improved_count > self.early_stop:
                    self.logger.info("Validation performance didn\'t improve for {} epochs. " "Training stops.".format(
                        self.early_stop))
                    break

            if epoch % self.save_period == 0:
                self._save_checkpoint(epoch, save_best=best)
            print('best performance in epoch: ', best_epoch)

        self._print_best()
        self._print_best_to_file()
        self._save_final_reports()

    def _record_best(self, log):
        improved_val = (self.mnt_mode == 'min' and log[self.val_metric] <= self.best_recorder['val'][
            self.val_metric]) or \
                       (self.mnt_mode == 'max' and log[self.val_metric] >= self.best_recorder['val'][self.val_metric])
        if improved_val:
            self.best_recorder['val'].update(log)

        improved_test = (self.mnt_mode == 'min' and log[self.mnt_metric_test] <= self.best_recorder['test'][
            self.mnt_metric_test]) or \
                        (self.mnt_mode == 'max' and log[self.mnt_metric_test] >= self.best_recorder['test'][
                            self.mnt_metric_test])
        if improved_test:
            self.best_recorder['test'].update(log)

    def _print_best(self):
        self.logger.info('Best results (w.r.t {}) in validation set:'.format(self.args.monitor_metric))
        for key, value in self.best_recorder['val'].items():
            if self._silent(key, value):
                continue
            self.logger.info('\t{:15s}: {}'.format(str(key), value))

        self.logger.info('Best results (w.r.t {}) in test set:'.format(self.args.monitor_metric))
        for key, value in self.best_recorder['test'].items():
            if self._silent(key, value):
                continue
            self.logger.info('\t{:15s}: {}'.format(str(key), value))

    def _print_best_to_file(self):
        crt_time = time.asctime(time.localtime(time.time()))
        self.best_recorder['val']['time'] = crt_time
        self.best_recorder['test']['time'] = crt_time
        self.best_recorder['val']['seed'] = self.args.seed
        self.best_recorder['test']['seed'] = self.args.seed
        self.best_recorder['val']['best_model_from'] = 'val'
        self.best_recorder['test']['best_model_from'] = 'test'

        if not os.path.exists(self.args.record_dir):
            os.makedirs(self.args.record_dir)
        record_path = os.path.join(self.args.record_dir, self.args.dataset_name + '.csv')
        if not os.path.exists(record_path):
            record_table = pd.DataFrame()
        else:
            record_table = pd.read_csv(record_path)
        record_table = pd.concat([record_table,
                                  pd.DataFrame([self.best_recorder['val']]),
                                  pd.DataFrame([self.best_recorder['test']])], ignore_index=True)
        record_table.to_csv(record_path, index=False)

    def _raw_model(self):
        return self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model

    def _prepare_device(self, n_gpu_use):
        n_gpu = torch.cuda.device_count()
        if n_gpu_use > 0 and n_gpu == 0:
            self.logger.warning(
                "Warning: There\'s no GPU available on this machine," "training will be performed on CPU.")
            n_gpu_use = 0
        if n_gpu_use > n_gpu:
            self.logger.warning(
                "Warning: The number of GPU\'s configured to use is {}, but only {} are available " "on this machine.".format(
                    n_gpu_use, n_gpu))
            n_gpu_use = n_gpu
        device = torch.device('cuda:0' if n_gpu_use > 0 else 'cpu')
        list_ids = list(range(n_gpu_use))
        return device, list_ids

    def _save_checkpoint(self, epoch, save_best=False):
        state = {
            'epoch': epoch,
            'state_dict': self._raw_model().checkpoint_state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'monitor_best': self.mnt_best
        }
        filename = os.path.join(self.checkpoint_dir, 'current_checkpoint.pth')
        torch.save(state, filename)
        self._last_saved = filename
        self.logger.info("Saving checkpoint: {} ...".format(filename))
        if save_best:
            best_path = os.path.join(self.checkpoint_dir, 'model_best.pth')
            torch.save(state, best_path)
            self.logger.info("Saving current best: model_best.pth ...")

    def _resume_checkpoint(self, resume_path):
        resume_path = str(resume_path)
        self.logger.info("Loading checkpoint: {} ...".format(resume_path))
        checkpoint = torch.load(resume_path, map_location=self.device, weights_only=False)
        self.start_epoch = checkpoint['epoch'] + 1
        self.mnt_best = checkpoint['monitor_best']
        self._load_weights(checkpoint)

        self.logger.info("Checkpoint loaded. Resume training from epoch {}".format(self.start_epoch))


    def _load_weights(self, checkpoint):
        # checkpoints do not hold the frozen Qwen weights, so an editor run is loaded non-strict
        self._raw_model().load_state_dict(checkpoint['state_dict'], strict=self._raw_model().editor is None)
        self.optimizer.load_state_dict(checkpoint['optimizer'])

    def _weights_finite(self):
        model = self._raw_model()
        # parameters only: the gate thresholds are buffers that are +-inf by design
        return all(bool(torch.isfinite(p).all()) for p in model.parameters())

    def _restore_last_good(self):
        """Weights are NaN / inf: go back to the checkpoint saved after the previous epoch. False if there is none."""
        path = getattr(self, '_last_saved', None)       # only a checkpoint written by this run, never an old file
        if path is None or not os.path.exists(path):
            return False
        self._load_weights(torch.load(path, map_location=self.device, weights_only=False))
        self.logger.warning('weights were not finite, reloaded {}'.format(path))
        return True


class Trainer(BaseTrainer):
    def __init__(self, model, criterion, metric_ftns, optimizer, args, lr_scheduler, train_dataloader, val_dataloader,
                 test_dataloader):
        super(Trainer, self).__init__(model, criterion, metric_ftns, optimizer, args, lr_scheduler)
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader

    def _eval_decoder(self, epoch):

        if self.args.decoder == 'llm_decoder':
            return 'llm_decoder'
        if self.args.decoder == 'llm_editor' and epoch > self.args.warmup_epochs:
            return 'llm_editor'
        return 'base'

    def _guarded(self, images, image_ids, mode):

        try:
            return self.model(images, mode=mode)
        except AssertionError:
            pass
        self._beam_fallbacks += 1
        finite = self._weights_finite()
        self.logger.warning('beam search AssertionError in a {} batch, weights finite: {}, images {}'.format(
            mode, finite, list(image_ids)))
        if not finite and self._restore_last_good():
            try:
                return self.model(images, mode=mode)
            except AssertionError:
                pass
        return self.model(images, mode=mode, update_opts={'beam_size': 1, 'sample_method': 'greedy'})

    def _evaluate(self, loader, split, epoch, eval_decoder):
        """One pass over val / test. Returns (log entries, (ids, gts, res, drafts))."""
        raw_model = self._raw_model()
        self.model.eval()
        raw_model.tag_counts = dict.fromkeys(raw_model.tag_counts, 0)
        raw_model.protected = 0
        self._beam_fallbacks = 0
        ids, gts, res, drafts, scripts, stats, items, tags_all, confs_all = [], [], [], [], [], [], [], [], []
        with torch.no_grad():
            if eval_decoder == 'llm_editor' and split == 'val' and raw_model.base_conf and raw_model.conf_bucket == 'quantile':
                # the [low] / [high] cuts of the evaluation drafts are quantiles of the validation set (reused for test)
                confs = []
                for images_id, images, *_ in loader:
                    confs.extend(self._guarded(images.to(self.device), images_id, 'confs'))
                raw_model.fit_conf_cuts(confs)
            for images_id, images, reports_ids, reports_masks, *_ in loader:
                images, reports_ids = images.to(self.device), reports_ids.to(self.device)
                if eval_decoder == 'llm_editor':
                    reports, info = self._guarded(images, images_id, 'edit')
                    drafts.extend(info['draft'])
                    scripts.extend(info['script'])
                    stats.extend(info['stats'])
                    items.extend(info['items'])
                    tags_all.extend(info['tags'])
                    confs_all.extend(info['confs'])
                elif eval_decoder == 'llm_decoder':
                    reports, _ = self.model(images, mode='llm_decoder')
                else:
                    reports, _ = self._guarded(images, images_id, 'sample')

                gts.extend(raw_model.tokenizer.decode_batch(reports_ids[:, 1:].cpu().numpy()))
                res.extend(reports)
                ids.extend(images_id)

        thr = None
        if eval_decoder == 'llm_editor':

            if split == 'val' and raw_model.edit_gate_auto:
                objective = GateObjective(gts, drafts, getattr(self.args, 'gate_cider_weight', 0.0),
                                          getattr(self.args, 'gate_cider_tol', -1.0))
                if raw_model.edit_gate_per_op:
                    per_op, _ = calibrate_per_op_capped(gts, items, objective, raw_model.max_delete_frac, raw_model.max_add)
                    raw_model.edit_thr_op.copy_(torch.tensor([per_op['edit'], per_op['delete'], per_op['add']]))
                else:
                    thr, _ = calibrate_capped(gts, items, objective, raw_model.max_delete_frac, raw_model.max_add)
                    raw_model.edit_thr.fill_(thr)
            thr = raw_model.current_min_conf()
            res, stats = [], []
            for sents, text, cands, invalid in items:
                final, st = finalize_capped(sents, text, cands, invalid, thr, raw_model.max_delete_frac, raw_model.max_add)
                res.append(final)
                stats.append(st)

        met = self.metric_ftns({i: [g] for i, g in enumerate(gts)}, {i: [r] for i, r in enumerate(res)})
        log = {split + '_' + k: v for k, v in met.items()}
        log[split + '_beam_fallback'] = self._beam_fallbacks

        if eval_decoder == 'llm_editor':
            n = max(len(stats), 1)
            for k in ('keep', 'edit', 'delete', 'add', 'invalid', 'blocked', 'gated'):
                log['{}_edit_{}'.format(split, k)] = sum(st[k] for st in stats) / n
            log[split + '_edit_changed'] = sum(1 for r, d in zip(res, drafts) if r != d) / n   # share of changed reports
            log[split + '_edit_thr'] = str({k: round(v, 3) for k, v in thr.items()}) if isinstance(thr, dict) else thr
            if isinstance(thr, dict):
                for k, v in thr.items():
                    log['{}_edit_thr_{}'.format(split, k)] = v
            if raw_model.base_conf:
                ev = op_evidence(items, tags_all, gts, thr, raw_model.max_delete_frac)
                n_ops = sum(v[0] for v in ev.values())
                log[split + '_edit_on_low_share'] = ev['low'][0] / n_ops if n_ops else float('nan')
                for t, (n_t, good) in ev.items():
                    log['{}_edit_n_{}'.format(split, t)] = n_t / n
                    log['{}_edit_prec_{}'.format(split, t)] = good / n_t if n_t else float('nan')
                log[split + '_conf_cuts'] = str([round(c, 3) for c in raw_model._cuts(False)])
                # one row per draft sentence for make_figures.py
                cdir = os.path.join(self.record_dir, 'captions')
                os.makedirs(cdir, exist_ok=True)
                pd.DataFrame(sentence_rows(items, tags_all, confs_all, gts, ids, thr, raw_model.max_delete_frac)).to_csv(
                    os.path.join(cdir, 'conf_epoch_{}_{}.csv'.format(epoch, split)), index=False)
                if split == 'val':      # recent training sentences, for the train / val confidence histogram
                    pd.DataFrame({'conf': raw_model._conf_pool}).to_csv(
                        os.path.join(cdir, 'conf_train_epoch_{}.csv'.format(epoch)), index=False)
                tc = raw_model.tag_counts
                total = max(sum(tc.values()), 1)
                for t in tc:
                    log['{}_draft_{}_frac'.format(split, t)] = tc[t] / total
                log[split + '_edit_protected'] = raw_model.protected / n
            log[split + '_edit_fallback'] = sum(st['fallback'] for st in stats) / n
            draft_met = self.metric_ftns({i: [g] for i, g in enumerate(gts)},
                                         {i: [d] for i, d in enumerate(drafts)}, meteor=False)
            for k in ('BLEU_4', 'ROUGE_L', 'CIDEr'):
                log['{}_draft_{}'.format(split, k)] = draft_met[k]
            self.logger.info('[{}/{}] {} edit ops per report: keep {:.2f} edit {:.2f} delete {:.2f} add {:.2f} | '
                             'changed {:.0%} | gate thr {} | BLEU_4 draft {:.4f} -> final {:.4f}'.format(
                                 epoch, self.epochs, split, log[split + '_edit_keep'], log[split + '_edit_edit'],
                                 log[split + '_edit_delete'], log[split + '_edit_add'], log[split + '_edit_changed'],
                                 thr, log[split + '_draft_BLEU_4'], log[split + '_BLEU_4']))

        tagged = None
        if eval_decoder == 'llm_editor' and raw_model.base_conf:
            # the draft with its confidence tags, as the editor reads it: "1 [low] ... . 2 [high] ... ."
            tagged = [numbered_draft(it[0], tg) if tg is not None else '' for it, tg in zip(items, tags_all)]
        self._save_captions(epoch, split, ids, gts, res, eval_decoder,
                            drafts=drafts if eval_decoder == 'llm_editor' else None,
                            scripts=scripts if eval_decoder == 'llm_editor' else None,
                            tagged=tagged)
        return log, (list(ids), list(gts), list(res), list(drafts) if eval_decoder == 'llm_editor' else None)

    def _train_epoch(self, epoch):
        self.logger.info('[{}/{}] Start to train in the training set.'.format(epoch, self.epochs))
        train_loss = 0
        editor_sums = {}
        editor_skipped = 0
        skipped_loss = 0
        skipped_grad = 0
        grad_peak, grad_cnt = (0.0, ''), [0, 0]     # largest finite |gradient| and its parameter; NaN / inf elements seen
        bad_params = {}
        raw_model = self._raw_model()
        raw_model.set_epoch(epoch)
        eval_decoder = self._eval_decoder(epoch)
        if self.args.decoder != 'base':
            self.logger.info('[{}/{}] decoder={} | editor learns: {} | results show: {}'.format(
                epoch, self.epochs, self.args.decoder,
                'edit scripts (' + self.args.draft_source + ' drafts)' if raw_model.edit_active else 'ground-truth reports',
                eval_decoder))
        self.model.train()
        n_batches = len(self.train_dataloader)
        accum = self.args.grad_accum_steps if self.args.use_grad_accum else 1
        clip_all = float(getattr(self.args, 'grad_clip_all', 0.0)) or float('inf')    # 0 = no clipping (old behaviour), finite check stays
        gn_sum, gn_max, gn_n, gn_over = 0.0, 0.0, 0, 0     # gradient-norm statistics of the epoch (logged)
        self.optimizer.zero_grad()
        for batch_idx, (images_id, images, reports_ids, reports_masks, *_) in enumerate(self.train_dataloader):
            images, reports_ids, reports_masks = images.to(self.device), reports_ids.to(self.device), \
                reports_masks.to(self.device)

            output, aux_loss_dict = self.model(images, reports_ids, mode='train')
            editor_terms = {k: aux_loss_dict.pop(k) for k in list(aux_loss_dict) if k.startswith('editor')}
            if getattr(raw_model, 'freeze_base', False):        # stage 2: the base model is frozen, only the editor loss exists
                loss = editor_terms['editor_loss']
            else:
                weighted_loss = sum(v for v in aux_loss_dict.values())
                gen_loss = self.criterion(output, reports_ids, reports_masks)
                loss = 0.9 * gen_loss + 0.1 * weighted_loss
                if 'editor_loss' in editor_terms:
                    loss = loss + editor_terms['editor_loss']


            if not torch.isfinite(loss):
                skipped_loss += 1
                self.optimizer.zero_grad()
                continue

            if 'editor_loss' in editor_terms:
                for k, v in editor_terms.items():
                    editor_sums[k] = editor_sums.get(k, 0.0) + float(v)

            train_loss += loss.item()
            group_size = min(accum, n_batches - (batch_idx // accum) * accum)
            (loss / group_size).backward()
            if (batch_idx + 1) % accum == 0 or (batch_idx + 1) == n_batches:
                if editor_terms:
                    editor_params = [p for p in raw_model.llm_parameters() if p.grad is not None]
                    grad_norm = torch.nn.utils.clip_grad_norm_(editor_params, max_norm=1.0)
                    if not torch.isfinite(grad_norm):
                        for p in editor_params:
                            p.grad = None
                        editor_skipped += 1
                all_params = [p for g in self.optimizer.param_groups for p in g['params'] if p.grad is not None]
                if clip_all == float('inf'):
                    grad_norm_all = torch.linalg.vector_norm(torch.stack(
                        [torch.linalg.vector_norm(p.grad.detach()) for p in all_params]))
                else:
                    grad_norm_all = torch.nn.utils.clip_grad_norm_(all_params, max_norm=clip_all)
                gn = float(grad_norm_all)
                if gn == gn and gn != float('inf'):
                    gn_sum, gn_n, gn_max, gn_over = gn_sum + gn, gn_n + 1, max(gn_max, gn), gn_over + int(gn > 5.0)
                if torch.isfinite(grad_norm_all):
                    self.optimizer.step()
                else:
                    skipped_grad += 1
                    seen = {}
                    for name, p in raw_model.named_parameters():
                        if p.grad is None:
                            continue
                        g = p.grad.detach()
                        fin = torch.isfinite(g)
                        n_nan, n_inf = int(torch.isnan(g).sum()), int(torch.isinf(g).sum())
                        big = float(g.abs()[fin].max()) if fin.any() else 0.0
                        if big > grad_peak[0]:
                            grad_peak = (big, name)
                        grad_cnt[0] += n_nan
                        grad_cnt[1] += n_inf
                        grp = name.split('.')[0] + ('.' + name.split('.')[1] if name.startswith(('visual_extractor.backbone', 'encoder_decoder.')) else '')
                        bad, tot = seen.get(grp, (0, 0))
                        seen[grp] = (bad + int(not torch.isfinite(p.grad).all()), tot + 1)
                    for grp, (bad, tot) in seen.items():
                        old = bad_params.get(grp, (0, tot, 0))
                        bad_params[grp] = (max(old[0], bad), tot, old[2] + int(bad > 0))
                self.optimizer.zero_grad()

            if batch_idx % self.args.log_period == 0:
                self.logger.info('[{}/{}] Step: {}/{}, Training Loss: {:.5f}.'
                                 .format(epoch, self.epochs, batch_idx, len(self.train_dataloader),
                                         train_loss / (batch_idx + 1)))

        log = {'train_loss': train_loss / len(self.train_dataloader)}
        log.update({'train_' + k: v / len(self.train_dataloader) for k, v in editor_sums.items()})
        log['eval_decoder'] = eval_decoder
        if editor_skipped:
            log['editor_skipped_steps'] = editor_skipped
        if skipped_loss:
            log['skipped_loss_batches'] = skipped_loss
        if skipped_grad:
            log['skipped_grad_steps'] = skipped_grad
            log['grad_nan_inf_elems'] = '{} nan / {} inf'.format(*grad_cnt)
            log['grad_max_finite'] = '{:.3e} at {}'.format(*grad_peak)
            log['nonfinite_params'] = ' | '.join('{}: {}/{} params in {} steps'.format(g, b, t, n) for g, (b, t, n) in bad_params.items())
        if gn_n:
            log['grad_norm_mean'], log['grad_norm_max'], log['grad_norm_over5'] = gn_sum / gn_n, gn_max, gn_over
        if raw_model.shuffle_skipped:
            self.logger.warning('region_control=shuffle: {} batch(es) of size 1 could not be shuffled'.format(
                raw_model.shuffle_skipped))

        if not self._weights_finite():
            self.logger.warning('[{}/{}] weights are not finite after training'.format(epoch, self.epochs))
            self._restore_last_good()

        self.logger.info('[{}/{}] Start to evaluate in the validation set.'.format(epoch, self.epochs))
        val_log, _ = self._evaluate(self.val_dataloader, 'val', epoch, eval_decoder)
        log.update(val_log)

        self.logger.info('[{}/{}] Start to evaluate in the test set.'.format(epoch, self.epochs))
        test_log, self._last_test = self._evaluate(self.test_dataloader, 'test', epoch, eval_decoder)
        log.update(test_log)

        self.lr_scheduler.step()

        return log
