import torch
import torch.nn as nn


class SupervisedLearningLoss(nn.Module):
    """Masked negative log-likelihood. `logits` are already log-probabilities."""

    def forward(self, logits, target_labels, mask):
        target_labels = target_labels[:, :logits.size(1)]
        mask = mask[:, :logits.size(1)]
        nll = -logits.gather(2, target_labels.long().unsqueeze(2)).squeeze(2)
        masked_nll = nll * mask
        return torch.sum(masked_nll) / (torch.sum(mask) + 1e-4)


def compute_loss(output_logits, target_reports_ids, target_reports_masks, criterion=None):
    if criterion is None:
        criterion = SupervisedLearningLoss()
    # targets are shifted by one: the model predicts token t+1 from tokens <= t
    return criterion(output_logits, target_reports_ids[:, 1:], target_reports_masks[:, 1:]).mean()
