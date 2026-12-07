# main_train.py

import argparse
import os
import pickle
import numpy as np
import torch
from models.sman import Sman
from modules.contrastive_loss import SupConLoss
from modules.dataloaders import R2DataLoader
from modules.loss import compute_loss
from modules.metrics import compute_scores, compute_mlc
from modules.optimizers import build_optimizer, build_lr_scheduler
from modules.process_emb import read_word_embeddings
from modules.tokenizers import Tokenizer
from modules.trainer import Trainer
from utils import *


def parse_agrs():
    parser = argparse.ArgumentParser()

    # # Data input settings
    # parser.add_argument('--image_dir', type=str, default=r'E:\usman\GADA\R2Gen\data\iu_xray\images',help='the path to the directory containing the data.')
    # parser.add_argument('--ann_path', type=str, default=r'E:\usman\GADA\R2Gen\data\iu_xray\annotation.json', help='the path to the directory containing the data.')
    # parser.add_argument('--vocab-path', type=str, default=r'E:\usman\GADA\R2Gen\data\vocab_iu_xray.pkl')
    # #parser.add_argument('--emb_path', type=str, default=r'E:\usman\GADA\R2Gen\data\embedding\glove.6B.200d-relativized.txt')
    # mimic-cxr
    parser.add_argument('--image_dir', type=str, default=r'E:\usman\R2Gen_m4\data\mimic_cxr\images',   help='the path to the directory containing the data.')
    parser.add_argument('--ann_path', type=str, default=r'E:\usman\R2Gen_m4\data\mimic_cxr\annotation.json', help='the path to the directory containing the data.')
    parser.add_argument('--vocab-path', type=str, default=r'E:\usman\R2Gen_m4\R2Gen_m4XE\data\vocabmimc.pkl')

    # Data loader settings
    parser.add_argument('--dataset_name', type=str, default='mimic_cxr', choices=['iu_xray', 'mimic_cxr'], help='the dataset to be used.')
    parser.add_argument('--max_seq_length', type=int, default=120,help='the maximum sequence length of the reports.')  #60
    parser.add_argument('--threshold', type=int, default=3, help='the cut off frequency for the words.')
    parser.add_argument('--num_workers', type=int, default=0, help='the number of workers for dataloader.')
    parser.add_argument('--batch_size', type=int, default=8, help='the number of samples for a batch')  #16

    # Model settings (for visual extractor)
    parser.add_argument('--visual_extractor', type=str, default='resnet101', help='the visual extractor to be used"resnet152,efficientnet_b5".')  #101
    parser.add_argument('--visual_extractor_pretrained', type=bool, default=True,  help='whether to load the pretrained visual extractor')

    # Model settings (for Transformer)
    parser.add_argument('--d_model', type=int, default=512, help='the dimension of Transformer.')
    parser.add_argument('--d_ff', type=int, default=1024, help='the dimension of FFN.')
    parser.add_argument('--d_vf', type=int, default=2048, help='the dimension of the patch features.')
    parser.add_argument('--num_heads', type=int, default=8, help='the number of heads in Transformer.')
    parser.add_argument('--num_layers', type=int, default=3, help='the number of layers of Transformer.')  #NUM_LYERS
    parser.add_argument('--dropout', type=float, default=0.3, help='the dropout rate of Transformer.')
    parser.add_argument('--logit_layers', type=int, default=1, help='the number of the logit layer.')
    parser.add_argument('--bos_idx', type=int, default=0, help='the index of <bos>.')
    parser.add_argument('--eos_idx', type=int, default=0, help='the index of <eos>.')
    parser.add_argument('--pad_idx', type=int, default=0, help='the index of <pad>.')
    parser.add_argument('--use_bn', type=int, default=0, help='whether to use batch normalization.')
    parser.add_argument('--drop_prob_lm', type=float, default=0.5, help='the dropout rate of the output layer.')

    # for Cross-modal Memory
    parser.add_argument('--topk', type=int, default=32, help='the number of k.')
    parser.add_argument('--cmm_size', type=int, default=2048, help='the number of cmm size.')
    parser.add_argument('--cmm_dim', type=int, default=512, help='the dimension of cmm dimension.')

    # Sample related
    parser.add_argument('--sample_method', type=str, default='beam_search', help='the sample methods to sample a report.')
    parser.add_argument('--beam_size', type=int, default=3, help='the beam size when beam searching.')
    parser.add_argument('--temperature', type=float, default=1.0, help='the temperature when sampling.')  # 1.0
    parser.add_argument('--sample_n', type=int, default=1, help='the sample number per image.')
    parser.add_argument('--group_size', type=int, default=1, help='the group size.')
    parser.add_argument('--output_logsoftmax', type=int, default=1, help='whether to output the probabilities.')
    parser.add_argument('--decoding_constraint', type=int, default=0, help='whether decoding constraint.')
    parser.add_argument('--block_trigrams', type=int, default=1, help='whether to use block trigrams.')

    # Trainer settings
    parser.add_argument('--n_gpu', type=int, default=1, help='the number of gpus to be used.')
    parser.add_argument('--epochs', type=int, default=100, help='the number of training epochs.')  # EPOCHS
    parser.add_argument('--save_dir', type=str, default=r'E:\usman\GADA\R2Gen\results\iu_xray', help='the patch to save the models.')
    parser.add_argument('--record_dir', type=str, default=r'E:\usman\GADA\R2Gen\records', help='the patch to save the results of experiments.')
    parser.add_argument('--log_period', type=int, default=100, help='the logging interval (in batches).')
    parser.add_argument('--save_period', type=int, default=1, help='the saving period (in epochs).')
    parser.add_argument('--monitor_mode', type=str, default='max', choices=['min', 'max'], help='whether to max or min the metric.')
    parser.add_argument('--monitor_metric', type=str, default='BLEU_4', help='the metric to be monitored.')
    parser.add_argument('--early_stop', type=int, default=50, help='the patience of training.') # EarlyStop

    # Optimization
    parser.add_argument('--optim', type=str, default='Adam', help='the type of the optimizer.')  # Adam,SGD
    parser.add_argument('--lr_ve', type=float, default=5e-5, help='the learning rate for the visual extractor.') # Decrease ,5e-5 se 0.00005 ya 0.00002# 0.0001 orginal paper
    parser.add_argument('--lr_ed', type=float, default=7e-4, help='the learning rate for the remaining parameters.') # Increase 7e-4 se 9e-4 ya 1e-3
    parser.add_argument('--weight_decay', type=float, default=0.00005, help='the weight decay.')# Decrease 5e-5 se 0.00002
    parser.add_argument('--adam_betas', type=tuple, default=(0.9, 0.98), help='betas for Adam optimizer (momentum and variance tracking).') # 0.9,0.98 se 0.95,0.95 or 0.97,0.92
    parser.add_argument('--adam_eps', type=float, default=0.000000001, help='Epsilon value for the Adam optimizer for numerical stability.(Gradients vanishing)')#1e-9 Keep same
    parser.add_argument('--amsgrad', type=bool, default=True, help='.')
    parser.add_argument('--noamopt_warmup', type=int, default=4000, help='Zyada warmup steps se model ko initial training phase mein zyada stability milti hai') # 5000 se 3000,4000
    parser.add_argument('--noamopt_factor', type=int, default=1, help='.') # 1 se 1.2 or 1.5
    parser.add_argument('--momentum', type=float, default=0.9, help='Momentum factor for SGD optimizer.')  # Added for SGD Optimizer
    parser.add_argument('--nesterov', type=bool, default=True, help='Use Nesterov momentum in SGD optimizer.')  # Added for SGD

    # # Learning Rate Scheduler
    parser.add_argument('--lr_scheduler', type=str, default='StepLR', help='the type of the learning rate scheduler.')
    parser.add_argument('--step_size', type=int, default=20, help='the step size of the learning rate scheduler.')
    parser.add_argument('--gamma', type=float, default=0.5, help='the gamma of the learning rate scheduler.') #0.1 se 0.01, 0.05,

    # ITRG
    parser.add_argument('--max_visits', type=int, default=3, help='Max visits for CPR-Layer')    # PTA Config
    parser.add_argument('--pta_num_entries', type=int, default=4096, help='PTA Memory size')
    # M2Decoder
    parser.add_argument('--rm_num_slots', type=int, default=3, help='Number of memory slots in relational memory')
    parser.add_argument('--rm_num_heads', type=int, default=8, help='Number of heads in relational memory')
    parser.add_argument('--rm_d_model', type=int, default=512, help='Dimension/vectors of relational memory')  # rm_d_model ∈ {256, 384, 512 , 640, (768), 1024,1280, 2048 and 3072 }

    # Others
    parser.add_argument('--seed', type=int, default=2041, help='Set seed for reproducibility of results.') #9233
    parser.add_argument('--resume', type=str, help='whether to resume the training from existing checkpoints.')
    #parser.add_argument('--resume', type=str, default= r'E:\usman\GADA\R2Gen\results\iu_xray\model_best.pth', help='Path to resume the training from existing checkpoint.')

    parser.add_argument('--num_classes', type=int, default=31)  # 21,31,41
    parser.add_argument('--current_epoch', type=int, default=0, help='Current epoch number')  # Added for Freeze last 2 layers of visual extractor
    args = parser.parse_args()
    return args


def main():
    # parse arguments
    args = parse_agrs()

    with open(args.vocab_path, 'rb') as f:
          vocab = pickle.load(f)

    file_path = r'E:\usman\R2Gen_m4\data\embedding\glove.6B.200d-relativized.txt'

    if os.path.exists(file_path):
        print("File exists, proceeding with reading embeddings.")
    # embs = read_word_embeddings(file_path)
    else:
        print("File does not exist, check the path.")
    # print(embs.vectors)

    # fix random seeds
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(args.seed)

    # create tokenizer
    tokenizer = Tokenizer(args)

    # create data loader
    train_dataloader = R2DataLoader(args, tokenizer, split='train', shuffle=True)
    val_dataloader = R2DataLoader(args, tokenizer, split='val', shuffle=False)
    test_dataloader = R2DataLoader(args, tokenizer, split='test', shuffle=False)

    with open(r'E:\usman\R2Gen_m4\data\auxillary_openi_matrix_30nodes.txt', 'r') as matrix_file:
        adjacency_matrix = [[int(num) for num in line.split(',')] for line in matrix_file]

    forward_adj = torch.tensor(adjacency_matrix, dtype=torch.float).to('cuda:0')
    identity_matrix = torch.eye(args.num_classes).to('cuda:0')
    backward_adj = forward_adj.t().to('cuda:0')
    forward_adj = forward_adj.add(identity_matrix).to('cuda:0')
    backward_adj = backward_adj.add(identity_matrix).to('cuda:0')
    # print(backward_adj)

    # build model architecture
    model = Sman(args, tokenizer, args.num_classes, forward_adj, backward_adj)  # forward_adj, backward_adj ,  args.num_classes, forward_adj,  backward_adj

    # get function handles of loss and metrics
    criterion = compute_loss # XE
    #criterion=compute_loss_with_rl
    ##criterion_c = SupConLoss(temperature=2)  # 0.03 0.05 0.07 0.1  0.15 0.2 SupervisedLearningLoss
    metrics = compute_scores

    # build optimizer, learning rate scheduler
    optimizer = build_optimizer(args, model)
    lr_scheduler = build_lr_scheduler(args, optimizer)

   # build NEW trainer and start to trainng
    trainer = Trainer(model, criterion, metrics, optimizer, args, lr_scheduler, train_dataloader, val_dataloader,  test_dataloader)


    trainer.train()


if __name__ == '__main__':
    main()


