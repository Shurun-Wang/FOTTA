from datasets.senic.senic_load import senic_train_val_data_load, senic_normalize_data, senic_normalize_test_data, senic_test_data_load_by_day
from datasets.grabmyo.grabmyo_load import grabmyo_train_val_data_load, grabmyo_normalize_data, grabmyo_normalize_test_data, grabmyo_test_data_load_by_day
from datasets.disrupt_test_datasets import abrupt_electrode_shift, class_imbalanced_stream, gaussian_noise, uniformly_poor_batches
import torch
import argparse
import random
import numpy as np
import os
from utils import create_files
from methods.bn_adapt import bn_adapt
from methods.no_adapt import no_adapt
from methods.CoTTA import CoTTA
from methods.TTIME import TTIME
from methods.T2A import T2A
from methods.DELTA import DELTA
from methods.SAR import SAR
from methods.FOTTA import FOTTA

from source_train import training_source_model

import warnings


def seed_everything(seed=6718):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description='online test-time domain adaptation')
    parser.add_argument('--algo', type=str, default='FOTTA', help='no_adapt, bn_adapt, TTIME, CoTTA, T2A, DELTA, SAR, ideal_result')
    parser.add_argument('--arch', type=str, default='XceptionTime', help='backbone')
    parser.add_argument('--dataset', type=str, default='senic', help='senic, grabmyo')
    parser.add_argument('--subject', type=int, default=1)
    parser.add_argument('--test_batch', type=int, default=32)
    parser.add_argument('--stride', type=int, default=32)
    parser.add_argument('--momentum', type=float, default=0.1)
    parser.add_argument('--fuzzy_par_k', type=float, default=1)
    parser.add_argument('--fuzzy_par_c', type=float, default=0.2)
    parser.add_argument('--adapt_step', type=int, default=1)
    parser.add_argument('--seed', type=int, default=1, help='1, 2, 3, 4, 5')
    parser.add_argument('--ablation', type=str, default="all")
    parser.add_argument('--device', type=str, default='mps', help='mps or cpu or cuda')
    parser.add_argument('--disrupt', type=str, default='none', choices=['none', 'electrode_shift', 'gaussian_noise',
                                                                        'class_imbalance', 'uniform_poor'], help='stress test applied to every normalized test stream')
    parser.add_argument('--disrupt_ratio', type=float, default=1.0, help='fraction')
    parser.add_argument('--disrupt_selection', type=str, default='suffix', choices=['auto', 'suffix', 'random'])

    parser.add_argument('--imbalance_count', type=int, default=16, help='samples from the rotating dominant gesture in each test batch')
    parser.add_argument('--poor_batches', type=int, default=1, help='number of consecutive uniformly poor batches')

    args = parser.parse_args()
    seed_everything(args.seed)
    create_files(args)

    # stage 1: data preprocessing
    if args.dataset == "senic":
        if args.subject not in [0, 1, 2, 3, 4, 5]:
            raise NotImplementedError
        X_train, y_train, X_val, y_val = senic_train_val_data_load(args)
        X_train_norm, X_val_norm, mean, std = senic_normalize_data(X_train, X_val)
        test_sets = senic_test_data_load_by_day(args=args, base_folder="datasets/senic/h"+str(args.subject), days=9)
        test_sets_normalized = {day: (senic_normalize_test_data(X_test, mean, std), y_test) for day, (X_test, y_test) in test_sets.items()}
    elif args.dataset == "grabmyo":
        if args.subject not in range(1, 44):
            raise NotImplementedError
        X_train, y_train, X_val, y_val = grabmyo_train_val_data_load(args)
        X_train_norm, X_val_norm, mean, std = grabmyo_normalize_data(X_train, X_val)
        test_sets = grabmyo_test_data_load_by_day(args=args, base_folder="datasets/grabmyo", days=2)
        test_sets_normalized = {day: (grabmyo_normalize_test_data(X_test, mean, std), y_test) for day, (X_test, y_test) in test_sets.items()}
    else:
        raise NotImplementedError

    # stage 2: source domain training
    model_pt = 'checkpoints/' + args.dataset + '/' + args.arch + '/S' + str(args.subject) + '/best_model_'+ str(args.seed)+'.pth'
    if os.path.exists(model_pt):
        pass
    else:
        training_source_model(args, X_train_norm, y_train, X_val_norm, y_val, model_pt)

    if args.disrupt == "none":
        pass
    elif args.disrupt == "electrode_shift":
        test_sets_normalized = abrupt_electrode_shift(test_sets_normalized, ratio=args.disrupt_ratio, seed=args.seed)
    elif args.disrupt == "gaussian_noise":
        test_sets_normalized = gaussian_noise(test_sets_normalized, ratio=args.disrupt_ratio, seed=args.seed)
    elif args.disrupt == "class_imbalance":
        test_sets_normalized = class_imbalanced_stream(test_sets_normalized, batch_size=args.test_batch,  dominant_count=args.imbalance_count,seed=args.seed)
    elif args.disrupt == "uniform_poor":
        test_sets_normalized = uniformly_poor_batches(test_sets_normalized, batch_size=args.test_batch, num_batches=args.poor_batches, seed=args.seed)
    else:
        raise NotImplementedError(f"Unknown test disruption: {args.disrupt}")

    print(f"stress test: {args.disrupt}, batch size: {args.test_batch}, "
          f"seed: {args.seed}")
    # stage 3: target domain adaptation
    if args.algo == "no_adapt":
        no_adapt(args, test_sets_normalized, model_pt)
    elif args.algo == "bn_adapt":
        bn_adapt(args, test_sets_normalized, model_pt)
    elif args.algo == "TTIME":
        TTIME(args, test_sets_normalized, model_pt)
    elif args.algo == "CoTTA":
        CoTTA(args, test_sets_normalized, model_pt)
    elif args.algo == "T2A":
        T2A(args, test_sets_normalized, model_pt)
    elif args.algo == "DELTA":
        DELTA(args, test_sets_normalized, model_pt)
    elif args.algo == "SAR":
        SAR(args, test_sets_normalized, model_pt)
    elif args.algo == "FOTTA":
        FOTTA(args, test_sets_normalized, model_pt)
    else:
        raise NotImplementedError
