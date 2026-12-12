import torch.utils.data as Data

from architectures.XceptionTime import XceptionTime
import torch
import numpy as np
import time
import torch.nn as nn
from sklearn.metrics import accuracy_score


def set_bn_mode(model, mode="train"):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if mode == "train":
                m.train()
            elif mode == "eval":
                m.eval()


def bn_adapt(args, test_sets_normalized, model_pt):
    if args.dataset == "senic":
        n_classes = 8
        features = 8
    elif args.dataset == "grabmyo":
        n_classes = 17
        features = 12
    else:
        raise NotImplementedError

    model = XceptionTime(features, n_classes).float().to(args.device)
    model.load_state_dict(torch.load(model_pt, map_location=args.device))

    for day, (X_test, y_test) in test_sets_normalized.items():
        stream_dataset = Data.TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.long)
        )
        stream_dataloader = Data.DataLoader(stream_dataset, batch_size=1, shuffle=False, drop_last=False)
        all_preds, all_targets = [], []

        iter_test = iter(stream_dataloader)
        time2_list = []
        for i in range(len(stream_dataloader)):
            # --------- Phase 1: target model prediction ---------#
            model.eval()
            data = next(iter_test)
            inputs = data[0].to(args.device)
            labels = data[1].to(args.device)
            _, outputs = model(inputs)
            _, preds = torch.max(outputs.data, 1)
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(labels.detach().cpu().numpy())

            # --------- Phase 2: target model update ---------#
            if i == 0:
                data_concat = inputs
            else:
                data_concat = torch.cat((data_concat, inputs), 0)
            model.train()
            # sliding batch
            if (i + 1) >= args.test_batch and (i + 1) % args.stride == 0:
                time2 = time.time()
                batch_test = data_concat[i - args.test_batch + 1:i + 1]
                for step in range(args.adapt_step):
                    set_bn_mode(model, mode="train")
                    _, _ = model(batch_test)
                    set_bn_mode(model, mode="eval")
                time2_list.append(time.time() - time2)
            model.eval()

        accuracy = accuracy_score(all_targets, all_preds)
        print('dataset:{0}, arch:{1}, algo:{2}, subject:{3}, day:{4}, acc: {5}'.format(
            args.dataset, args.arch, args.algo, args.subject, day, accuracy
        ))