import torch.utils.data as Data
from architectures.XceptionTime import XceptionTime
import torch
import time
import numpy as np
import torch as tr
import torch.nn as nn
from sklearn.metrics import accuracy_score
import time


def Entropy(input_):
    epsilon = 1e-5
    entropy = -input_ * tr.log(input_ + epsilon)
    entropy = tr.sum(entropy, dim=1)
    return entropy


def DELTA(args, test_sets_normalized, model_pt):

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
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    z = [1 / n_classes] * n_classes

    for day, (X_test, y_test) in test_sets_normalized.items():
        stream_dataset = Data.TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
        stream_dataloader = Data.DataLoader(stream_dataset, batch_size=1, shuffle=False, drop_last=False)
        all_preds, all_targets = [], []

        iter_test = iter(stream_dataloader)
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
                batch_test = data_concat[i - args.test_batch + 1:i + 1]
                for step in range(args.adapt_step):
                    _, outputs = model(batch_test)
                    outputs = outputs.float().cpu()

                    args.epsilon = 1e-5
                    softmax_out = nn.Softmax(dim=1)(outputs / 2)
                    msoftmax = softmax_out.mean(dim=0)
                    # CEM
                    CEM_loss = torch.mean(Entropy(softmax_out))
                    # DELTA
                    # Dynamic online re-weighting (DOT)
                    pl = torch.max(softmax_out, 1)[1]
                    w = torch.zeros((batch_test.shape[0],))
                    w_bar = torch.zeros((batch_test.shape[0],))
                    for b in range(batch_test.shape[0]):
                        w[b] = 1 / (z[pl[b]] + args.epsilon)
                    for b in range(batch_test.shape[0]):
                        w_bar[b] = args.test_batch * w[b] / torch.sum(w)
                    msoftmax_weighted = torch.mm(softmax_out.T.cpu(),
                                                 torch.tensor(w_bar).to(torch.float32).reshape(batch_test.shape[0],
                                                                                               1)) / batch_test.shape[0]
                    args.lambda_z = 0.9  # DELTA-DOT momentum
                    if (i + 1) % args.test_batch == 0:
                        for c in range(len(z)):
                            z[c] = z[c] * args.lambda_z + msoftmax[c].cpu() * (1 - args.lambda_z)

                    gentropy_loss = torch.sum(msoftmax_weighted * torch.log(msoftmax_weighted + args.epsilon))

                    loss = CEM_loss + gentropy_loss
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            model.eval()

        accuracy = accuracy_score(all_targets, all_preds)
        print('dataset:{0}, arch:{1}, algo:{2}, subject:{3}, day:{4}, acc: {5}'.format(args.dataset, args.arch, args.algo,
                                                                                       args.subject, day, accuracy))


