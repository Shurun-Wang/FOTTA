import torch.utils.data as Data
from architectures.XceptionTime import XceptionTime
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
import torch as tr


def Entropy(input_):
    epsilon = 1e-5
    entropy = -input_ * tr.log(input_ + epsilon)
    entropy = tr.sum(entropy, dim=1)
    return entropy


def TTIME(args, test_sets_normalized, model_pt):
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

    for day, (X_test, y_test) in test_sets_normalized.items():
        stream_dataset = Data.TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
        stream_dataloader = Data.DataLoader(stream_dataset, batch_size=1, shuffle=False, drop_last=False)
        all_preds, all_targets = [], []

        iter_test = iter(stream_dataloader)
        for i in range(len(stream_dataloader)):

            model.eval()
            data = next(iter_test)
            inputs = data[0].to(args.device)
            labels = data[1].to(args.device)
            _, outputs = model(inputs)
            _, preds = torch.max(outputs.data, 1)
            all_preds.append(preds.detach().cpu().numpy())
            all_targets.append(labels.detach().cpu().numpy())

            if i == 0:
                data_concat = inputs
            else:
                data_concat = torch.cat((data_concat, inputs), 0)
            model.train()
            if (i + 1) >= args.test_batch and (i + 1) % args.stride == 0:
                batch_test = data_concat[i - args.test_batch + 1:i + 1]
                for step in range(args.adapt_step):
                    _, outputs = model(batch_test)
                    outputs = outputs.float()

                    args.epsilon = 1e-5
                    softmax_out = nn.Softmax(dim=1)(outputs / 2)
                    CEM_loss = torch.mean(Entropy(softmax_out))
                    msoftmax = softmax_out.mean(dim=0)

                    MDR_loss = torch.sum(msoftmax * torch.log(msoftmax + args.epsilon))
                    loss = CEM_loss + MDR_loss

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            model.eval()

        accuracy = accuracy_score(all_targets, all_preds)
        print('dataset:{0}, arch:{1}, algo:{2}, subject:{3}, day:{4}, acc: {5}'.format(args.dataset, args.arch, args.algo,
                                                                                       args.subject, day, accuracy))

