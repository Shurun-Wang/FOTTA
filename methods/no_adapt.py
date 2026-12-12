import torch.utils.data as Data
from architectures.XceptionTime import XceptionTime
import torch
from sklearn.metrics import accuracy_score


def no_adapt(args, test_sets_normalized, model_pt):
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

        accuracy = accuracy_score(all_targets, all_preds)
        print('dataset:{0}, algo:{1}, subject:{2}, day:{3}, acc: {4}'.format(args.dataset, args.algo, args.subject, day, accuracy))


