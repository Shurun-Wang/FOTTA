import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
import torch
import numpy as np
from torch.optim.lr_scheduler import StepLR
from architectures.XceptionTime import XceptionTime


class MyDataset(Dataset):
    def __init__(self, data, labels):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def training_source_model(args, X_train_norm, y_train, X_val_norm, y_val, model_pt):
    device = args.device
    emg_train = X_train_norm
    label_train = y_train
    emg_val = X_val_norm
    label_val = y_val
    train_dataset = MyDataset(emg_train, label_train)
    val_dataset = MyDataset(emg_val, label_val)

    if args.dataset == "senic":
        n_classes = 8
        features = 8
    elif args.dataset == "grabmyo":
        n_classes = 17
        features = 12
    else:
        raise NotImplementedError


    model = XceptionTime(features, n_classes).float().to(args.device)

    batch_size = 128
    learning_rate = 0.001
    total_epochs = 50

    # Define data loaders for training and testing data in this fold
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    vali_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    criteria = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    scheduler = StepLR(optimizer, step_size=20, gamma=0.8)
    best_val_loss = float('inf')
    for epoch in range(0, total_epochs):
        model.train()
        for batch_idx, (emg, label) in enumerate(train_loader):
            emg, label = emg.to(device), label.to(device)
            optimizer.zero_grad()
            _, outputs = model(emg)
            loss = criteria(outputs, label)
            loss.backward()
            optimizer.step()
        scheduler.step()

        # Validation
        model.eval()
        val_loss = []
        for i, (inputs, labels) in enumerate(vali_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            _, outputs = model(inputs)
            loss = criteria(outputs, labels)
            val_loss.append(loss.cpu().detach().numpy())
        val_loss = np.mean(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_pt)

    model.load_state_dict(torch.load(model_pt))
    model.eval()

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for inputs, labels in vali_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            _, outputs = model(inputs)
            _, preds = torch.max(outputs.data, 1)
            all_preds.extend(preds.detach().cpu().numpy())
            all_targets.extend(labels.detach().cpu().numpy())
    accuracy = accuracy_score(all_targets, all_preds)
    print('dataset:{0}, arch:{1}, subject:{2}, acc: {3}'.format(args.dataset, args.arch, args.subject, accuracy))
