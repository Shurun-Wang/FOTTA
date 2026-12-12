import torch.utils.data as Data
from architectures.XceptionTime import XceptionTime
import time
import numpy as np
from sklearn.metrics import accuracy_score
import torch.nn.functional as F
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.optim as optim



class NormalizedLoss(torch.nn.Module):
    def __init__(self, num_classes: int = 8, gamma: float = 0.0):
        super(NormalizedLoss, self).__init__()
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, input, target):
        target = target.view(-1, 1)
        logpt = F.log_softmax(input, dim=1)
        norm = torch.sum(-1 * (1 - logpt.data.exp()) ** self.gamma * logpt, dim=1)
        logpt = logpt.gather(1, target)
        logpt = logpt.view(-1)
        pt = torch.autograd.Variable(logpt.data.exp())
        loss = -1 * (1 - pt) ** self.gamma * logpt
        loss = loss / norm
        return loss.mean()


class NormalizedNegativeLoss(torch.nn.Module):
    def __init__(self, num_classes: int = 2, gamma: float = 0.0, p0: float = 1e-8) -> None:
        super().__init__()
        self.gamma = gamma
        self.num_classes = num_classes
        self.p0 = p0
        self.logmp = torch.tensor(self.p0).log()
        self.p0 = -((1 - self.p0) ** self.gamma) * self.logmp

    def forward(self, input, target):
        logmp = self.logmp.to(input.device)
        target = target.view(-1, 1)
        logpt = F.log_softmax(input, dim=1).clamp(min=logmp)
        norm = torch.sum(-1 * (1 - logpt.data.exp()) ** self.gamma * logpt, dim=1)
        logpt = logpt.gather(1, target)
        logpt = logpt.view(-1)
        pt = torch.autograd.Variable(logpt.data.exp())
        loss = -1 * (1 - pt) ** self.gamma * logpt
        loss = 1 - (self.p0 - loss) / (self.num_classes * self.p0 - norm)
        return loss.mean()


def compute_noise_tolerant_negative_loss(
        x, noise_type: str = "pseudo_labels", gamma: float = 2.0, alpha: float = 1.0, beta: float = 1.0
):  # -> torch.Tensor:
    num_classes = x.shape[1]
    probs = x.softmax(-1)  # shape: (batch_size, num_classes)
    pseudo_labels = x.argmax(dim=-1)  # shape: (batch_size,)
    if noise_type == "bernoulli":
        flip_probs = 1 - probs
        flipped_labels = torch.bernoulli(flip_probs).long()
    elif noise_type == "uniform":
        flipped_labels = (pseudo_labels == 0).long()  # shape: (batch_size,)
    else:
        flipped_labels = pseudo_labels

    Lnorm = NormalizedLoss(num_classes=num_classes, gamma=gamma)
    Lnorm_loss = Lnorm(probs, flipped_labels)
    Lnn = NormalizedNegativeLoss(num_classes=num_classes, gamma=gamma, p0=probs.min())
    Lnn_loss = Lnn(probs, flipped_labels)
    return alpha * Lnorm_loss + beta * Lnn_loss  # Eq. 12 in the paper


def compute_cosine_similarity(a, b):
    if a.dim() == 1:
        a = a.unsqueeze(0)
    if b.dim() == 1:
        b = b.unsqueeze(0)

    if a.shape[1] > b.shape[1]:
        b = F.pad(b, (0, a.shape[1] - b.shape[1]))
    elif b.shape[1] > a.shape[1]:
        a = F.pad(a, (0, b.shape[1] - a.shape[1]))
    return F.cosine_similarity(a, b, dim=1).item()


class BaseAdapter(nn.Module, ABC):
    """Base class for test-time adaptation methods"""

    def __init__(self, model: nn.Module, device, **kwargs):
        super().__init__()
        self.config = kwargs
        self.device = device
        self.model = model
        self.setup_adapter()
        self.setup_model()

    @abstractmethod
    def setup_adapter(self):
        """Configure adaptation-specific parameters"""
        pass

    @abstractmethod
    def setup_model(self):
        """Configure model for adaptation"""
        pass


    @torch.enable_grad()  # Enable gradients for adaptation
    def adapt_and_predict(self, data_dict: dict):
        """Adapt model and make predictions"""
        predictions = self.forward(data_dict)
        return predictions

    @abstractmethod
    def forward(self, data_dict: dict):
        """Forward pass with adaptation"""
        pass

class T2AAdapter(BaseAdapter):
    def setup_adapter(self):
        self.steps = 1
        self.episodic = False
        self.noise_type = "pseudo_labels"
        self.gamma = 2.0
        self.l1_lambda = 0.0
        self.psi = 0.01
        self.alpha = 1.0
        self.beta = 1.0

    def setup_model(self):
        """Configure model for adaptation"""
        # Setup optimizer
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.SGD(params,lr=0.001)
        # Store states for reset
        self.model_state = self.model.state_dict()
        self.optimizer_state = self.optimizer.state_dict()

    def reset(self):
        """Reset model and optimizer to initial state"""
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("Cannot reset without saved model/optimizer state")
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)

    @torch.enable_grad()
    def entropy_minimization(self, data_dict):
        _, logits = self.model(data_dict)
        entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1)
        coeff = 1 / (torch.exp(entropy - 1e-7))
        loss = (entropy * coeff).mean(0)
        return loss

    @torch.enable_grad()
    def noise_tolerant_negative_loss(self, data_dict):
        _, outputs = self.model(data_dict)
        loss = compute_noise_tolerant_negative_loss(
            outputs, noise_type=self.noise_type, gamma=self.gamma, alpha=self.alpha, beta=self.beta
        )
        return loss

    def perform_gradient_masking(self):
        bn_grads = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                if module.weight.grad is not None:
                    bn_grads.append(module.weight.grad.flatten())
                if module.bias.grad is not None:
                    bn_grads.append(module.bias.grad.flatten())

        bn_grad_vector = torch.cat(bn_grads)
        for name, param in self.model.named_parameters():
            if param.grad is not None and not any(
                isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
                for n, m in self.model.named_modules()
                if name in n
            ):
                param_grad_flat = param.grad.flatten().unsqueeze(0)
                cos_sim = compute_cosine_similarity(
                    param_grad_flat, bn_grad_vector
                )
                if cos_sim < self.psi:
                    param.grad.zero_()

    @torch.enable_grad()
    def forward(self, data_dict):
        if self.episodic:
            self.reset()

        for _ in range(self.steps):
            loss = self.entropy_minimization(
                data_dict
            ) + self.noise_tolerant_negative_loss(data_dict)
            for param in self.model.parameters():
                if param.requires_grad:
                    loss += self.l1_lambda * torch.norm(param, p=1)
            self.optimizer.zero_grad()
            loss.backward()
            # if self.filter_grad:
            self.perform_gradient_masking()
            self.optimizer.step()

        with torch.no_grad():
            _, logits = self.model(data_dict)
            prob = logits.softmax(1)[:, 1]

        return {"cls": logits, "prob": prob}


def T2A(args, test_sets_normalized, model_pt):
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
    t2a = T2AAdapter(model, args.device)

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
                t2a.adapt_and_predict(batch_test)
            model.eval()

        accuracy = accuracy_score(all_targets, all_preds)
        print('dataset:{0}, arch:{1}, algo:{2}, subject:{3}, day:{4}, acc: {5}'.format(args.dataset, args.arch, args.algo,
                                                                                       args.subject, day, accuracy))







