import torch.utils.data as Data
from architectures.XceptionTime import XceptionTime
import torch
import torch as tr
import torch.nn as nn
from sklearn.metrics import accuracy_score



class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)

            for p in group["params"]:
                if p.grad is None: continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)  # climb to the local maximum "w + e(w)"

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]  # get back to "w" from "w + e(w)"

        self.base_optimizer.step()  # do the actual "sharpness-aware" update

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "Sharpness Aware Minimization requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)  # the closure should do a full forward-backward pass

        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device  # put everything on the same device, in case of model parallelism
        norm = torch.norm(
                    torch.stack([
                        ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
                        for group in self.param_groups for p in group["params"]
                        if p.grad is not None
                    ]),
                    p=2
               )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups



def Entropy(input_):
    epsilon = 1e-5
    entropy = -input_ * tr.log(input_ + epsilon)
    entropy = tr.sum(entropy, dim=1)
    return entropy


def SAR(args, test_sets_normalized, model_pt):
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
    base_optimizer = torch.optim.SGD
    optimizer = SAM(model.parameters(), base_optimizer, lr=0.001)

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
                    optimizer.zero_grad()
                    loss = torch.mean(Entropy(nn.Softmax(dim=1)(model(batch_test)[-1].float().cpu() / 2)))
                    loss.backward()
                    optimizer.first_step(zero_grad=True)
                    torch.mean(Entropy(nn.Softmax(dim=1)(model(batch_test)[-1].float().cpu() / 2))).backward()
                    optimizer.second_step(zero_grad=True)
            model.eval()

        accuracy = accuracy_score(all_targets, all_preds)
        print('dataset:{0}, arch:{1}, algo:{2}, subject:{3}, day:{4}, acc: {5}'.format(args.dataset, args.arch, args.algo,
                                                                                       args.subject, day, accuracy))
