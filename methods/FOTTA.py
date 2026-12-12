import torch.utils.data as Data
from architectures.XceptionTime import XceptionTime
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from sklearn.cluster import KMeans
import torch.nn.functional as F


class PrototypeMemory:
    def __init__(self, n_classes, feat_dim, device, momentum=0.1):
        self.n_classes = n_classes
        self.feat_dim = feat_dim
        self.device = device
        self.momentum = momentum
        self.prototypes = torch.zeros(n_classes, feat_dim, device=device)  # 类锚点
        self.counts = torch.zeros(n_classes, device=device)  # 样本数计数
        self.has_ever_seen = torch.zeros(n_classes, dtype=torch.bool, device=device)  # 记录历史是否出现过

    def has_all_classes_ever_seen(self):
        return self.has_ever_seen.all()

    def update(self, features, labels):
        for c in range(self.n_classes):
            mask = (labels == c)
            if mask.sum() > 0:
                self.has_ever_seen[c] = True
                feat_c = features[mask].mean(0)
                if self.counts[c] == 0:
                    self.prototypes[c] = feat_c
                else:
                    self.prototypes[c] = (1 - self.momentum) * self.prototypes[c] + self.momentum * feat_c
                self.counts[c] += mask.sum()

    def assign(self, features):
        dists = 1 - F.cosine_similarity(features.unsqueeze(1), self.prototypes.unsqueeze(0), dim=-1)
        pseudo_labels = torch.argmin(dists, dim=1)
        return pseudo_labels


def normalize_minmax(x, eps=1e-12):
    return (x - x.min()) / (x.max() - x.min() + eps)


def mu_l(I, k=1, c=0.2):
    if not isinstance(I, torch.Tensor):
        I = torch.tensor(I, dtype=torch.float32)
    mid = 0.5
    result = torch.zeros_like(I)
    mask1 = I < c
    result[mask1] = 1.0
    mask2 = (I >= c) & (I < mid)
    term = (I[mask2] - c) / (1 - 2*c)
    result[mask2] = 1.0 - (term ** k)* (2**(k - 1))
    mask3 = (I >= mid) & (I < (1-c))
    term = (1-c - I[mask3]) / (1 - 2*c)
    result[mask3] = (term ** k) * (2**(k - 1))
    return result


def mu_r(I, k=1, c=0.2):
    if not isinstance(I, torch.Tensor):
        I = torch.tensor(I, dtype=torch.float32)
    mid = 1 / 2
    result = torch.zeros_like(I)
    mask2 = (I >= c) & (I < mid)
    term = (I[mask2] - c) / (1 - 2*c)
    result[mask2] = (term ** (k))* (2**(k - 1))
    mask3 = (I >= mid) & (I < 1-c)
    term = (1-c - I[mask3]) / (1 - 2*c)
    result[mask3] = 1.0 - (term ** k)* (2**(k - 1))
    mask4 = I >= 1-c
    result[mask4] = 1.0
    return result


def mu_ut(T, l=1/6, m=1/2):
    if not isinstance(T, torch.Tensor):
        T = torch.tensor(T, dtype=torch.float32)
    result = torch.zeros_like(T)
    mask1 = T < l
    result[mask1] = 1.0
    mask2 = (T >= l) & (T <= m)
    result[mask2] = (m - T[mask2]) / (m - l)
    return result


def mu_nt(T, l=1/6, m=1/2, r=5/6):
    if not isinstance(T, torch.Tensor):
        T = torch.tensor(T, dtype=torch.float32)
    result = torch.zeros_like(T)
    # l ≤ T ≤ m
    mask1 = (T >= l) & (T <= m)
    result[mask1] = (T[mask1] - l) / (m - l)
    # m < T < r
    mask2 = (T > m) & (T < r)
    result[mask2] = (r - T[mask2]) / (r - m)
    return result


def mu_st(T, m=1/2, r=5/6):
    if not isinstance(T, torch.Tensor):
        T = torch.tensor(T, dtype=torch.float32)
    result = torch.zeros_like(T)
    # m ≤ T ≤ r
    mask1 = (T >= m) & (T <= r)
    result[mask1] = (T[mask1] - m) / (r - m)
    # T > r
    mask2 = T > r
    result[mask2] = 1.0
    return result


def consistency_loss(logits, pseudo_labels, T=2.0):
    p = F.log_softmax(logits / T, dim=1)
    q = F.one_hot(pseudo_labels, num_classes=logits.size(1)).float()
    q = q / q.sum(dim=1, keepdim=True)
    loss = F.kl_div(p, q, reduction="batchmean")
    return loss


@torch.no_grad()
def mamdani_transferability_batch(entropy_norm, margin_norm, args):
    e_low  = mu_l(entropy_norm, k=args.fuzzy_par_k, c=args.fuzzy_par_c)
    e_high = mu_r(entropy_norm, k=args.fuzzy_par_k, c=args.fuzzy_par_c)
    m_low  = mu_l(margin_norm, k=args.fuzzy_par_k, c=args.fuzzy_par_c)
    m_high = mu_r(margin_norm, k=args.fuzzy_par_k, c=args.fuzzy_par_c)

    s1 = torch.minimum(e_low,  m_high)
    s2 = torch.minimum(e_high, m_high)
    s3 = torch.minimum(e_low,  m_low)
    s4 = torch.minimum(e_high, m_low)

    U = torch.linspace(0.0, 1.0, 101, device=args.device)
    mf_non   = mu_ut(U)
    mf_norm  = mu_nt(U)
    mf_trans = mu_st(U)

    agg_non   = torch.minimum(s4[:, None], mf_non[None, :])
    agg_norm  = torch.minimum(torch.maximum(s2, s3)[:, None], mf_norm[None, :])
    agg_trans = torch.minimum(s1[:, None], mf_trans[None, :])
    mu_agg = torch.maximum(torch.maximum(agg_non, agg_norm), agg_trans)

    num = (mu_agg * U[None, :]).sum(dim=1)
    den = mu_agg.sum(dim=1).clamp_min(1e-12)
    y_crisp = (num / den).clamp(0.0, 1.0)

    km = KMeans(n_clusters=3, random_state=0).fit(y_crisp.view(-1, 1).detach().cpu().numpy())
    centers = sorted(km.cluster_centers_.flatten())
    t1 = (centers[0] + centers[1]) / 2
    t2 = (centers[1] + centers[2]) / 2

    High_index = [y_crisp >= t2]
    middle_index = [(y_crisp >= t1) & (y_crisp < t2)]
    low_index = [y_crisp < t1]

    return High_index, middle_index, low_index


def FOTTA(args, test_sets_normalized, model_pt):
    if args.dataset == "senic":
        n_classes = 8
        features = 8
        mid_fea = 400
    elif args.dataset == "grabmyo":
        n_classes = 17
        features = 12
        mid_fea = 850
    else:
        raise NotImplementedError

    model = XceptionTime(features, n_classes).float().to(args.device)
    model.load_state_dict(torch.load(model_pt, map_location=args.device))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    memory = PrototypeMemory(n_classes, mid_fea, device=args.device, momentum=args.momentum)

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
                label_concat = labels
            else:
                data_concat = torch.cat((data_concat, inputs), 0)
                label_concat = torch.cat((label_concat, labels), 0)
            model.train()
            if (i + 1) >= args.test_batch and (i + 1) % args.stride == 0:

                batch_test = data_concat[i - args.test_batch + 1:i + 1]
                for step in range(args.adapt_step):
                    features, outputs = model(batch_test)
                    outputs = outputs.float()

                    args.epsilon = 1e-5
                    softmax_out = nn.Softmax(dim=1)(outputs / 2)
                    entropy = -torch.sum(softmax_out * torch.log(softmax_out + 1e-12), dim=1)
                    top2 = torch.topk(softmax_out, k=2, dim=1).values
                    margin = top2[:, 0] - top2[:, 1]

                    entropy_norm = normalize_minmax(entropy)
                    margin_norm = normalize_minmax(margin)

                    High_index, middle_index, low_index = mamdani_transferability_batch(entropy_norm, margin_norm, args)

                    pseudo_labels = softmax_out.argmax(dim=1)

                    logits_transferable = outputs[High_index]
                    pl_transferable = pseudo_labels[High_index]
                    fea_transferable = features[High_index]

                    logits_normal = outputs[middle_index]
                    pl_normal = pseudo_labels[middle_index]

                    logits_non = outputs[low_index]
                    pl_non = pseudo_labels[low_index]
                    fea_non = features[low_index]

                    memory.update(fea_transferable, pl_transferable)
                    if memory.has_all_classes_ever_seen():
                        pl_non_proto = memory.assign(fea_non)
                    else:
                        pl_non_proto = pl_non

                    all_logits = torch.cat([logits_transferable, logits_normal, logits_non], dim=0)
                    all_labels = torch.cat([pl_transferable, pl_normal, pl_non_proto], dim=0)

                    loss_entropy = F.cross_entropy(all_logits, all_labels)
                    loss_cons = consistency_loss(logits_non, pl_non_proto)
                    loss = loss_entropy + loss_cons
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()

            model.eval()
        accuracy = accuracy_score(all_targets, all_preds)
        print('dataset:{0}, algo:{1}, subject:{2}, day:{3}, acc: {4}'.format(args.dataset, args.algo, args.subject, day, accuracy))

