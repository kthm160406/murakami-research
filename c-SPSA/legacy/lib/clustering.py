"""SLM位相パラメータのクラスタリング関連ユーティリティ。"""
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler


class ClusterSelector:
    def __init__(self, n):
        self.n = n
        self.losses = np.zeros(n); self.counts = np.zeros(n)

    def select(self, acc=None):
        if acc is None or acc < 30 or not np.all(self.counts > 0):
            return np.random.randint(0, self.n)
        avg = self.losses / (self.counts + 1e-8)
        if np.random.rand() < 0.1:
            return np.random.randint(0, self.n)
        return int(np.argmax(avg))

    def update(self, idx, loss):
        self.losses[idx] += loss; self.counts[idx] += 1

    def reset(self):
        self.losses[:] = 0; self.counts[:] = 0


def create_clusters(H, W, n, param_values, gradient_map=None, update_history=None):
    def to_np(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.array(x)
    v = to_np(param_values)
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    feats = [v.ravel(), ii.ravel()/H, jj.ravel()/W,
             np.abs(v.ravel()-np.pi), ((ii-H/2)**2+(jj-W/2)**2).ravel()]
    if gradient_map  is not None: feats.append(np.abs(to_np(gradient_map)).ravel())
    if update_history is not None: feats.append(to_np(update_history).ravel())
    feats  = MinMaxScaler().fit_transform(np.stack(feats, axis=1))
    labels = KMeans(n_clusters=n, random_state=42, n_init=10, max_iter=200).fit_predict(feats)
    return [np.where(labels==m)[0].tolist() for m in range(n)]
