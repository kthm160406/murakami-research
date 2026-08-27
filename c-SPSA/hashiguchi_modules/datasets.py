"""データセットの読み込みとクラス別サンプリング。"""
import math

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms


def build_transform(slm_size, grayscale=False):
    t = [transforms.Grayscale()] if grayscale else []
    t += [transforms.ToTensor(), transforms.Pad(2),
          transforms.Resize(slm_size),
          transforms.Lambda(lambda x: x * math.pi)]
    return transforms.Compose(t)


def load_datasets(task, slm_size):
    if task == 'mnist':
        tf = build_transform(slm_size)
        return (datasets.MNIST('./data', train=True,  transform=tf, download=True),
                datasets.MNIST('./data', train=False, transform=tf, download=True))
    elif task == 'fashion_mnist':
        tf = build_transform(slm_size)
        return (datasets.FashionMNIST('./data', train=True,  transform=tf, download=True),
                datasets.FashionMNIST('./data', train=False, transform=tf, download=True))
    elif task == 'kmnist':
        tf = build_transform(slm_size)
        return (datasets.KMNIST('./data', train=True,  transform=tf, download=True),
                datasets.KMNIST('./data', train=False, transform=tf, download=True))
    elif task == 'emnist':
        tf = build_transform(slm_size)
        return (datasets.EMNIST('./data', split='letters', train=True,  transform=tf, download=True),
                datasets.EMNIST('./data', split='letters', train=False, transform=tf, download=True))
    elif task == 'cifar10_gray':
        tf = build_transform(slm_size, grayscale=True)
        return (datasets.CIFAR10('./data', train=True,  transform=tf, download=True),
                datasets.CIFAR10('./data', train=False, transform=tf, download=True))
    else:
        raise ValueError(f"Unknown TASK: {task}")


def get_label_offset(task):
    return 1 if task == 'emnist' else 0


def build_class_indices(dataset, classes_to_use_raw):
    return {c: [i for i, (_, l) in enumerate(dataset) if l == c] for c in classes_to_use_raw}


def sample_subset(full_ds, class_indices, classes_to_use_raw, label_offset, n_per_class,
                   device, shuffle=False):
    indices = []
    for c in classes_to_use_raw:
        idx = class_indices[c]
        if shuffle:
            idx = list(np.random.permutation(idx))
        indices.extend(idx[:n_per_class])
    ds = Subset(full_ds, indices)
    x  = torch.stack([img for img,_ in ds]).to(device)
    y  = torch.tensor([l - label_offset for _,l in ds], device=device)
    return x, y
