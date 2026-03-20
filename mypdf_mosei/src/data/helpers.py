#!/usr/bin/env python3
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import functools
import json
import os
import pickle
from collections import Counter

import torch
import torchvision.transforms as transforms

from torch.utils.data import DataLoader

from src.data.dataset import MultiModalDataset





def get_labels_and_frequencies(path):
    label_freqs = Counter()
    # print(path)
    data_labels = [json.loads(line)["label"] for line in open(path)]
    if type(data_labels[0]) == list:
        for label_row in data_labels:
            label_freqs.update(label_row)
    else:
        label_freqs.update(data_labels)

    return list(label_freqs.keys()), label_freqs





def get_data_loaders(args):

    with open("datasets/alignedmosei_50.pkl", "rb") as file:
        data = pickle.load(file)

    # args.labels, args.label_freqs = get_labels_and_frequencies(
    #     os.path.join(args.data_path, args.task, "train.jsonl")
    # )

    # vocab = get_vocab(args)
    # args.vocab = vocab
    # args.vocab_sz = vocab.vocab_sz
    # args.n_classes = len(args.labels)
    if args.task_type == 'classification':
        args.n_classes = 3
    elif args.task_type == 'acc7':
        args.n_classes = 7
    elif args.task_type == 'acc2':
        args.n_classes = 2
        
    train = MultiModalDataset(
        data['train'],
        args,
    )
    args.train_data_len = len(train)

    val = MultiModalDataset(
        data['valid'],
        args,
    )

    train_loader = DataLoader(
        train,
        batch_size=args.batch_sz,
        shuffle=True,
        num_workers=args.n_workers,
    )

    val_loader = DataLoader(
        val,
        batch_size=args.batch_sz,
        shuffle=False,
        num_workers=args.n_workers,
    )

    test_set = MultiModalDataset(
        data['test'],
        args,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_sz,
        shuffle=False,
        num_workers=args.n_workers,
    )

    test = {"test": test_loader}


    return train_loader, val_loader, test
