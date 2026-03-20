#!/usr/bin/env python3
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#


import argparse
from sklearn.metrics import f1_score, accuracy_score
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from pytorch_pretrained_bert import BertAdam

from src.data.helpers import get_data_loaders
from src.models import get_model
from src.utils.logger import create_logger
from src.utils.utils import *

def get_args(parser):
    parser.add_argument("--batch_sz", type=int, default=128)
    parser.add_argument("--bert_model", type=str, default="bert-base-uncased")#, choices=["bert-base-uncased", "bert-large-uncased"])
    parser.add_argument("--data_path", type=str, default="/path/to/data_dir/")
    parser.add_argument("--drop_img_percent", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--embed_sz", type=int, default=300)
    parser.add_argument("--freeze_img", type=int, default=0)
    parser.add_argument("--freeze_txt", type=int, default=0)
    parser.add_argument("--glove_path", type=str, default="./datasets/glove_embeds/glove.840B.300d.txt")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=24)
    parser.add_argument("--hidden", nargs="*", type=int, default=[])
    parser.add_argument("--hidden_sz", type=int, default=768)
    parser.add_argument("--img_embed_pool_type", type=str, default="avg", choices=["max", "avg"])
    parser.add_argument("--vis_hidden_sz", type=int, default=35)
    parser.add_argument("--aud_hidden_sz", type=int, default=74)
    parser.add_argument("--include_bn", type=int, default=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--lr_patience", type=int, default=2)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--model", type=str, default="bow", choices=["bow", "img", "bert", "concatbow", "concatbert", "mmbt","latefusion_pdf"])
    parser.add_argument("--n_workers", type=int, default=12)
    parser.add_argument("--name", type=str, default="nameless")
    parser.add_argument("--num_image_embeds", type=int, default=1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--savedir", type=str, default="/path/to/save_dir/")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--task", type=str, default="CMU_MOSEI", choices=["CMU_MOSEI"])
    parser.add_argument("--task_type", type=str, default="classification", choices=["acc7", "classification"])
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--weight_classes", type=int, default=1)
    parser.add_argument("--df", type=bool, default=True)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--baseline", type=str)
    parser.add_argument("--weight_decay", type=float, default=0.0)



def get_criterion(args):

    criterion = nn.CrossEntropyLoss()

    return criterion


def get_optimizer(model, args):

    # param_optimizer = list(model.named_parameters())
    # optimizer = optim.Adam(model.parameters(), lr=args.lr)
    param_optimizer = list(model.named_parameters())
    decay=["ConfidNet_txt.0.weight","ConfidNet_vis.1.weight","ConfidNet_aud.0.weight"]
    name = [n for n, p in param_optimizer if any(nd in n for nd in decay)]
    print(name)
    optimizer_grouped_parameters = [
        {"params": [p for n, p in param_optimizer if any(nd in n for nd in decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in param_optimizer if not any(nd in n for nd in decay)], "weight_decay": 0.0, },
    ]
    optimizer = optim.Adam(optimizer_grouped_parameters, lr=args.lr)

    return optimizer


def get_scheduler(optimizer, args):
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "max", patience=args.lr_patience, verbose=True, factor=args.lr_factor
    )


def KL_regular(mu_1, var_1, mu_2, var_2, mu_3, var_3):

    KL_loss_1=var_2.log()-var_1.log()+((var_1.pow(2)+(mu_1-mu_2).pow(2))/(2*var_2.pow(2)))-0.5
    KL_loss_1=KL_loss_1.sum(dim=1).mean()

    KL_loss_2=var_3.log()-var_1.log()+((var_1.pow(2)+(mu_1-mu_3).pow(2))/(2*var_3.pow(2)))-0.5
    KL_loss_2=KL_loss_2.sum(dim=1).mean()

    sub_kl_loss_1 = -(1 + var_1.log() - mu_1.pow(2) - var_1) / 2
    sub_kl_loss_1 = sub_kl_loss_1.sum(dim=1).mean()

    sub_kl_loss_2 = -(1 + var_2.log() - mu_2.pow(2) - var_2) / 2
    sub_kl_loss_2 = sub_kl_loss_2.sum(dim=1).mean()

    sub_kl_loss_3 = -(1 + var_3.log() - mu_3.pow(2) - var_3) / 2
    sub_kl_loss_3 = sub_kl_loss_3.sum(dim=1).mean()

    sub_kl_loss=sub_kl_loss_1 + sub_kl_loss_2 + sub_kl_loss_3

    return KL_loss_1 + KL_loss_2 + sub_kl_loss*1e-3


def model_eval(i_epoch, data, model, args, criterion,optimizer, store_preds=False):
    with torch.no_grad():
        losses, preds, tgts = [], [], []
        for batch in data:
            loss, out, tgt = model_forward(i_epoch, model, args, criterion,optimizer, batch,mode='train')
            losses.append(loss.item())

            pred = torch.nn.functional.softmax(out, dim=1).argmax(dim=1).cpu().detach().numpy()

            preds.append(pred)
            tgt = tgt.cpu().detach().numpy()
            tgts.append(tgt)

    metrics = {"loss": np.mean(losses)}

    tgts = [l for sl in tgts for l in sl]
    preds = [l for sl in preds for l in sl]
    metrics["f1_score"] = f1_score(tgts,preds,average="weighted")
    metrics["acc"] = accuracy_score(tgts, preds)

    SENTIMENT_CLASSES = [
    "strongly negative",     
    "negative",   
    "weakly negative",      
    "neutral",  
    "weakly positive",   
    "positive",  
    "strongly positive"    
    ]


    # # 计算混淆矩阵
    # if len(tgts) > 0:
    #     cm = confusion_matrix(tgts, preds)
    #     cm_prob = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    #     # print("Confusion Matrix:")
    #     # print(cm_prob)

    #     cm_df = pd.DataFrame(cm_prob, index=SENTIMENT_CLASSES, columns=SENTIMENT_CLASSES)
    #     print("Confusion Matrix (Table):")
    #     print(cm_df)

    #     # fig, ax = plt.subplots(figsize=(8, 6))
    #     fig, ax = plt.subplots(figsize=(11, 9))
    #     sns.heatmap(cm_prob, annot=True, fmt=".2f", cmap="Blues",
    #                 xticklabels=SENTIMENT_CLASSES, yticklabels=SENTIMENT_CLASSES, ax=ax)
    #     ax.set_xlabel("Prediction")
    #     ax.set_ylabel("Ground Truth")
    #     ax.set_title("Confusion Matrix")
    #     fig.savefig(f"MOSEI_7way_test_ep{i_epoch}.svg")


    if store_preds:
        store_preds_to_disk(tgts, preds, args)

    return metrics

# def assign_value(x):
#     # 创建一个空列表来存储处理后的标签
#     processed_tgt = []
#     for value in x:
#         value = value+3
#         if 0.00 <= value < 1.00:
#             processed_tgt.append(0)
#         elif 1.00 <= value < 2.00:
#             processed_tgt.append(1)
#         elif 2.00 <= value < 3.00:
#             processed_tgt.append(2)
#         elif  value == 3.00:
#             processed_tgt.append(3)
#         elif 3.00 < value < 4.00:
#             processed_tgt.append(4)
#         elif 4.00 <= value < 5.00:
#             processed_tgt.append(5)
#         elif 5.00 <= value <= 6.00:
#             processed_tgt.append(6)
#         else:
#             processed_tgt.append(-1)  # 如果值不在范围内，返回-1
#     # 将处理后的标签转换为张量
#     return torch.tensor(processed_tgt, dtype=torch.long)

# 混淆矩阵特供版
def assign_value(x):
    # 创建一个空列表来存储处理后的标签
    processed_tgt = []
    for value in x:
        value = value+3
        if 0.00 <= value < 0.85:
            processed_tgt.append(0)
        elif 0.85 <= value < 1.70:
            processed_tgt.append(1)
        elif 1.70 <= value < 2.55:
            processed_tgt.append(2)
        elif 2.55 <=value  < 3.45:
            processed_tgt.append(3)
        elif 3.45 <= value < 4.30:
            processed_tgt.append(4)
        elif 4.30 <= value < 5.15:
            processed_tgt.append(5)
        elif 5.15 <= value <= 6.00:
            processed_tgt.append(6)
        else:
            processed_tgt.append(-1)  # 如果值不在范围内，返回-1
    # 将处理后的标签转换为张量
    return torch.tensor(processed_tgt, dtype=torch.long)


def model_forward(i_epoch, model, args, criterion,optimizer, batch,mode='eval'):
    txt = batch['text']
    vis = batch['vision']
    aud = batch['audio']
    tgt = batch['regression_label']
    tgt = assign_value(tgt)
    txt, vis, aud, tgt = txt.cuda(),vis.cuda(),aud.cuda(),tgt.cuda()
    # freeze_img = i_epoch < args.freeze_img
    # freeze_txt = i_epoch < args.freeze_txt


    if args.model == "latefusion_pdf":
        maeloss = nn.L1Loss(reduction='mean')
        # out, txt_logits, vis_logits, aud_logits, txt_tcp_pred, vis_tcp_pred, aud_tcp_pred = model(txt, vis, aud,'pdf_train')
        out, txt_logits, vis_logits, aud_logits, txt_tcp_pred, vis_tcp_pred, aud_tcp_pred,txt_mu,txt_logvar,vis_mu,vis_logvar,aud_mu,aud_logvar = model(txt, vis, aud,'pdf_train')
        label = F.one_hot(tgt, num_classes=args.n_classes)  # [b,c]


        txt_pred = torch.nn.functional.softmax(txt_logits, dim=1)
        vis_pred = torch.nn.functional.softmax(vis_logits, dim=1)
        aud_pred = torch.nn.functional.softmax(aud_logits, dim=1)
        txt_tcp, _ = torch.max(txt_pred * label, dim=1,keepdim=True)
        vis_tcp, _ = torch.max(vis_pred * label, dim=1,keepdim=True)
        aud_tcp, _ = torch.max(aud_pred * label, dim=1,keepdim=True)
        tcp_pred_loss = maeloss(txt_tcp_pred, txt_tcp.detach()) + maeloss(vis_tcp_pred, vis_tcp.detach()) + maeloss(aud_tcp_pred, aud_tcp.detach())


    tgt = tgt.cuda()

    txt_clf_loss = nn.CrossEntropyLoss()(txt_logits, tgt)
    vis_clf_loss = nn.CrossEntropyLoss()(vis_logits, tgt)
    aud_clf_loss = nn.CrossEntropyLoss()(aud_logits, tgt)
    # clf_loss=txt_clf_loss+vis_clf_loss+aud_clf_loss+nn.CrossEntropyLoss()(out,tgt)
    clf_loss=0.17*txt_clf_loss+0.17*vis_clf_loss+0.17*aud_clf_loss+0.49*nn.CrossEntropyLoss()(out,tgt)

    #todo：加KL损失
    txt_logvar=torch.exp(txt_logvar)
    vis_logvar=torch.exp(vis_logvar)
    aud_logvar=torch.exp(aud_logvar)

    kl_loss=KL_regular(txt_mu,txt_logvar,vis_mu,vis_logvar,aud_mu,aud_logvar)
    # print("clf:",torch.mean(clf_loss).item(),"tcp:",torch.mean(tcp_pred_loss).item(),"kl:",torch.mean(kl_loss).item())
    if mode=='train':
        # loss = torch.mean(clf_loss)+torch.mean(tcp_pred_loss)       
        loss = torch.mean(clf_loss)+torch.mean(tcp_pred_loss)+torch.mean(kl_loss)
        return loss,out,tgt


def train(args):
    set_seed(args.seed)
    args.savedir = os.path.join(args.savedir, args.name)
    os.makedirs(args.savedir, exist_ok=True)
    print(args.df)
    train_loader, val_loader, test_loaders = get_data_loaders(args)
    model = get_model(args)
    criterion = get_criterion(args)
    optimizer = get_optimizer(model, args)
    scheduler = get_scheduler(optimizer, args)
    logger = create_logger("%s/logfile.log" % args.savedir, args)
    model.cuda()
    torch.save(args, os.path.join(args.savedir, "args.pt"))
    start_epoch, global_step, n_no_improve, best_metric = 0, 0, 0, -np.inf
    if os.path.exists(os.path.join(args.savedir, "checkpoint.pt")):
        checkpoint = torch.load(os.path.join(args.savedir, "checkpoint.pt"))
        start_epoch = checkpoint["epoch"]
        n_no_improve = checkpoint["n_no_improve"]
        best_metric = checkpoint["best_metric"]
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
    logger.info("Training..")
    logger.info(model)

    for i_epoch in range(start_epoch, args.max_epochs):
        train_losses = []
        model.train()
        optimizer.zero_grad()

        for batch in tqdm(train_loader, total=len(train_loader)):
            loss, _, _ = model_forward(i_epoch, model, args, criterion,optimizer, batch,mode='train')
            train_losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


        model.eval()
        metrics = model_eval(i_epoch, val_loader, model, args, criterion,optimizer)
        logger.info("Train Loss: {:.4f}".format(np.mean(train_losses)))
        log_metrics("Val", metrics, args, logger)

        tuning_metric = (
            metrics["micro_f1"] if args.task_type == "multilabel" else metrics["acc"]
        )
        scheduler.step(tuning_metric)
        is_improvement = tuning_metric > best_metric
        if is_improvement:
            best_metric = tuning_metric
            n_no_improve = 0
        else:
            n_no_improve += 1

        save_checkpoint(
            {
                "epoch": i_epoch + 1,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "n_no_improve": n_no_improve,
                "best_metric": best_metric,
            },
            is_improvement,
            args.savedir,
        )
        if n_no_improve >= args.patience:
            logger.info("No improvement. Breaking out of loop.")
            break

    load_checkpoint(model, os.path.join(args.savedir, "model_best.pt"))
    model.eval()
    for test_name, test_loader in test_loaders.items():
        test_metrics = model_eval(
            np.inf, test_loader, model, args, criterion, optimizer
        )
        log_metrics(f"Test - {test_name}", test_metrics, args, logger)


def cli_main():
    parser = argparse.ArgumentParser(description="Train Models")
    get_args(parser)
    args, remaining_args = parser.parse_known_args()
    assert remaining_args == [], remaining_args
    train(args)


if __name__ == "__main__":
    import warnings

    warnings.filterwarnings("ignore")

    cli_main()
