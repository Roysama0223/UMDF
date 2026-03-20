import argparse
# from sklearn.metrics import f1_score, accuracy_score
# from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
# from pytorch_pretrained_bert import BertAdam

from src.data.helpers import get_data_loaders
from src.models import get_model
from src.utils.logger import create_logger
from src.utils.utils import *

def get_args(parser):
    parser.add_argument("--batch_sz", type=int, default=64)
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
    parser.add_argument("--vis_hidden_sz", type=int, default=20)
    parser.add_argument("--aud_hidden_sz", type=int, default=5)
    parser.add_argument("--include_bn", type=int, default=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--lr_patience", type=int, default=2)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--model", type=str, default="latefusion_pdf", choices=["bow", "img", "bert", "concatbow", "concatbert", "mmbt","latefusion_pdf"])
    parser.add_argument("--n_workers", type=int, default=12)
    parser.add_argument("--name", type=str, default="nameless")
    parser.add_argument("--num_image_embeds", type=int, default=1)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--savedir", type=str, default="/path/to/save_dir/")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--task", type=str, default="food101", choices=["food101","MVSA_Single"])
    parser.add_argument("--task_type", type=str, default="classification", choices=["multilabel", "classification"])
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--weight_classes", type=int, default=1)
    parser.add_argument("--df", type=bool, default=True)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--baseline", type=str)
    parser.add_argument("--weight_decay", type=float, default=0.0)





def main():
    parser = argparse.ArgumentParser(description="Train Models")
    get_args(parser)
    args, remaining_args = parser.parse_known_args()
    assert remaining_args == [], remaining_args
    train_loader, val_loader, test_loaders = get_data_loaders(args)
    model = get_model(args)
    model.cuda()
    for sample in val_loader:
        txt = sample['text']
        vis = sample['vision']
        aud = sample['audio']
        txt, vis, aud = txt.cuda(),vis.cuda(),aud.cuda()
        # out, txt_out, vis_out, aud_out, txt_tcp, vis_tcp, aud_tcp, _, _, _ = model(txt,vis,aud,'pdf_test')
        tgt = sample['classification_label'][1]
        print(tgt)

    # # 获取所有参数及其名称
    # param_optimizer = list(model.named_parameters())

    # # 打印参数名称
    # for name, param in param_optimizer:
    #     print(f"Parameter Name: {name}, Shape: {param.shape}")









if __name__ == "__main__":
    main()