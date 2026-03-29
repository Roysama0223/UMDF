# -*- coding: utf-8 -*-
"""
Created on Fri Jun 26 09:57:23 2020

@author: Iacopo

UMDF (Uncertainty-aware Multimodal Deep Fusion) model architecture.
Incorporates PDF-inspired confidence estimation and co-belief fusion mechanisms
from the mypdf_mosei project while maintaining compatibility with the MultiModalSA-master framework.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence as PACK
from torch.nn.utils.rnn import pad_packed_sequence as PAD
from torch.nn.parameter import Parameter
from torch.autograd import Variable
import math

def create_mask(src, lengths):
    """Create a mask hiding future tokens
    Parameters:
        src (tensor): the source tensor having shape [batch_size, number_of_steps, features_dimensions]
        length (list): a list of integers representing the length (i.e. number_of_steps) of each sample in the batch."""
    mask = []
    max_len = src.shape[1]
    for index, i in enumerate(src):
        mask.append([False if i<lengths[index] else True for i in range(max_len)])
    return torch.tensor(mask)

class TransformerShapeConverter(nn.Module):
    """Transformer-based shape converter from mypdf_mosei.
    Converts input features to specified dimensions using Transformer encoder.
    支持2维(batch, features)和3维(batch, seq, features)输入"""
    def __init__(self, input_dim, output_dim, num_layers=2, num_heads=4):
        super(TransformerShapeConverter, self).__init__()
        if input_dim == 35:
            num_heads = 5
        elif input_dim == 74:
            num_heads = 2
        from torch.nn import TransformerEncoder, TransformerEncoderLayer
        self.transformer = TransformerEncoder(
            TransformerEncoderLayer(d_model=input_dim, nhead=num_heads, batch_first=True),
            num_layers=num_layers
        )
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        # 如果输入是2维 (batch, features)，添加序列维度
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, features)
        # 如果输入是3维 (batch, seq, features)，直接使用
        x = self.transformer(x)
        x = x.mean(dim=1)  # 在序列维度上取平均
        x = self.fc(x)
        return x

class ShapeConverter(nn.Module):
    """Simple mean-pooling shape converter."""
    def __init__(self, input_dim, output_dim):
        super(ShapeConverter, self).__init__()
        self.fc = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x = x.mean(dim=1)
        x = self.fc(x)
        return x

class SubNet(nn.Module):
    """Subnetwork used in late fusion for video and audio in the pre-fusion stage."""
    def __init__(self, in_size, hidden_size, dropout):
        super(SubNet, self).__init__()
        self.norm = nn.BatchNorm1d(in_size)
        self.drop = nn.Dropout(p=dropout)
        self.linear_1 = nn.Linear(in_size, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, hidden_size)
        self.linear_3 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        normed = self.norm(x)
        dropped = self.drop(normed)
        y_1 = F.relu(self.linear_1(dropped))
        y_2 = F.relu(self.linear_2(y_1))
        y_3 = F.relu(self.linear_3(y_2))
        return y_3

class TextSubNet(nn.Module):
    """Simple projection layer to parameterise and reduce the text modality to suitable dimension."""
    def __init__(self, in_size, out_size, dropout=0.2):
        super(TextSubNet, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear_1 = nn.Linear(in_size, out_size)

    def forward(self, x):
        x = self.dropout(x)
        y_1 = self.linear_1(x)
        return y_1

class ConfidenceNet(nn.Module):
    """Confidence estimation network for each modality.
    Estimates the reliability/quality of each modality's prediction."""
    def __init__(self, input_dim, hidden_dim, output_dim=1):
        super(ConfidenceNet, self).__init__()
        if input_dim == 768:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Linear(hidden_dim, output_dim),
                nn.Sigmoid()
            )
        elif input_dim == 35:
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.Linear(128, 32),
                nn.Linear(32, output_dim),
                nn.Sigmoid()
            )
        elif input_dim == 74:
            self.net = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.Linear(256, 128),
                nn.Linear(128, output_dim),
                nn.Sigmoid()
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Linear(hidden_dim // 2, output_dim),
                nn.Sigmoid()
            )

    def forward(self, x):
        return self.net(x)

class Cobeliefparam(nn.Module):
    """Co-belief parameter network that learns modality interaction weights.
    Combines modality-specific information with holistic entropy information."""
    def __init__(self, merged_dim):
        super(Cobeliefparam, self).__init__()
        self.cobelif = nn.Sequential(
            nn.Linear(merged_dim, merged_dim * 2),
            nn.BatchNorm1d(merged_dim * 2),
            nn.Dropout(p=0.3),
            nn.Linear(merged_dim * 2, merged_dim),
            nn.Linear(merged_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, merged):
        return self.cobelif(merged)

class UMDFLateFusion(nn.Module):
    """Uncertainty-aware Multimodal Deep Fusion (UMDF) Late Fusion model.
    
    Integrates PDF-inspired confidence estimation and co-belief fusion mechanisms:
    1. Each modality is processed by a separate classifier with VAE-style latent variables
    2. Confidence networks estimate per-modality reliability
    3. Entropy-based holistic uncertainty is computed from softmax predictions
    4. Co-belief parameters learn to balance modality-specific and holistic information
    5. Uncertainty-weighted fusion combines modality predictions
    """
    def __init__(self, args):
        super(UMDFLateFusion, self).__init__()
        self.args = args
        self.audio_shape = args.audio_shape
        self.video_shape = args.video_shape
        self.text_shape = args.text_shape
        self.hidden_sz = args.hidden_text_size
        self.vis_hidden_sz = args.hidden_video_size
        self.aud_hidden_sz = args.hidden_audio_size
        self.output_dim = args.output_dimension if hasattr(args, 'output_dimension') else 1

        # 文本数据已经是2维 (batch, 768)，不需要Transformer转换
        # 音频和视频数据是3维 (batch, seq_len, features)，需要Transformer转换
        self.txttrans = None  # 文本直接使用
        self.vistrans = TransformerShapeConverter(35, 35)
        self.audtrans = TransformerShapeConverter(74, 74)

        self.txtclf = TextClf(args)
        self.visclf = VisClf(args)
        self.audclf = AudClf(args)

        self.Cobeliefparam = Cobeliefparam(877)

        self.ConfidNet_txt = ConfidenceNet(768, 768)
        self.ConfidNet_vis = ConfidenceNet(35, 128)
        self.ConfidNet_aud = ConfidenceNet(74, 256)

    def forward(self, txt, vis, aud, choice='pdf_train'):
        # 文本数据已经是2维 (batch, 768)，直接使用
        # 音频和视频数据是3维，需要Transformer转换
        vis = self.vistrans(vis)
        aud = self.audtrans(aud)

        merged = torch.cat([txt, vis, aud], dim=-1)

        txt_out, txt_mu, txt_logvar, txt_f = self.txtclf(txt)
        vis_out, vis_mu, vis_logvar, vis_f = self.visclf(vis)
        aud_out, aud_mu, aud_logvar, aud_f = self.audclf(aud)

        # 对于回归任务，使用预测值的绝对值作为"置信度"的代理
        # 对于分类任务才使用softmax
        if self.output_dim > 1:
            txt_pred = torch.nn.functional.softmax(txt_out, dim=1)
            vis_pred = torch.nn.functional.softmax(vis_out, dim=1)
            aud_pred = torch.nn.functional.softmax(aud_out, dim=1)
            txt_holo = -torch.sum(txt_pred * torch.log(txt_pred + 1e-8), dim=1, keepdim=True)
            vis_holo = -torch.sum(vis_pred * torch.log(vis_pred + 1e-8), dim=1, keepdim=True)
            aud_holo = -torch.sum(aud_pred * torch.log(aud_pred + 1e-8), dim=1, keepdim=True)
        else:
            # 回归任务：使用sigmoid将输出映射到(0,1)作为伪概率
            txt_pred = torch.sigmoid(txt_out)
            vis_pred = torch.sigmoid(vis_out)
            aud_pred = torch.sigmoid(aud_out)
            # 使用预测值的熵作为不确定性度量（简化处理）
            txt_holo = -txt_pred * torch.log(txt_pred + 1e-8) - (1-txt_pred) * torch.log(1-txt_pred + 1e-8)
            vis_holo = -vis_pred * torch.log(vis_pred + 1e-8) - (1-vis_pred) * torch.log(1-vis_pred + 1e-8)
            aud_holo = -aud_pred * torch.log(aud_pred + 1e-8) - (1-aud_pred) * torch.log(1-aud_pred + 1e-8)

        txt_tcp = self.ConfidNet_txt(txt_f)
        vis_tcp = self.ConfidNet_vis(vis_f)
        aud_tcp = self.ConfidNet_aud(aud_f)

        l = self.Cobeliefparam(merged)
        cb_txt = l * txt_tcp.detach() + (1 - l) * (aud_holo.detach() + vis_holo.detach()) / 2
        cb_vis = l * vis_tcp.detach() + (1 - l) * (aud_holo.detach() + txt_holo.detach()) / 2
        cb_aud = l * aud_tcp.detach() + (1 - l) * (txt_holo.detach() + vis_holo.detach()) / 2

        txt_du = torch.sum(txt_logvar, dim=1, keepdim=True) / 128
        vis_du = torch.sum(vis_logvar, dim=1, keepdim=True) / 128
        aud_du = torch.sum(aud_logvar, dim=1, keepdim=True) / 128

        rc_t = (vis_du + aud_du) / txt_du * 2
        rc_v = (txt_du + aud_du) / vis_du * 2
        rc_a = (vis_du + txt_du) / aud_du * 2

        ccb_txt = cb_txt * rc_t
        ccb_vis = cb_vis * rc_v
        ccb_aud = cb_aud * rc_a

        w_all = torch.stack((ccb_txt, ccb_vis, ccb_aud), 1)
        w_all = nn.Softmax(1)(w_all)
        w_txt = w_all[:, 0]
        w_vis = w_all[:, 1]
        w_aud = w_all[:, 2]

        txt_vis_aud_out = w_txt.detach() * txt_out + w_vis.detach() * vis_out + w_aud.detach() * aud_out

        return txt_vis_aud_out, txt_out, vis_out, aud_out, txt_tcp, vis_tcp, aud_tcp, txt_mu, txt_logvar, vis_mu, vis_logvar, aud_mu, aud_logvar

class TextClf(nn.Module):
    """Text classifier with VAE-style latent variables."""
    def __init__(self, args):
        super(TextClf, self).__init__()
        self.args = args
        self.input_dim = 768  # BERT特征维度
        self.hidden_sz = args.hidden_text_size
        # 使用output_dimension作为输出维度（回归任务为1）
        self.output_dim = args.output_dimension if hasattr(args, 'output_dimension') else 1

        self.clf = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_sz * 2),
            nn.Linear(self.hidden_sz * 2, self.hidden_sz),
            nn.Linear(self.hidden_sz, self.output_dim)
        )
        self.mu = nn.Linear(self.input_dim, 128)
        self.logvar = nn.Linear(self.input_dim, 128)

    def forward(self, txt):
        return self.clf(txt), self.mu(txt), self.logvar(txt), txt

class VisClf(nn.Module):
    """Visual classifier with VAE-style latent variables."""
    def __init__(self, args):
        super(VisClf, self).__init__()
        self.args = args
        self.input_dim = 35  # FACET特征维度
        self.vis_hidden_sz = args.hidden_video_size
        # 使用output_dimension作为输出维度（回归任务为1）
        self.output_dim = args.output_dimension if hasattr(args, 'output_dimension') else 1

        self.clf = nn.Sequential(
            nn.Linear(self.input_dim, self.vis_hidden_sz * 2),
            nn.Linear(self.vis_hidden_sz * 2, self.vis_hidden_sz),
            nn.Linear(self.vis_hidden_sz, self.output_dim)
        )
        self.mu = nn.Linear(self.input_dim, 128)
        self.logvar = nn.Linear(self.input_dim, 128)

    def forward(self, vis):
        return self.clf(vis), self.mu(vis), self.logvar(vis), vis

class AudClf(nn.Module):
    """Audio classifier with VAE-style latent variables."""
    def __init__(self, args):
        super(AudClf, self).__init__()
        self.args = args
        self.input_dim = 74  # COAVAREP特征维度
        self.aud_hidden_sz = args.hidden_audio_size
        # 使用output_dimension作为输出维度（回归任务为1）
        self.output_dim = args.output_dimension if hasattr(args, 'output_dimension') else 1

        self.clf = nn.Sequential(
            nn.Linear(self.input_dim, self.aud_hidden_sz * 2),
            nn.Linear(self.aud_hidden_sz * 2, self.aud_hidden_sz),
            nn.Linear(self.aud_hidden_sz, self.output_dim)
        )
        self.mu = nn.Linear(self.input_dim, 128)
        self.logvar = nn.Linear(self.input_dim, 128)

    def forward(self, aud):
        return self.clf(aud), self.mu(aud), self.logvar(aud), aud

class LateFusion(nn.Module):
    """Late Fusion model from MultiModalSA-master for compatibility."""
    def __init__(self, audio=True, video=True, hidden_audio=32, hidden_video=32,
                 hidden_text=64, audio_shape=74, video_shape=35, text_shape=768,
                 post_fusion_dim=32, drop_audio=0.2, drop_video=0.2, drop_text=0.2,
                 drop_post_fusion=0.2, out_dim=1):
        super(LateFusion, self).__init__()
        self.audio_in = audio_shape
        self.video_in = video_shape
        self.text_in = text_shape

        self.audio_hidden = hidden_audio
        self.video_hidden = hidden_video
        self.text_hidden = hidden_text
        self.text_out = hidden_text
        self.post_fusion_dim = post_fusion_dim
        self.out_dim = out_dim

        self.audio_prob = drop_audio
        self.video_prob = drop_video
        self.text_prob = drop_text
        self.post_fusion_prob = drop_post_fusion

        if audio:
            self.audio_subnet = SubNet(self.audio_in, self.audio_hidden, self.audio_prob)
        if video:
            self.video_subnet = SubNet(self.video_in, self.video_hidden, self.video_prob)
        self.text_subnet = TextSubNet(self.text_in, self.text_out, dropout=self.text_prob)

        if audio and video:
            self.dense = nn.Sequential(
                nn.Dropout(self.post_fusion_prob),
                nn.Linear(self.audio_hidden + self.video_hidden + self.text_hidden, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, out_dim)
            )
        elif audio:
            self.dense = nn.Sequential(
                nn.Dropout(self.post_fusion_prob),
                nn.Linear(self.audio_hidden + self.text_hidden, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, out_dim)
            )
        elif video:
            self.dense = nn.Sequential(
                nn.Dropout(self.post_fusion_prob),
                nn.Linear(self.video_hidden + self.text_hidden, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, out_dim)
            )
        else:
            self.dense = nn.Sequential(
                nn.Dropout(self.post_fusion_prob),
                nn.Linear(self.text_hidden, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, out_dim)
            )

    def forward(self, audio_in, text_in, video_in, audio=True, video=True):
        if audio:
            audio_h = self.audio_subnet(audio_in)
        if video:
            video_h = self.video_subnet(video_in)
        text_h = self.text_subnet(text_in)
        if audio and video:
            combined = torch.cat((audio_h, text_h, video_h), dim=1)
        elif audio:
            combined = torch.cat((audio_h, text_h), dim=1)
        elif video:
            combined = torch.cat((text_h, video_h), dim=1)
        else:
            combined = text_h
        output = self.dense(combined)
        return (output,)

class EarlyFusion(nn.Module):
    """Early Fusion model from MultiModalSA-master for compatibility."""
    def __init__(self, audio=True, video=True, drop_in=0.2, drop_post_fusion=0.2, hidden_dim=32,
                 audio_shape=74, video_shape=35, text_shape=768, out_dim=1):
        super(EarlyFusion, self).__init__()
        self.audio_in = audio_shape
        self.video_in = video_shape
        self.text_in = text_shape
        self.post_fusion_dim = hidden_dim
        self.out_dim = out_dim
        self.post_fusion_prob = drop_post_fusion

        if audio and video:
            self.dense = nn.Sequential(
                nn.Dropout(self.post_fusion_prob),
                nn.Linear(self.audio_in + self.video_in + self.text_in, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, out_dim)
            )
        elif audio:
            self.dense = nn.Sequential(
                nn.Dropout(self.post_fusion_prob),
                nn.Linear(self.audio_in + self.text_in, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, out_dim)
            )
        elif video:
            self.dense = nn.Sequential(
                nn.Dropout(self.post_fusion_prob),
                nn.Linear(self.video_in + self.text_in, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, out_dim)
            )
        else:
            self.dense = nn.Sequential(
                nn.Dropout(self.post_fusion_prob),
                nn.Linear(self.text_in, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, self.post_fusion_dim),
                nn.ReLU(),
                nn.Linear(self.post_fusion_dim, out_dim)
            )

    def forward(self, audio_in, text_in, video_in, audio=True, video=True):
        if audio and video:
            combined = torch.cat((audio_in, text_in, video_in), dim=1)
        elif audio:
            combined = torch.cat((audio_in, text_in), dim=1)
        elif video:
            combined = torch.cat((text_in, video_in), dim=1)
        else:
            combined = text_in
        output = self.dense(combined)
        return (output,)