#!/usr/bin/env python3
#
# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.transutil import TransformerShapeConverter,ShapeConverter





class MultimodalLateFusionClf_pdf(nn.Module):
    def __init__(self, args):
        super(MultimodalLateFusionClf_pdf, self).__init__()
        self.args = args
        self.txttrans = TransformerShapeConverter(768,768)
        self.vistrans = TransformerShapeConverter(35,35)
        self.audtrans = TransformerShapeConverter(74,74)
        self.txtclf = TextClf(args)
        self.visclf = VisClf(args)
        self.audclf = AudClf(args)
        self.ConfidNet_txt = nn.Sequential(
            nn.Linear(768, 768*2),
            nn.Linear(768*2, 768),
            nn.Linear(768, 1),
            nn.Sigmoid()
        )
        self.ConfidNet_vis = nn.Sequential(
            nn.Linear(35, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 32),
            nn.BatchNorm1d(32),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        self.ConfidNet_aud = nn.Sequential(
            nn.Linear(74, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 74),
            nn.BatchNorm1d(74),
            nn.Linear(74, 1),
            nn.Sigmoid()
        )
        
    def forward(self, txt, vis, aud,choice):
        txt = self.txttrans(txt) 
        vis = self.vistrans(vis)
        aud = self.audtrans(aud)
        txt_out,txt_f = self.txtclf(txt)
        vis_out,vis_f = self.visclf(vis)
        aud_out,aud_f = self.audclf(aud)
        if self.args.df:
            # pdf train
            if choice=='pdf_train':
                #pro1 shang:
                txt_pred = torch.nn.functional.softmax(txt_out, dim=1)
                vis_pred = torch.nn.functional.softmax(vis_out, dim=1)
                aud_pred = torch.nn.functional.softmax(aud_out, dim=1)
                # entropy
                txt_sh = -torch.sum(txt_pred * torch.log(txt_pred + 1e-8), dim=1,keepdim=True)
                vis_sh = -torch.sum(vis_pred * torch.log(vis_pred + 1e-8), dim=1,keepdim=True)
                aud_sh = -torch.sum(aud_pred * torch.log(aud_pred + 1e-8), dim=1,keepdim=True)               


                txt_f_cp = txt_f.clone().detach()
                vis_f_cp = vis_f.clone().detach()
                aud_f_cp = aud_f.clone().detach()
                #pro1 shang:
                txt_tcp = self.ConfidNet_txt(txt_f_cp)+ txt_sh
                vis_tcp = self.ConfidNet_vis(vis_f_cp)+ vis_sh
                aud_tcp = self.ConfidNet_aud(aud_f_cp)+ aud_sh
                # txt_tcp = self.ConfidNet_txt(txt_f_cp)
                # vis_tcp = self.ConfidNet_vis(vis_f_cp)
                # aud_tcp = self.ConfidNet_aud(aud_f_cp)
                txt_holo = torch.log(vis_tcp*aud_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8)
                vis_holo = torch.log(txt_tcp*aud_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8)
                aud_holo = torch.log(txt_tcp*vis_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8)
                cb_txt = txt_tcp.detach() + txt_holo.detach()
                cb_vis = vis_tcp.detach() + vis_holo.detach()
                cb_aud = aud_tcp.detach() + aud_holo.detach()
                w_all = torch.stack((cb_txt,cb_vis,cb_aud),1)
                softmax = nn.Softmax(1)
                w_all = softmax(w_all)
                w_txt = w_all[:,0]
                w_vis = w_all[:,1]
                w_aud = w_all[:,2]
                txt_vis_aud_out = w_txt.detach()*txt_out+w_vis.detach()*vis_out+w_aud.detach()*aud_out
                return txt_vis_aud_out, txt_out, vis_out, aud_out, txt_tcp, vis_tcp, aud_tcp
            # pdf test
            elif choice=='pdf_test':
                #pro1 shang:
                txt_pred = torch.nn.functional.softmax(txt_out, dim=1)
                vis_pred = torch.nn.functional.softmax(vis_out, dim=1)
                aud_pred = torch.nn.functional.softmax(aud_out, dim=1)
                # entropy
                txt_sh = -torch.sum(txt_pred * torch.log(txt_pred + 1e-8), dim=1,keepdim=True)
                vis_sh = -torch.sum(vis_pred * torch.log(vis_pred + 1e-8), dim=1,keepdim=True)
                aud_sh = -torch.sum(aud_pred * torch.log(aud_pred + 1e-8), dim=1,keepdim=True)                


                txt_f_cp = txt_f.clone().detach()
                vis_f_cp = vis_f.clone().detach()
                aud_f_cp = aud_f.clone().detach()
                #pro1 shang:
                txt_tcp = self.ConfidNet_txt(txt_f_cp)+1/txt_sh
                vis_tcp = self.ConfidNet_vis(vis_f_cp)+1/vis_sh
                aud_tcp = self.ConfidNet_aud(aud_f_cp)+1/aud_sh
                # txt_tcp = self.ConfidNet_txt(txt_f_cp)
                # vis_tcp = self.ConfidNet_vis(vis_f_cp)
                # aud_tcp = self.ConfidNet_aud(aud_f_cp)
                # txt_holo = (torch.log(vis_tcp*aud_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8))+ aud_sh+ vis_sh
                # vis_holo = (torch.log(txt_tcp*aud_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8))+ txt_sh+ aud_sh
                # aud_holo = (torch.log(txt_tcp*vis_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8))+ txt_sh+ vis_sh
                txt_holo = aud_sh+ vis_sh/2*txt_sh
                vis_holo = txt_sh+ aud_sh/2*vis_sh
                aud_holo = txt_sh+ vis_sh/2*aud_sh                
                cb_txt = txt_tcp.detach() + txt_holo.detach()
                cb_vis = vis_tcp.detach() + vis_holo.detach()
                cb_aud = aud_tcp.detach() + aud_holo.detach()
                txt_pred = torch.nn.functional.softmax(txt_out, dim=1)
                vis_pred = torch.nn.functional.softmax(vis_out, dim=1)
                aud_pred = torch.nn.functional.softmax(aud_out, dim=1)
                # KL 散度
                # txt_du = torch.mean(torch.abs(txt_pred - 1 / txt_pred.shape[1]), dim=1, keepdim=True)
                # vis_du = torch.mean(torch.abs(vis_pred - 1 / vis_pred.shape[1]), dim=1, keepdim=True)
                # aud_du = torch.mean(torch.abs(aud_pred - 1 / aud_pred.shape[1]), dim=1, keepdim=True)

                # 基于置信度的不确定性
                # txt_du = torch.max(txt_pred, dim=1,keepdim=True)[0]
                # vis_du = torch.max(vis_pred, dim=1,keepdim=True)[0]
                # aud_du = torch.max(aud_pred, dim=1,keepdim=True)[0]

                # Gini 不纯度
                txt_du = torch.sum(txt_pred**2, dim=1,keepdim=True)
                vis_du = torch.sum(vis_pred**2, dim=1,keepdim=True)
                aud_du = torch.sum(aud_pred**2, dim=1,keepdim=True)

                # entropy
                # txt_du = torch.sum(txt_pred * torch.log(txt_pred + 1e-8), dim=1,keepdim=True)
                # vis_du = torch.sum(vis_pred * torch.log(vis_pred + 1e-8), dim=1,keepdim=True)
                # aud_du = torch.sum(aud_pred * torch.log(aud_pred + 1e-8), dim=1,keepdim=True)

                # Variance
                # txt_du = -torch.var(txt_out, dim=1,keepdim=True)
                # vis_du = -torch.var(vis_out, dim=1,keepdim=True)
                # aud_du = -torch.var(aud_out, dim=1,keepdim=True)

                rc_t = txt_du*2/vis_du+aud_du 
                rc_v = vis_du*2/txt_du+aud_du
                rc_a = aud_du*2/vis_du+txt_du

                # rc_t = torch.where(rc_t>=1,torch.ones_like(txt_du),rc_t)
                # rc_v = torch.where(rc_v>=1,torch.ones_like(vis_du),rc_v)
                # rc_a = torch.where(rc_a>=1,torch.ones_like(aud_du),rc_a)
                #entropy Variance

                # rc_t = torch.where(rc_t>=1,1/rc_t,torch.ones_like(txt_du))
                # rc_v = torch.where(rc_v>=1,1/rc_v,torch.ones_like(vis_du))
                # rc_a = torch.where(rc_a>=1,1/rc_a,torch.ones_like(aud_du))
                ccb_txt = cb_txt * rc_t
                ccb_vis = cb_vis * rc_v
                ccb_aud = cb_aud * rc_a
                w_all = torch.stack((ccb_txt,ccb_vis,ccb_aud),1)
                softmax = nn.Softmax(1)
                w_all = softmax(w_all)
                w_txt = w_all[:,0]
                w_vis = w_all[:,1]
                w_aud = w_all[:,2]
                txt_vis_aud_out = w_txt.detach()*txt_out+w_vis.detach()*vis_out+w_aud.detach()*aud_out
                return txt_vis_aud_out, txt_out, vis_out, aud_out, txt_tcp, vis_tcp, aud_tcp,w_txt,w_vis,w_aud


class TextClf(nn.Module):
    def __init__(self, args):
        super(TextClf, self).__init__()
        self.args = args
        self.clf = nn.Sequential(
            nn.Linear(args.hidden_sz, 256),
            nn.BatchNorm1d(256),  # 加速收敛
            nn.ReLU(),
            nn.Dropout(0.2),         # 防止过拟合          
            nn.Linear(256,128),
            nn.LeakyReLU(0.1),           # 更灵活的非线性
            nn.LayerNorm(128), # 稳定训练
            nn.Linear(128, args.n_classes)
        )

    def forward(self, txt):
        return self.clf(txt), txt    
    
class VisClf(nn.Module):
    def __init__(self, args):
        super(VisClf, self).__init__()
        self.args = args
        self.clf = nn.Sequential(
            nn.Linear(args.vis_hidden_sz, 256),
            nn.BatchNorm1d(256),  # 加速收敛
            nn.ReLU(),
            nn.Dropout(0.2),         # 防止过拟合          
            nn.Linear(256,128),
            nn.LeakyReLU(0.1),           # 更灵活的非线性
            nn.LayerNorm(128), # 稳定训练
            nn.Linear(128, args.n_classes)
        )
        

    def forward(self, vis):
        return self.clf(vis), vis
    
class AudClf(nn.Module):
    def __init__(self, args):
        super(AudClf, self).__init__()
        self.args = args
        self.clf = nn.Sequential(
            nn.Linear(args.aud_hidden_sz, 256),
            nn.BatchNorm1d(256),  # 加速收敛
            nn.ReLU(),
            nn.Dropout(0.2),         # 防止过拟合          
            nn.Linear(256,128),
            nn.LeakyReLU(0.1),           # 更灵活的非线性
            nn.LayerNorm(128), # 稳定训练
            nn.Linear(128, args.n_classes)
        )
        

    def forward(self, aud):
        return self.clf(aud), aud