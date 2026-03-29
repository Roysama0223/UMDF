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
        self.Cobeliefparam = Cobeliefparam(args)
        self.ConfidNet_txt = nn.Sequential(
            nn.Linear(768, 768*2),
            nn.Linear(768*2, 768),
            nn.Linear(768, 1),
            nn.Sigmoid()
        )
        self.ConfidNet_vis = nn.Sequential(
            nn.Linear(35, 128),
            nn.Linear(128, 32),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        self.ConfidNet_aud = nn.Sequential(
            nn.Linear(74, 256),
            nn.Linear(256, 74),
            nn.Linear(74, 1),
            nn.Sigmoid()
        )
        
    def forward(self, txt, vis, aud,choice):
        txt = self.txttrans(txt) 
        vis = self.vistrans(vis)
        aud = self.audtrans(aud)
        merged = torch.cat([txt, vis, aud], dim=-1)
        txt_out,txt_mu,txt_logvar,txt_f = self.txtclf(txt)
        vis_out,vis_mu,vis_logvar,vis_f = self.visclf(vis)
        aud_out,aud_mu,aud_logvar,aud_f = self.audclf(aud)
        if self.args.df:
            # pdf train
            if (choice=='pdf_train') or (choice=='pdf_test'):
                txt_f_cp = txt_f.clone().detach()
                vis_f_cp = vis_f.clone().detach()
                aud_f_cp = aud_f.clone().detach()
                txt_tcp = self.ConfidNet_txt(txt_f_cp)
                vis_tcp = self.ConfidNet_vis(vis_f_cp)
                aud_tcp = self.ConfidNet_aud(aud_f_cp)
                # pdf
                # txt_holo = torch.log(vis_tcp*aud_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8)
                # vis_holo = torch.log(txt_tcp*aud_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8)
                # aud_holo = torch.log(txt_tcp*vis_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8)
                txt_pred = torch.nn.functional.softmax(txt_out, dim=1)
                vis_pred = torch.nn.functional.softmax(vis_out, dim=1)
                aud_pred = torch.nn.functional.softmax(aud_out, dim=1)

                # entropyholo
                txt_holo = -torch.sum(txt_pred * torch.log(txt_pred + 1e-8), dim=1,keepdim=True)
                vis_holo = -torch.sum(vis_pred * torch.log(vis_pred + 1e-8), dim=1,keepdim=True)
                aud_holo = -torch.sum(aud_pred * torch.log(aud_pred + 1e-8), dim=1,keepdim=True) 

                l=self.Cobeliefparam(merged)
                cb_txt = l*txt_tcp.detach() + (1-l)*(aud_holo.detach()+vis_holo.detach())/2
                cb_vis = l*vis_tcp.detach() + (1-l)*(aud_holo.detach()+txt_holo.detach())/2
                cb_aud = l*aud_tcp.detach() + (1-l)*(txt_holo.detach()+vis_holo.detach())/2

                # cb_txt = l*txt_tcp.detach() + (1-l)*txt_holo.detach()
                # cb_vis = l*vis_tcp.detach() + (1-l)*vis_holo.detach()
                # cb_aud = l*aud_tcp.detach() + (1-l)*aud_holo.detach()

                # cb_txt = txt_tcp.detach()
                # cb_vis = vis_tcp.detach()
                # cb_aud = aud_tcp.detach() 

                # cb_txt = txt_holo.detach()
                # cb_vis = vis_holo.detach()
                # cb_aud = aud_holo.detach()

                # cb_txt = torch.ones_like(txt_tcp)
                # cb_vis = torch.ones_like(txt_tcp)
                # cb_aud = torch.ones_like(txt_tcp)

                txt_du = torch.sum(txt_logvar, dim=1,keepdim=True)/128
                vis_du = torch.sum(vis_logvar, dim=1,keepdim=True)/128
                aud_du = torch.sum(aud_logvar, dim=1,keepdim=True)/128

                rc_t = (vis_du+aud_du)/txt_du*2 
                rc_v = (txt_du+aud_du)/vis_du*2
                rc_a = (vis_du+txt_du)/aud_du*2

                ccb_txt = cb_txt * rc_t
                ccb_vis = cb_vis * rc_v
                ccb_aud = cb_aud * rc_a

                w_all = torch.stack((cb_txt,cb_vis,cb_aud),1)
                softmax = nn.Softmax(1)
                w_all = softmax(w_all)
                w_txt = w_all[:,0]
                w_vis = w_all[:,1]
                w_aud = w_all[:,2]
                txt_vis_aud_out = w_txt.detach()*txt_out+w_vis.detach()*vis_out+w_aud.detach()*aud_out
                return txt_vis_aud_out, txt_out, vis_out, aud_out, txt_tcp, vis_tcp, aud_tcp,txt_mu,txt_logvar,vis_mu,vis_logvar,aud_mu,aud_logvar
            # pdf test
            # elif choice=='pdf_test':
            #     txt_tcp = self.ConfidNet_txt(txt_f)
            #     vis_tcp = self.ConfidNet_vis(vis_f)
            #     aud_tcp = self.ConfidNet_aud(aud_f)
            #     txt_holo = torch.log(vis_tcp*aud_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8)
            #     vis_holo = torch.log(txt_tcp*aud_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8)
            #     aud_holo = torch.log(txt_tcp*vis_tcp)/(torch.log(txt_tcp*vis_tcp*aud_tcp)+1e-8)
            #     l=self.Cobeliefparam(merged)
            #     cb_txt = l*txt_tcp.detach() + (1-l)*txt_holo.detach()
            #     cb_vis = l*vis_tcp.detach() + (1-l)*vis_holo.detach()
            #     cb_aud = l*aud_tcp.detach() + (1-l)*aud_holo.detach()

            #     # cb_txt = txt_tcp.detach()
            #     # cb_vis = vis_tcp.detach()
            #     # cb_aud = aud_tcp.detach() 

            #     # cb_txt = txt_holo.detach()
            #     # cb_vis = vis_holo.detach()
            #     # cb_aud = aud_holo.detach()

            #     # cb_txt = torch.ones_like(txt_tcp)
            #     # cb_vis = torch.ones_like(txt_tcp)
            #     # cb_aud = torch.ones_like(txt_tcp)

            #     txt_pred = torch.nn.functional.softmax(txt_out, dim=1)
            #     vis_pred = torch.nn.functional.softmax(vis_out, dim=1)
            #     aud_pred = torch.nn.functional.softmax(aud_out, dim=1)
            #     # DU
            #     # txt_du = torch.mean(torch.abs(txt_pred - 1 / txt_pred.shape[1]), dim=1, keepdim=True)
            #     # vis_du = torch.mean(torch.abs(vis_pred - 1 / vis_pred.shape[1]), dim=1, keepdim=True)
            #     # aud_du = torch.mean(torch.abs(aud_pred - 1 / aud_pred.shape[1]), dim=1, keepdim=True)

            #     # 基于置信度的不确定性
            #     # txt_du = torch.max(txt_pred, dim=1,keepdim=True)[0]
            #     # vis_du = torch.max(vis_pred, dim=1,keepdim=True)[0]
            #     # aud_du = torch.max(aud_pred, dim=1,keepdim=True)[0]

            #     # Gini 不纯度
            #     txt_du = torch.sum(txt_pred**2, dim=1,keepdim=True)
            #     vis_du = torch.sum(vis_pred**2, dim=1,keepdim=True)
            #     aud_du = torch.sum(aud_pred**2, dim=1,keepdim=True)

            #     # entropy
            #     # txt_du = torch.sum(txt_pred * torch.log(txt_pred + 1e-8), dim=1,keepdim=True)
            #     # vis_du = torch.sum(vis_pred * torch.log(vis_pred + 1e-8), dim=1,keepdim=True)
            #     # aud_du = torch.sum(aud_pred * torch.log(aud_pred + 1e-8), dim=1,keepdim=True)

            #     # Variance
            #     # txt_du = -torch.var(txt_out, dim=1,keepdim=True)
            #     # vis_du = -torch.var(vis_out, dim=1,keepdim=True)
            #     # aud_du = -torch.var(aud_out, dim=1,keepdim=True)

            #     rc_t = txt_du*2/vis_du+aud_du 
            #     rc_v = vis_du*2/txt_du+aud_du
            #     rc_a = aud_du*2/vis_du+txt_du

            #     # rc_t = torch.where(rc_t>=1,torch.ones_like(txt_du),rc_t)
            #     # rc_v = torch.where(rc_v>=1,torch.ones_like(vis_du),rc_v)
            #     # rc_a = torch.where(rc_a>=1,torch.ones_like(aud_du),rc_a)
                
            #     #entropy Variance
            #     # rc_t = torch.where(rc_t>=1,1/rc_t,torch.ones_like(txt_du))
            #     # rc_v = torch.where(rc_v>=1,1/rc_v,torch.ones_like(vis_du))
            #     # rc_a = torch.where(rc_a>=1,1/rc_a,torch.ones_like(aud_du))
            #     ccb_txt = cb_txt * rc_t
            #     ccb_vis = cb_vis * rc_v
            #     ccb_aud = cb_aud * rc_a
            #     w_all = torch.stack((ccb_txt,ccb_vis,ccb_aud),1)
            #     softmax = nn.Softmax(1)
            #     w_all = softmax(w_all)
            #     w_txt = w_all[:,0]
            #     w_vis = w_all[:,1]
            #     w_aud = w_all[:,2]
            #     txt_vis_aud_out = w_txt.detach()*txt_out+w_vis.detach()*vis_out+w_aud.detach()*aud_out
            #     return txt_vis_aud_out, txt_out, vis_out, aud_out, txt_tcp, vis_tcp, aud_tcp,w_txt,w_vis,w_aud


class Cobeliefparam(nn.Module):
    def __init__(self, args):
        super(Cobeliefparam, self).__init__()
        self.args = args
        self.cobelif = nn.Sequential(
            nn.Linear(877, 877*2),
            nn.BatchNorm1d(877*2),
            nn.Dropout(p=0.3),       
            nn.Linear(877*2,877),
            nn.Linear(877, 1),
            nn.Sigmoid()
        )

    def forward(self, merged):
        return self.cobelif(merged)


class TextClf(nn.Module):
    def __init__(self, args):
        super(TextClf, self).__init__()
        self.args = args
        self.clf = nn.Sequential(
            nn.Linear(args.hidden_sz, 768*2),       
            nn.Linear(768*2,768),
            nn.Linear(768, args.n_classes)
        )
        self.mu=nn.Sequential(      
            # nn.BatchNorm1d(args.hidden_sz, eps=2e-5,affine=False),
            # nn.Dropout(p=0.4),
            # Flatten(),
            nn.Linear(args.hidden_sz, 128))
            # nn.BatchNorm1d(128,eps=2e-5))
        self.logvar=nn.Sequential(       
            # nn.BatchNorm1d(args.hidden_sz, eps=2e-5,affine=False),
            # nn.Dropout(p=0.4),
            # Flatten(),
            nn.Linear(args.hidden_sz, 128))
            # nn.BatchNorm1d(128,eps=2e-5))

    def forward(self, txt):
        return self.clf(txt), self.mu(txt),self.logvar(txt),txt    
    
class VisClf(nn.Module):
    def __init__(self, args):
        super(VisClf, self).__init__()
        self.args = args
        self.clf = nn.Sequential(
            nn.Linear(args.vis_hidden_sz, 512),       
            nn.Linear(512,256),
            nn.Linear(256, args.n_classes)
        )
        self.mu=nn.Sequential(      
            # nn.BatchNorm1d(args.hidden_sz, eps=2e-5,affine=False),
            # nn.Dropout(p=0.4),
            # Flatten(),
            nn.Linear(args.vis_hidden_sz, 128))
            # nn.BatchNorm1d(128,eps=2e-5))
        self.logvar=nn.Sequential(       
            # nn.BatchNorm1d(args.hidden_sz, eps=2e-5,affine=False),
            # nn.Dropout(p=0.4),
            # Flatten(),
            nn.Linear(args.vis_hidden_sz, 128))
            # nn.BatchNorm1d(128,eps=2e-5))

    def forward(self, vis):
        return self.clf(vis), self.mu(vis),self.logvar(vis),vis
    
class AudClf(nn.Module):
    def __init__(self, args):
        super(AudClf, self).__init__()
        self.args = args
        self.clf = nn.Sequential(
            nn.Linear(args.aud_hidden_sz, 512),        
            nn.Linear(512,256),
            nn.Linear(256, args.n_classes)
        )
        self.mu=nn.Sequential(      
            # nn.BatchNorm1d(args.hidden_sz, eps=2e-5,affine=False),
            # nn.Dropout(p=0.4),
            # Flatten(),
            nn.Linear(args.aud_hidden_sz, 128))
            # nn.BatchNorm1d(128,eps=2e-5))
        self.logvar=nn.Sequential(       
            # nn.BatchNorm1d(args.hidden_sz, eps=2e-5,affine=False),
            # nn.Dropout(p=0.4),
            # Flatten(),
            nn.Linear(args.aud_hidden_sz, 128))
            # nn.BatchNorm1d(128,eps=2e-5))        

    def forward(self, aud):
        return self.clf(aud),self.mu(aud),self.logvar(aud),aud