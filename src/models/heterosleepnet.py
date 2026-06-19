import torch
import torch.nn as nn
import torch.nn.functional as F
from .common import PerChannelEncoder, make_transformer

class HeteroSleepNet(nn.Module):
    def __init__(self, in_ch=3, samples=3000, hidden=64, num_classes=5, seq_len=20,
                 nhead=4, layers=2, channel_dropout=0.10, aux_weight=0.03, dropout=0.10, **kw):
        super().__init__()
        self.channel_dropout=channel_dropout
        self.aux_weight=aux_weight
        self.enc=PerChannelEncoder(hidden)
        self.mask_emb=nn.Linear(1,hidden)
        self.gate=nn.Sequential(nn.Linear(hidden*2,hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden,1))
        self.temporal=make_transformer(hidden,nhead,layers,dropout)
        self.post_mlp=nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden,hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden,hidden))
        self.post_norm=nn.LayerNorm(hidden)
        self.head=nn.Linear(hidden,num_classes)
        self.reconstruct=nn.Sequential(nn.Linear(hidden,hidden), nn.GELU(), nn.Linear(hidden,hidden))
    def _drop_channels(self,mask):
        if not self.training or self.channel_dropout<=0: return mask
        keep=(torch.rand_like(mask)>self.channel_dropout).float()
        keep=torch.where(keep.sum(-1,keepdim=True)==0, torch.ones_like(keep), keep)
        return mask*keep
    def forward(self,x,mask=None,return_aux=False,**kw):
        b,t,c,l=x.shape
        if mask is None: mask=torch.ones(b,t,c,device=x.device)
        mask=self._drop_channels(mask); x=x*mask.unsqueeze(-1)
        z=self.enc(x); z=z+self.mask_emb(mask.unsqueeze(-1))
        s=self.gate(torch.cat([z,mask.unsqueeze(-1).expand_as(z)],-1)).squeeze(-1)
        s=s.masked_fill(mask<=0,-1e4)
        a=torch.softmax(s,dim=-1)
        fused=(z*a.unsqueeze(-1)).sum(2)
        obs=(z*mask.unsqueeze(-1)).sum(2)/mask.sum(2,keepdim=True).clamp_min(1.0)
        aux=self.aux_weight*F.mse_loss(self.reconstruct(fused),obs.detach())
        feat=self.temporal(fused); feat=feat+self.post_mlp(feat); feat=self.post_norm(feat)
        logits=self.head(feat)
        if return_aux: return {"logits":logits,"aux_loss":aux,"channel_attn":a,"feat":feat}
        return logits
