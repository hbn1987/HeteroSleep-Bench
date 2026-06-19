import torch, torch.nn as nn
from .common import PerChannelEncoder, make_transformer
class MultiChannelSleepNet(nn.Module):
    def __init__(self,in_ch=3,samples=3000,hidden=64,num_classes=5,nhead=4,layers=1,**kw):
        super().__init__(); self.enc=PerChannelEncoder(hidden); self.attn=nn.Sequential(nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1)); self.temporal=make_transformer(hidden,nhead,layers); self.head=nn.Linear(hidden,num_classes)
    def forward(self,x,mask=None,return_aux=False,**kw):
        b,t,c,l=x.shape
        if mask is None: mask=torch.ones(b,t,c,device=x.device)
        z=self.enc(x*mask.unsqueeze(-1)); s=self.attn(z).squeeze(-1).masked_fill(mask<=0,-1e4); a=torch.softmax(s,-1); fused=(z*a.unsqueeze(-1)).sum(2); logits=self.head(self.temporal(fused))
        return {"logits":logits,"channel_attn":a} if return_aux else logits
