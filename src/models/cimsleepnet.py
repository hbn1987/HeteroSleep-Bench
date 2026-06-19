import torch, torch.nn as nn, torch.nn.functional as F
from .common import PerChannelEncoder, make_transformer
class CIMSleepNet(nn.Module):
    def __init__(self,in_ch=3,samples=3000,hidden=64,num_classes=5,nhead=4,layers=1,aux_weight=0.05,**kw):
        super().__init__(); self.aux_weight=aux_weight; self.enc=PerChannelEncoder(hidden); self.imagine=nn.Sequential(nn.Linear(hidden,hidden),nn.GELU(),nn.Linear(hidden,hidden)); self.fuse=nn.Linear(hidden*3,hidden); self.temporal=make_transformer(hidden,nhead,layers); self.head=nn.Linear(hidden,num_classes)
    def forward(self,x,mask=None,return_aux=False,**kw):
        b,t,c,l=x.shape
        if mask is None: mask=torch.ones(b,t,c,device=x.device)
        z=self.enc(x*mask.unsqueeze(-1)); obs=(z*mask.unsqueeze(-1)).sum(2)/mask.sum(2,keepdim=True).clamp_min(1); im=self.imagine(obs).unsqueeze(2).expand_as(z); z2=torch.where(mask.unsqueeze(-1)>0,z,im); fused=self.fuse(z2.reshape(b,t,-1)); logits=self.head(self.temporal(fused)); aux=self.aux_weight*F.mse_loss(self.imagine(fused),fused.detach())
        return {"logits":logits,"aux_loss":aux} if return_aux else logits
