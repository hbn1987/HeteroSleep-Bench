import torch.nn as nn
from .common import EpochEncoder, make_transformer, grad_reverse
class SleepDG(nn.Module):
    def __init__(self,in_ch=3,samples=3000,hidden=64,num_classes=5,nhead=4,layers=1,num_domains=3,grl_lambda=0.05,domain_weight=0.02,**kw):
        super().__init__(); self.grl_lambda=grl_lambda; self.domain_weight=domain_weight; self.encoder=EpochEncoder(in_ch,hidden); self.temporal=make_transformer(hidden,nhead,layers); self.head=nn.Linear(hidden,num_classes); self.domain_head=nn.Sequential(nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,num_domains))
    def forward(self,x,mask=None,return_aux=False,**kw):
        z=self.encoder(x if mask is None else x*mask.unsqueeze(-1)); h=self.temporal(z); logits=self.head(h)
        if return_aux: return {"logits":logits,"epoch_domain_logits":self.domain_head(grad_reverse(h.reshape(-1,h.shape[-1]),self.grl_lambda)),"domain_weight":self.domain_weight}
        return logits
