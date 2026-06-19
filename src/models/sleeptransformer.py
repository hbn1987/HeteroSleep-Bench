import torch.nn as nn
from .common import EpochEncoder, make_transformer
class SleepTransformer(nn.Module):
    def __init__(self,in_ch=3,samples=3000,hidden=64,num_classes=5,nhead=4,layers=2,**kw):
        super().__init__(); self.encoder=EpochEncoder(in_ch,hidden); self.temporal=make_transformer(hidden,nhead,layers); self.norm=nn.LayerNorm(hidden); self.head=nn.Linear(hidden,num_classes)
    def forward(self,x,mask=None,return_aux=False,**kw):
        z=self.encoder(x if mask is None else x*mask.unsqueeze(-1)); logits=self.head(self.norm(self.temporal(z)))
        return {"logits":logits} if return_aux else logits
