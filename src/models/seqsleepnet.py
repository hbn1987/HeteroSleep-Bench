import torch.nn as nn
from .common import EpochEncoder
class SeqSleepNet(nn.Module):
    def __init__(self,in_ch=3,samples=3000,hidden=64,num_classes=5,**kw):
        super().__init__(); self.encoder=EpochEncoder(in_ch,hidden); self.rnn1=nn.GRU(hidden,hidden,batch_first=True,bidirectional=True); self.rnn2=nn.GRU(hidden*2,hidden,batch_first=True,bidirectional=True); self.head=nn.Linear(hidden*2,num_classes)
    def forward(self,x,mask=None,return_aux=False,**kw):
        z=self.encoder(x if mask is None else x*mask.unsqueeze(-1)); h,_=self.rnn1(z); h,_=self.rnn2(h); logits=self.head(h)
        return {"logits":logits} if return_aux else logits
