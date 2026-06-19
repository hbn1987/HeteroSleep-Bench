import torch.nn as nn
class USleep(nn.Module):
    def __init__(self,in_ch=3,samples=3000,hidden=32,num_classes=5,**kw):
        super().__init__(); self.enc1=nn.Sequential(nn.Conv1d(in_ch,hidden,15,padding=7),nn.BatchNorm1d(hidden),nn.ReLU()); self.enc2=nn.Sequential(nn.Conv1d(hidden,hidden*2,15,stride=2,padding=7),nn.BatchNorm1d(hidden*2),nn.ReLU()); self.enc3=nn.Sequential(nn.Conv1d(hidden*2,hidden*4,15,stride=2,padding=7),nn.BatchNorm1d(hidden*4),nn.ReLU()); self.dec2=nn.ConvTranspose1d(hidden*4,hidden*2,4,stride=2,padding=1); self.dec1=nn.ConvTranspose1d(hidden*2,hidden,4,stride=2,padding=1); self.pool=nn.AdaptiveAvgPool1d(1); self.fc=nn.Linear(hidden,num_classes)
    def forward(self,x,mask=None,return_aux=False,**kw):
        b,t,c,l=x.shape; x=x if mask is None else x*mask.unsqueeze(-1); x=x.reshape(b*t,c,l); h=self.enc1(x); h=self.enc2(h); h=self.enc3(h); h=self.dec2(h).relu(); h=self.dec1(h).relu(); z=self.pool(h).squeeze(-1); logits=self.fc(z).reshape(b,t,-1); return {"logits":logits} if return_aux else logits
