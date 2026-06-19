import torch
import torch.nn as nn

class PerChannelEncoder(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1,16,25,stride=5,padding=12), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16,32,11,stride=2,padding=5), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(32, hidden)
    def forward(self, x):
        b,t,c,l=x.shape
        z=self.net(x.reshape(b*t*c,1,l)).squeeze(-1)
        return self.fc(z).reshape(b,t,c,-1)

class EpochEncoder(nn.Module):
    def __init__(self, in_ch=3, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch,32,25,stride=5,padding=12), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32,64,11,stride=2,padding=5), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc=nn.Linear(64,hidden)
    def forward(self,x):
        b,t,c,l=x.shape
        z=self.net(x.reshape(b*t,c,l)).squeeze(-1)
        return self.fc(z).reshape(b,t,-1)

def make_transformer(hidden=64, nhead=4, layers=2, dropout=0.1):
    layer=nn.TransformerEncoderLayer(hidden,nhead,hidden*4,dropout,activation="gelu",batch_first=True,norm_first=True)
    return nn.TransformerEncoder(layer,layers)

class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,lambd): ctx.lambd=lambd; return x.view_as(x)
    @staticmethod
    def backward(ctx,g): return -ctx.lambd*g, None
def grad_reverse(x,lambd=1.0): return GRL.apply(x,lambd)
