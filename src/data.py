from pathlib import Path
import numpy as np, torch
from torch.utils.data import Dataset
DOMAIN_MAP={"sleepedf":0,"isruc":1,"cap":2}
def infer_domain(root): return DOMAIN_MAP.get(Path(root).name.lower(),0)
def apply_mask_mode(mask,mode):
    if mode is None or mode=="full": return mask
    mask=mask.copy()
    if mode=="eeg_only": mask[:,1:]=0
    elif mode=="eeg_eog": mask[:,2]=0
    elif mode=="eeg_emg": mask[:,1]=0
    elif mode=="drop_eog": mask[:,1]=0
    elif mode=="drop_emg": mask[:,2]=0
    elif mode=="drop_eeg": mask[:,0]=0
    else: raise ValueError(f"Unknown mask_mode: {mode}")
    return mask
class PSGSequenceDataset(Dataset):
    def __init__(self,roots,split="train",seq_len=10,stride=10,max_subjects_per_dataset=None,mask_mode="full",file_filter=None,return_domain=True):
        self.items=[]; self.seq_len=seq_len; self.mask_mode=mask_mode; self.return_domain=return_domain
        for root in [Path(r) for r in roots]:
            domain=infer_domain(root); files=sorted((root/split).glob("*.npz"))
            if file_filter: files=[fp for fp in files if file_filter in fp.name]
            if max_subjects_per_dataset: files=files[:max_subjects_per_dataset]
            for fp in files:
                with np.load(fp) as z: y=z["y"]
                for s in range(0,max(0,len(y)-seq_len+1),stride): self.items.append((str(fp),s,domain))
        if not self.items: raise RuntimeError(f"No data found: split={split}, roots={roots}, mask_mode={mask_mode}")
    def __len__(self): return len(self.items)
    def __getitem__(self,idx):
        fp,s,domain=self.items[idx]
        with np.load(fp) as z:
            x=z["x"][s:s+self.seq_len].astype("float32"); y=z["y"][s:s+self.seq_len].astype("int64")
            mask=z["mask"][s:s+self.seq_len].astype("float32") if "mask" in z else np.ones(x.shape[:2],dtype="float32")
        mask=apply_mask_mode(mask,self.mask_mode); x=x*mask[:,:,None]
        if self.return_domain: return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(mask),torch.tensor(domain,dtype=torch.long)
        return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(mask)
