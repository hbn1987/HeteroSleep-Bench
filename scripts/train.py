#!/usr/bin/env python
import argparse,json,random,time,sys
from pathlib import Path
import numpy as np, torch, yaml
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import PSGSequenceDataset
from src.models import build_model
from src.metrics import compute_metrics

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def get_logits(out):
    if isinstance(out,dict): return out["logits"],out.get("aux_loss")
    return out,None

def get_class_weights(y,num_classes=5,eps=1e-6,power=0.25):
    yy=y.reshape(-1); counts=torch.bincount(yy,minlength=num_classes).float(); freq=counts/counts.sum().clamp_min(eps)
    w=1.0/torch.pow(freq+eps,power)
    return w/w.mean().clamp_min(eps)

def focal_cross_entropy(logits,target,weight=None,gamma=1.5,label_smoothing=0.0):
    ce=F.cross_entropy(logits,target,weight=weight,reduction="none",label_smoothing=label_smoothing)
    pt=torch.exp(-ce); return (((1-pt)**gamma)*ce).mean()

def compute_stage_loss(logits,y,cfg):
    loss_type=cfg.get("loss_type","ce")
    label_smoothing=float(cfg.get("label_smoothing",0.0))
    class_weight_power=float(cfg.get("class_weight_power",0.25))
    focal_gamma=float(cfg.get("focal_gamma",1.5))
    flat_logits=logits.reshape(-1,logits.shape[-1]); flat_y=y.reshape(-1)
    if loss_type=="ce": return F.cross_entropy(flat_logits,flat_y,label_smoothing=label_smoothing)
    weights=get_class_weights(y,logits.shape[-1],power=class_weight_power).to(logits.device)
    if loss_type=="balanced_ce": return F.cross_entropy(flat_logits,flat_y,weight=weights,label_smoothing=label_smoothing)
    if loss_type=="focal": return focal_cross_entropy(flat_logits,flat_y,weights,focal_gamma,label_smoothing)
    raise ValueError(f"Unknown loss_type: {loss_type}")

def compute_domain_loss(out,domain,seq_len,cfg):
    if domain is None or not isinstance(out,dict): return None
    dom=out.get("epoch_domain_logits")
    if dom is None: return None
    target=domain.unsqueeze(1).repeat(1,seq_len).reshape(-1)
    weight=float(cfg.get("domain_weight",out.get("domain_weight",0.0)))
    return weight*F.cross_entropy(dom,target)

def run_epoch(model,loader,device,opt=None,max_batches=None,train_cfg=None):
    model.train(opt is not None); ys=[]; ps=[]; losses=[]
    for bi,batch in enumerate(loader):
        if max_batches and bi>=max_batches: break
        if len(batch)==4:
            x,y,mask,domain=batch; domain=domain.to(device)
        else:
            x,y,mask=batch; domain=None
        x,y,mask=x.to(device),y.to(device),mask.to(device)
        out=model(x,mask=mask,return_aux=True)
        logits,aux=get_logits(out)
        loss=compute_stage_loss(logits,y,train_cfg or {})
        if aux is not None: loss=loss+float((train_cfg or {}).get("aux_weight",1.0))*aux
        dloss=compute_domain_loss(out,domain,y.shape[1],train_cfg or {})
        if dloss is not None: loss=loss+dloss
        if opt:
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        losses.append(float(loss.detach().cpu()))
        ys.append(y.detach().cpu().numpy().reshape(-1)); ps.append(logits.argmax(-1).detach().cpu().numpy().reshape(-1))
    return compute_metrics(np.concatenate(ys),np.concatenate(ps),np.mean(losses) if losses else None)

def make_dataset(data,roots_key,split):
    return PSGSequenceDataset(data[roots_key],split=split,seq_len=data["seq_len"],stride=data["stride"],
        max_subjects_per_dataset=data.get("max_subjects_per_dataset"),
        mask_mode=data.get(f"{split}_mask_mode",data.get("mask_mode","full")),
        file_filter=data.get(f"{split}_file_filter",data.get("file_filter")),return_domain=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); args=ap.parse_args()
    cfg=yaml.safe_load(open(args.config,encoding="utf-8"))
    set_seed(cfg.get("seed",42)); torch.set_num_threads(int(cfg.get("num_threads",4)))
    device=torch.device(cfg.get("device","cpu")); data=cfg["data"]; tr=cfg["train"]
    train_ds=make_dataset(data,"train_roots","train"); val_ds=make_dataset(data,"val_roots","val"); test_ds=make_dataset(data,"test_roots","test")
    train_ld=DataLoader(train_ds,batch_size=tr["batch_size"],shuffle=True,num_workers=tr.get("num_workers",0))
    val_ld=DataLoader(val_ds,batch_size=tr["batch_size"],shuffle=False,num_workers=tr.get("num_workers",0))
    test_ld=DataLoader(test_ds,batch_size=tr["batch_size"],shuffle=False,num_workers=tr.get("num_workers",0))
    model=build_model(cfg["model"]["name"],cfg["model"].get("params",{})).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=tr["lr"],weight_decay=tr.get("weight_decay",0.0))
    out_dir=Path(cfg.get("out_dir","runs/default")); out_dir.mkdir(parents=True,exist_ok=True)
    best,bad,start=-1,0,time.time()
    for ep in range(1,tr["epochs"]+1):
        train=run_epoch(model,train_ld,device,opt,tr.get("max_train_batches"),tr)
        val=run_epoch(model,val_ld,device,None,tr.get("max_val_batches"),tr)
        print(json.dumps({"epoch":ep,"train":train,"val":val},ensure_ascii=False))
        if val["macro_f1"]>best:
            best,bad=val["macro_f1"],0; torch.save(model.state_dict(),out_dir/"best.pt")
        else: bad+=1
        if bad>=tr.get("patience",2): break
        if tr.get("max_minutes") and (time.time()-start)/60>tr["max_minutes"]: break
    if (out_dir/"best.pt").exists():
        model.load_state_dict(torch.load(out_dir/"best.pt",map_location=device))
    test=run_epoch(model,test_ld,device,None,tr.get("max_test_batches"),tr)
    result={"test":test,"out_dir":str(out_dir),"data":data,"loss_type":tr.get("loss_type","ce"),
            "class_weight_power":tr.get("class_weight_power"),"label_smoothing":tr.get("label_smoothing",0.0)}
    print(json.dumps(result,ensure_ascii=False))
    (out_dir/"result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
if __name__=="__main__": main()
