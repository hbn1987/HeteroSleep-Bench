import numpy as np
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix, classification_report
LABELS=["W","N1","N2","N3","REM"]
def compute_metrics(y_true,y_pred,loss=None):
    y_true=np.asarray(y_true); y_pred=np.asarray(y_pred)
    out={"acc":float(accuracy_score(y_true,y_pred)),
         "macro_f1":float(f1_score(y_true,y_pred,average="macro",labels=[0,1,2,3,4],zero_division=0)),
         "kappa":float(cohen_kappa_score(y_true,y_pred,labels=[0,1,2,3,4])),
         "per_class_f1":[float(x) for x in f1_score(y_true,y_pred,average=None,labels=[0,1,2,3,4],zero_division=0)],
         "confusion":confusion_matrix(y_true,y_pred,labels=[0,1,2,3,4]).tolist(),
         "report":classification_report(y_true,y_pred,labels=[0,1,2,3,4],target_names=LABELS,zero_division=0)}
    if loss is not None: out["loss"]=float(loss)
    return out
