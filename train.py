import argparse, json, re
from pathlib import Path
import pandas as pd
import requests
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import joblib
LABELS=['Class I','Class II','Class III']
OUT=Path('outputs')
def load(n):
    path=Path('recalls.json')
    if not path.exists():
        rows=[]
        for skip in range(0,n,1000):
            r=requests.get('https://api.fda.gov/drug/enforcement.json',params={'limit':min(1000,n-skip),'skip':skip},timeout=60); r.raise_for_status(); rows.extend(r.json()['results'])
        path.write_text(json.dumps(rows))
    d=pd.DataFrame(json.loads(path.read_text()))
    d=d.dropna(subset=['reason_for_recall','product_description','classification','event_id','recall_number']).copy()
    d=d[d.classification.isin(LABELS)]
    for c in ['reason_for_recall','product_description','event_id','recall_number']:
        d[c]=d[c].astype(str).str.strip(); d=d[d[c]!='']
    d['text']=(d.reason_for_recall+' Product: '+d.product_description).str.replace(r'\bclass\s+(?:III|II|I)\b','',case=False,regex=True).str.replace(r'\s+',' ',regex=True)
    d=d.drop_duplicates('recall_number').drop_duplicates(['text','classification']).reset_index(drop=True)
    d['label']=d.classification.map({v:i for i,v in enumerate(LABELS)})
    return d

def evaluate(name,y,p):
    report=classification_report(y,p,labels=[0,1,2],target_names=LABELS,output_dict=True,zero_division=0)
    (OUT/f'{name}_metrics.json').write_text(json.dumps(report,indent=2)); print(name,report)
    ConfusionMatrixDisplay(confusion_matrix(y,p,labels=[0,1,2]),display_labels=LABELS).plot(); plt.tight_layout(); plt.savefig(OUT/f'{name}_confusion.png'); plt.close()

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--records',type=int,default=3000); parser.add_argument('--baseline-only',action='store_true'); args=parser.parse_args()
    OUT.mkdir(exist_ok=True); d=load(args.records)
    folds=list(StratifiedGroupKFold(n_splits=7,shuffle=True,random_state=42).split(d,d.label,d.event_id))
    test=folds[0][1]; val=folds[1][1]; train=np.setdiff1d(np.arange(len(d)),np.r_[test,val]); a,b,c=[d.iloc[i] for i in [train,val,test]]
    assert not(set(a.event_id)&set(b.event_id) or set(a.event_id)&set(c.event_id) or set(b.event_id)&set(c.event_id))
    for name,part in [('train',a),('validation',b),('test',c)]:
        if set(part.label)!=set(range(3)): raise ValueError(f'{name} lacks a class; collect more data')
        part.to_csv(OUT/f'{name}.csv',index=False)
        print(name,part.classification.value_counts().to_dict())
    evaluate('majority',c.label,np.full(len(c),a.label.mode()[0]))
    baseline=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2),LogisticRegression(class_weight='balanced',max_iter=2000,random_state=42)); baseline.fit(a.text,a.label); evaluate('logistic',c.label,baseline.predict(c.text)); joblib.dump(baseline,OUT/'baseline.joblib')
    if args.baseline_only:return
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer,AutoModelForSequenceClassification,Trainer,TrainingArguments,DataCollatorWithPadding,set_seed
    from sklearn.metrics import f1_score
    set_seed(42); tok=AutoTokenizer.from_pretrained('distilbert-base-uncased'); model=AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased',num_labels=3,id2label=dict(enumerate(LABELS)),label2id={v:i for i,v in enumerate(LABELS)})
    def ds(part):return Dataset.from_pandas(part[['text','label']],preserve_index=False).map(lambda x:tok(x['text'],truncation=True,max_length=256),batched=True,remove_columns=['text'])
    weights=torch.tensor(compute_class_weight('balanced',classes=np.arange(3),y=a.label),dtype=torch.float32)
    class WeightedTrainer(Trainer):
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            labels=inputs.pop('labels'); outputs=model(**inputs); loss=torch.nn.functional.cross_entropy(outputs.logits,labels,weight=weights.to(outputs.logits.device)); return (loss,outputs) if return_outputs else loss
    trainer=WeightedTrainer(model=model,args=TrainingArguments(output_dir=str(OUT/'checkpoints'),num_train_epochs=3,learning_rate=2e-5,per_device_train_batch_size=8,per_device_eval_batch_size=8,eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,metric_for_best_model='macro_f1',greater_is_better=True,report_to='none',seed=42),train_dataset=ds(a),eval_dataset=ds(b),data_collator=DataCollatorWithPadding(tok),compute_metrics=lambda p:{'macro_f1':f1_score(p.label_ids,p.predictions.argmax(-1),average='macro',labels=[0,1,2],zero_division=0)})
    trainer.train(); evaluate('distilbert',c.label,trainer.predict(ds(c)).predictions.argmax(-1)); trainer.save_model(str(OUT/'model')); tok.save_pretrained(OUT/'model')
if __name__=='__main__':main()
