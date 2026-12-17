"""Reproduce experiments 1–5 and baseline comparison on development data only.
Use --only shift for the supplemental distribution-shift experiment.
The final held-out test set is not evaluated by this program.
"""
import argparse, json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict, RepeatedStratifiedKFold
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, roc_auc_score
from common import ROOT, split_data, metrics, grids, finalists
from preprocessing import make_pipeline, make_preprocessor, NUMERIC, INPUTS
from knn_from_scratch import KNNFromScratch

OUT=ROOT/'reproduced'; OUT.mkdir(exist_ok=True)
GRID=np.round(np.arange(.10,.81,.05),2)
CV=StratifiedKFold(5,shuffle=True,random_state=42)

def save(rows,name):
    d=pd.DataFrame(rows); d.to_csv(OUT/(name+'.csv'),index=False); return d

def score(model,x):
    return model.predict_proba(x)[:,1] if hasattr(model,'predict_proba') else model.decision_function(x)

def eval_model(model,x,y,t=None):
    s=score(model,x); p=model.predict(x) if t is None else (s>=t).astype(int)
    return metrics(y,p,s)

def choose_threshold(y,s):
    rows=[dict(Threshold=float(t),**metrics(y,(s>=t).astype(int),s)) for t in GRID]
    return max(rows,key=lambda r:r['F1'])['Threshold'], min(rows,key=lambda r:r['Cost'])['Threshold'],rows

def run_shift(tr,va,yt,yv,models):
    # Covariate shift simulation: change prevalence of observed economic regimes,
    # not the values or outcomes themselves. Cutoff derived only from training.
    cutoff=float(tr['euribor3m'].median()); high=va['euribor3m'].to_numpy()>cutoff
    rows=[]
    for name,(pipe,t) in models.items():
        rows.append(dict(Model=name,Condition='Original',Repeat=0,Rows=len(va),High_rate=high.mean(),Positive_rate=yv.mean(),Threshold=t,**eval_model(pipe,va,yv,t)))
        for condition,weight in [('High-rate enriched (4x)',np.where(high,4.,1.)),('Low-rate enriched (4x)',np.where(high,1.,4.))]:
            for seed in range(10):
                # Sampling with replacement represents a hypothetical different customer mix.
                idx=np.random.default_rng(12000+seed).choice(len(va),len(va),replace=True,p=weight/weight.sum())
                rows.append(dict(Model=name,Condition=condition,Repeat=seed+1,Rows=len(idx),High_rate=high[idx].mean(),Positive_rate=yv.iloc[idx].mean(),Threshold=t,**eval_model(pipe,va.iloc[idx],yv.iloc[idx],t)))
    d=save(rows,'experiment_05_distribution_shift_raw')
    summary=d.groupby(['Model','Condition'],sort=False).agg(Repeats=('F1','size'),High_rate=('High_rate','mean'),Positive_rate=('Positive_rate','mean'),F1=('F1','mean'),F1_SD=('F1','std'),ROC_AUC=('ROC-AUC','mean'),Precision=('Precision','mean'),Recall=('Recall','mean'),Cost=('Cost','mean')).reset_index()
    summary.to_csv(OUT/'experiment_05_distribution_shift_summary.csv',index=False)
    (OUT/'distribution_shift_design.json').write_text(json.dumps({'feature':'euribor3m','training_median':cutoff,'weight_multiplier':4,'repeats':10,'validation_rows':len(va),'note':'Synthetic mixture shift; resampling with replacement. No test rows, no retraining, no threshold changes. Not real temporal drift.'},indent=2))
    print('Distribution shift:',summary.round(4).to_string(index=False),sep='\n')
    return summary

def main(only):
    df,tr,va,_,yt,yv,_=split_data()
    models={name:(make_pipeline(clf).fit(tr,yt),t) for name,(clf,t) in finalists().items()}
    run_shift(tr,va,yt,yv,models)
    if only=='shift': return
    # Baseline and five initial classifiers, all with corrected feature policy.
    initial={'Baseline':DummyClassifier(strategy='most_frequent'),'KNN':KNeighborsClassifier(n_neighbors=5),'Decision Tree':DecisionTreeClassifier(random_state=42),'Random Forest':RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=1),'Logistic Regression':LogisticRegression(max_iter=2000,random_state=42),'SVM':SVC(random_state=42)}
    save([dict(Model=n,**eval_model(make_pipeline(clone(c)).fit(tr,yt),va,yv)) for n,c in initial.items()],'baseline_and_initial_models')
    # 1. Scaling: identical settings, only scaling changed.
    rows=[]
    for n,c in {'KNN':KNeighborsClassifier(n_neighbors=5,p=2),'SVM':SVC(C=1,gamma='scale',kernel='rbf')}.items():
        for scaling in [False,True]:
            p=make_pipeline(clone(c),scale_numeric=scaling).fit(tr,yt); rows.append(dict(Model=n,Scaling='Scaled' if scaling else 'Unscaled',**eval_model(p,va,yv)))
    save(rows,'experiment_01_scaling')
    # 2. Feature selection / PCA: only fit on training.
    pre=make_preprocessor(dense=True); a=pre.fit_transform(tr,yt); b=pre.transform(va)
    names=pre.named_steps['columns'].get_feature_names_out()
    mask=np.array([False]*len(NUMERIC)+[True]*(a.shape[1]-len(NUMERIC)))
    sel=SelectKBest(lambda x,y:mutual_info_classif(x,y,discrete_features=mask,random_state=42),k=30).fit(a,yt)
    pca=PCA(n_components=.95,svd_solver='full',random_state=42).fit(a)
    pd.DataFrame({'Selected transformed feature':names[sel.get_support()]}).to_csv(OUT/'experiment_02_selected_features.csv',index=False)
    (OUT/'pca_info.json').write_text(json.dumps(dict(features=a.shape[1],components=int(pca.n_components_),variance=float(pca.explained_variance_ratio_.sum())),indent=2))
    rows=[]
    for rep,x,z in [('All Features',a,b),('Feature Selection (Top 30)',sel.transform(a),sel.transform(b)),('PCA (95% variance)',pca.transform(a),pca.transform(b))]:
        for n,c in {'Logistic Regression':LogisticRegression(max_iter=3000,random_state=42),'KNN':KNeighborsClassifier(n_neighbors=5,p=2)}.items():
            rows.append(dict(Model=n,Representation=rep,Dimensions=x.shape[1],**eval_model(c.fit(x,yt),z,yv)))
    save(rows,'experiment_02_feature_selection_pca')
    # NumPy KNN verification, on identical transformed arrays.
    scratch=KNNFromScratch(n_neighbors=5,p=2,weights='uniform').fit(a,yt)
    lib=KNeighborsClassifier(n_neighbors=5,p=2,weights='uniform').fit(a,yt)
    sp=scratch.predict_proba(b)[:,1]; lp=lib.predict_proba(b)[:,1]; s_pred=scratch.predict(b); l_pred=lib.predict(b)
    save([dict(Implementation='NumPy',**metrics(yv,s_pred,sp)),dict(Implementation='Scikit-learn',**metrics(yv,l_pred,lp))],'knn_from_scratch_comparison')
    (OUT/'knn_agreement.json').write_text(json.dumps(dict(agreement=float(np.mean(s_pred==l_pred)),different_predictions=int(np.sum(s_pred!=l_pred)),note='Equal distances at neighbor boundary can produce different neighbor choices; see KNN tests.'),indent=2))
    # 3. Full grid search; save all candidates, including failures to improve.
    rows=[]; best={}
    for n,(c,grid) in grids().items():
        g=GridSearchCV(make_pipeline(c),{'classifier__'+k:v for k,v in grid.items()},scoring='f1',cv=CV,n_jobs=1,return_train_score=True,refit=True).fit(tr,yt)
        best[n]=g.best_estimator_; ix=g.best_index_
        pd.DataFrame(g.cv_results_).to_csv(OUT/('grid_'+n.lower().replace(' ','_')+'.csv'),index=False)
        rows.append(dict(Model=n,**{'CV Train F1':g.cv_results_['mean_train_score'][ix],'CV Validation F1':g.best_score_,'Best Parameters':json.dumps(g.best_params_)},**eval_model(g.best_estimator_,va,yv)))
        print('Tuned',n,flush=True)
    save(rows,'experiment_03_hyperparameter_tuning')
    rows=[]
    for depth in [1,2,3,5,8,None]:
        p=make_pipeline(DecisionTreeClassifier(max_depth=depth,random_state=42)).fit(tr,yt)
        rows.append(dict(max_depth=str(depth),**{'Training F1':f1_score(yt,p.predict(tr),zero_division=0),'Validation F1':f1_score(yv,p.predict(va),zero_division=0),'Training Accuracy':p.score(tr,yt),'Validation Accuracy':p.score(va,yv)}))
    save(rows,'experiment_03_tree_complexity')
    # 4. Out-of-fold threshold selection with hypothetical cost FP+3FN.
    rows=[]; curves=[]
    for n in models:
        p=best[n]; oof=cross_val_predict(clone(p),tr,yt,cv=CV,method='predict_proba',n_jobs=1)[:,1]
        tf,tc,curve=choose_threshold(yt,oof); curves.extend([dict(Model=n,**r) for r in curve])
        for label,t in [('Default',.5),('OOF F1-optimal',tf),('OOF cost-optimal',tc)]: rows.append(dict(Model=n,Strategy=label,Threshold=t,**eval_model(p,va,yv,t)))
    save(rows,'experiment_04_threshold_evaluation'); save(curves,'experiment_04_oof_threshold_curves')
    # 5. Missingness and Gaussian noise on copies of validation only.
    rows=[]; eligible=[c for c in va.columns if c not in ['duration','campaign','pdays']]; continuous=[c for c in NUMERIC if c not in ['pdays','previous']]; std=tr[continuous].std()
    for n,(p,t) in models.items():
        rows.append(dict(Model=n,Condition='Clean',Repeat=0,**eval_model(p,va,yv,t)))
        for rate in [.05,.10,.20]:
            for seed in range(5):
                x=va.copy(); rng=np.random.default_rng(8000+seed+int(rate*100)*100); m=rng.random((len(x),len(eligible)))<rate
                for j,c in enumerate(eligible): x.loc[m[:,j],c]=np.nan
                rows.append(dict(Model=n,Condition=f'Missing {rate:.0%}',Repeat=seed+1,**eval_model(p,x,yv,t)))
        for severity in [.10,.25,.50]:
            for seed in range(5):
                x=va.copy(); rng=np.random.default_rng(9000+seed+int(severity*100)*100)
                for c in continuous: x[c]=x[c].astype(float)+rng.normal(0,severity*std[c],len(x))
                rows.append(dict(Model=n,Condition=f'Noise {severity:.2f} SD',Repeat=seed+1,**eval_model(p,x,yv,t)))
    d=save(rows,'experiment_05_robustness_repeats_raw')
    d.groupby(['Model','Condition']).agg(F1_Mean=('F1','mean'),F1_Std=('F1','std'),ROC_AUC_Mean=('ROC-AUC','mean'),ROC_AUC_Std=('ROC-AUC','std'),Repeats=('F1','size')).to_csv(OUT/'experiment_05_robustness_summary.csv')
    rows=[]; outer=RepeatedStratifiedKFold(n_splits=5,n_repeats=2,random_state=42)
    for n,(p,_) in models.items():
        for fold,(i,j) in enumerate(outer.split(tr,yt)):
            a,b=tr.iloc[i],tr.iloc[j]; ya,yb=yt.iloc[i],yt.iloc[j]
            oof=cross_val_predict(clone(p),a,ya,cv=StratifiedKFold(3,shuffle=True,random_state=42),method='predict_proba',n_jobs=1)[:,1]
            t,_,_=choose_threshold(ya,oof); fit=clone(p).fit(a,ya); rows.append(dict(Model=n,Fold=fold+1,Threshold=t,**eval_model(fit,b,yb,t)))
    d=save(rows,'experiment_05_nested_folds'); d.groupby('Model').agg(F1_Mean=('F1','mean'),F1_Std=('F1','std'),ROC_AUC_Mean=('ROC-AUC','mean'),ROC_AUC_Std=('ROC-AUC','std')).to_csv(OUT/'experiment_05_nested_stability.csv')
    print('All development experiments complete.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--only',choices=['all','shift'],default='all');main(p.parse_args().only)
