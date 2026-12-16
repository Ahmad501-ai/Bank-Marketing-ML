"""Fixed dataset split, shared metrics and model definitions."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
ROOT = Path(__file__).resolve().parent
SEED = 42
THRESHOLD = .5

def split_data():
    df = pd.read_csv(ROOT/'bank-additional.csv', sep=';')
    X, y = df.drop(columns='y'), df.y.map({'no':0,'yes':1})
    assert df.shape == (4119,21) and y.notna().all()
    a,b,c,d = train_test_split(X,y,test_size=.30,stratify=y,random_state=SEED)
    e,f,g,h = train_test_split(b,d,test_size=.50,stratify=d,random_state=SEED)
    assert len(set(a.index)&set(e.index)) == len(set(a.index)&set(f.index)) == len(set(e.index)&set(f.index)) == 0
    return df,a,e,f,c,g,h

def metrics(y,p,s):
    tn,fp,fn,tp = confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(Accuracy=accuracy_score(y,p),Precision=precision_score(y,p,zero_division=0),Recall=recall_score(y,p,zero_division=0),F1=f1_score(y,p,zero_division=0), **{'ROC-AUC':roc_auc_score(y,s) if len(set(y))==2 else float('nan'),'Average Precision':average_precision_score(y,s) if len(set(y))==2 else float('nan')}, TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),Cost=int(fp+3*fn))

def final_classifier():
    return RandomForestClassifier(n_estimators=100,max_depth=8,min_samples_leaf=3,class_weight='balanced_subsample',random_state=42,n_jobs=1)

def finalists():
    return {'Random Forest':(final_classifier(),.5),'Logistic Regression':(LogisticRegression(C=.1,class_weight='balanced',max_iter=3000,random_state=42),.6)}

def grids():
    return {
        'KNN':(KNeighborsClassifier(),dict(n_neighbors=[3,5,7,11,15,21],weights=['uniform','distance'],p=[1,2])),
        'Decision Tree':(DecisionTreeClassifier(random_state=42),dict(max_depth=[1,2,4,8,None],min_samples_leaf=[1,5,10],class_weight=[None,'balanced'])),
        'Random Forest':(RandomForestClassifier(random_state=42,n_jobs=1),dict(n_estimators=[100,200],max_depth=[None,8,15],min_samples_leaf=[1,3],class_weight=[None,'balanced_subsample'])),
        'Logistic Regression':(LogisticRegression(max_iter=3000,random_state=42),dict(C=[.01,.1,1,10],class_weight=[None,'balanced'])),
        'SVM':(SVC(kernel='rbf',random_state=42),dict(C=[.1,1,10],gamma=['scale','auto'],class_weight=[None,'balanced']))}
