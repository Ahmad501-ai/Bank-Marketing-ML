"""Rebuild the locked model, with optional reproduction of the already published test metrics."""
import argparse, json
import joblib
import pandas as pd
from common import ROOT, split_data, final_classifier, metrics, THRESHOLD
from preprocessing import make_pipeline

def train(evaluate=False):
    _,tr,va,te,yt,yv,ye = split_data()
    model=make_pipeline(final_classifier()).fit(pd.concat([tr,va]),pd.concat([yt,yv]))
    joblib.dump(model,ROOT/'final_bank_marketing_model.joblib')
    print('Saved portable model (3,501 training + validation rows).')
    if evaluate:
        s=model.predict_proba(te)[:,1]; result=metrics(ye,(s>=THRESHOLD).astype(int),s)
        print(json.dumps(result,indent=2))
        (ROOT/'reports'/'reproduced_test_metrics.json').write_text(json.dumps(result,indent=2))
    return model

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--reproduce-test',action='store_true',help='Reproduce published test metrics only; never use to tune.'); train(p.parse_args().reproduce_test)
