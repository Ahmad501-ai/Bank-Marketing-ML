"""Common input validation and prediction logic for both interfaces."""
import json, math
from collections.abc import Mapping
from numbers import Real
from functools import lru_cache
from pathlib import Path
import joblib
import pandas as pd
from preprocessing import INPUTS, NUMERIC, CATEGORICAL
ROOT=Path(__file__).resolve().parent
LABELS={'age':'Age','job':'Job','marital':'Marital status','education':'Education','default':'Credit in default','housing':'Housing loan','loan':'Personal loan','contact':'Planned contact type','month':'Planned contact month','day_of_week':'Planned contact weekday','pdays':'Days since previous campaign contact (999 = not recorded)','previous':'Contacts before this campaign','poutcome':'Previous campaign outcome','emp.var.rate':'Employment variation rate','cons.price.idx':'Consumer price index','cons.conf.idx':'Consumer confidence index','euribor3m':'Euribor 3-month rate','nr.employed':'Employment indicator'}
GROUPS=[('Customer profile',['age','job','marital','education','default','housing','loan']),('Campaign context',['contact','month','day_of_week','pdays','previous','poutcome']),('Economic context',['emp.var.rate','cons.price.idx','cons.conf.idx','euribor3m','nr.employed'])]
INTEGER={'age','pdays','previous'}
@lru_cache(maxsize=1)
def load_model(): return joblib.load(ROOT/'final_bank_marketing_model.joblib')
@lru_cache(maxsize=1)
def schema(): return json.loads((ROOT/'streamlit_input_schema.json').read_text())

def validate(values):
    if not isinstance(values, Mapping):
        raise ValueError("Provide customer inputs as a mapping of field names to values.")
    spec=schema(); result={}
    for name in INPUTS:
        if name not in values: raise ValueError(f'Missing field: {name}')
        v=values[name]
        if name in NUMERIC:
            if isinstance(v, bool) or not isinstance(v, (Real, str)):
                raise ValueError(f'{LABELS[name]} must be a number.')
            try:
                v = float(v)
            except (ValueError, TypeError, OverflowError):
                raise ValueError(f'{LABELS[name]} must be a finite number.') from None
            if not math.isfinite(v): raise ValueError(f'{LABELS[name]} must be finite.')
            lo,hi=spec['numeric_ranges'][name]
            if name=='pdays' and v==999: pass
            elif not lo<=v<=hi: raise ValueError(f'{LABELS[name]} outside observed development range [{lo}, {hi}].')
            if name in INTEGER:
                if not v.is_integer(): raise ValueError(f'{LABELS[name]} must be an integer.')
                v=int(v)
        elif not isinstance(v, str) or v not in spec['categorical_options'][name]:
            raise ValueError(f'{LABELS[name]} has an unsupported category. Choose one of the listed options.')
        result[name]=v
    # pdays=999 and previous>0 coexist in the source data; do not conflate them.
    if result['pdays']!=999 and result['previous']==0: raise ValueError('A recorded previous-contact interval requires at least one previous contact.')
    if result['previous']==0 and result['poutcome']!='nonexistent': raise ValueError('No previous contacts requires outcome nonexistent.')
    if result['previous']>0 and result['poutcome']=='nonexistent': raise ValueError('Previous contacts require a recorded campaign outcome.')
    return pd.DataFrame([result],columns=INPUTS)

def predict_customer(values):
    x=validate(values); m=load_model(); s=float(m.predict_proba(x)[0,list(m.classes_).index(1)]); t=float(schema()['threshold'])
    return {'score':s,'threshold':t,'prediction':'Yes' if s>=t else 'No'}
