"""Training-only EDA for model decisions; whole-file inventory for provenance."""
import json, hashlib
import pandas as pd
import numpy as np
from common import ROOT, split_data
from preprocessing import NUMERIC, CATEGORICAL

def main():
    df,tr,va,te,yt,yv,ye=split_data()
    out=ROOT/'reproduced'
    inventory = {
    'file': 'bank-additional.csv',

    'sha256': hashlib.sha256(
        (ROOT/'bank-additional.csv')
        .read_bytes()
    ).hexdigest(),

    'records': len(df),

    'columns': df.shape[1],

    'raw_nan': int(df.isna().sum().sum()),

    'duplicate_rows': int(
        df.duplicated().sum()
    ),

    'class_counts': df.y.value_counts().to_dict(),

    'split_sizes': {
        'train': len(tr),
        'validation': len(va),
        'test': len(te)
    },

    'seed': 42,

    'note': 'Whole-file inventory only; detailed EDA uses training.'
}
    (out/'dataset_inventory.json').write_text(
    json.dumps(inventory, indent=2)
)
    unknown = tr[CATEGORICAL].eq('unknown').sum()

    unknown.to_csv(
        out/'eda_training_unknown.csv',
        header=['Unknown count']
    )
    numeric = tr[NUMERIC].copy()

    numeric['pdays'] = numeric.pdays.replace(
        999, np.nan
    )
    numeric.describe().to_csv(out/'eda_training_numeric_summary.csv');numeric.corr().to_csv(out/'eda_training_correlation.csv')
    q1,q3=numeric.quantile(.25),numeric.quantile(.75);iqr=q3-q1
    ((numeric<q1-1.5*iqr)|(numeric>q3+1.5*iqr)).sum().to_csv(out/'eda_training_iqr_flags.csv',header=['IQR flags, not necessarily errors'])
    for col in ['month','contact','poutcome']:
        tr.assign(target=yt).groupby(col).target.agg(['size','mean']).to_csv(out/f'eda_training_{col}_rates.csv')
    pd.concat([pd.DataFrame({'row_index':frame.index,'partition':name}) for frame,name in [(tr,'train'),(va,'validation'),(te,'test')]],ignore_index=True).sort_values('row_index').to_csv(out/'fixed_split_indices.csv',index=False)
    print(json.dumps(inventory,indent=2))
if __name__=='__main__': main()
