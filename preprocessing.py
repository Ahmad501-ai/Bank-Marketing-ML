"""Shared preprocessing; importable when loading the saved model in a fresh process."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = ['age','pdays','previous','emp.var.rate','cons.price.idx','cons.conf.idx','euribor3m','nr.employed']
CATEGORICAL = ['job','marital','education','default','housing','loan','contact','month','day_of_week','poutcome']
INPUTS = NUMERIC + CATEGORICAL
EXCLUDED = ['duration','campaign']
SEED = 42

def add_point_in_time_features(frame):
    frame = frame.copy().drop(columns=EXCLUDED, errors='ignore')
    frame['previously_contacted'] = (frame['pdays'].notna() & (frame['pdays'] != 999)).astype('int8')
    frame['pdays'] = frame['pdays'].replace(999, np.nan)
    return frame

def make_preprocessor(scale_numeric=True, dense=False):
    num = [('imputer', SimpleImputer(strategy='median'))]
    if scale_numeric: num.append(('scaler', StandardScaler()))
    cat = Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='missing')), ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=not dense))])
    binary = Pipeline([('imputer', SimpleImputer(strategy='most_frequent'))])
    columns = ColumnTransformer([('num', Pipeline(num), NUMERIC), ('binary', binary, ['previously_contacted']), ('cat', cat, CATEGORICAL)], sparse_threshold=0.3)
    return Pipeline([('feature_engineering', FunctionTransformer(add_point_in_time_features, validate=False)), ('columns', columns)])

def make_pipeline(classifier, scale_numeric=True, dense=False):
    return Pipeline([('preprocessing', make_preprocessor(scale_numeric, dense)), ('classifier', classifier)])
