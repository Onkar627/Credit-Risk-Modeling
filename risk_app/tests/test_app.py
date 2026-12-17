"""Integration tests. All loan rows and trained pipelines here are synthetic."""
from pathlib import Path
import sys

import duckdb
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import create_app
from scoring import inputs

example = dict(loan_amnt=10000,annual_inc=58000,dti=15,fico_range_low=710,
               emp_length="5 years",home_ownership="RENT",purpose="credit_card",
               delinq_2yrs=0,inq_last_6mths=1,open_acc=10,total_acc=22,
               revol_bal=6000,revol_util=42,pub_rec=0,int_rate=12.69)


def test_snapshot():
    client=TestClient(create_app())
    assert client.get('/').status_code==200
    report=client.get('/api/portfolio').json()
    assert report['mode']=='snapshot'
    for m in report['models']:
        assert sum(r[0] for r in m['rows'])==report['volume']
        assert sum(r[-1] for r in m['rows'])==report['n']
        assert abs(sum(r[4] for r in m['rows'])-m['loss'][0])<20
    assert client.post('/api/simulate',json=example).status_code==409


def test_live(tmp_path):
    (tmp_path/'models').mkdir()
    (tmp_path/'data').mkdir()
    with duckdb.connect(str(tmp_path/'data/credit_risk.duckdb')) as con:
        con.execute("""
        CREATE TABLE modeling_loans AS SELECT i::VARCHAR AS id,
            DATE '2014-01-01' AS issue_date, 2000 + i % 30000 AS loan_amnt,
            24000 + i % 80000 AS annual_inc, (i%75)*4 AS revol_bal,
            (i%6=0)::INT AS default_flag, 'RENT' AS home_ownership,
            'credit_card' AS purpose, '5 years' AS emp_length
            FROM range(162570) AS t(i)
        """)
        con.execute("""
        CREATE TABLE raw_loans AS SELECT i::VARCHAR AS id,
            CASE WHEN i<162570 THEN 'Jan-2014' ELSE 'Jan-2011' END AS issue_d,
            CASE WHEN i%6=0 THEN 'Charged Off' ELSE 'Fully Paid' END AS loan_status,
            '36 months' AS term, 'A1' AS sub_grade, (i%10+6)::VARCHAR AS int_rate
            FROM range(162570+57571) AS t(i)
        """)
    rng=np.random.default_rng(42)
    frame=pd.DataFrame([example]*700)
    frame['loan_amnt']=rng.uniform(1000,35000,len(frame))
    frame['annual_inc']=rng.uniform(20000,115000,len(frame))
    frame['int_rate']=rng.uniform(6,20,len(frame))
    y=(rng.random(len(frame))<frame['loan_amnt']/50000).astype(int)
    for name in ['independent','enhanced']:
        nums=['loan_to_income','log_annual_inc','log_revol_bal']
        if name=='enhanced': nums+=['int_rate']
        cats=['purpose','home_ownership','emp_length']
        b=dict(numerical_features=nums,categorical_features=cats)
        transformer=ColumnTransformer([('num',StandardScaler(),nums),('cat',OneHotEncoder(),cats)])
        estimator=LogisticRegression() if name=='independent' else XGBClassifier(max_depth=2,n_estimators=15,n_jobs=2)
        b['model']=Pipeline([('preprocessor',transformer),('classifier',estimator)]).fit(inputs(frame,b),y)
        b['calibrator']=LogisticRegression().fit([[-1],[1]],[0,1])
        joblib.dump(b,tmp_path/'models'/f'{name}_calibrated.joblib')
    client=TestClient(create_app(True,tmp_path))
    data=client.get('/api/portfolio').json()
    assert data['mode']=='live' and data['n']==162570
    assert all(sum(r[-1] for r in model['rows'])==162570 for model in data['models'])
    result=client.post('/api/simulate',json=example).json()
    assert set(result)=={'Enhanced','Independent'}
    assert all(0<=p<=1 for values in result.values() for p in values)
    assert client.post('/api/simulate',json={**example,'int_rate':20}).json()['Independent']==result['Independent']
    assert client.post('/api/simulate',json={**example,'annual_inc':0}).status_code==422
    assert client.post('/api/simulate',json={**example,'open_acc':30}).status_code==422
