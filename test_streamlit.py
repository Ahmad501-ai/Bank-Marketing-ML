"""Optional official UI smoke test. Run after installing requirements.txt."""
from streamlit.testing.v1 import AppTest
from common import ROOT
from prediction import predict_customer, schema

a=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
assert not a.exception, a.exception
next(b for b in a.button if b.label=='Predict subscription').click().run()
assert not a.exception, a.exception
s=schema(); expected=predict_customer({**s['numeric_defaults'],**s['categorical_defaults']})
metrics={m.label:m.value for m in a.metric}
assert metrics['Predicted class']==expected['prediction'], metrics
assert metrics['Uncalibrated score']==f"{expected['score']:.3f}",metrics
print('Streamlit default input test passed:',metrics)
