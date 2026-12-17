"""Official course interface: run with python -m streamlit run app.py."""
import streamlit as st
from prediction import GROUPS, LABELS, INTEGER, schema, predict_customer
from preprocessing import NUMERIC
st.set_page_config(page_title='Bank Marketing Decision Support',page_icon='🏦',layout='wide')
st.title('Bank Marketing Decision Support System')
st.caption('Academic prototype • UCI bank-additional.csv • Random Forest • Before the planned call')
st.info('Enter a hypothetical customer. The model score is uncalibrated, not a reliable probability or guarantee. Do not use this prototype to make real banking decisions.')
spec=schema(); values={}
# Keep all widgets visible so values do not depend on a form rerun.
with st.form('customer'):
    for title,fields in GROUPS:
        st.subheader(title); cols=st.columns(3)
        for i,name in enumerate(fields):
            with cols[i%3]:
                if name=='pdays':
                    values[name]=st.selectbox(LABELS[name],[999]+list(range(int(spec['numeric_ranges'][name][0]),int(spec['numeric_ranges'][name][1])+1)),format_func=lambda v:'999 — not recorded' if v==999 else str(v))
                elif name in NUMERIC:
                    lo,hi=spec['numeric_ranges'][name]; d=spec['numeric_defaults'][name]
                    if name in INTEGER: values[name]=st.number_input(LABELS[name],min_value=int(lo),max_value=int(hi),value=int(d),step=1)
                    else: values[name]=st.number_input(LABELS[name],min_value=float(lo),max_value=float(hi),value=float(d),format='%.3f')
                else:
                    choices=spec['categorical_options'][name]; values[name]=st.selectbox(LABELS[name],choices,index=choices.index(spec['categorical_defaults'][name]))
    submitted=st.form_submit_button('Predict subscription',type='primary')
if submitted:
    try:
        result=predict_customer(values); a,b,c=st.columns(3)
        a.metric('Predicted class',result['prediction']); b.metric('Uncalibrated score',f"{result['score']:.3f}"); c.metric('Threshold',f"{result['threshold']:.2f}")
        st.progress(result['score']); st.write('Potential subscriber for human review.' if result['prediction']=='Yes' else 'Below the selected threshold; not a guarantee of non-subscription.')
    except ValueError as exc: st.error(str(exc))
with st.expander('Model limitations'):
    st.write('Historical Portuguese telemarketing data; not validated for current customers. The model misses some subscribers and can produce false positives. The model excludes duration and campaign; context variables refer to the planned contact. Scores are not calibrated.')
