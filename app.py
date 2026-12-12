import streamlit as st
from transformers import pipeline
st.title('Drug quality pre-screening')
st.warning('Research prototype only. Not an official FDA classification or a substitute for professional review. Do not delay reporting or escalation.')
@st.cache_resource
def load():return pipeline('text-classification',model='outputs/model',tokenizer='outputs/model')
reason=st.text_area('Describe the quality issue'); product=st.text_input('Product description')
if st.button('Analyze') and reason.strip() and product.strip():
    result=load()(reason+' Product: '+product,truncation=True,max_length=256)[0]
    st.write('Potential recall class:',result['label']); st.write('Uncalibrated model score:',round(result['score'],3))
    st.write('Suggested next steps: escalate to Quality/Regulatory, assess affected lots and distribution, investigate the defect and evaluate containment and reporting requirements. Class I predictions warrant urgent review; any class can require prompt action.')
