"""DISASTERGUARD AI research dashboard. Educational, no emergency warnings."""
import datetime as dt
import io
import json
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report

st.set_page_config(page_title="DISASTERGUARD AI", page_icon="🌍", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1120px}
h1,h2,h3{letter-spacing:-.025em}
[data-testid="stSidebar"]{background-color:#f1f6fb}
</style>""", unsafe_allow_html=True)
st.title("🌍 DISASTERGUARD AI")
st.caption("Multi-hazard research dashboard • Genuine weather datasets • No emergency alerts")
st.warning("**Research only:** This tool does not predict natural disasters or issue safety warnings. For emergencies, consult official authorities.", icon="⚠️")

GEOCODE="https://geocoding-api.open-meteo.com/v1/search"
CURRENT="https://api.open-meteo.com/v1/forecast"
ARCHIVE="https://archive-api.open-meteo.com/v1/archive"
FIELDS=["precipitation_sum","temperature_2m_max","temperature_2m_min","wind_speed_10m_max"]
MODEL_FIELDS=FIELDS+["rain_yesterday","rain_3day_mean","month_sin","month_cos"]

@st.cache_data(ttl=3600, show_spinner=False)
def api_json(base, pairs):
    url=base+'?'+urllib.parse.urlencode(pairs)
    req=urllib.request.Request(url,headers={"User-Agent":"DisasterGuardStudentResearch/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        obj=json.load(r)
    if obj.get('error'):
        raise ValueError(str(obj.get('reason','API returned an error')))
    return obj

@st.cache_data(ttl=3600, show_spinner=False)
def search_places(query):
    return api_json(GEOCODE,{"name":query,"count":10,"language":"en","format":"json"}).get("results",[])

@st.cache_data(ttl=1800, show_spinner=False)
def get_current(lat,lon):
    return api_json(CURRENT,{"latitude":lat,"longitude":lon,
        "current":"temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "timezone":"auto"})

@st.cache_data(ttl=86400, show_spinner=False)
def get_history(lat,lon,start,end):
    response=api_json(ARCHIVE,{"latitude":lat,"longitude":lon,"start_date":start,
        "end_date":end,"daily":','.join(FIELDS),"timezone":"auto"})
    df=pd.DataFrame(response['daily'])
    df['time']=pd.to_datetime(df['time'])
    for col in FIELDS:
        df[col]=pd.to_numeric(df[col],errors='coerce')
    return df.sort_values('time').dropna(subset=FIELDS).reset_index(drop=True)

def model_result(df):
    d=df.copy()
    d['rain_yesterday']=d['precipitation_sum'].shift(1)
    d['rain_3day_mean']=d['precipitation_sum'].rolling(3).mean()
    d['month_sin']=np.sin(2*np.pi*d['time'].dt.month/12)
    d['month_cos']=np.cos(2*np.pi*d['time'].dt.month/12)
    d['tomorrow_rain']=d['precipitation_sum'].shift(-1)
    d=d.dropna(subset=MODEL_FIELDS+['tomorrow_rain']).reset_index(drop=True)
    if len(d)<200:
        return None,'At least 200 complete historical days are needed.'
    n=int(len(d)*.8)
    train,test=d.iloc[:n].copy(),d.iloc[n:].copy()
    cutoff=float(train['tomorrow_rain'].quantile(.9))
    if cutoff<=0:
        return None,'This location has too many recorded dry days for this particular rainfall threshold.'
    ytr=(train['tomorrow_rain']>=cutoff).astype(int)
    yte=(test['tomorrow_rain']>=cutoff).astype(int)
    if ytr.nunique()<2:
        return None,'The training period lacks both classes needed for comparison.'
    model=RandomForestClassifier(n_estimators=120, min_samples_leaf=5,
                                  class_weight='balanced',random_state=42)
    model.fit(train[MODEL_FIELDS],ytr)
    prediction=model.predict(test[MODEL_FIELDS])
    conf=confusion_matrix(yte,prediction,labels=[0,1])
    report=classification_report(yte,prediction,labels=[0,1],output_dict=True,zero_division=0)
    result=pd.DataFrame({'Date':test['time'].dt.strftime('%Y-%m-%d'),
        'Actual high rainfall':yte.to_numpy(), 'Model classification':prediction})
    return {'cutoff':cutoff,'train_count':len(train),'test_count':len(test),
        'matrix':conf,'report':report,'results':result},None

with st.sidebar:
    st.subheader('📍 Choose a location')
    query=st.text_input('City or town', value='Hosur',help='Try "Paris, France" for a more specific search.')
    place=None
    if len(query.strip())>=2:
        try:
            options=search_places(query.strip())
            if options:
                names=[f"{p['name']}, {p.get('admin1','')}, {p.get('country','')}  ({p['latitude']:.2f}, {p['longitude']:.2f})" for p in options]
                idx=st.selectbox('Matching locations', range(len(names)),format_func=lambda i:names[i])
                place=options[idx]
            else:
                st.info('No matching location was returned. Try a city and country.')
        except Exception as e:
            st.error(f'Location search unavailable: {e}')
    mode=st.checkbox('Use coordinates instead',value=False)
    if mode:
        lat=st.number_input('Latitude',-90.0,90.0,12.74,step=.01)
        lon=st.number_input('Longitude',-180.0,180.0,77.83,step=.01)
        location_label=f'{lat:.2f}, {lon:.2f}'
    elif place:
        lat,lon=float(place['latitude']),float(place['longitude'])
        location_label=f"{place['name']}, {place.get('country','')}"
    else:
        lat=lon=None
        location_label='Choose a location'
    st.markdown('---')
    st.caption('Historical analysis period: Jan 2022 to Dec 2025. Uses weather reanalysis, not recorded disaster-event labels.')

if lat is None or lon is None:
    st.info('Choose a valid location in the sidebar to begin.')
    st.stop()

st.subheader(f'📍 {location_label}')
tab1,tab2,tab3,tab4=st.tabs(['🌤️ Current weather','📈 Historical records','🧠 Rainfall AI study','🖼️ Image AI & research'])
with tab1:
    st.write('Current weather values supplied by Open-Meteo. They are not measurements from your own weather station.')
    try:
        cur=get_current(lat,lon)['current']
        a,b,c,d=st.columns(4)
        a.metric('Temperature',f"{cur['temperature_2m']} °C")
        b.metric('Humidity',f"{cur['relative_humidity_2m']} %")
        c.metric('Precipitation',f"{cur['precipitation']} mm")
        d.metric('Wind speed',f"{cur['wind_speed_10m']} km/h")
        st.caption(f"Provider time: {cur.get('time','not given')} (local location time)")
        st.info('This tab displays conditions only. No live disaster risk score is calculated.')
    except Exception as e:
        st.error(f'Current conditions could not be retrieved: {e}. No example numbers will be substituted.')

with tab2:
    st.write('Source: Open-Meteo Historical Weather API. These are real model-based historical reanalysis records, not synthetic classroom observations.')
    try:
        with st.spinner('Retrieving historical records…'):
            hist=get_history(lat,lon,'2022-01-01','2025-12-31')
        if hist.empty:
            st.info('No complete historical records were available.')
        else:
            st.metric('Historical records',len(hist))
            st.line_chart(hist.set_index('time')[['precipitation_sum']])
            st.line_chart(hist.set_index('time')[['temperature_2m_max','temperature_2m_min']])
            st.dataframe(hist.tail(12),hide_index=True,use_container_width=True)
            st.download_button('⬇️ Download authentic historical CSV',
                hist.to_csv(index=False).encode('utf-8'),file_name='disasterguard_historical_weather.csv',mime='text/csv')
    except Exception as e:
        st.error(f'Historical data unavailable: {e}')

with tab3:
    st.write('**Research question:** Can a Random Forest classify whether the *next* day has unusually high rainfall using older weather measurements?')
    st.caption('Training uses the oldest 80% of dated observations; testing uses the newer 20%. The rainfall cutoff comes only from training data.')
    try:
        df=get_history(lat,lon,'2022-01-01','2025-12-31')
        if st.button('🔬 Train and evaluate with genuine historical data',type='primary'):
            with st.spinner('Training the research model…'):
                result,msg=model_result(df)
            if msg:
                st.warning(msg)
            else:
                x,y,z=st.columns(3)
                x.metric('Training days',result['train_count'])
                y.metric('Unseen test days',result['test_count'])
                z.metric('High-rainfall cutoff',f"{result['cutoff']:.1f} mm/day")
                rp=result['report']
                st.metric('Test accuracy',f"{rp['accuracy']:.1%}")
                st.write('**High-rainfall precision:**',f"{rp['1']['precision']:.2f}",
                         '| **Recall:**',f"{rp['1']['recall']:.2f}")
                cm=result['matrix']
                st.write('**Confusion matrix** (actual class is the row, estimated class is the column)')
                st.dataframe(pd.DataFrame(cm,index=['Actual ordinary','Actual high'],
                    columns=['Predicted ordinary','Predicted high']))
                st.caption(f"False alarms: {cm[0,1]}; missed high-rainfall days: {cm[1,0]}.")
                st.dataframe(result['results'].tail(25),hide_index=True,use_container_width=True)
                st.download_button('⬇️ Download historical test predictions',
                    result['results'].to_csv(index=False).encode('utf-8'),
                    file_name='disasterguard_test_scores.csv',mime='text/csv')
                st.warning('These results are an experimental *rainfall category* backtest. They do not measure flood, cyclone, landslide, or disaster prediction accuracy.')
    except Exception as e:
        st.error(f'AI experiment could not run: {e}')

with tab4:
    st.markdown('### Before Storm / After Storm image classifier')
    st.write('Open your existing Google Teachable Machine image model here:')
    st.link_button('🖼️ Open your Teachable Machine model',
                   'https://teachablemachine.withgoogle.com/models/kQ9OP3LwE/')
    st.caption('The image-classification model runs on its own site; it has not been integrated into this Python dashboard.')
    st.markdown('### Current research scope')
    st.markdown('''- **Computer vision:** your separate storm-related image classifier.
- **Machine learning:** genuine historical next-day rainfall-category analysis above.
- **Data visualization:** real historical weather graphs.
- **Language interface:** a basic planned feature, not a trained language model.
- **Other hazards:** earthquakes, droughts, cyclones and landslides are **not predicted** by this application.''')
    st.markdown('### Source links')
    st.markdown('- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)\n- [Open-Meteo Forecast API](https://open-meteo.com/en/docs)\n- [Open-Meteo Geocoding](https://open-meteo.com/en/docs/geocoding-api)')
    st.caption('Data attribution: weather and geocoding from Open-Meteo. Model evaluation implemented with scikit-learn. These services require network connectivity.')
