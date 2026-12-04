"""Local COMP495 demonstration. Generations and simulated events are explicit actions."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from coh_recommender.context import DiscoveryIntent
from coh_recommender.daemon import DaemonConfig
from coh_recommender.domain import DataError,GENRES,Restrictions
from coh_recommender.service import DemoController,RecommendationRequest,RecommendationService

st.set_page_config(page_title='COH Movie Explorer',page_icon='🎬',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
 .block-container {padding-top:5rem; max-width:1560px;}
 [data-testid="stSidebar"] {border-right:1px solid #e5eaf2;}
 [data-testid="stMetric"] {background:#f5f7fb;border:1px solid #e6ebf3;border-radius:12px;padding:14px 18px;}
 .eyebrow {color:#245de8;letter-spacing:.12em;font-size:.76rem;font-weight:700;margin-bottom:.4rem;}
 .intro {font-size:1.03rem;color:#647189;margin-top:-.5rem;margin-bottom:1.7rem;}
 h1 {font-weight:750;letter-spacing:-.035em;}
 @media (max-width:1100px) {
   [data-testid="stHorizontalBlock"]:has([data-testid="stDataFrame"]) {flex-direction:column;}
   [data-testid="stHorizontalBlock"]:has([data-testid="stDataFrame"]) > [data-testid="stColumn"] {width:100%;flex:1 1 100%;}
 }
 </style>''',unsafe_allow_html=True)

if 'controller' not in st.session_state:
    try:
        with st.spinner('Loading the trained movie models…'):
            st.session_state.controller=DemoController(RecommendationService(prepared=ROOT/'data/processed/stage1', run=ROOT/'artifacts/daemon'))
    except (DataError,OSError,ValueError,KeyError) as exc:
        st.error('The local project data or model recipes could not be loaded. '+str(exc))
        st.stop()
controller=st.session_state.controller
service=controller.service
METHODS={'hybrid':'Hybrid recommender','collaborative':'Collaborative filtering',
         'content':'Content recommendations','popularity':'Popularity baseline'}
VARIANTS={'learned':'Learned genre representation','raw':'Original genres'}
REASONS={'low_current_diversity':'The original list was below the diversity limit.',
         'low_rolling_five_diversity':'The last five served lists had low average diversity.',
         'three_consecutive_abandons':'Three simulated abandonments requested exploration.'}

with st.sidebar:
    st.markdown('### Your recommendation setup')
    users=sorted(service.counts)+[99999]
    user=st.selectbox('Profile',users,key='profile',format_func=lambda u:
        f'User {u} · {service.counts[u]} ratings' if u in service.counts else 'New profile · no history')
    method=st.selectbox('Recommendation method',list(METHODS),format_func=METHODS.get,key='method')
    variant=st.selectbox('Content representation',list(VARIANTS),format_func=VARIANTS.get,key='variant',
                         disabled=method in ('collaborative','popularity'))
    try:
        validated=service.model(variant).daemon.config
    except (DataError,OSError,ValueError,KeyError) as exc:
        st.error(str(exc)); st.stop()
    daemon_enabled=st.checkbox('Enable diversity control',True,key='daemon_enabled',disabled=method!='hybrid')
    use_validated=st.checkbox('Use validated diversity settings',True,key='use_validated',disabled=method!='hybrid')
    with st.form('recommendation_setup'):
        st.markdown('**Discovery and restrictions**')
        discovery=st.selectbox('Discover a genre',['None']+list(GENRES[1:]),key='discovery',
                               disabled=method not in ('hybrid','content'))
        influence=st.slider('Discovery influence',0.,.5,.25,.05,key='influence',
                            help='Influences the content profile. Historical preferences keep at least half of the blend.',
                            disabled=method not in ('hybrid','content'))
        banned_genres=st.multiselect('Genres to exclude',list(GENRES),key='banned_genres')
        observed=sorted(service.popularity.counts)
        banned_movies=st.multiselect('Movies to exclude',observed,key='banned_movies',
                                    format_func=lambda i:f'{service.movie_lookup[i].title} · {i}')
        k=st.selectbox('Recommendations per list',[10,5],key='list_size')
        with st.expander('Diversity settings'):
            threshold=st.slider('Minimum diversity',0.,1.,float(validated.threshold),.05,
                                key='threshold_'+variant,disabled=method!='hybrid' or use_validated)
            weight=st.slider('Relevance weight',0.,1.,float(validated.relevance_weight),.05,
                             key='weight_'+variant,disabled=method!='hybrid' or use_validated)
            st.caption('Custom settings are for demonstration; they do not change the saved evaluation settings.')
        submitted=st.form_submit_button('Generate recommendations',type='primary',width='stretch')
    st.divider()
    st.markdown('### Simulated viewing activity')
    session=controller.session(user)
    if st.button('Abandon a show',key='abandon',width='stretch'): controller.event(user,'abandon')
    if st.button('Complete a show',key='complete',width='stretch'): controller.event(user,'complete')
    if st.button('Reset this session',key='reset',width='stretch'): controller.event(user,'reset')

st.markdown('<div class="eyebrow">COMP495 · CONSTRAINED OBJECT HIERARCHIES</div>',unsafe_allow_html=True)
st.title('COH Movie Explorer')
st.markdown('<p class="intro">Follow the path from personal relevance to a more varied movie list.</p>',unsafe_allow_html=True)

if submitted:
    try:
        intent=DiscoveryIntent(discovery if discovery!='None' and method in ('hybrid','content') else None,influence)
        request=RecommendationRequest(user,method,variant,k,
            Restrictions(frozenset(banned_movies),frozenset(banned_genres)),intent,
            daemon_enabled if method=='hybrid' else False,
            None if use_validated else DaemonConfig(threshold,weight))
        controller.generate(request)
    except (DataError,OSError,ValueError,KeyError) as exc:
        st.error(str(exc))
        st.caption('The last generated result is preserved; this failed request did not serve a new list.')

with st.sidebar:
    session=controller.session(user)
    st.caption(f'Consecutive abandonments: {session.consecutive_abandons}')
    if session.exploration_pending:
        st.info('Exploration is ready for the next generated list.')
    st.caption('Activity is simulated and stays in this browser session. Generate explicitly to serve a new list.')

last=controller.last_results.get(user)
summary=st.columns(3)
summary[0].metric('Prior ratings',service.counts[user])
summary[1].metric('Positive ratings',service.positive_counts[user])
summary[2].metric('Recent lists',len(controller.session(user).served_diversities))
st.caption('MovieLens 100K · training history only · local demonstration · course start September 1, 2026')

def rows(result):
    return pd.DataFrame([{'#':r['rank'],'Movie':r['title'],'Genres':', '.join(r['genres']),
                          'Score':round(r['score'],4)} for r in result['recommendations']],
                        columns=['#','Movie','Genres','Score'])

def diversity_text(value): return 'Not measurable' if value is None else f'{value:.4f}'

tabs=st.tabs(['Recommendations','Why it changed','Session','Project status'])
with tabs[0]:
    if last is None:
        st.info('Choose a profile and generate recommendations to begin.')
        st.markdown('#### A comparison you can explain')
        st.write('See the relevance ranking beside the served list. Apply a genre restriction, choose a discovery intent, or simulate three abandonments to inspect how the result changes.')
    else:
        req=last['request']; served=last['served']; trace=served.get('daemon_trace')
        st.caption(f"Showing generation {last['generation_number']} · User {user} · {METHODS[req['method']]} · {VARIANTS[req['variant']]} · change controls and generate to apply them.")
        if served.get('fallback_reason'):
            st.warning('This profile cannot be personalized with the current model. A popularity fallback is shown with the same restrictions. Reason: '+served['fallback_reason'].replace('_',' '))
        if last['context_trace']['applied']:
            st.info(f"Discovery intent: {req['intent']['genre']} · influence {req['intent']['strength']:.0%}. This is an explicit choice, not an inferred mood.")
        elif req['intent']['genre']:
            st.info('Discovery intent could not be applied: '+last['context_trace']['reason'].replace('_',' '))
        if served['status']!='ok': st.warning('There are too few eligible movies to fill the requested list.')
        left,right=st.columns(2,gap='large')
        for column,label,result,value in ((left,last['baseline_label'],last['baseline'],last['diversity_before']),
                                           (right,'Served recommendations',served,last['diversity_after'])):
            with column:
                st.subheader(label)
                st.caption('Genre diversity: '+diversity_text(value))
                st.dataframe(rows(result),hide_index=True,width='stretch',height=420,
                             column_config={'#':st.column_config.NumberColumn(width=35),
                                            'Movie':st.column_config.TextColumn(width=160),
                                            'Genres':st.column_config.TextColumn(width=150),
                                            'Score':st.column_config.NumberColumn(format='%.4f',width=80)})
        if trace:
            if trace['applied']:
                st.success(f"Diversity control applied · {len(trace['introduced_ids'])} movies introduced · one reranking pass.")
                if trace['goal_met'] is False: st.warning('The final list remains below the diversity target after one pass. All restrictions remain enforced.')
            elif trace['status']=='not_triggered': st.info('The original list already meets the active diversity checks. No reranking was needed.')
            elif trace['status']=='disabled': st.info('Diversity control is disabled. The served list preserves the hybrid ranking.')
        st.caption('Scores are ranking signals, not probabilities. Diversity compares genres inside one list.')
        st.download_button('Download this comparison',controller.export(user),file_name=f'COMP495_demo_user{user}.json',
                           mime='application/json',on_click='ignore',key='download_comparison')

with tabs[1]:
    st.subheader('A trace for each decision')
    if last is None: st.write('Generate a comparison to inspect its explanation.')
    else:
        trace=last['served'].get('daemon_trace')
        if trace:
            for reason in trace['trigger_reasons']: st.write('• '+REASONS.get(reason,reason))
            st.write('Termination: '+trace['termination_reason'].replace('_',' '))
            if trace['selection_steps']:
                st.dataframe(pd.DataFrame(trace['selection_steps']),hide_index=True,width='stretch')
        st.markdown('**Eligibility exclusions**')
        st.json(last['served']['excluded_counts'])
        with st.expander('Full comparison and reproducibility details'):
            st.json(json.loads(controller.export(user)))
with tabs[2]:
    state=controller.session(user)
    st.subheader(f'Simulated session for user {user}')
    st.write(f'{state.consecutive_abandons} consecutive abandonments · '+('exploration pending' if state.exploration_pending else 'no exploration pending'))
    st.write('Recent served-list diversity:',[diversity_text(v) for v in state.served_diversities])
    rolling=state.rolling_diversity()
    st.caption('Five-list average: '+diversity_text(rolling))
    st.write('Three consecutive abandonments request exploration for one generated list. Completing a show clears that sequence. Reset clears the session and its last comparison. Editing controls, reading tabs, and downloading do not serve another list.')
with tabs[3]:
    st.subheader('A demonstrable academic prototype')
    st.write('Data loading, individual recommenders, hybrid scoring, diversity monitoring, simulated session events, and this local interface are integrated.')
    st.write('Validation results are development evidence. The archived final evaluation and reproduction results are documented with the project. This interface uses earlier demonstration models.')
    st.caption('Final test labels are not loaded by this interface. No online participant study is claimed.')
