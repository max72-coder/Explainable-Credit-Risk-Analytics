"""Educational credit-risk analysis. Run: python analysis.py."""
from pathlib import Path
import argparse, json, sqlite3, urllib.request, hashlib, html
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score, recall_score, f1_score, accuracy_score, confusion_matrix, brier_score_loss, roc_curve, precision_recall_curve)
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
URL = 'https://archive.ics.uci.edu/static/public/350/data.csv'
SEED = 42
PAY = ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']
BILL = [f'BILL_AMT{i}' for i in range(1,7)]
PMT = [f'PAY_AMT{i}' for i in range(1,7)]
RAW = ['LIMIT_BAL','SEX','EDUCATION','MARRIAGE','AGE'] + PAY + BILL + PMT
DEMO = ['SEX','EDUCATION','MARRIAGE','AGE']
FIN = [x for x in RAW if x not in DEMO]
RENAME = {f'X{i+1}':name for i,name in enumerate(RAW)}
RENAME['Y'] = 'default_flag'
RENAME.update({'default.payment.next.month':'default_flag','default payment next month':'default_flag'})


def load_data(path, smoke=False):
    if not path.exists():
        if smoke: raise FileNotFoundError(path)
        if path.suffix.lower() != '.csv': raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.download')
        print('Downloading original UCI CSV ...', flush=True)
        try:
            with urllib.request.urlopen(URL, timeout=60) as src, tmp.open('wb') as f:
                f.write(src.read())
            tmp.replace(path)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise SystemExit(f'Download failed: {e}\nOpen {URL} in your browser, save it as {path}, then run python analysis.py again.')
    df = pd.read_excel(path, header=1) if path.suffix.lower()=='.xls' else pd.read_csv(path)
    df = df.rename(columns=RENAME)
    cols = ['ID'] + RAW + ['default_flag']
    if not set(cols).issubset(df.columns): raise ValueError(f'Missing columns: {set(cols)-set(df.columns)}')
    df = df[cols].apply(pd.to_numeric, errors='raise')
    assert not df.isna().any().any(), 'Unexpected missing values'
    assert np.isfinite(df.to_numpy()).all(), 'Nonfinite values'
    assert df.ID.is_unique and df.default_flag.isin([0,1]).all()
    assert (df.LIMIT_BAL>0).all() and (df[PMT]>=0).all().all()
    if not smoke:
        assert len(df)==30000 and df.default_flag.sum()==6636, 'Unexpected dataset size or default count; use the original UCI file.'
    return df


def features(df):
    # All values are known before the next-month target; demographics and ID excluded.
    x = df[FIN].copy()
    x['late_months_6m'] = (df[PAY]>0).sum(axis=1)
    x['max_delay_6m'] = df[PAY].clip(lower=0).max(axis=1)
    x['mean_bill_to_limit'] = df[BILL].clip(lower=0).mean(axis=1)/df.LIMIT_BAL
    x['latest_bill_to_limit'] = df.BILL_AMT1.clip(lower=0)/df.LIMIT_BAL
    x['total_payment_to_limit'] = df[PMT].sum(axis=1)/df.LIMIT_BAL
    x['zero_payment_months'] = (df[PMT]==0).sum(axis=1)
    return x


def metric(name,y,p,t):
    pred = (p>=t).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(model=name,threshold=float(t),roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),brier=brier_score_loss(y,p),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def choose_threshold(y,p):
    # Tune on validation only; no business loss assumptions.
    grid=np.linspace(.05,.95,91)
    return float(max(grid,key=lambda t:f1_score(y,p>=t,zero_division=0)))


def group_summary(df, key):
    g=df.groupby(key,observed=True).agg(records=('default_flag','size'),defaults=('default_flag','sum'),mean_score=('risk_score','mean')).reset_index()
    g['observed_default_rate']=g.defaults/g.records
    return g


def audit_groups(test,t):
    rows=[]
    a=test.copy(); a['age_band']=pd.cut(a.AGE, [0,29,44,59,120], labels=['18-29','30-44','45-59','60+'])
    for field in ['SEX','age_band']:
        for value, g in a.groupby(field,observed=True):
            m=metric('selected',g.default_flag,g.risk_score,t) if g.default_flag.nunique()==2 else None
            rows.append(dict(group_field=field,group=str(value),records=len(g),observed_default_rate=g.default_flag.mean(),flag_rate=(g.risk_score>=t).mean(),recall=m['recall'] if m else np.nan,false_positive_rate=m['fp']/(m['fp']+m['tn']) if m else np.nan))
    return pd.DataFrame(rows)


def save_dashboard(out, metrics, segments, importance, curves, cal, groups, delay, selected, count, rate, threshold, smoke):
    fig=make_subplots(rows=3,cols=2,subplot_titles=('ROC curves (test)','Precision-recall curves (test)','Risk groups: observed default rate','Model reliance: permutation importance','Latest recorded repayment delay (all records)','Calibration (test)'),vertical_spacing=.12,horizontal_spacing=.13)
    palette=['#166a8f','#d57531']
    for i,(name,(fpr,tpr,rec,prec)) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=fpr,y=tpr,name=name,line=dict(color=palette[i])),row=1,col=1)
        fig.add_trace(go.Scatter(x=rec,y=prec,name=name,showlegend=False,line=dict(color=palette[i])),row=1,col=2)
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],line=dict(dash='dash',color='#9ca3af'),showlegend=False),row=1,col=1)
    fig.add_trace(go.Scatter(x=[0,1],y=[rate,rate],line=dict(dash='dash',color='#9ca3af'),showlegend=False),row=1,col=2)
    fig.add_trace(go.Bar(x=segments.risk_group.astype(str),y=segments.observed_default_rate*100,marker_color='#166a8f',customdata=segments.records,hovertemplate='%{x}: %{y:.1f}%<br>n=%{customdata}<extra></extra>',showlegend=False),row=2,col=1)
    top=importance.head(9).iloc[::-1]
    fig.add_trace(go.Bar(x=top.auc_decrease,y=top.feature,orientation='h',marker_color='#d57531',showlegend=False),row=2,col=2)
    fig.add_trace(go.Bar(x=delay.delay_group.astype(str),y=delay.observed_default_rate*100,customdata=delay.records,marker_color='#166a8f',showlegend=False),row=3,col=1)
    fig.add_trace(go.Scatter(x=cal.mean_prediction,y=cal.observed_fraction,mode='lines+markers',name='Selected model',showlegend=False,line=dict(color='#166a8f')),row=3,col=2)
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],line=dict(dash='dash',color='#9ca3af'),showlegend=False),row=3,col=2)
    fig.update_xaxes(title_text='False positive rate',row=1,col=1);fig.update_yaxes(title_text='True positive rate',row=1,col=1)
    fig.update_xaxes(title_text='Recall',row=1,col=2);fig.update_yaxes(title_text='Precision',row=1,col=2)
    fig.update_yaxes(title_text='Observed default (%)',row=2,col=1);fig.update_xaxes(title_text='Decrease in ROC-AUC',row=2,col=2)
    fig.update_yaxes(title_text='Observed default (%)',row=3,col=1);fig.update_xaxes(title_text='Mean score',row=3,col=2);fig.update_yaxes(title_text='Observed fraction',row=3,col=2)
    fig.update_layout(template='plotly_white',height=1060,margin=dict(l=130,r=40,t=65,b=60),legend=dict(orientation='h',y=1.08),font=dict(family='Arial',size=12))
    chart=fig.to_html(full_html=False,include_plotlyjs=True,config={'displaylogo':False,'responsive':True})
    best=metrics.loc[metrics.model==selected].iloc[0]
    cards=[('Customer records',f'{count:,}'),('Observed default rate',f'{rate:.2%}'),('Test ROC-AUC',f'{best.roc_auc:.3f}'),('Test recall',f'{best.recall:.1%}')]
    cards_html=''.join(f'<div class="card"><small>{k}</small><strong>{v}</strong></div>' for k,v in cards)
    banner='SYNTHETIC SOFTWARE TEST ONLY - NOT UCI RESULTS' if smoke else 'Historical UCI data | Taiwan, 2005 | Educational case study'
    body=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Credit Risk Intelligence</title><style>body{{margin:0;background:#f1f5f9;color:#15263a;font:15px Arial,sans-serif}}main{{max-width:1250px;margin:auto;padding:28px}}header{{background:#14354a;color:white;padding:26px;border-radius:12px}}h1{{margin:0 0 9px}}h2{{margin-top:28px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:18px 0}}.card,section{{background:white;padding:18px;border-radius:10px}}strong{{display:block;font-size:28px;margin-top:8px;color:#166a8f}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:9px;border-bottom:1px solid #ddd;text-align:right}}td:first-child,th:first-child{{text-align:left}}.scroll{{overflow:auto}}p{{line-height:1.5}}a{{color:#166a8f}}</style></head><body><main><header><h1>Credit Risk Intelligence</h1>{banner}</header><div class="cards">{cards_html}</div><section>{chart}</section><h2>Model evaluation</h2><section><p>Selected on validation ROC-AUC: <b>{html.escape(selected)}</b>. Threshold {threshold:.2f} selected on validation F1, not the test set. A constant-score prevalence baseline is included.</p><div class="scroll">{metrics[['model','threshold','roc_auc','average_precision','brier','accuracy','precision','recall','f1','tn','fp','fn','tp']].round(4).to_html(index=False,border=0)}</div></section><h2>Portfolio segmentation</h2><section><p>Risk groups use validation-score tertiles; these are relative groups, not lending decisions. The counts below are held-out records.</p>{segments.round(4).to_html(index=False,border=0)}</section><h2>Subgroup audit</h2><section><p>Demographics were excluded from model training and used only for descriptive auditing. Differences do not establish discrimination or fairness; proxies and sampling bias may remain.</p><div class="scroll">{groups.round(4).to_html(index=False,border=0)}</div></section><h2>Limitations and next steps</h2><section><p>Single historical cohort, one-month outcome, random split (not out-of-time validation). Scores are not guaranteed calibrated probabilities; calibration and threshold tradeoffs must be re-evaluated on representative current data. Permutation importance measures model reliance, not causation; correlated features can mask importance. This educational model must not be used to approve, deny or price credit.</p><p>Source: Yeh, I. (2009), UCI Default of Credit Card Clients, <a href="https://doi.org/10.24432/C55S3H">DOI 10.24432/C55S3H</a>, CC BY 4.0. Columns renamed and financial features derived.</p></section></main></body></html>'''
    (out/'dashboard.html').write_text(body,encoding='utf-8')


def save_preview(out, metrics, segments, importance, curves, selected, count, rate, smoke):
    # Static image for GitHub README; generated from the same run as the HTML dashboard.
    fig,ax=plt.subplots(2,2,figsize=(12,7.8),facecolor='#f2f5f8')
    fig.subplots_adjust(left=.11,right=.96,top=.77,bottom=.10,hspace=.52,wspace=.39)
    subtitle='SYNTHETIC SOFTWARE TEST ONLY - NOT UCI RESULTS' if smoke else 'UCI Taiwan credit-card cohort | 2005 | Educational research'
    fig.text(.06,.94,'CREDIT RISK INTELLIGENCE',fontsize=22,fontweight='bold',color='#14354a')
    fig.text(.06,.897,subtitle,fontsize=11,color='#42566b')
    best=metrics.loc[metrics.model==selected].iloc[0]
    for x,label,value in zip([.06,.30,.54,.78],['Records','Observed default','Test ROC-AUC','Test recall'],[f'{count:,}',f'{rate:.2%}',f'{best.roc_auc:.3f}',f'{best.recall:.1%}']):
        fig.text(x,.852,label,fontsize=10,color='#42566b');fig.text(x,.812,value,fontsize=17,fontweight='bold',color='#166a8f')
    for a in ax.ravel():
        a.set_facecolor('white');a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.18);a.set_axisbelow(True);a.tick_params(labelsize=9)
    for name,(fpr,tpr,rec,prec) in curves.items(): ax[0,0].plot(fpr,tpr,lw=2,label=name)
    ax[0,0].plot([0,1],[0,1],'--',color='gray',lw=1);ax[0,0].set(xlabel='False positive rate',ylabel='True positive rate',title='Test ROC curves');ax[0,0].legend(fontsize=8,loc='lower right')
    ax[0,1].bar(segments.risk_group.astype(str),segments.observed_default_rate*100,color=['#7cabc1','#166a8f','#d57531'][:len(segments)])
    ax[0,1].set(title='Held-out risk groups',ylabel='Observed default rate (%)')
    top=importance.head(6).iloc[::-1];ax[1,0].barh(top.feature,top.auc_decrease,color='#166a8f');ax[1,0].set(title='Validation permutation importance',xlabel='ROC-AUC decrease');ax[1,0].tick_params(axis='y',labelsize=7)
    comp=metrics[metrics.model!='Prevalence baseline'];x=np.arange(len(comp));w=.22
    for i,(k,c) in enumerate([('precision','#7cabc1'),('recall','#166a8f'),('f1','#d57531')]): ax[1,1].bar(x+(i-1)*w,comp[k],w,label=k,color=c)
    ax[1,1].set_xticks(x,comp.model,fontsize=8);ax[1,1].set_ylim(0,1);ax[1,1].set_title('Test classification metrics');ax[1,1].legend(fontsize=8,loc='upper right')
    fig.text(.06,.025,'Model and threshold selected on validation data. Relative score groups, not lending decisions.',fontsize=9,color='#42566b')
    fig.savefig(out/'dashboard_preview.png',dpi=160,bbox_inches='tight',facecolor=fig.get_facecolor());plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=ROOT/'data'/'uci_credit_default.csv');parser.add_argument('--output',type=Path,default=ROOT/'outputs');parser.add_argument('--smoke-test',action='store_true',help='Only for testing software with a separate synthetic fixture.');args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    df=load_data(args.data,args.smoke_test); X=features(df); y=df.default_flag
    assert not set(DEMO+['ID','default_flag']) & set(X.columns)
    trainval,test=train_test_split(df.index,test_size=.2,stratify=y,random_state=SEED)
    train,val=train_test_split(trainval,test_size=.25,stratify=y.loc[trainval],random_state=SEED)
    assert len(set(train)&set(val))==len(set(train)&set(test))==len(set(val)&set(test))==0
    models={'Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=SEED)), 'Random Forest':RandomForestClassifier(n_estimators=160,max_depth=9,min_samples_leaf=15,random_state=SEED,n_jobs=-1)}
    results=[]; curves={}; scores={}; vs={}; thresholds={}; validation=[]
    print(f'Records: {len(df):,} | observed default rate: {y.mean():.2%}\nTrain/validation/test: {len(train)}/{len(val)}/{len(test)}',flush=True)
    for name,model in models.items():
        print('Training '+name+' ...',flush=True)
        model.fit(X.loc[train],y.loc[train]); pv=model.predict_proba(X.loc[val])[:,1]; pt=model.predict_proba(X.loc[test])[:,1]
        t=choose_threshold(y.loc[val],pv); thresholds[name]=t; vs[name]=pv; scores[name]=pt
        validation.append(metric(name,y.loc[val],pv,t));results.append(metric(name,y.loc[test],pt,t))
        fpr,tpr,_=roc_curve(y.loc[test],pt); prec,rec,_=precision_recall_curve(y.loc[test],pt);curves[name]=(fpr,tpr,rec,prec)
    val_metrics=pd.DataFrame(validation);selected=val_metrics.sort_values('roc_auc',ascending=False).iloc[0].model
    base=np.repeat(y.loc[train].mean(),len(test)); results.insert(0,metric('Prevalence baseline',y.loc[test],base,.5));metrics=pd.DataFrame(results);t=thresholds[selected]
    test_df=df.loc[test,['ID','SEX','AGE','default_flag']].copy();test_df['risk_score']=scores[selected];test_df['flag_for_review']=(test_df.risk_score>=t).astype(int)
    cuts=np.quantile(vs[selected],[1/3,2/3]); assert cuts[0]<cuts[1], 'Risk grouping requires distinct score boundaries'
    test_df['risk_group']=pd.cut(test_df.risk_score,[-np.inf,*cuts,np.inf],labels=['Lower','Middle','Higher'],include_lowest=True)
    segments=group_summary(test_df,'risk_group');groups=audit_groups(test_df,t)
    # Permutation importance on validation set so holdout is reserved for evaluation.
    print('Computing model explainability ...',flush=True)
    imp=permutation_importance(models[selected],X.loc[val],y.loc[val],scoring='roc_auc',n_repeats=3,random_state=SEED,n_jobs=1)
    importance=pd.DataFrame({'feature':X.columns,'auc_decrease':imp.importances_mean,'std':imp.importances_std}).sort_values('auc_decrease',ascending=False)
    coeff=pd.DataFrame({'feature':X.columns,'standardized_log_odds_coefficient':models['Logistic Regression'].named_steps['logisticregression'].coef_[0]})
    coeff=coeff.sort_values('standardized_log_odds_coefficient',key=abs,ascending=False)
    frac,mean=calibration_curve(y.loc[test],scores[selected],n_bins=10,strategy='quantile');cal=pd.DataFrame({'mean_prediction':mean,'observed_fraction':frac})
    all_records=df[['ID','LIMIT_BAL','PAY_0','default_flag']].copy();all_records['delay_group']=np.select([all_records.PAY_0<=0,all_records.PAY_0==1,all_records.PAY_0==2],['No positive delay code','1 month','2 months'],default='3+ months')
    # Raw codes -2 and 0 are not defined in UCI documentation; no positive delay is a literal grouping.
    delay=all_records.groupby('delay_group',sort=False).agg(records=('ID','size'),defaults=('default_flag','sum')).reset_index();delay['observed_default_rate']=delay.defaults/delay.records
    delay['delay_group']=pd.Categorical(delay.delay_group,['No positive delay code','1 month','2 months','3+ months'],ordered=True);delay=delay.sort_values('delay_group')
    summary={'software_smoke_test':args.smoke_test,'rows':len(df),'defaults':int(y.sum()),'default_rate':float(y.mean()),'train':len(train),'validation':len(val),'test':len(test),'financial_features':len(X.columns),'selected_model':selected,'validation_threshold':t,'risk_group_cuts':cuts.tolist(),'source_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'seed':SEED}
    exports={'model_metrics':metrics,'validation_metrics':val_metrics,'risk_segments':segments,'feature_importance':importance,'logistic_coefficients':coeff,'subgroup_audit':groups,'calibration':cal,'repayment_delay':delay,'test_predictions':test_df}
    for name,table in exports.items(): table.to_csv(out/f'{name}.csv',index=False)
    with sqlite3.connect(out/'credit_risk.sqlite') as conn:
        all_records.to_sql('customers',conn,if_exists='replace',index=False);test_df.to_sql('test_predictions',conn,if_exists='replace',index=False)
        for name in ['model_metrics','risk_segments','subgroup_audit','feature_importance']: exports[name].to_sql(name,conn,if_exists='replace',index=False)
        sql=ROOT/'queries.sql';queries=[q.strip() for q in sql.read_text().split(';') if q.strip()]
        for i,q in enumerate(queries,1): pd.read_sql_query(q,conn).to_csv(out/f'sql_query_{i}.csv',index=False)
        assert conn.execute('SELECT COUNT(*), SUM(default_flag) FROM customers').fetchone()==(len(df),int(y.sum()))
    assert len(test_df)==len(test) and test_df.ID.is_unique and test_df.risk_score.between(0,1).all()
    assert segments.records.sum()==len(test) and segments.defaults.sum()==y.loc[test].sum()
    assert (metrics[['tn','fp','fn','tp']].sum(axis=1)==len(test)).all()
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    save_dashboard(out,metrics,segments,importance,curves,cal,groups,delay,selected,len(df),float(y.mean()),t,args.smoke_test)
    save_preview(out,metrics,segments,importance,curves,selected,len(df),float(y.mean()),args.smoke_test)
    best=metrics.loc[metrics.model==selected].iloc[0]
    report=f'''# Executive research report\n\n{'SYNTHETIC SOFTWARE TEST ONLY - NOT UCI RESULTS' if args.smoke_test else 'Independent educational case study | UCI Taiwan credit-card dataset (2005).'}\n\n## Objective\nEvaluate next-month default-score ranking using historical financial behaviour, not make lending decisions.\n\n## Method\n{len(df):,} records; {len(X.columns)} financial features, including six engineered features. Demographic fields and ID excluded. Stratified 60/20/20 training, validation and test split with fixed seed. Model selected by validation ROC-AUC and threshold tuned for validation F1. No test-based threshold tuning.\n\n## Findings\n- Observed overall default rate: {y.mean():.2%}.\n- Selected model: {selected}; test ROC-AUC {best.roc_auc:.3f}, average precision {best.average_precision:.3f}, F1 {best.f1:.3f}, recall {best.recall:.2%}, precision {best.precision:.2%}, Brier score {best.brier:.3f}.\n- Validation-selected threshold: {t:.2f}; test false negatives {best.fn:.0f}, false positives {best.fp:.0f}.\n- Highest validation permutation importance: {importance.iloc[0].feature} (ROC-AUC decrease {importance.iloc[0].auc_decrease:.4f}); not a causal claim.\n- Test group observed default rates: {', '.join(f'{r.risk_group}: {r.observed_default_rate:.2%} (n={r.records})' for r in segments.itertuples())}.\n\n## Interpretation and limitations\nHistorical Taiwan cohort, not Bank of Baroda data; random split is not out-of-time validation. Scores may be miscalibrated. The flag is an analytical threshold, not a lending action. Demographic audit is descriptive and does not prove fairness. Credit limits and other variables can encode indirect demographic information. Repayment-status codes 0 and -2 are retained without assigning undocumented meanings. Feature importance is not causality. No capital, LGD, EAD or expected-loss model is claimed.\n\n## Source\nYeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H. CC BY 4.0. Raw data downloaded from {URL}; columns renamed and derived financial features added.\n'''
    (out/'executive_report.md').write_text(report,encoding='utf-8')
    print(metrics[['model','roc_auc','average_precision','precision','recall','f1','brier']].round(4).to_string(index=False))
    print('\nSelected by validation ROC-AUC:',selected,'| threshold:',round(t,2));print(segments.to_string(index=False));print('\nValidation passed: dataset, disjoint splits, SQL counts, test probabilities, group totals and confusion matrices.');print('Outputs:',out)

if __name__=='__main__': main()
