import React, {useState, useEffect, useRef} from 'react'
import {createRoot} from 'react-dom/client'
import {Download, Database, ChartNoAxesCombined, SlidersHorizontal, Layers, Camera, ChartBar, Github, Scale} from 'lucide-react'
import {paint, paintStrategy} from './chart.js'
import './style.css'

const pct=x=>x.toFixed(2)+'%'
const cash=x=>'$'+(x/1e6).toFixed(2)+'M'
const fmt=x=>x.toLocaleString('en-US')
const fixed=x=>x.toFixed(4)
const demo=import.meta.env.MODE==='demo'
const algos=['XGBoost with pricing','Logistic regression']

function Chart({model,decile,setDecile}){
  const ref=useRef()
  useEffect(()=>{
    const watcher=new ResizeObserver(()=>paint(ref,model,decile))
    watcher.observe(ref.current)
    paint(ref,model,decile)
    return ()=>watcher.disconnect()
  },[model,decile])
  const values=['Decile '+(decile+1), ...model.rows[decile].slice(1,4).map(pct)]
  return <section className="card chart">
    <h2>Charge-offs by risk decile</h2>
    <p className="muted">Decile 1 has the lowest predicted risk. Select a decile to compare rates.</p>
    <div className="legend">{['Observed','Original','Calibrated'].map(t=><span key={t}><i/>{t}</span>)}</div>
    <div className="plot"><canvas ref={ref} aria-label="Charge-off rate by risk decile. Data appears in the table below."/>
      <div className="hit" style={{left:39,right:16}}>
        {model.rows.map((r,i)=><button aria-pressed={decile===i} aria-label={'Inspect decile '+(i+1)}
          style={{flex:i===0||i===9?0.5:1}} key={i} onFocus={()=>setDecile(i)}
          onMouseEnter={()=>setDecile(i)} onClick={()=>setDecile(i)}/>)}
      </div></div>
    <div className="readout">{['Selected','Observed','Original','Calibrated'].map((t,i)=>
      <div key={t}><small>{t}</small><strong>{values[i]}</strong></div>)}</div>
  </section>
}

function exportReport(m,lgd){
  const rows=m.rows.map(([volume,a,o,c,l,k,n],i)=>[m.model,i+1,n,volume,...[a,o,c].map(fixed),lgd,(l*lgd/60).toFixed(2),(k*lgd/60).toFixed(2)].join(','))
  const header='model,decile,loans,volume_usd,observed_pct,original_pct,calibrated_pct,lgd_pct,original_scenario_usd,calibrated_scenario_usd'
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([[header,...rows].join('\r\n')],{type:'text/csv'}))
  a.download=m.model+'-2014-lgd-'+lgd+'.csv'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}

function Portfolio({data}){
  const [index,choose]=useState(0), [lgd,setLGD]=useState(60), [decile,setDecile]=useState(9)
  const m=data.models[index]
  const cards=[['Loan volume','$'+(data.volume/1e9).toFixed(3)+'B',fmt(data.n)+' issued loans'],
    ['Charge-off rate',pct(data.charged*100/data.n),fmt(data.charged)+' charged off'],
    ['ROC-AUC',fixed(m.auc),algos[index]],['Top vs bottom decile',(m.rows[9][1]/m.rows[0][1]).toFixed(2)+'×','Observed rate ratio']]
  return <>
    <div className="row heading"><div><h1>Portfolio overview</h1><p className="muted">LendingClub · 2014 test cohort · 36-month loans</p></div>
      <div className="switch">{data.models.map((model,i)=><button key={i} aria-pressed={index===i} onClick={()=>choose(i)}>{model.model}</button>)}</div></div>
    <div className="card kpis">{cards.map(([label,value,note])=><div key={label}><span>{label}</span><strong>{value}</strong><small>{note}</small></div>)}</div>
    <div className="mid">
      <Chart model={m} decile={decile} setDecile={setDecile}/>
      <section className="card scenario">
        <div><div className="row"><h2>Loss scenario</h2><button onClick={()=>setLGD(60)}>Reset</button></div><p>Estimated across the full portfolio</p></div>
        <div className="slider"><div className="row"><label htmlFor="lgd">Loss given default</label><output>{lgd}%</output></div>
          <input type="range" id="lgd" value={lgd} onChange={e=>setLGD(+e.target.value)} min="0" max="100"/><div className="row"><small>0%</small><small>100%</small></div></div>
        {m.loss.map((amt,i)=><div key={i} className={i?'secondary':''}><small>{i?'Calibrated':'Original'} probabilities</small><b className="cash">{cash(amt*lgd/60)}</b>
          <div className="track"><i style={{width:(amt*lgd/60/3e6)+'%'}}/></div></div>)}
        <p className="hint">Hypothetical loss using original principal as the exposure proxy. LGD is an assumption.</p>
      </section>
    </div>
    <section className="card"><div className="row"><div><h2>Decile breakdown</h2><p className="muted description">{m.model} model · Scenario losses at {lgd}% LGD · USD millions</p></div>
      <button className="export" onClick={()=>exportReport(m,lgd)}><Download size={15}/>Export CSV</button></div>
      <div className="scroll"><table><thead><tr>{['Risk decile','Loans','Loan volume','Observed','Original','Calibrated','Original loss','Calibrated loss'].map(s=><th key={s}>{s}</th>)}</tr></thead>
        <tbody>{m.rows.map((r,i)=><tr key={i} className={decile===i?'chosen':''}><td>{i+1}{!i?' · Lowest':i===9?' · Highest':''}</td><td>{fmt(r[6])}</td><td>{cash(r[0])}</td>
          {r.slice(1,4).map((v,k)=><td key={k}>{pct(v)}</td>)}{r.slice(4,6).map((v,k)=><td key={k}>{cash(v*lgd/60)}</td>)}</tr>)}</tbody></table></div>
    </section></>
}

function Comparison({data}){
  const rows=[['Subgrade benchmark', ...data.benchmark]]
  for(const m of [...data.models].reverse()) for(const i of [0,1])
    rows.push([m.model+(i?' · calibrated':' · original'),m.auc,m.gini,m.ks,m.ap,m.brier[i],m.pred[i]])
  const rate=data.charged/data.n
  return <div className="compare">
    <div className="heading"><h1>Model comparison</h1><p className="muted">2014 out-of-time test · {fmt(data.n)} loans · Observed charge-off rate of {pct(rate*100)}</p></div>
    <div className="card"><h2>Discrimination and probability error</h2><p className="muted">Higher ROC-AUC, Gini, KS and average precision indicate better ranking. Lower Brier scores indicate smaller probability errors.</p>
      <div className="scroll"><table><thead><tr>{['Model','ROC-AUC','Gini','KS','Avg. precision','Brier score','Predicted rate'].map(t=><th key={t}>{t}</th>)}</tr></thead>
      <tbody>{rows.map(([name,...s])=><tr key={name}><td>{name}</td>{s.slice(0,5).map((v,i)=><td key={i}>{fixed(v)}</td>)}<td>{pct(s[5]*100)}</td></tr>)}</tbody></table></div></div>
    <div className="pair"><div className="card"><h2>Average predicted risk</h2><div className="bars">
      {[['Observed',rate],...rows.slice(1).map(s=>[s[0],s[6]])].map(([l,v],i)=><div key={l} className={i&&i%2===0?'cal':''}><div className="row"><span>{l}</span><b>{pct(v*100)}</b></div>
        <div className="track"><i style={{width:Math.min(100,v*500)+'%',background:i?'':'#03856e'}}/></div></div>)}</div></div>
      <div className="card stack"><h2>How to read the comparison</h2><p>The independent logistic regression model uses borrower and loan characteristics. The enhanced XGBoost model also uses the assigned interest rate, so it can only be evaluated after pricing.</p>
        <p>The benchmark assigns each subgrade its historical charge-off rate from 2011–2012.</p><p>The calibrators adjusted the probability scale using 2013 outcomes. Each positive slope preserved the risk ordering. A smaller gap between the portfolio averages alone cannot establish accurate individual probabilities.</p></div></div>
  </div>
}

const fields=[
 ['loan_amnt','Loan amount ($)',10000,1000,35000],['annual_inc','Annual income ($)',58000,1],['fico_range_low','FICO lower bound',710,660,845,5],
 ['int_rate','Interest rate (%)',12.69,.01,100,.01],['dti','Debt-to-income (%)',15,0,100,.01],['revol_util','Revolving utilization (%)',42,0,null,.01],
 ['revol_bal','Revolving balance ($)',6000,0],['open_acc','Open accounts',10,0],['total_acc','Total accounts',22,0],
 ['inq_last_6mths','Inquiries in 6 months',1,0],['delinq_2yrs','Delinquencies in 2 years',0,0],['pub_rec','Public records',0,0],
 ['emp_length','Employment length','5 years'],['home_ownership','Home ownership','RENT'],['purpose','Loan purpose','credit_card']
]

function Simulator({data}){
  const [scores,setScores]=useState(null),[busy,setBusy]=useState(false),[error,setError]=useState('')
  async function submit(e){
    e.preventDefault()
    const form=new FormData(e.currentTarget)
    const payload=Object.fromEntries(fields.map(([key])=>[key,data.categories[key]?form.get(key):Number(form.get(key))]))
    setBusy(true);setError('')
    try{
      const r=await fetch('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})
      const v=await r.json()
      if(!r.ok)throw Error(v.detail?.[0]?.msg||v.detail||'Check input values.')
      setScores(v)
    }catch(err){setError(err.message)}finally{setBusy(false)}
  }
  return <><div className="heading"><h1>Scenario simulator</h1><p className="muted">Explore a hypothetical 36-month loan. Use fictional examples only.</p></div>
    {data.mode==='snapshot'?<div className="card stack"><h2>Connect your saved models</h2><p>This snapshot contains portfolio summaries. Start the app in local model mode to simulate individual examples.</p><p>Stop the server with Control + C, then run the following command in your project folder.</p><pre>python risk_app/run.py --live</pre><p>Refresh this page after startup. The app reads the DuckDB database and two trusted joblib files on your Mac.</p></div>:
    <div className="mid"><form className="card" onSubmit={submit} onChange={()=>{setScores(null);setError('')}} onReset={()=>{setScores(null);setError('')}}>
      <fieldset disabled={busy} style={{border:0,padding:0,margin:0,minWidth:0}}>
      <div className="fields">{fields.map(([key,label,start,min,max,step])=><label key={key}>{label}
        {data.categories[key]?<select name={key} defaultValue={start}>{data.categories[key].map(v=><option key={v} value={v}>{v.replaceAll('_',' ')}</option>)}</select>:
        <input name={key} type="number" required min={min} max={max??undefined} step={step||1} defaultValue={start}/>}</label>)}</div>
      <div className="formfoot">{error&&<p role="alert" className="error">{error}</p>}<div className="row"><button className="export" type="reset">Reset example</button><button className="btn" type="submit">{busy?'Calculating…':'Compare predictions'}</button></div></div></fieldset>
    </form><div className="card stack" aria-live="polite"><h2>Lifetime charge-off risk</h2>
      {scores?['Independent','Enhanced'].map(name=><div key={name}><h3>{name}</h3><div className="row"><small>Original</small><b>{pct(scores[name][0]*100)}</b></div><div className="row"><small>Calibrated</small><b>{pct(scores[name][1]*100)}</b></div></div>):<p>Run the example to see both models’ estimates.</p>}
      <p className="muted">Try changing only the interest rate. Only the enhanced model uses this input. The results describe associations in historical data and cannot establish a causal effect.</p>
      <p className="muted">For demonstration only. The models were trained on historical accepted loans. Predictions outside this population may be unreliable.</p></div></div>}</>
}

function Drivers({data}){
  const [index,choose]=useState(0)
  const ordered=data.importance.filter(row=>row[index+1]!==null)
    .sort((a,b)=>b[index+1]-a[index+1])
  const [first,second]=ordered
  const top=Math.max(...ordered.map(row=>row[index+1]))
  return <div className="compare">
    <div className="row heading">
      <div><h1>Risk drivers</h1><p className="muted">2013 validation sample · 10,000 loans · Five shuffles per feature</p></div>
      <div className="switch">{data.models.map((model,i)=>
        <button key={i} aria-pressed={index===i} onClick={()=>choose(i)}>{model.model}</button>)}</div>
    </div>
    <div className="mid">
      <section className="card">
        <h2>Mean decrease in ROC-AUC</h2>
        <p className="muted">The longer the bar, the more the model relied on that information to rank loans.</p>
        <div className="bars">{ordered.map(row=>{
          const value=row[index+1]
          return <div key={row[0]} className="driver">
            <div className="row"><span>{row[0]}</span><b>{fixed(value)}</b></div>
            <div className="track" aria-hidden="true"><i style={{width:Math.max(0,value)/top*100+'%'}}/></div>
          </div>
        })}</div>
      </section>
      <aside className="card stack">
        <div><h2>{first[0]} leads</h2>
          <p>Shuffling {first[0].toLowerCase()} lowered ROC-AUC by {fixed(first[index+1])} on average, followed by {second[0].toLowerCase()} at {fixed(second[index+1])}. {index?'This model excludes the assigned interest rate, so it can score an application before pricing.':'Rates reflect the lender’s pricing decisions, so this model needs a quoted rate.'}</p>
        </div>
        <div><h2>How the test works</h2>
          <p>Each shuffle redistributes one input across loans, recalculates derived features and scores the same loans again. The other inputs stay in place.</p>
        </div>
        <p className="muted">A small negative value means ranking improved slightly after shuffling. This can happen by chance. Related inputs can share information, and these results do not establish causation.</p>
      </aside>
    </div>
  </div>
}

const STRATEGY_MODELS=[
  ['independent','Independent model','#125fbb','The independent logistic regression uses application data only, so it can decide before a loan is priced.'],
  ['scorecard','Points scorecard','#c16a1b','The points scorecard adds up eight binned characteristics. Every decision can be traced to the points behind it.'],
  ['benchmark','LendingClub grade','#6f8597','LendingClub’s own sub-grade, the reference any new model has to beat.'],
]

function Strategy({data}){
  const [model,setModel]=useState('independent'),[rate,setRate]=useState(80)
  const ref=useRef()
  useEffect(()=>{
    const draw=()=>paintStrategy(ref,data.strategy,STRATEGY_MODELS,model,rate)
    const watcher=new ResizeObserver(draw)
    watcher.observe(ref.current)
    draw()
    return ()=>watcher.disconnect()
  },[data,model,rate])
  const rows=data.strategy[model]
  const at=r=>rows.find(row=>Math.round(row[0]*100)===r)
  const [,badRate,avoided,declined,netReturn]=at(rate), all=at(100)
  const stats=[['Bad rate of approved loans',pct(badRate*100),pct(all[1]*100)+' if every loan is approved'],
    ['Charge-offs avoided',pct(avoided*100),'Share of all charged-off loans declined'],
    ['Good loans declined',pct(declined*100),'Share of fully paid loans turned away'],
    ['Realized net return',pct(netReturn*100),pct(all[4]*100)+' if every loan is approved']]
  return <>
    <div className="row heading"><div><h1>Approval strategy</h1><p className="muted">What if the riskiest 2014 applications had been declined? · {fmt(data.n)} loans</p></div>
      <div className="switch">{STRATEGY_MODELS.map(([key,name])=><button key={key} aria-pressed={model===key} onClick={()=>setModel(key)}>{name}</button>)}</div></div>
    <div className="mid">
      <section className="card chart"><h2>Bad rate of the approved book</h2>
        <p className="muted">Loans are approved safest first. A lower line separates risk better.</p>
        <div className="legend models">{STRATEGY_MODELS.map(([key,name,color])=><span key={key}><i style={{borderColor:color}}/>{name}</span>)}</div>
        <div className="plot tall"><canvas ref={ref} aria-label="Charge-off rate of approved loans at each approval rate, by model. Values appear beside the chart."/></div>
      </section>
      <section className="card scenario">
        <div><h2>Cut-off</h2><p>Decline every loan riskier than the cut-off</p></div>
        <div className="slider"><div className="row"><label htmlFor="approval">Approve the safest</label><output>{rate}%</output></div>
          <input type="range" id="approval" value={rate} onChange={e=>setRate(+e.target.value)} min="50" max="100"/>
          <div className="row"><small>50%</small><small>100%</small></div></div>
        <p>{fmt(Math.round(data.n*rate/100))} of {fmt(data.n)} loans approved</p>
        <div className="stats">{stats.map(([name,value,note])=><div key={name} className="stat"><small>{name}</small><b>{value}</b><small>{note}</small></div>)}</div>
      </section>
    </div>
    <section className="card stack"><h2>How to read this</h2>
      <p>{STRATEGY_MODELS.find(m=>m[0]===model)[3]}</p>
      <p>Every loan here was in fact approved, so declines are counterfactual and judged on outcomes that are now known. Realized net return is cash collected less principal funded, before servicing fees, funding costs and the time value of money.</p>
      <p className="muted">Declining risky loans cuts losses, but those borrowers also paid higher interest. Risk-based pricing covered much of their extra risk, so the return on the approved book improves only modestly while total profit falls with volume.</p>
    </section>
  </>
}

const VIEWS=[
  {name:'Portfolio',icon:Layers},
  {name:'Model comparison',icon:ChartNoAxesCombined,view:data=><Comparison data={data}/>},
  {name:'Approval strategy',icon:Scale,ready:data=>Boolean(data.strategy),view:data=><Strategy data={data}/>},
  {name:'Risk drivers',icon:ChartBar,ready:data=>Boolean(data.importance),view:data=><Drivers data={data}/>},
  {name:'Simulator',icon:SlidersHorizontal,ready:()=>!demo,view:data=><Simulator data={data}/>},
]

function App(){
 const [data,setData]=useState(demo?__SNAPSHOT__:null),[err,setErr]=useState(''),[tab,setTab]=useState(0)
 useEffect(()=>{
   if(demo)return
   fetch('/api/portfolio').then(r=>{if(!r.ok)throw Error('Portfolio request failed');return r.json()}).then(setData).catch(e=>setErr(e.message))},[])
 if(!data)return <main className="wrap"><div className="heading"><h1>Credit Risk Explorer</h1><p>{err||'Loading portfolio…'}</p>{err&&<button className="btn" onClick={()=>location.reload()}>Retry</button>}</div></main>
 const views=VIEWS.filter(v=>!v.ready||v.ready(data))
 return <><header><div className="wrap"><div className="nav"><div className="brand"><span aria-hidden className="logo"><b/><b/><b/></span>Credit Risk Explorer</div>
   <nav className="tabs">{views.map(({name,icon:Icon},i)=><button key={name} onClick={()=>setTab(i)} aria-pressed={tab===i}><Icon size={16}/>{name}</button>)}</nav>
   <div className="navEnd">{demo?
     <a className="status" href="https://github.com/Onkar627/Credit-Risk-Modeling" target="_blank" rel="noopener noreferrer"><Github size={16}/>GitHub</a>:
     <span className="status">{data.mode==='live'?<><Database size={16}/>Local models</>:<><Camera size={16}/>Snapshot</>}</span>}</div></div></div></header>
   <main className="wrap"><section hidden={tab!==0}><Portfolio data={data}/></section>
   {tab>0&&views[tab].view(data)}
   <footer><details><summary>Data, method and limitations</summary>
    <p>{data.mode==='live'?'This report was calculated at startup from your local DuckDB database and saved models. Restart the server to refresh.':'This report uses rounded aggregate results for the 2014 test cohort, generated by the project pipeline. Decile losses can differ slightly from the full portfolio total due to rounding.'}</p>
    <p>Models were trained using 2011–2012 loans and selected and calibrated using 2013 outcomes. Some loan outcomes became known later, so this is a retrospective comparison. The target is lifetime charge-off on accepted loans.</p>
    <p>Deciles rank each model’s original predictions from lowest to highest. Switching models can change group membership. Scenario losses sum loan amount × predicted probability × assumed loss given default. A lower estimate does not demonstrate realized savings.</p>
    </details><div className="foot">Onkar Mahapatra · Historical LendingClub analysis · USD · Research use only</div></footer>
   </main></>
}
createRoot(document.getElementById('root')).render(<App/>)
