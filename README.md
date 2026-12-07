# Model-for-calculate-de-Heston-s-parameters
"""Pilot: same V6 likelihood, warm start, bounded evaluations, no overwrite."""
import argparse, io, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ncx2
from scipy.optimize import minimize
from numba import njit
DT=1/252
NAMES='mu kappa theta sigma rho v0'.split()
@njit(cache=True)
def forward(y,P,mean,var,w,grid):
    ii,jj=np.nonzero(P)
    m=np.empty(len(ii)); inv=np.empty(len(ii)); coef=np.empty(len(ii))
    for h in range(len(ii)):
        i,j=ii[h],jj[h]; m[h]=mean[i,j]; inv[h]=-.5/var[i,j]; coef[h]=P[i,j]/np.sqrt(2*np.pi*var[i,j])
    z=np.zeros(len(w)); ll=0.; path=np.empty(len(y))
    for t in range(len(y)):
        z[:]=0.
        for h in range(len(ii)):
            e=y[t]-m[h]; z[jj[h]]+=w[ii[h]]*coef[h]*np.exp(e*e*inv[h])
        total=z.sum()
        if total<=1e-290 or not np.isfinite(total): return -1e100,path
        ll+=np.log(total); w=z/total; path[t]=np.dot(w,grid)
    return ll,path

import os, json, hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed

def atomic(df,path):
    tmp=path.with_name(path.stem+'.tmp'+path.suffix)
    if path.suffix=='.xlsx': df.to_excel(tmp,index=False)
    else: df.to_csv(tmp,index=False)
    tmp.replace(path)

def model(y,iv,n):
    annual=max(np.var(y)*252,1e-5)
    grid=np.geomspace(max(annual*1e-5,1e-9),max(annual*100,4,iv*2),n)
    edges=np.r_[0,np.sqrt(grid[:-1]*grid[1:]),np.inf]
    a=grid[:,None]; b=grid[None,:]; I=DT*(a+b)/2
    bounds=np.array([[-3,3],[.03,400],[annual*.03,annual*20],[.03,10],[-.99,.99],[annual*.03,max(annual*20,iv*2)]])
    pos=np.array([False,True,True,True,False,True])
    def enc(p):
        q=np.array(p,float); q[pos]=np.log(q[pos]); return q
    lo=enc(bounds[:,0]); span=enc(bounds[:,1])-lo
    def encode(p): return np.clip((enc(p)-lo)/span,0,1)
    def decode(q):
        v=lo+span*q; v[pos]=np.exp(v[pos]); return v
    def evaluate(q):
        mu,k,theta,sigma,rho,v0=decode(q); c=sigma*sigma*(-np.expm1(-k*DT))/(4*k)
        C=ncx2.cdf(edges[None,:]/c,4*k*theta/sigma**2,(grid*np.exp(-k*DT)/c)[:,None]); P=np.maximum(np.diff(C,axis=1),0)
        if not np.isfinite(P).all(): raise ValueError('Transicion invalida')
        mean=mu*DT-I/2+rho/sigma*(b-a-k*theta*DT+k*I); var=(1-rho*rho)*I
        j=max(1,min(n-1,np.searchsorted(grid,v0))); w=np.zeros(n); f=np.clip((v0-grid[j-1])/(grid[j]-grid[j-1]),0,1); w[j-1]=1-f; w[j]=f
        ll,path=forward(y,P,mean,var,w,grid)
        if not np.isfinite(ll) or ll<=-1e90: raise ValueError('Verosimilitud invalida')
        return ll,path
    return encode,decode,evaluate

def worker(task):
    ticker,zipname,outname,cfg=task; out=Path(outname); dest=out/'Individuales'/f'{ticker}.csv'; partial=out/'Parciales'/f'{ticker}.csv'; t=time.monotonic()
    row={'Ticker':ticker}; calls=0
    try:
        with zipfile.ZipFile(zipname) as z:
            def read(suffix):
                matches=[x for x in z.namelist() if x.endswith('/'+ticker+suffix)]
                if len(matches)!=1: raise ValueError('Archivo no unico: '+ticker+suffix)
                return io.BytesIO(z.read(matches[0]))
            old=pd.read_csv(read('_resumen.csv')).iloc[0]; data=pd.read_excel(read('_filtrada.xlsx'))
        y=data.LogReturn.to_numpy(float); iv=float(old.IVVariance); p=old[NAMES].to_numpy(float)
        if len(y)!=int(old.Observations) or not np.isfinite(y).all() or not np.isfinite(p).all() or iv<=0: raise ValueError('Datos invalidos')
        row.update(Company=old.Company,Grupo=old.Grupo,Observations=len(y),Start=old.Start,End=old.End,DataFlags=old.DataFlags,Estado_V6=old.Estado,LL_V6=old.LogLikelihood,IVVariance=iv,StartLLSpread_V6=old.StartLLSpread)
        row.update({k+'_V6':v for k,v in zip(NAMES,p)})
        e,d,f=model(y,iv,200); ll200,_=f(e(p)); row['LL200']=ll200
        if abs(ll200-old.LogLikelihood)>1e-5: raise ValueError('No reproduce V6')
        e,d,f=model(y,iv,400); x=e(p); ll,path=f(x); best=[ll,x.copy(),path]; row['LL400_inicial']=ll
        delta=abs(ll-ll200)/len(y); row['Delta200_400_por_obs']=delta
        refine=not bool(old.ValidatedCandidate) or old.StartLLSpread>1 or delta>cfg['tol']
        status='Sin refinamiento'; converged=False; clock=time.monotonic()
        if partial.exists():
            prev=pd.read_csv(partial).iloc[0]; q=e(prev[NAMES].to_numpy(float)); value,pp=f(q)
            if value>best[0]: best=[value,q,pp]
        def checkpoint():
            atomic(pd.DataFrame([dict(zip(NAMES,d(best[1])))|{'LogLikelihood':best[0]}]),partial)
        def objective(q):
            nonlocal calls
            if calls>=cfg['maxeval'] or time.monotonic()-clock>=cfg['minutes']*60: raise TimeoutError('Presupuesto alcanzado')
            value,pp=f(q); calls+=1
            if value>best[0]: best[:]=[value,q.copy(),pp]; checkpoint()
            return -value/len(y)
        if refine:
            checkpoint()
            try:
                r=minimize(objective,best[1].copy(),method='L-BFGS-B',bounds=[(0,1)]*6,options={'maxiter':100,'eps':1e-6,'ftol':1e-12,'gtol':1e-7,'maxls':20}); status=str(r.message); converged=bool(r.success)
            except TimeoutError as exc: status=str(exc)
        q=best[1]; final=d(q); row.update(dict(zip(NAMES,final))); row.update(Grid=400,LogLikelihood=best[0],LL400_mejora=best[0]-ll,Refinado=refine,Convergencia_V8=converged if refine else None,Optimizador=status,Evaluaciones=calls)
        # Independent projected gradient, normalized per observation.
        grad=[]
        for j in range(6):
            a=q.copy(); b=q.copy(); a[j]=max(0,a[j]-1e-5); b[j]=min(1,b[j]+1e-5)
            g=-(f(b)[0]-f(a)[0])/(b[j]-a[j])/len(y)
            if (q[j]<1e-6 and g>0) or (q[j]>1-1e-6 and g<0): g=0
            grad.append(abs(g))
        pg=max(grad); boundary=','.join(k for k,v in zip(NAMES,q) if min(v,1-v)<1e-5)
        mu,k,theta,sigma,rho,v0=final; ratio=2*k*theta/sigma**2
        row.update(GradientPerObservation=pg,BoundaryParameters=boundary,FellerRatio=ratio,Feller=ratio>=1,HalfLifeTradingDays=252*np.log(2)/k,LongRunVolatility=np.sqrt(theta),FilteredFinal=best[2][-1],FilteredFinalVolatility=np.sqrt(best[2][-1]),AIC=12-2*best[0],BIC=6*np.log(len(y))-2*best[0])
        flags=[]
        if delta>cfg['tol'] or best[0]-ll>1:
            if not cfg['skip800']:
                ee,dd,ff=model(y,iv,800); l8,_=ff(ee(final)); row['LL800_validacion']=l8; row['Delta400_800_por_obs']=abs(l8-best[0])/len(y)
                if row['Delta400_800_por_obs']>cfg['tol']: flags.append('Sensibilidad malla 400/800')
            else: flags.append('Validacion 800 pendiente')
        if pg>=1e-4: flags.append('Gradiente elevado')
        if boundary: flags.append('Limites: '+boundary)
        if ratio<1: flags.append('Feller no satisfecha')
        if row['HalfLifeTradingDays']<1: flags.append('Reversion subdiaria')
        if old.StartLLSpread>1: flags.append('Sensibilidad a inicios V6 pendiente')
        if refine and not converged: flags.append('Optimizacion no confirmada')
        if pd.notna(old.DataFlags) and str(old.DataFlags).strip(): flags.append(str(old.DataFlags))
        row.update(Estado='REVISION' if flags else 'OK_PRELIMINAR',MotivosRevision='; '.join(flags))
        atomic(pd.DataFrame({'Date':data.Date,'LogReturn':y,'FilteredVariance':best[2],'FilteredVolatility':np.sqrt(best[2])}),out/'Filtradas'/f'{ticker}.csv')
    except Exception as exc:
        row.update(Estado='ERROR',MotivosRevision=str(exc))
    row['Segundos']=time.monotonic()-t; atomic(pd.DataFrame([row]),dest)
    return ticker,row['Estado'],row['Segundos']

def main():
    p=argparse.ArgumentParser(description='Heston V8: validacion y refinamiento selectivo')
    p.add_argument('--zip',type=Path,default=Path(__file__).with_name('grid_200_k400_s10_iter250_starts3.zip')); p.add_argument('--workers',type=int,default=2); p.add_argument('--minutes',type=float,default=5); p.add_argument('--maxeval',type=int,default=100); p.add_argument('--tol',type=float,default=.001); p.add_argument('--skip800',action='store_true'); p.add_argument('--ticker'); p.add_argument('--retry-errors',action='store_true'); args=p.parse_args()
    if not 1<=args.workers<=4 or args.minutes<=0 or args.maxeval<1 or args.tol<=0: p.error('Configuracion invalida')
    if not args.zip.is_file(): p.error('ZIP no encontrado: '+str(args.zip))
    cfg=dict(minutes=args.minutes,maxeval=args.maxeval,tol=args.tol,skip800=args.skip800)
    key=hashlib.sha256(args.zip.read_bytes()+json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]
    out=Path(__file__).with_name('RESULTADOS_HESTON_V8')/key
    for sub in ['Individuales','Parciales','Filtradas']: (out/sub).mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    with zipfile.ZipFile(args.zip) as z: tickers=sorted({Path(x).name[:-12] for x in z.namelist() if x.endswith('_resumen.csv')})
    if args.ticker:
        if args.ticker.upper() not in tickers: p.error('Ticker no encontrado')
        tickers=[args.ticker.upper()]
    tasks=[]
    for ticker in tickers:
        dest=out/'Individuales'/f'{ticker}.csv'
        if dest.exists() and not (args.retry_errors and pd.read_csv(dest).Estado.iloc[0]=='ERROR'): continue
        tasks.append((ticker,str(args.zip.resolve()),str(out),cfg))
    def consolidate():
        rows=[pd.read_csv(f) for f in sorted((out/'Individuales').glob('*.csv')) if not f.name.endswith('.tmp.csv')]
        if not rows:return
        df=pd.concat(rows,ignore_index=True); atomic(df,out/'Resumen_Heston_V8.csv'); atomic(df,out/'Resumen_Heston_V8.xlsx'); atomic(df[df.Estado!='OK_PRELIMINAR'],out/'Pendientes_Revision.xlsx')
    print(f'Empresas: {len(tickers)} | pendientes: {len(tasks)} | procesos: {args.workers}\nSalida: {out}',flush=True)
    start=time.monotonic(); done=0
    if args.workers==1:
        for task in tasks:
            ticker,status,seconds=worker(task); done+=1; print(f'{done}/{len(tasks)} {ticker}: {status} | {seconds:.1f}s',flush=True); consolidate()
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(worker,task) for task in tasks]
            for future in as_completed(futures):
                ticker,status,seconds=future.result(); done+=1; elapsed=time.monotonic()-start; print(f'{done}/{len(tasks)} {ticker}: {status} | {seconds:.1f}s | restante aprox. {elapsed/done*(len(tasks)-done)/60:.1f} min',flush=True); consolidate()
    consolidate(); print('Finalizado:',out,flush=True)

if __name__=='__main__':
    main()
