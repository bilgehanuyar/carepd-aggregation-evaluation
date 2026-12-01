"""H4 stage 2: per-fold selection of the HAA aggregator on INNER OOF only, application to the outer test fold,
evaluation in S-multi and S-single (200 draws), random-grouping control (50 partitions).
Writes results/h4_pilot/agg/{proto}_{model}_s{seed}.npz (labels for bootstrap), fold_rows.csv, selected_configs.csv."""
import sys, os, time, json, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, __import__('os').environ['CAREPD_ROOT']+'/src/v2'); sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from common_v2 import load_labeled_v2, LABELED, ROOT
from h4_base import load_X
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
OUT=f'{ROOT}/results/h4_pilot'; os.makedirs(f'{OUT}/agg', exist_ok=True)
LAMS=[0.0,0.25,0.5,0.75,1.0]; TAUS=[0.1,0.3,1.0,3.0,10.0,np.inf]; SPACES=['post','feat']
N_INNER_DRAWS=20; N_DRAWS=200; N_RAND=50
def mf1(y, yh, w=None):
    w=np.ones(len(y)) if w is None else w
    C=np.bincount(y*4+yh, weights=w, minlength=16).reshape(4,4); tp=np.diag(C); sup=C.sum(1); pred=C.sum(0)
    pres=sup>0; f=np.where(sup+pred>0, 2*tp/np.maximum(sup+pred,1e-12), 0.0)
    return float(f[pres].mean()) if pres.any() else 0.0
def js(P):
    P=np.clip(P,1e-8,1); M=0.5*(P[:,None,:]+P[None,:,:])
    return 0.5*(P[:,None,:]*np.log(P[:,None,:]/M)).sum(-1)+0.5*(P[None,:,:]*np.log(P[None,:,:]/M)).sum(-1)
def sqd(Z): G=(Z[:,None,:]-Z[None,:,:]); return (G*G).mean(-1)
class Groups:
    """precomputed within-participant distance matrices for a set of walk indices"""
    def __init__(self, idx, uid, P, Z):
        self.g={}
        for u in np.unique(uid[idx]):
            ii=idx[uid[idx]==u]; self.g[u]=(ii, js(P[ii]) if len(ii)>1 else np.zeros((1,1)), sqd(Z[ii]) if len(ii)>1 else np.zeros((1,1)))
    def offdiag_median(self, space):
        v=[ (D[np.triu_indices(len(ii),1)]) for ii,Dp,Df in self.g.values() for D in [Dp if space=='post' else Df] if len(ii)>1]
        v=np.concatenate(v) if v else np.array([1.0]); return float(np.median(v)) if np.median(v)>0 else 1e-6
    def smooth(self, P, space, tau, m, mask=None):
        S=P.copy()
        for ii,Dp,Df in self.g.values():
            sel=np.arange(len(ii)) if mask is None else np.where(mask[ii])[0]
            if len(sel)==0: continue
            if len(sel)==1: S[ii[sel]]=P[ii[sel]]; continue
            if np.isinf(tau): K=np.ones((len(sel),len(sel)))
            else: D=(Dp if space=='post' else Df)[np.ix_(sel,sel)]; K=np.exp(-D/(tau*m))
            S[ii[sel]]=(K@P[ii[sel]])/K.sum(1,keepdims=True)
        return S
def unit_draws(df, n, seed0):
    """boolean masks: one documented annotation unit per participant, fixed seeds"""
    units=df.groupby('uid').unit_doc.unique(); M=np.zeros((n,len(df)),bool); ud=df.unit_doc.values
    for r in range(n):
        rng=np.random.default_rng(seed0+r); ch=set(rng.choice(units[u]) for u in units.index); M[r]=np.isin(ud, list(ch))
    return M
def feat_Z(Xm, tr):
    imp=SimpleImputer(strategy='median').fit(Xm[tr]); sc=StandardScaler().fit(imp.transform(Xm[tr])); return sc.transform(imp.transform(Xm)).astype(np.float32)
def subject_mean(P, uid, idx, mask=None):
    S=P.copy(); keep=idx if mask is None else idx[mask[idx]]
    for u in np.unique(uid[keep]):
        ii=keep[uid[keep]==u]; S[ii]=P[ii].mean(0)
    return S
if __name__=='__main__':
    df=load_labeled_v2(); X=load_X(df); y=df.y.values; uid=df.uid.values; n=len(df)
    ud=df.unit_doc.values; mixed=(df.groupby('uid').y.transform('nunique')>1).values
    models=os.environ.get('H4_MODELS','speed_LR,bio_HGB,magf_LR').split(',')
    plan=[('SUBJ5',s) for s in range(5)]+[('LOCO',0)]
    rows=[]; cfgs=[]
    for proto, seed in plan:
        DRAWS=unit_draws(df, N_DRAWS, 500000+1000*seed)          # identical across models -> paired
        for model in models:
            fo=f'{OUT}/agg/{proto}_{model}_s{seed}.npz'
            if os.path.exists(fo): continue
            t0=time.time(); K=4 if proto=='LOCO' else 5
            Pfull=np.zeros((n,4)); lab={a:np.full(n,-1,np.int8) for a in ['A0','A1','A2']}
            single={a:np.full((N_DRAWS,n),-1,np.int8) for a in ['A0','A1','A2']}; rnd=np.full((N_RAND,n),-1,np.int8); fold_of=np.full(n,-1,np.int8)
            for k in range(K):
                z=np.load(f'{OUT}/base/{proto}_{model}_s{seed}_f{k}.npz'); tr,Pin,te,Pte=z['tr_idx'],z['P_inner'],z['te_idx'],z['P_test']
                Z=feat_Z(X[model], tr); Ptr_full=np.zeros((n,4)); Ptr_full[tr]=Pin; Pte_full=np.zeros((n,4)); Pte_full[te]=Pte
                # ---- selection on inner OOF (outer-training participants only) ----
                Gi=Groups(tr, uid, Ptr_full, Z); med={s:Gi.offdiag_median(s) for s in SPACES}
                idraws=unit_draws(df.iloc[tr].reset_index(drop=True), N_INNER_DRAWS, 900000+1000*seed+10*k)
                imask=np.zeros((N_INNER_DRAWS,n),bool); imask[:,tr]=idraws
                best=None; cand=[]
                for sp in SPACES:
                    for tau in TAUS:
                        if np.isinf(tau) and sp=='feat': continue      # tau=inf identical in both spaces
                        Sm=Gi.smooth(Ptr_full, sp, tau, med[sp]); Sd=[Gi.smooth(Ptr_full, sp, tau, med[sp], imask[d]) for d in range(N_INNER_DRAWS)]
                        for lam in LAMS:
                            jm=mf1(y[tr], ((1-lam)*Ptr_full[tr]+lam*Sm[tr]).argmax(1))
                            js_=np.mean([mf1(y[imask[d]], ((1-lam)*Ptr_full[imask[d]]+lam*Sd[d][imask[d]]).argmax(1)) for d in range(N_INNER_DRAWS)])
                            J=0.5*jm+0.5*js_; cand.append(dict(space=sp,tau=tau,lam=lam,J=J,J_multi=jm,J_single=js_))
                            key=(round(J,9), -lam, tau, sp=='post')
                            if best is None or key>best[0]: best=(key, sp, tau, lam, J)
                C=pd.DataFrame(cand); _,sp,tau,lam,J=best
                Jw=C[(C.lam==0)].J.max(); Js=C[(C.lam==1)&(np.isinf(C.tau))].J.max()
                cfgs.append(dict(protocol=proto,model=model,seed=seed,fold=k,space=sp,tau=tau,lam=lam,J_selected=J,J_walk=Jw,J_subject=Js))
                # ---- apply to outer test fold ----
                Gt=Groups(te, uid, Pte_full, Z); fold_of[te]=k; Pfull[te]=Pte
                A1=subject_mean(Pte_full, uid, te); A2=(1-lam)*Pte_full+lam*Gt.smooth(Pte_full, sp, tau, med[sp])
                lab['A0'][te]=Pte.argmax(1); lab['A1'][te]=A1[te].argmax(1); lab['A2'][te]=A2[te].argmax(1)
                for r in range(N_DRAWS):
                    m=DRAWS[r]; tt=te[m[te]]
                    if len(tt)==0: continue
                    single['A0'][r,tt]=Pte_full[tt].argmax(1); single['A1'][r,tt]=subject_mean(Pte_full,uid,te,m)[tt].argmax(1)
                    single['A2'][r,tt]=((1-lam)*Pte_full+lam*Gt.smooth(Pte_full, sp, tau, med[sp], m))[tt].argmax(1)
                rng=np.random.default_rng(70000+1000*seed+k)
                for q in range(N_RAND):
                    R=Pte_full.copy()
                    for u in np.unique(uid[te]):
                        ii=te[uid[te]==u]; sizes=pd.Series(ud[ii]).value_counts().values; perm=rng.permutation(ii); s=0
                        for sz in sizes: g=perm[s:s+sz]; R[g]=Pte_full[g].mean(0); s+=sz
                    rnd[q,te]=R[te].argmax(1)
                # ---- fold x cohort rows ----
                for c in LABELED+['ALL']:
                    cm=np.zeros(n,bool); cm[te]=True
                    if c!='ALL': cm&=(df.cohort.values==c)
                    if cm.sum()==0: continue
                    r0=dict(protocol=proto,model=model,seed=seed,fold=k,cohort=c,n_walks=int(cm.sum()),n_participants=int(df.uid[cm].nunique()),lam=lam,tau=tau,space=sp)
                    for a in ['A0','A1','A2']:
                        r0[f'{a}_multi_mF1']=mf1(y[cm],lab[a][cm]); r0[f'{a}_multi_acc']=float((lab[a][cm]==y[cm]).mean())
                        sm=[(single[a][r][cm]>=0) for r in range(N_DRAWS)]
                        r0[f'{a}_single_mF1']=float(np.mean([mf1(y[cm][s_], single[a][r][cm][s_]) for r,s_ in enumerate(sm) if s_.any()]))
                        for grp,gm in [('mixed',mixed),('homog',~mixed)]:
                            mm=cm&gm; r0[f'{a}_multi_acc_{grp}']=float((lab[a][mm]==y[mm]).mean()) if mm.any() else np.nan
                    r0['A3_multi_mF1']=float(np.mean([mf1(y[cm],rnd[q][cm]) for q in range(N_RAND)]))
                    rows.append(r0)
                print(proto, model, seed, 'fold', k, 'sel', sp, tau, lam, f'J={J:.3f} (walk {Jw:.3f}, subj {Js:.3f})', flush=True)
            def js_to_mean(Pu):
                Pu=np.clip(Pu,1e-8,1); mu=Pu.mean(0,keepdims=True); M=0.5*(Pu+mu)
                return float(np.mean(0.5*(Pu*np.log(Pu/M)).sum(1)+0.5*(mu*np.log(mu/M)).sum(1)))
            hU={u: js_to_mean(Pfull[uid==u]) for u in np.unique(uid)}   # protocol: mean JS(p_i, participant mean)
            np.savez_compressed(fo, y=y, P=Pfull, fold=fold_of, A0=lab['A0'], A1=lab['A1'], A2=lab['A2'], S0=single['A0'], S1=single['A1'], S2=single['A2'], R=rnd, draws=DRAWS,
                                h_u=np.array([hU[u] for u in uid]), mixed=mixed, uid=uid, cohort=df.cohort.values)
            print('saved', fo, f'{time.time()-t0:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv(f'{OUT}/fold_rows_{os.environ.get("H4_TAG","all")}.csv', index=False)
            pd.DataFrame(cfgs).to_csv(f'{OUT}/selected_configs_{os.environ.get("H4_TAG","all")}.csv', index=False)
    print('ALLDONE', flush=True)
