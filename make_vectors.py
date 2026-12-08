"""Build the HW4 16-dimensional stock and investor vectors.

Primary submission mode (offline): read data/*.csv and external.parquet.
Optional local-test mode: if external.parquet is absent, read edgar_meta.csv
and emb_bge.npy from the project root instead.
"""
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

SEED = 17
CUTOFF = pd.Timestamp('2026-03-02')
QUARTERS = pd.to_datetime(['2025-03-31','2025-06-30','2025-09-30','2025-12-31'])
QUARTER_WEIGHTS = np.array([0.25,0.50,0.75,1.00], dtype=float)

# Selected from leakage-aware pseudo-listing / pseudo-T3 experiments.
APPETITE_WEIGHT = 2.0
BPR_BLOCK_WEIGHT = 0.20
SVD_DIMS = 10
BPR_DIMS = 5
BPR_EPOCHS = 35
BPR_LR = 0.025
BPR_REG = 0.015
COLD_K = 10
COLD_TAU = 0.10
SIC_BONUS = 0.10
EPS = 1e-12

ROOT = Path('.')
DATA = ROOT / 'data'
torch.set_num_threads(1)


def normalize_rows(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + EPS)


def load_external(companies):
    path = ROOT / 'external.parquet'
    if path.exists():
        ext = pd.read_parquet(path)
        if not {'stock_id','sic','bge_embedding'}.issubset(ext.columns):
            raise ValueError('external.parquet must contain stock_id, sic, and bge_embedding')
        ext = ext.set_index('stock_id').loc[companies.stock_id].reset_index()
        bge = np.asarray(ext['bge_embedding'].tolist(), dtype=np.float64)
        sic = pd.to_numeric(ext['sic'], errors='coerce').to_numpy()
    else:
        # Fallback is for local development only; the submitted repo should
        # contain external.parquet as required by SUBMISSION.md.
        meta = pd.read_csv(ROOT / 'edgar_meta.csv', dtype={'stock_id':str})
        meta = meta.set_index('stock_id').loc[companies.stock_id].reset_index()
        bge = np.load(ROOT / 'emb_bge.npy').astype(np.float64)
        sic = pd.to_numeric(meta['sic'], errors='coerce').to_numpy()

    if bge.shape != (len(companies), 768):
        raise ValueError(f'Expected BGE matrix {(len(companies),768)}, got {bge.shape}')
    if not np.isfinite(bge).all():
        raise ValueError('BGE embeddings contain NaN or infinity')
    if np.isnan(sic).any():
        raise ValueError('SIC codes are missing; check edgar_meta.csv / external.parquet')
    return normalize_rows(bge), sic.astype(int)


def load_inputs():
    companies = pd.read_csv(DATA/'companies.csv', dtype=str)
    managers = pd.read_csv(DATA/'manager_info.csv', dtype=str)
    holdings = pd.read_csv(DATA/'holdings.csv', dtype={'manager_id':str,'stock_id':str},
                           parse_dates=['quarter_end','filing_date'])
    filings = pd.read_csv(DATA/'filings.csv', dtype={'manager_id':str},
                          parse_dates=['quarter_end','filing_date'])
    companies['listing_date'] = pd.to_datetime(companies.listing_date, errors='coerce')
    bge, sic = load_external(companies)
    if companies.stock_id.duplicated().any() or managers.manager_id.duplicated().any():
        raise ValueError('Duplicate stock_id or manager_id')
    holdings = holdings[holdings.filing_date <= CUTOFF].copy()
    filings = filings[filings.filing_date <= CUTOFF].copy()
    return companies, managers, holdings, filings, bge, sic


def make_quarter_matrices(companies, managers, holdings, filings):
    mids = managers.manager_id.tolist()
    sids = companies.stock_id.tolist()
    mi = {x:i for i,x in enumerate(mids)}
    si = {x:i for i,x in enumerate(sids)}
    mats=[]; filed_masks=[]
    for q in QUARTERS:
        hq = holdings[holdings.quarter_end == q]
        X = np.zeros((len(mids),len(sids)),dtype=np.float64)
        if len(hq):
            rr=hq.manager_id.map(mi).to_numpy(); cc=hq.stock_id.map(si).to_numpy()
            if pd.isna(rr).any() or pd.isna(cc).any():
                raise ValueError('Unknown manager_id or stock_id in holdings.csv')
            X[rr.astype(int),cc.astype(int)] = 1.0
        fq=filings[filings.quarter_end == q]
        filed=np.zeros(len(mids),dtype=bool)
        if len(fq):
            rr=fq.manager_id.map(mi).to_numpy()
            if pd.isna(rr).any(): raise ValueError('Unknown manager_id in filings.csv')
            filed[rr.astype(int)] = True
        mats.append(X); filed_masks.append(filed)
    return mats,filed_masks


def deterministic_svd(M,k):
    U,s,Vt=np.linalg.svd(M,full_matrices=False)
    A=U[:,:k]*np.sqrt(s[:k])
    B=Vt[:k].T*np.sqrt(s[:k])
    for j in range(k):
        pivot=int(np.argmax(np.abs(B[:,j])))
        if B[pivot,j] < 0:
            A[:,j]*=-1.0; B[:,j]*=-1.0
    return A,B


def fit_bpr(M, n_users, n_stocks):
    """BPR matrix factorization with repeated holdings weighted as stronger positives."""
    rng=np.random.default_rng(SEED)
    active=np.where(M.sum(axis=0)>0)[0]
    pairs=[]; pools={}
    for i in range(n_users):
        positives=np.flatnonzero(M[i]>0)
        if not len(positives): continue
        pool=np.setdiff1d(active,positives,assume_unique=True)
        if not len(pool): continue
        pools[i]=pool
        for s in positives:
            repeats=max(1,int(np.floor(M[i,s]+0.5)))
            pairs.extend([(i,int(s))]*repeats)
    if not pairs:
        raise ValueError('No BPR training pairs available')
    user_idx=np.asarray([p[0] for p in pairs],dtype=np.int64)
    pos_idx=np.asarray([p[1] for p in pairs],dtype=np.int64)
    user_positions={i:np.flatnonzero(user_idx==i) for i in pools}

    torch.manual_seed(SEED)
    users=torch.nn.Embedding(n_users,BPR_DIMS)
    stocks=torch.nn.Embedding(n_stocks,BPR_DIMS)
    torch.nn.init.normal_(users.weight,mean=0.0,std=0.08)
    torch.nn.init.normal_(stocks.weight,mean=0.0,std=0.08)
    optimizer=torch.optim.Adam([users.weight,stocks.weight],lr=BPR_LR)
    u_t=torch.as_tensor(user_idx,dtype=torch.long)
    p_t=torch.as_tensor(pos_idx,dtype=torch.long)

    for _ in range(BPR_EPOCHS):
        neg_idx=np.empty(len(user_idx),dtype=np.int64)
        for i,positions in user_positions.items():
            neg_idx[positions]=rng.choice(pools[i],size=len(positions),replace=True)
        n_t=torch.as_tensor(neg_idx,dtype=torch.long)
        u=users(u_t); p=stocks(p_t); n=stocks(n_t)
        difference=(u*p).sum(dim=1)-(u*n).sum(dim=1)
        loss=-torch.nn.functional.logsigmoid(difference).mean()
        loss += BPR_REG*(u.square().sum(dim=1).mean()+p.square().sum(dim=1).mean()+n.square().sum(dim=1).mean())
        optimizer.zero_grad(); loss.backward(); optimizer.step()

    A=users.weight.detach().cpu().numpy().copy()
    B=stocks.weight.detach().cpu().numpy().copy()
    # Fix arbitrary component signs for deterministic CSV output.
    for j in range(BPR_DIMS):
        pivot=int(np.argmax(np.abs(B[:,j])))
        if B[pivot,j] < 0:
            A[:,j]*=-1.0; B[:,j]*=-1.0
    return A,B


def cold_start_vector(target, reference, stock_factors, bge, sic2):
    reference=np.asarray(reference,dtype=int)
    similarity=bge[reference] @ bge[target]
    similarity += SIC_BONUS*(sic2[reference] == sic2[target])
    chosen=np.argsort(-similarity,kind='stable')[:min(COLD_K,len(reference))]
    weights=np.exp((similarity[chosen]-similarity[chosen].max())/COLD_TAU)
    weights/=weights.sum()
    vector=weights @ stock_factors[reference[chosen]]
    return vector/(np.linalg.norm(vector)+EPS)


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    companies,managers,holdings,filings,bge,sic=load_inputs()
    mats,filed_masks=make_quarter_matrices(companies,managers,holdings,filings)
    status=companies.status.to_numpy()
    is_ipo=np.isin(status,['ipo_2025H2','ipo_2026'])
    is_established=status=='established'
    sic2=np.where(sic>=0,(sic//100).astype(str),'NA')

    # Holdings are included only if the corresponding 13F was public by cutoff.
    M=sum(w*X for w,X in zip(QUARTER_WEIGHTS,mats))

    # IPO appetite: prefer managers with more prior IPO holdings, adjusted for
    # established-stock concentration. The first coordinate is shared with IPOs.
    q4=mats[3]
    n_ipo=q4[:,is_ipo].sum(axis=1)
    n_est=q4[:,is_established].sum(axis=1)
    total=q4.sum(axis=1)
    appetite_signal=n_ipo-0.5*n_est/(total+1.0)
    appetite_rank=rankdata(appetite_signal,method='average')/len(managers)

    # Collaborative filtering: 10 SVD dimensions plus a 5-dimensional BPR block.
    svd_manager,svd_stock=deterministic_svd(M,SVD_DIMS)
    bpr_manager,bpr_stock=fit_bpr(M,len(managers),len(companies))
    svd_manager=normalize_rows(svd_manager); svd_stock=normalize_rows(svd_stock)
    bpr_manager=normalize_rows(bpr_manager); bpr_stock=normalize_rows(bpr_stock)

    # Concatenate two shared spaces. The BPR block receives 20% of the CF weight;
    # the SVD block receives 90%, based on the leakage-aware comparison.
    manager_cf=np.concatenate([
        np.sqrt(1.0-BPR_BLOCK_WEIGHT)*svd_manager,
        np.sqrt(BPR_BLOCK_WEIGHT)*bpr_manager
    ],axis=1)
    stock_cf=np.concatenate([
        np.sqrt(1.0-BPR_BLOCK_WEIGHT)*svd_stock,
        np.sqrt(BPR_BLOCK_WEIGHT)*bpr_stock
    ],axis=1)

    cold=M.sum(axis=0)==0
    warm_reference=np.where((~cold)&(~(status=='ipo_2026')))[0]
    if len(warm_reference)<COLD_K:
        raise ValueError('Not enough warm reference stocks for cold-start projection')

    # Project every IPO with no holdings history from prospectus neighbours.
    for s in np.where(cold & is_ipo)[0]:
        v_svd=cold_start_vector(s,warm_reference,svd_stock,bge,sic2)
        v_bpr=cold_start_vector(s,warm_reference,bpr_stock,bge,sic2)
        stock_cf[s,:SVD_DIMS]=np.sqrt(1.0-BPR_BLOCK_WEIGHT)*v_svd
        stock_cf[s,SVD_DIMS:]=np.sqrt(BPR_BLOCK_WEIGHT)*v_bpr

    # Defensive fallback for any cold established stock (none in current data).
    for s in np.where(cold & ~is_ipo)[0]:
        stock_cf[s]=stock_cf[warm_reference].mean(axis=0)

    manager_vectors=np.column_stack([APPETITE_WEIGHT*appetite_rank,manager_cf])
    stock_vectors=np.column_stack([is_ipo.astype(float),stock_cf])
    stock_vectors[cold & ~is_ipo,0]=1e-6

    if manager_vectors.shape!=(len(managers),16) or stock_vectors.shape!=(len(companies),16):
        raise AssertionError('Output vectors must both have exactly 16 dimensions')
    if not np.isfinite(manager_vectors).all() or not np.isfinite(stock_vectors).all():
        raise ValueError('Output contains NaN or infinity')
    if (np.linalg.norm(manager_vectors,axis=1)==0).any() or (np.linalg.norm(stock_vectors,axis=1)==0).any():
        raise ValueError('Output contains an all-zero vector')

    dims=[f'd{i}' for i in range(1,17)]
    stocks=pd.DataFrame(stock_vectors,columns=dims);stocks.insert(0,'stock_id',companies.stock_id.to_numpy())
    manager_df=pd.DataFrame(manager_vectors,columns=dims);manager_df.insert(0,'manager_id',managers.manager_id.to_numpy())
    stocks.to_csv(ROOT/'stocks.csv',index=False,float_format='%.12g')
    manager_df.to_csv(ROOT/'managers.csv',index=False,float_format='%.12g')
    print('Created stocks.csv:',stocks.shape)
    print('Created managers.csv:',manager_df.shape)
    print('BPR settings:',{'dims':BPR_DIMS,'epochs':BPR_EPOCHS,'weight':BPR_BLOCK_WEIGHT,'seed':SEED})
    print('IPO appetite weight:',APPETITE_WEIGHT)
    print('Cold IPO stocks projected:',int((cold&is_ipo).sum()))
    print('Public filers by quarter:',[int(x.sum()) for x in filed_masks])
    checker=ROOT/'check_tables.py'
    if checker.exists():
        result=subprocess.run([sys.executable,str(checker),'stocks.csv','managers.csv'],capture_output=True,text=True)
        print(result.stdout.strip())
        if result.stderr.strip():print(result.stderr.strip())
        if result.returncode:raise SystemExit(result.returncode)

if __name__=='__main__':
    main()
