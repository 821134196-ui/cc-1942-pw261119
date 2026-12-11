import numpy as np, tempfile, os, time
from app import physics as ph, store, worker
if __name__ == '__main__':
    d=tempfile.mkdtemp(); st=store.Store(os.path.join(d,'t.db'))
    R=5e-3;H=30e-3;nu=0.495;c10,c01=1e6,0.3e6;K=ph.bulk_from_poisson(2*(c10+c01),nu)
    dd=np.linspace(0,2.2e-3,60); f=ph.predict_force(dd,R,H,c10,c01,K)
    csv="\n".join(f"{x*1e3},{y}" for x,y in zip(dd,f)).encode()
    payload=dict(content=csv,filename='c.csv',radius_mm=5.0,thickness_mm=30.0,poisson_ratio=0.495,duplicate_policy='average')
    pool=worker.FitPool(st)
    jid=st.create_job({k:v for k,v in payload.items() if k!='content'})
    ms=pool.submit(jid,payload)
    print('enqueue ms',ms)
    for _ in range(200):
        j=st.get_job(jid)
        if j['status'] not in ('queued','running'): break
        time.sleep(0.02)
    print(j['status'],j['run_ms'],j['peak_rss_mib'])
    print(j['result']['parameters'] if j['result'] else j['error'])
    print('metrics',pool.enqueue_metrics.snapshot())
    pool.shutdown()
