import numpy as np, time, tempfile
from fastapi.testclient import TestClient
from app.main import create_app
from app import physics as ph

def main():
    app=create_app()
    with TestClient(app) as c:
        R=5e-3;H=30e-3;nu=0.495;c10,c01=1e6,0.3e6;K=ph.bulk_from_poisson(2*(c10+c01),nu)
        d=np.linspace(0,2.2e-3,60); f=ph.predict_force(d,R,H,c10,c01,K)
        csv="\n".join(f"{x*1e3},{y}" for x,y in zip(d,f))
        r=c.post('/v1/fits',files={'file':('c.csv',csv)},data={'radius_mm':'5','thickness_mm':'30','poisson_ratio':'0.495','duplicate_policy':'average'})
        print('post',r.status_code,r.json())
        jid=r.json()['job_id']
        for _ in range(200):
            j=c.get(f'/v1/fits/{jid}').json()
            if j['status'] not in ('queued','running'): break
            time.sleep(0.02)
        print('status',j['status'],j['run_ms'],j['peak_rss_mib'])
        if j['result']:
            print('params',j['result']['parameters']['c10_pa'],j['result']['parameters']['c01_pa'])
            print('series n',len(j['result']['series']),j['result']['series'][-1])
        else: print('err',j['error'])
        print('slo',c.get('/v1/slo').json()['measured_availability'])
        print('jobs',c.get('/v1/jobs').json())
if __name__=='__main__': main()
