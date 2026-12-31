from pathlib import Path
import sys,ctypes as c
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
from fastapi.testclient import TestClient
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'server'))
import muse_fast as f,pipe2_muse as api

class MockDLL:
    def resume156(self,state,cursor,keep,goal):
        self.position=keep
        return 1
    def run156(self,state,x,n,out,mode,anchor,room,tm,idx,count):
        assert mode in (0,1)
        self.position+=n
        c.c_int.from_address(out).value=200008
        return self.position
    def close95(self,state):return 0

def test_session():
    app=f.Resident.__new__(f.Resident)
    app.lib=MockDLL()
    app.total=0
    app.pool156=ThreadPoolExecutor(max_workers=1)
    app.table=np.zeros((8,2),dtype='<u2')
    app.state=1
    key='mock-test-authentication-only'
    codec=SimpleNamespace(encode=lambda turns:[1]*int(turns[0]['content']),decode=lambda ids:'ok')
    with TestClient(api.create_app(app,codec,key)) as client:
        client.headers['Authorization']='Bearer '+key
        for scope,n,k in [('a',4097,0),('a',8192,4096),('b',8192,0),(None,8192,0),(None,8192,0)]:
            req=dict(model=api.MODEL,messages=[dict(role='user',content=str(n))],max_tokens=1,temperature=0)
            response=client.post('/v1/chat/completions',json=req,headers={'X-PipeEngine-Session':scope} if scope else {})
            assert response.status_code==200,response.text
            assert app.cached==k and sum(app.parts)==n-k
            if k:assert app.parts==[4096]
    app.close()
    print('PASS fast HTTP, cache isolation, boundary')

if __name__=='__main__':test_session()
