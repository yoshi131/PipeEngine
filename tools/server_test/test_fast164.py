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

def test_sampled_session():
    class Target(MockDLL):
        def __init__(self):
            self.goals = []
            self.anchors = []

        def resume156(self, state, cursor, keep, goal):
            self.goals.append((cursor, keep, goal))
            return super().resume156(state, cursor, keep, goal)

        def run156(self, state, x, n, out, mode, anchor, room, tm, idx, count):
            self.anchors.append(anchor)
            return super().run156(state, x, n, out, mode, anchor, room, tm, idx, count)

        def logits127(self, state, ptr):
            logits = np.ctypeslib.as_array((c.c_float * f.V).from_address(ptr))
            logits.fill(-10.)
            logits[[3, 5, 200008][len(self.anchors)-1]] = 5.
            return 1

    backend = f.Resident.__new__(f.Resident)
    backend.lib = Target()
    backend.total = 0
    backend.pool156 = ThreadPoolExecutor(max_workers=1)
    backend.table = np.zeros((8, 2), dtype="<u2")
    backend.state = 1
    codec = SimpleNamespace(encode=lambda turns: [1, 2], decode=lambda ids: str(ids))
    key = "mock-test-authentication-only"
    with TestClient(api.create_app(backend, codec, key)) as client:
        client.headers["Authorization"] = "Bearer " + key
        req = dict(model=api.MODEL, messages=[dict(role="user", content="hello")],
                   max_tokens=4, temperature=0.7, top_k=1)
        r = client.post("/v1/chat/completions", json=req)
        assert r.status_code == 200, r.text
        choice = r.json()["choices"][0]
        assert choice["message"]["content"] == "[3, 5, 200008]" and choice["finish_reason"] == "stop"
        assert backend.lib.goals == [(0, 0, 2), (2, 2, 3), (3, 3, 4)]
        assert backend.lib.anchors == [1, 3, 5]
        assert backend.owner is None and backend.cursor == 4
    backend.close()


if __name__ == "__main__":
    test_session()
    test_sampled_session()
    print("PASS sampled target state, EOS and HTTP")
