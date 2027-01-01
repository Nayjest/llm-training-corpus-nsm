import torch
from training.value_gated import _delta_chunks
torch.manual_seed(55)
for dtype, repeated in ((torch.float64,False), (torch.float32,False), (torch.float32,True)):
    b,h,t,d = 2,3,512,64
    q,k,e,z,log = [torch.randn(b,h,t,d,dtype=dtype) for _ in range(5)]
    q,k = [torch.nn.functional.normalize(x,dim=-1) for x in (q,k)]
    if repeated:
        k = k[:, :, :1].expand_as(k).contiguous()
    e = e.sigmoid()*k
    log = -torch.nn.functional.softplus(log-4).clamp_max(.125)
    a = [x.requires_grad_() for x in (q,k,e,z,log)]
    init = q.new_zeros(b,h,d,d)
    expected = _delta_chunks(*a,init)[0]
    dy = torch.randn_like(q)
    dg = torch.autograd.grad(expected,a,dy)
    with torch.no_grad():
        tr=lambda x: x.transpose(-2,-1)
        Q,K,E,Z,L,DY = [x.view(b,h,-1,32,d).movedim(2,0) for x in (*a,dy)]
        G = L.cumsum(-2).exp()
        Q,K,E = Q*G,K/G,E*G
        P = (Q@tr(K)).tril()
        A = (E@tr(K)).tril(-1)
        r = torch.arange(32)[:, None]
        col = torch.arange(32)[None, :]
        R = torch.eye(32)-A*(r//2==col//2)
        for w in [2,4,8,16]:
            cross = -A*((r//(2*w)==col//(2*w)) & (r//w>col//w))
            R = R + R@(cross@R)
        S,U,Y=[init],[],[]
        for g,q0,k0,e0,p,r,z0 in zip(G,Q,K,E,P,R,Z):
            u = r@(z0-e0@S[-1])
            Y.append(q0@S[-1]+p@u)
            S.append(g[...,-1:, :].transpose(-2,-1)*(S[-1]+tr(k0)@u))
            U.append(u)
        U,Y = torch.stack(U),torch.stack(Y)
        grad=init
        H,DZ=[],[]
        for i in reversed(range(len(G))):
            H.insert(0,grad)
            grad=grad*tr(G[i,...,-1:,:])
            dz=tr(R[i])@(tr(P[i])@DY[i]+K[i]@grad)
            grad=grad+tr(Q[i])@DY[i]-tr(E[i])@dz
            DZ.insert(0,dz)
        DZ, H = torch.stack(DZ),torch.stack(H)
        dp = (DY@tr(U)).tril()
        dl = -(DZ@tr(U)).tril(-1)
        dq = DY@tr(torch.stack(S[:-1])) + dp@K
        de = dl@K - DZ@tr(torch.stack(S[:-1]))
        dk = tr(dp)@Q + tr(dl)@E + (U@tr(H))*G[...,-1:,:]
        dlog = (Q*dq+E*de-K*dk).flip(-2).cumsum(-2).flip(-2) + (torch.stack(S[1:])*H).sum(-1).unsqueeze(-2)
        for actual,ref in zip((Y,dq*G,dk/G,de*G,DZ,dlog),(expected,*dg)):
            actual=actual.movedim(0,2).reshape(b,h,t,d)
            err=(actual-ref).norm()/ref.norm()
            print(dtype,float(err.detach()))
            assert err < (1e-10 if dtype==torch.float64 else 2e-5)
