"""Independent physical checks: six pair forces, unprojected four-body integrations."""
from itertools import combinations
import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from weighted_shape import invariants

PAIRS = tuple(combinations(range(4),2))


def pair_field(q, v, mass, alpha):
    acc = np.zeros_like(q)
    U = Udot = 0.
    hessian_quadratic = 0.
    for i,j in PAIRS:
        r, w = q[j]-q[i], v[j]-v[i]
        rr = r@r
        z = rr**(-alpha/2)
        coeff = alpha*z/rr
        acc[i] += mass[j]*coeff*r
        acc[j] -= mass[i]*coeff*r
        prod = mass[i]*mass[j]
        U += prod*z
        Udot -= prod*coeff*(r@w)
        hessian_quadratic += prod*coeff*((alpha+2)*(r@w)**2/rr-w@w)
    Uddot = hessian_quadratic+np.sum(mass[:,None]*acc**2)
    return U,Udot,Uddot,acc


def turn(x):
    return np.stack((-x[...,1], x[...,0]),axis=-1)


def full(q):
    return np.vstack((q,-q))


def stress_test():
    rng = np.random.default_rng(860301)
    errors = np.zeros(4)
    for _ in range(700):
        mu = math.exp(rng.uniform(-2.5,2.5))
        alpha = math.exp(rng.uniform(math.log(.25),math.log(4.5)))
        theta,phi = rng.uniform(.14,1.4),rng.uniform(.24,2.9)
        a,b = math.cos(theta),math.sin(theta)/math.sqrt(mu)
        q = np.array([[a,0.],[b*math.cos(phi),b*math.sin(phi)]])
        m = np.array([1,mu,1,mu])
        F,_,_,acc = pair_field(full(q),np.zeros((4,2)),m,alpha)
        mass = m[:2,None]
        f = alpha*F
        n = 2*acc[:2]+f*q
        d_phys = np.sum(mass*n**2)
        speed = math.sqrt(f/2)
        beta = rng.uniform(-math.pi,math.pi)
        omega,h = speed*math.cos(beta),speed*math.sin(beta)
        p = omega*turn(q)+h*turn(n)/math.sqrt(d_phys)
        lengths = np.array([a,b,np.linalg.norm(q[0]-q[1]),np.linalg.norm(q[0]+q[1])])
        D,E,K = invariants(mu,alpha,lengths**2,lengths**(-alpha),F,omega**2)
        _,ud,udd,_ = pair_field(full(q),full(p),m,alpha)
        i1 = 4*np.sum(mass*q*p)
        i2 = 4*np.sum(mass*p*p)-2*f
        base = D*D/2+h*h*(f*D+E)
        signed = D*udd
        expected = signed*(base-2*omega*h*D**1.5)
        errors = np.maximum(errors, [abs(D-d_phys)/(1+d_phys),
            max(abs(i1),abs(i2),abs(ud))/(1+F+abs(ud)),
            abs(udd-(D/2+h*h*(f+E/D)+2*omega*h*math.sqrt(D)))/(1+abs(udd)),
            abs(expected-K)/(1+base**2+4*omega**2*h**2*D**3)])
    assert max(errors)<1e-8
    return dict(count=700,seed=860301,mu_range="exp([-2.5,2.5])",alpha_range=[.25,4.5],
                max_scaled_D=errors[0],max_scaled_low_constraints=errors[1],
                max_scaled_direct_Uddot=errors[2],max_scaled_squared_obstruction=errors[3])


def rhombus(mu, alpha):
    A,B,C = 2**(-alpha),mu**2*2**(-alpha),2*mu
    s=alpha/2
    def slope(x):
        return s*(A*mu*(1-mu*x)**(-s-1)-B*x**(-s-1)
                  -2*C*(1-mu)*(1+(1-mu)*x)**(-s-1))
    x=brentq(slope,1.e-12/mu,(1-1.e-12)/mu,xtol=5e-15,rtol=1e-14)
    a,b=math.sqrt(1-mu*x),math.sqrt(x)
    q = full(np.array([[a,0.],[0.,b]]))
    mass=np.array([1,mu,1,mu])
    F,_,_,acc=pair_field(q,np.zeros_like(q),mass,alpha)
    omega2=alpha*F/2
    err=float(np.max(np.abs(acc+omega2*q)))
    assert err<2e-9*(1+omega2)
    return dict(mu=mu,alpha=alpha,b_over_a=b/a,omega_squared=omega2,force_residual=err), q, math.sqrt(omega2)*turn(q)


def track(mu,alpha,q,v,end,kind):
    mass=np.array([1,mu,1,mu])
    y0=np.stack((q,v))
    def rhs(y):
        pos,velocity=y
        _,_,_,acc=pair_field(pos,velocity,mass,alpha)
        return np.stack((velocity,acc))
    def obs(y):
        pos,velocity=y
        U,_,_,_=pair_field(pos,velocity,mass,alpha)
        return dict(I=float(np.sum(mass[:,None]*pos**2)),H=float(np.sum(mass[:,None]*velocity**2)/2-U),
                    L=float(np.sum(mass[:,None]*turn(pos)*velocity)),d13=float(np.linalg.norm(pos[0]-pos[2])),
                    min_distance=float(min(np.linalg.norm(pos[i]-pos[j]) for i,j in PAIRS)))
    ref=solve_ivp(lambda t,y:rhs(y.reshape(2,4,2)).reshape(-1),(0,end),y0.reshape(-1),method="DOP853",
                  dense_output=True,max_step=end/5,rtol=3e-14,atol=2e-15)
    assert ref.success
    yref=ref.y[:,-1].reshape(2,4,2)
    start,finish=obs(y0),obs(yref)
    rows=[]
    for n in (8,16,32):
        dt=end/n
        y=y0.copy()
        for _ in range(n):
            k1=rhs(y)
            k2=rhs(y+dt*k1/2)
            k3=rhs(y+dt*k2/2)
            k4=rhs(y+dt*k3)
            y+=dt*(k1+2*k2+2*k3+k4)/6
        final=obs(y)
        rows.append(dict(steps=n,endpoint=final,max_cartesian_error=float(np.max(np.abs(y-yref)))))
    p=math.log2(rows[0]["max_cartesian_error"]/rows[1]["max_cartesian_error"])
    times=np.linspace(0,end,33)
    series=[obs(ref.sol(t).reshape(2,4,2)) for t in times]
    assert 3.5<p<4.6 and min(r["min_distance"] for r in series)>.1
    return dict(mu=mu,alpha=alpha,kind=kind,t_end=end,initial=start,reference=finish,rk4=rows,
                sampled_max_I_drift=max(abs(r["I"]-start["I"]) for r in series),
                endpoint_change_d13=finish["d13"]-start["d13"],observed_state_order=p,
                reference_series=[dict(t=float(t),delta_I=r["I"]-start["I"],delta_d13=r["d13"]-start["d13"])
                                  for t,r in zip(times,series)],
                richardson_d13=(16*rows[-1]["endpoint"]["d13"]-rows[-2]["endpoint"]["d13"])/15)


def dynamics():
    shapes=[rhombus(mu,alpha)[0] for mu in (.25,1.,2.,4.) for alpha in (.5,1.,math.sqrt(2),2.,3.)]
    _,q,v=rhombus(2.,1.)
    rotation=track(2.,1.,q,v,.15,"relative equilibrium")
    examples=[]
    mu=2.
    q=full(np.eye(2)/math.sqrt(1+mu))
    m=np.array([1,mu,1,mu])
    for alpha in (1.,1.99,2.,2.01):
        U,_,_,_=pair_field(q,np.zeros_like(q),m,alpha)
        direction=full(np.array([[-mu*q[1,1],0.],[0.,q[0,0]]]))
        velocity=direction*math.sqrt(alpha*U/np.sum(m[:,None]*direction**2))
        rec=track(mu,alpha,q,velocity,.04,"radial tangent; I'(0)=I''(0)=0")
        if alpha==2:
            assert rec["sampled_max_I_drift"]<1e-13 and abs(rec["endpoint_change_d13"])>.1
        examples.append(rec)
    return dict(central_shapes=shapes,rotating_control=rotation,exponent_controls=examples)


def exponent_search():
    """Locate the exceptional power by differentiating the six Newton accelerations directly."""
    mu=2.
    q=full(np.eye(2)/math.sqrt(1+mu))
    mass=np.array([1,mu,1,mu])
    direction=full(np.array([[-mu*q[1,1],0.],[0.,q[0,0]]]))
    def third(alpha):
        U,_,_,acc=pair_field(q,np.zeros_like(q),mass,alpha)
        v=direction*math.sqrt(alpha*U/np.sum(mass[:,None]*direction**2))
        jerk=np.zeros_like(q)
        for i,j in PAIRS:
            r,w=q[j]-q[i],v[j]-v[i]
            ell2=r@r
            pair=alpha*ell2**(-alpha/2-1)*(w-(alpha+2)*(r@w)*r/ell2)
            jerk[i]+=mass[j]*pair
            jerk[j]-=mass[i]*pair
        return float(2*np.sum(mass[:,None]*(3*v*acc+q*jerk)))
    rows=[]
    for n in (31,61,121):
        nodes=np.linspace(.25,4,n+1)
        vals=[third(x) for x in nodes]
        brackets=[(a,b) for a,b,fa,fb in zip(nodes,nodes[1:],vals,vals[1:]) if fa*fb<0]
        assert len(brackets)==1
        a,b=brackets[0]
        root=brentq(third,a,b,xtol=2e-14)
        assert abs(root-2)<1e-12
        rows.append(dict(cells=n,exponents=nodes.tolist(),I3=vals,bracket=[a,b],root=root,residual=third(root)))
    return rows
