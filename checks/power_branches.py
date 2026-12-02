"""Follow the two logarithms from a physical level into complex shape space."""
from __future__ import annotations

import cmath
import math

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp

from weighted_shape import invariants


def lifted_path(mu, alpha, digits, rtol):
    s = alpha/2
    b0 = .26/math.sqrt(1+mu)
    a0 = math.sqrt(1-mu*b0*b0)
    S0 = a0*a0+b0*b0
    x0 = (S0-2*a0*b0*.58)/(2*S0)
    A,B,C = 2**(-alpha),mu**2*2**(-alpha),2*mu
    F = A*a0**(-alpha)+B*b0**(-alpha)+C*(2*S0)**(-s)*(x0**(-s)+(1-x0)**(-s))
    logs = np.array([math.log(x0),math.log(1-x0)],dtype=complex)
    w = math.log(b0)
    # An explicit detour around real turning points. The final segment is positive real b.
    return_b = 5e-4
    a2 = 1-mu*return_b**2
    S = a2+return_b**2
    return_Z = (2*S)**s*(F-A*a2**(-s)-B*return_b**(-alpha))/C
    assert return_Z < -2**(s+1)
    nodes = [complex(w,.38),complex(math.log(return_b),.38),complex(math.log(return_b),0)]
    nodes.extend(complex(-n*math.log(10),0) for n in digits)
    sampled = []
    nfev = 0
    for k,end in enumerate(nodes):
        step = end-w
        def rhs(t, y):
            log_b = w+step*t
            b2 = cmath.exp(2*log_b)
            a2 = 1-mu*b2
            S = a2+b2
            za,zb = a2**(-s),cmath.exp(-alpha*log_b)
            multiplier = (2*S)**s/C
            Z = multiplier*(F-A*za-B*zb)
            Zw = (2*s*(1-mu)*b2/S)*Z+multiplier*(-2*s*A*za*mu*b2/a2+alpha*B*zb)
            L,M = y
            deriv = s*(-np.exp(-(s+1)*L)+np.exp(-(s+1)*M))
            return step*Zw/deriv*np.array([np.exp(-L),-np.exp(-M)])
        sol = solve_ivp(rhs,(0,1),logs,method="DOP853",rtol=rtol,atol=rtol*.02)
        if not sol.success:
            raise RuntimeError(sol.message)
        logs = sol.y[:,-1]
        w = end
        nfev += sol.nfev
        if k>=3:
            sampled.append(tuple(complex(t) for t in logs))
    return b0,x0,F,sampled,nfev


def one_exponent(mu_text, alpha_text, irr=False):
    with mp.workdps(110):
        mu = mp.mpf(mu_text)
        alpha = mp.sqrt(2) if irr else mp.mpf(alpha_text)
        digits = (4,8,12,16)
        paths = [lifted_path(float(mu),float(alpha),digits,tol) for tol in (1e-8,1e-10,1e-12)]
        # Reconstruct the starting physical level using the defining inputs at full precision.
        b0 = mp.mpf(".26")/mp.sqrt(1+mu)
        a0 = mp.sqrt(1-mu*b0*b0)
        S0 = a0*a0+b0*b0
        x0 = (S0-2*a0*b0*mp.mpf(".58"))/(2*S0)
        s = alpha/2
        A,B,C = 2**(-alpha),mu**2*2**(-alpha),2*mu
        F = A*a0**(-alpha)+B*b0**(-alpha)+C*(2*S0)**(-s)*(x0**(-s)+(1-x0)**(-s))
        dstar = alpha**2*B**2/(mu*(C/B)**(1/s))
        kstar = dstar**4/4
        rows = []
        for i,n in enumerate(digits):
            b = mp.mpf(10)**(-n)
            a2 = 1-mu*b*b
            S = a2+b*b
            Z = (2*S)**s*(F-A*a2**(-s)-B*b**(-alpha))/C
            estimates = [path[3][i] for path in paths]
            small_index = int(estimates[-1][1].real<estimates[-1][0].real)
            logs = estimates[-1]
            L = mp.mpc(logs[small_index])
            other = logs[1-small_index]
            winding = int(mp.nint((other.imag-mp.arg(1-mp.exp(L)))/(2*mp.pi)))
            for _ in range(9):
                x = mp.exp(L)
                M = mp.log(1-x)+2j*mp.pi*winding
                u,v = mp.exp(-s*L),mp.exp(-s*M)
                L -= (u+v-Z)/(-s*u+s*v*x/(1-x))
            x = mp.exp(L)
            M = mp.log(1-x)+2j*mp.pi*winding
            zsmall = (2*S)**(-s)*mp.exp(-s*L)
            zlarge = (2*S)**(-s)*mp.exp(-s*M)
            small,large = 2*S*x,2*S*(1-x)
            c2,d2,zc,zd = (small,large,zsmall,zlarge) if small_index==0 else (large,small,zlarge,zsmall)
            z = (a2**(-s),b**(-alpha),zc,zd)
            D,E,K = invariants(mu,alpha,(a2,b*b,c2,d2),z,F,mp.mpf(".25"))
            force_residual = abs(A*z[0]+B*z[1]+C*(zc+zd)-F)/(1+abs(B*z[1]))
            d_error = abs(abs(D)*b**(2*alpha+4)/dstar-1)
            k_error = abs(abs(K)*b**(8*alpha+16)/kstar-1)
            assert force_residual < mp.mpf("1e-90")
            differences = [float(max(abs(v[small_index]-complex(L)),abs(v[1-small_index]-complex(M))))
                           for v in estimates]
            assert differences[-1]<1e-8 and max(differences)<1e-4
            rows.append(dict(b_power=-n,small_pair=("c","d")[small_index],relative_D_error=float(d_error),
                             relative_K_error=float(k_error),relative_level_residual=mp.nstr(force_residual,5),
                             ODE_log_errors_vs_polished=differences,
                             polished_small_log=[mp.nstr(L.real,24),mp.nstr(L.imag,24)]))
        assert rows[-1]["relative_K_error"]<1e-4
        return dict(mu=mu_text,alpha="sqrt(2)" if irr else alpha_text,physical_start_b=mp.nstr(b0,20),
                    physical_start_x=mp.nstr(x0,20),F=mp.nstr(F,25),omega_squared=.25,
                    abs_D_prefix=mp.nstr(dstar,30),abs_K_prefix=mp.nstr(kstar,30),precision_digits=110,
                    DOP853_tolerances=[1e-8,1e-10,1e-12],evaluations=[p[4] for p in paths],samples=rows)
