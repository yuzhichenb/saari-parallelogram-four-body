"""Exact elimination of spin z and varying shape t on the reversible slice."""
from __future__ import annotations

import math
import sympy as sp
from sympy.polys.fields import field

M = ((1,0),(0,1),(1,-1),(1,1))


def u4_coefficient(a,b,A,B,z):
    zero = 0*a
    inv_spin2 = (1+z*z)/((A*(1/a+1/b)+2*B)/2)
    coords = [((a,zero),(zero,b)),((zero,a-b*z),(-b-a*z,zero))]
    lengths = (a,b,a*0+1,a*0+1)
    sep, sq, power, inv = ([[] for _ in M] for _ in range(4))
    for n in range(5):
        f=[[zero,zero],[zero,zero]]
        value=zero
        for i,(s,k) in enumerate(M):
            r,S,C,U = sep[i],sq[i],power[i],inv[i]
            r.append(tuple(s*coords[n][0][j]+k*coords[n][1][j] for j in (0,1)))
            S.append(sum(r[j][l]*r[n-j][l] for j in range(n+1) for l in (0,1)))
            if n==0:
                U.append(1/lengths[i])
                C.append(1/lengths[i]**3)
            else:
                U.append(sum((j-2*n)*S[j]*U[n-j] for j in range(1,n+1))/(2*n*lengths[i]**2))
                if n<=2:
                    C.append(sum((-j-2*n)*S[j]*C[n-j] for j in range(1,n+1))/(2*n*lengths[i]**2))
            weight=(A,A,B,B)[i]
            value+=weight*U[n]
            if n<=2:
                for l in (0,1):
                    c=-weight*sum(r[j][l]*C[n-j] for j in range(n+1))/2
                    f[0][l]+=s*c
                    f[1][l]+=k*c
        if n<=2:
            coords.append(tuple(tuple(v*inv_spin2/((n+1)*(n+2)) for v in row) for row in f))
    return value


def coefficients_to_expr(arr,z):
    den=arr[0].denom
    for c in arr[1:]:
        den=den.lcm(c.denom)
    nums=[c.numer*den.exquo(c.denom) for c in arr]
    common=nums[0]
    for c in nums[1:]:
        common=common.gcd(c)
    out=sum(c.exquo(common).as_expr()*z**i for i,c in enumerate(nums))
    return out,common.as_expr(),den.as_expr()


def exact_eliminant(frame):
    K,t = field("t",sp.QQ)
    T,z = sp.symbols("t z")
    one=K.one
    a,b=(1-t*t)/(1+t*t),2*t/(1+t*t)
    A,B=(one/2,2*one) if frame=="rhombus" else (one,one/2)
    U=A*(1/a+1/b)+2*B
    V=U/2
    F=A*(b/a**2-a/b**2)
    C=F*(a*a-b*b)/(a*b)+6*B
    pcoeff=[F*F/2,2*V*F,F*F/2+V*C]
    samples=[u4_coefficient(a,b,A,B,i) for i in range(6)]
    qcoeff=[K.zero for _ in range(5)]
    for j in range(5):
        basis=sp.Poly(sp.prod(z-i for i in range(5) if i!=j)/math.prod(j-i for i in range(5) if i!=j),z)
        for k in range(5):
            qcoeff[k]+=samples[j]*K(basis.nth(k))
    assert sum(c*5**i for i,c in enumerate(qcoeff))==samples[5]
    P,pc,pd=coefficients_to_expr(pcoeff,z)
    Q,qc,qd=coefficients_to_expr(qcoeff,z)
    R=sp.Poly(sp.resultant(P,Q,z),T,domain=sp.QQ).primitive()[1]
    facs=R.factor_list()[1]
    rows=[]
    for poly,exp in facs:
        ints=poly.intervals(eps=sp.Rational(1,10**12),inf=0,sup=sp.Rational(1,2))
        rows.append(dict(degree=poly.degree(),multiplicity=exp,poly=str(poly.as_expr()),
                         positive_brackets=[[str(lo),str(hi)] for (lo,hi),_ in ints]))
    leading_gcd=sp.Poly(sp.gcd(sp.Poly(P,z).LC(),sp.Poly(Q,z).LC()),T,domain=sp.QQ).monic()
    assert all(lo==hi==0 for (lo,hi),_ in leading_gcd.intervals(inf=0,sup=sp.Rational(1,2)))
    physical_factor=next(poly for poly,_ in facs if poly.degree()==48)
    assert physical_factor.count_roots(0,sp.Rational(1,2))==2
    assert all(sp.Poly(x,T).degree()==0 for x in (pc,qc))
    interior=[]
    for poly,_ in facs:
        if poly.eval(0)==0 or poly==sp.Poly(T*T+2*T-1,T,domain=sp.QQ):
            continue
        for (lo,hi),_ in poly.intervals(eps=sp.Rational(1,10**13),inf=0,sup=sp.Rational(1,2)):
            assert 0<lo<hi<sp.Rational(1,3)
            interior.append([str(lo),str(hi)])
    assert len(interior)==2
    return dict(frame=frame,input_bidegrees=[[int(sp.degree(p,T)),int(sp.degree(p,z))] for p in (P,Q)],
                common_leading_coefficient_factor=str(sp.factor(leading_gcd.as_expr())),
                isolated_shape_roots=interior,
                content=[str(sp.factor(x)) for x in (pc,qc)],denominators=[str(sp.factor(x)) for x in (pd,qd)],
                resultant_degree=R.degree(),factors=rows,
                generators=[str(sp.Poly(p,z).as_expr()) for p in (P,Q)])
