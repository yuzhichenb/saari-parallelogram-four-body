"""Exhaustive interval test of both physical fourth-derivative velocity branches on a shape box."""
from __future__ import annotations

from fractions import Fraction
from math import atan, degrees, factorial

import numpy as np

from jet_certificates import Interval
from shape_jets import jets


def dot(x, y):
    return x[0]*y[0] + x[1]*y[1]


def square_length(x):
    return x[0]**2 + x[1]**2


def axpy(x, scale, y):
    return (x[0]+scale*y[0], x[1]+scale*y[1])


def pair_vectors(u, v):
    return (u, v, axpy(u, -1, v), axpy(u, 1, v))


def branches(t, eta):
    """Return enclosures of I^(5) and the two corresponding actual velocities, modulo sign."""
    one = t*0+1
    a, b = (1-t**2)/(1+t**2), 2*t/(1+t**2)
    cos_phi, sin_phi = (1-eta**2)/(1+eta**2), 2*eta/(1+eta**2)
    u, v = (a, t*0), (b*cos_phi, b*sin_phi)
    x = pair_vectors(u, v)
    skew_area = a*b*sin_phi
    mixed = 2*a*b*cos_phi
    lengths = (a, b, (one-mixed).sqrt(), (one+mixed).sqrt())
    weights = (one/2, one/2, 2, 2)
    inv = [1/l for l in lengths]
    w3 = [w*y**3 for w,y in zip(weights,inv)]
    w5 = [w*y**5 for w,y in zip(weights,inv)]
    w7 = [w*y**7 for w,y in zip(weights,inv)]
    F = sum(w*y for w,y in zip(weights,inv))
    cuu, cvv = -w3[0]-w3[2]-w3[3], -w3[1]-w3[2]-w3[3]
    cuv = w3[2]-w3[3]
    gu = (cuu*u[0]+cuv*v[0], cuv*v[1])
    gv = (cuv*u[0]+cvv*v[0], cvv*v[1])
    grad = pair_vectors(gu,gv)
    normal = pair_vectors(axpy(gu,F,u), axpy(gv,F,v))
    # x_j dot J g_j. Determinants of coefficient pairs avoid a subtractive cancellation.
    cross = [-skew_area*k for k in (cuv, -cuv, w3[1]-w3[0], w3[0]-w3[1])]
    D = square_length(normal[0])+square_length(normal[1])
    if D.sign() != 1:
        return None
    E = sum(3*l5*s**2-l3*square_length(n)
            for l5,l3,s,n in zip(w5,w3,cross,normal))
    discriminant = -D-F*E/D
    if discriminant.sign() != 1:
        return None
    radical = discriminant.sqrt()
    table = []
    for signed_root in (-radical,radical):
        p = signed_root-F
        scale2 = F/(2*(D+p**2))
        scale = scale2.sqrt()
        y = [axpy(g,signed_root,r) for g,r in zip(grad,x)]
        third = sum(9*l5*s*square_length(v0)-15*l7*s**3
                    for l5,l7,s,v0 in zip(w5,w7,cross,y))
        mixed_hessian = sum(s*(3*l5*dot(r,g)+signed_root*l3)
                            for l5,l3,s,r,g in zip(w5,w3,cross,x,grad))
        i5 = 2*scale*(scale2*third+2*mixed_hessian)
        velocity = [(-scale*r[1],scale*r[0]) for r in y[:2]]
        table.append((i5, velocity))
    return table, x[:2], discriminant


def split_box_certificate():
    """Cover the root rectangle by closed dyadic subboxes, with no discarded cells."""
    root = tuple(map(Fraction, ("0.095","0.105","0.45","0.60")))
    target_margin = 100
    stack = [("",root)]
    records = []
    outer = [None,None]
    disc_min = None
    while stack:
        path, (t0,t1,e0,e1) = stack.pop()
        got = branches(Interval.enclose(t0,t1), Interval.enclose(e0,e1))
        if got is not None and all(v.high < -target_margin*v.scale or v.low > target_margin*v.scale
                                   for v,_ in got[0]):
            enclosures = [v for v,_ in got[0]]
            for j,v in enumerate(enclosures):
                old = outer[j]
                outer[j] = v if old is None else Interval(min(old.low,v.low),max(old.high,v.high))
            disc_min = got[2].low if disc_min is None else min(disc_min,got[2].low)
            records.append(dict(path=path,I5=[v.bounds(6) for v in enclosures]))
            continue
        if len(path)>=22:
            raise ArithmeticError(f"Uncertified shape cell {path}: {(t0,t1,e0,e1)}")
        if len(path)%2 == 0:
            mid=(t0+t1)/2
            cells=((t0,mid,e0,e1),(mid,t1,e0,e1))
        else:
            mid=(e0+e1)/2
            cells=((t0,t1,e0,mid),(t0,t1,mid,e1))
        stack.extend([(path+"1",cells[1]),(path+"0",cells[0])])
    assert sum((Fraction(1,2**len(r["path"])) for r in records),Fraction()) == 1
    assert all(v.sign()!=0 for v in outer)
    # Test the mathematical I^(5) formula against Cartesian Taylor differentiation at nine points.
    worst = 0.
    low_order = 0.
    def center(value):
        return (value.low+value.high)/(2*value.scale)
    for t in (root[0],(root[0]+root[1])/2,root[1]):
        for eta in (root[2],(root[2]+root[3])/2,root[3]):
            table,q,_=branches(Interval.enclose(t),Interval.enclose(eta))
            q=np.array([[center(k) for k in row] for row in q])
            for v,vel in table:
                vel=np.array([[center(k) for k in row] for row in vel])
                direct=jets(q,vel,5)*[factorial(i) for i in range(6)]
                worst=max(worst,abs(direct[5]-center(v))/(1+abs(center(v))))
                low_order=max(low_order,float(max(abs(direct[1:5]))))
    assert worst<1e-9 and low_order<1e-8
    return dict(t_and_eta_bounds=[str(v) for v in root],full_binary_split_order=["t","eta"],
                semidiagonal_ratio_b_over_a=[str(2*t/(1-t*t)) for t in root[:2]],
                diagonal_angle_bounds_degrees=[degrees(2*atan(e)) for e in root[2:]],
                target_abs_I5_margin=target_margin,
                leaf_count=len(records),max_depth=max(len(r["path"]) for r in records),
                area_fraction="1",discriminant_lower=Interval(disc_min,disc_min).bounds(6)[0],
                I5_enclosures_in_minus_plus_order=[v.bounds(6) for v in outer],
                velocities="P=lambda J(g+alpha Q), lambda>0, alpha=-sqrt(discriminant) or +sqrt(discriminant); time reversal changes the I5 sign",
                direct_nine_shape_checks=dict(max_abs_I1_I4=low_order,max_scaled_I5_error=float(worst)),
                leaves=records)
