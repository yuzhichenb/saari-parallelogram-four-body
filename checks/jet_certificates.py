"""Rational enclosures and high precision checks for the reversible initial states."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math

import mpmath as mp


@dataclass(frozen=True)
class Interval:
    """Integer endpoints on the lattice 2^-224, rounded outwards at every operation."""
    low: int
    high: int
    scale = 1 << 224

    @classmethod
    def enclose(cls, low, high=None):
        if isinstance(low, cls) and high is None:
            return low
        low = Fraction(low)
        high = low if high is None else Fraction(high)
        assert low <= high
        return cls(math.floor(low*cls.scale), math.ceil(high*cls.scale))

    def __neg__(self):
        return Interval(-self.high, -self.low)

    def __add__(self, other):
        other = self.enclose(other)
        return Interval(self.low+other.low, self.high+other.high)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-self.enclose(other))

    def __rsub__(self, other):
        return self.enclose(other) - self

    def __mul__(self, other):
        other = self.enclose(other)
        products = [x*y for x in (self.low, self.high) for y in (other.low, other.high)]
        return Interval(min(products)//self.scale, -((-max(products))//self.scale))

    __rmul__ = __mul__

    def reciprocal(self):
        assert self.low*self.high > 0, "interval division through zero"
        return Interval(self.scale**2//self.high, -((-self.scale**2)//self.low))

    def __truediv__(self, other):
        return self * self.enclose(other).reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal() * other

    def __pow__(self, n):
        assert isinstance(n, int) and n >= 0
        if n == 0:
            return self.enclose(1)
        if n % 2 == 0:
            lower = 0 if self.low <= 0 <= self.high else min(abs(self.low), abs(self.high))
            higher = max(abs(self.low), abs(self.high))
        else:
            lower, higher = self.low, self.high
        den = self.scale**(n-1)
        return Interval(lower**n//den, -((-higher**n)//den))

    def sqrt(self):
        assert self.low >= 0
        h = math.isqrt(self.high*self.scale)
        return Interval(math.isqrt(self.low*self.scale),h+int(h*h != self.high*self.scale))

    def sign(self):
        return 1 if self.low > 0 else (-1 if self.high < 0 else 0)

    def bounds(self, places=10):
        unit = 10**places
        a = self.low*unit//self.scale
        b = -((-self.high*unit)//self.scale)
        def fmt(n):
            return ("-" if n < 0 else "")+str(abs(n)//unit)+"."+str(abs(n)%unit).zfill(places)
        return [fmt(a),fmt(b)]


def root_of(x):
    return x.sqrt() if isinstance(x,Interval) else mp.sqrt(x)


def geometry(t, frame):
    """t=tan(theta/2); for rectangles U,V are the orthogonal sums/differences."""
    a, b = (1-t*t)/(1+t*t), 2*t/(1+t*t)
    one = t*0+1
    A, B = (one/2,2*one) if frame=="rhombus" else (one,one/2)
    factor = one if frame=="rhombus" else root_of(2*one)
    F = A*(1/a+1/b)+2*B
    return a,b,A,B,F,factor


def shear_root(t, frame, branch):
    a,b,A,B,F,_ = geometry(t,frame)
    f = A*(b/a**2-a/b**2)
    V = F/2
    C = f*(a*a-b*b)/(a*b)+6*B
    q2, q1, q0 = f*f/2+V*C, 2*V*f, f*f/2
    return (-q1+branch*root_of(q1*q1-4*q2*q0))/(2*q2)


PAIR = ((1,0),(0,1),(1,-1),(1,1))


def ordinary_jets(t,z,frame,order):
    """Direct position Taylor coefficients from Q''=grad(U)/2 in tau=Omega*time.

    Uses the squared coordinate norm to compute I. No Lagrange--Jacobi substitution.
    """
    a,b,A,B,F,factor = geometry(t,frame)
    zero = t*0
    coords = [((a,zero),(zero,b)),((zero,a-b*z),(-b-a*z,zero))]
    inv_spin2 = (1+z*z)/(F/2)  # use the unscaled frame potential for the tau dynamics
    lengths = [a,b,t*0+1,t*0+1]
    weights = [A,A,B,B]
    separations = [[] for _ in PAIR]
    squares = [[] for _ in PAIR]
    powers = [[] for _ in PAIR]
    for n in range(order-1):
        f = [[zero,zero],[zero,zero]]
        for i,(s,k) in enumerate(PAIR):
            r,S,B3 = separations[i],squares[i],powers[i]
            r.append(tuple(s*coords[n][0][j]+k*coords[n][1][j] for j in (0,1)))
            S.append(sum(r[j][l]*r[n-j][l] for j in range(n+1) for l in (0,1)))
            if n==0:
                B3.append(1/lengths[i]**3)
            else:
                B3.append(sum((-j-2*n)*S[j]*B3[n-j] for j in range(1,n+1))/(2*n*S[0]))
            for l in (0,1):
                component = -weights[i]*sum(r[j][l]*B3[n-j] for j in range(n+1))/2
                f[0][l] += s*component
                f[1][l] += k*component
        coords.append(tuple(tuple(v*inv_spin2/((n+1)*(n+2)) for v in row) for row in f))
    spin = root_of(factor/inv_spin2)
    derivatives = []
    for n in range(order+1):
        coef = sum(coords[j][i][l]*coords[n-j][i][l] for j in range(n+1)
                   for i in (0,1) for l in (0,1))
        derivatives.append(2*math.factorial(n)*coef*spin**n)
    return derivatives, spin


def reversible_witness(frame, branch, guess):
    table = []
    for digits in (35,65,95):
        with mp.workdps(digits):
            def f(t):
                return ordinary_jets(t,shear_root(t,frame,branch),frame,6)[0][6]
            x = mp.mpf(str(guess))
            t = mp.findroot(f,(x-mp.mpf('.0001'),x+mp.mpf('.0001')),tol=mp.mpf(10)**(-digits+7))
            z = shear_root(t,frame,branch)
            jets,spin = ordinary_jets(t,z,frame,8)
            table.append(dict(digits=digits,t=mp.nstr(t,digits-3),z=mp.nstr(z,digits-3),
                              I6=mp.nstr(jets[6],7),I8=mp.nstr(jets[8],digits-3),
                              max_abs_I1_I7=mp.nstr(max(abs(v) for v in jets[1:8]),8)))
    den=10**18
    low=Fraction(math.floor(Fraction(table[-1]["t"])*den),den)
    high=low+Fraction(1,den)
    l,h=Interval.enclose(low),Interval.enclose(high)
    box=Interval.enclose(low,high)
    ends=[ordinary_jets(v,shear_root(v,frame,branch),frame,6)[0][6] for v in (l,h)]
    assert ends[0].sign()*ends[1].sign()==-1
    zr=shear_root(box,frame,branch)
    js,spin=ordinary_jets(box,zr,frame,8)
    assert js[8].sign()!=0 and (spin*zr).sign()!=0
    other=ordinary_jets(box,shear_root(box,frame,-branch),frame,6)[0][6]
    assert other.sign()!=0
    # Mathematical zeros up to order seven follow from parity, exact virial, the quadratic,
    # and IVT. An interval straddling zero alone would not prove existence.
    return dict(frame=frame,quadratic_sign=branch,t_bracket=[str(low),str(high)],
                endpoint_I6_enclosures=[v.bounds(30) for v in ends],endpoint_I6_signs=[v.sign() for v in ends],
                z_enclosure=zr.bounds(14),spin_enclosure=spin.bounds(14),
                signed_shape_speed_enclosure=(zr*spin).bounds(14),I8_enclosure=js[8].bounds(6),
                opposite_spin_branch_I6=other.bounds(6),precision_table=table)


def old_roots():
    t=Interval.enclose(Fraction(1,7))
    a,b,*_=geometry(t,"rhombus")
    assert a.low <= Fraction(24,25)*a.scale <= a.high
    assert b.low <= Fraction(7,25)*b.scale <= b.high
    rows=[]
    for branch in (-1,1):
        z=shear_root(t,"rhombus",branch)
        js,spin=ordinary_jets(t,z,"rhombus",8)
        assert js[6].sign()!=0 and (z*spin).sign()!=0
        rows.append(dict(z=z.bounds(14),I6=js[6].bounds(6),I7=js[7].bounds(30),
                         I1_I5_enclose_zero=all(v.low<=0<=v.high for v in js[1:6])))
    assert all(v["I1_I5_enclose_zero"] for v in rows)
    return rows
