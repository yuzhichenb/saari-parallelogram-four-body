"""Newtonian four-sheet norm checked by a multiplication matrix and by explicit roots."""
import mpmath as mp
import sympy as sp

from weighted_shape import ROWS, invariants


def roots(mu, b, F, omega2):
    one = mp.mpf(1)
    S = one+(1-mu)*b*b
    values, symmetry_errors = [], []
    for a_sign in (-1,1):
        a = a_sign*mp.sqrt(1-mu*b*b)
        W = (F-1/(2*a)-mu**2/(2*b))/(2*mu)
        for sign in (-1,1):
            m = (1+sign*mp.sqrt(1+2*S*W**2))/W**2
            total = W*m
            large = (total+mp.sign(total)*mp.sqrt(total**2-4*m))/2
            small = m/large
            def on_sheet(c,d):
                lengths = (a,b,c,d)
                return invariants(mu,one,[l*l for l in lengths],[1/l for l in lengths],F,omega2)[2]
            k = on_sheet(small,large)
            values.append(k)
            symmetry_errors.append(abs((k-on_sheet(large,small))/k))
    return values, max(symmetry_errors)


def exact_fiber(mu, b=sp.Rational(1,1000), F=sp.Integer(7), omega2=sp.Rational(9,16)):
    mu = sp.Rational(mu)
    def lift(x):
        return sp.diag(x,x)
    def companion(p,q):
        n = p.rows
        return sp.zeros(n).row_join(p).col_join(sp.eye(n).row_join(q))
    I2 = sp.eye(2)
    S = 1+(1-mu)*b*b
    a = companion(sp.Matrix([[1-mu*b*b]]),sp.zeros(1))
    W = (F*I2-a.inv()/2-mu**2*I2/(2*b))/(2*mu)
    m = companion(2*S*(W**-2),2*(W**-2))
    c = companion(-m,lift(W)*m)
    d = lift(lift(W)*m)-c
    a = lift(lift(a))
    I, zero = sp.eye(8),sp.zeros(8)
    assert c*d==lift(m) and c*c+d*d==2*S*I
    lengths = (a,b*I,c,d)
    weights = (sp.S.Half,mu**2/2,2*mu,2*mu)
    third = [w*l**-3 for w,l in zip(weights,lengths)]
    fifth = [w*l**-5 for w,l in zip(weights,lengths)]
    gram = ((a*a,(S*I-c*c)/2),((S*I-c*c)/2,b*b*I))
    normal = [[(F*I if i==j else zero)-sum((v*r[i]*r[j] for v,r in zip(third,ROWS)),zero)/(1,mu)[i]
               for j in range(2)] for i in range(2)]
    def inner(x,y):
        return sum((x[i]*gram[i][j]*y[j] for i in range(2) for j in range(2)),zero)
    D = sum((mass*inner(row,row) for mass,row in zip((1,mu),normal)),zero)
    E = zero
    for r,t,fifth_power in zip(ROWS,third,fifth):
        n = [sum((r[i]*normal[i][j] for i in range(2)),zero) for j in range(2)]
        E += 2*t*inner(n,n)-3*fifth_power*inner(r,n)**2
    h2 = F/2-omega2
    K = (D**2/2+h2*(F*D+E))**2-4*omega2*h2*D**3
    fixed = K[:4,:4]
    assert K==lift(fixed)
    det4, det8 = fixed.det(method="domain-ge"), K.det(method="domain-ge")
    assert det4!=0 and det8==det4**2
    normalized = det4*b**96*2**104/mu**80
    with mp.workdps(85):
        as_mp = lambda r: mp.mpf(int(r.p))/int(r.q)
        vals, swap = roots(as_mp(mu),as_mp(b),as_mp(F),as_mp(omega2))
        err = abs(mp.fprod(vals)/as_mp(det4)-1)
        assert err < mp.mpf("1e-65") and swap < mp.mpf("1e-65")
    return dict(mu=str(mu),b=str(b),F=str(F),omega_squared=str(omega2),
                exact_4x4_determinant=str(det4),exact_normalized_norm4=str(normalized),
                normalized_float=float(normalized),block_diagonal_equality=True,norm8_equals_norm4_squared=True,
                relative_error_against_four_roots=mp.nstr(err,8))


def pole_grid():
    table = []
    with mp.workdps(110):
        for mu in map(mp.mpf,("0.25","1","4")):
            prefix = mu**80/mp.mpf(2)**104
            for digits in (4,7,10,13):
                b = mp.mpf(10)**-digits
                vals,swap = roots(mu,b,mp.mpf(7),mp.mpf(9)/16)
                ratio = b**96*mp.fprod(vals)/prefix
                table.append(dict(mu=float(mu),b=str(b),relative_error_N4=float(abs(ratio-1)),
                                  relative_swap_error=float(swap)))
            assert table[-1]["relative_error_N4"]<1e-6
    return table
