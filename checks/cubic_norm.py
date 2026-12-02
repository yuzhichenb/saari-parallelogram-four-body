"""A finite-field certificate for exact nonvanishing at one rational exponent-three fiber."""
import sympy as sp

from weighted_shape import ROWS


def cubic_specialization():
    prime=1009
    def rem(mat):
        return mat.applyfunc(lambda x:int(x)%prime)
    def residue(x):
        r=sp.Rational(x)
        return int(r.p)*pow(int(r.q),-1,prime)%prime
    mu,F,omega2=2,7,residue(sp.Rational(9,16))
    half=pow(2,-1,prime)
    I6,I=sp.eye(6),sp.eye(12)
    zero=sp.zeros(12)
    b=residue(sp.Rational(20,201))
    S=(1+(1-mu)*b*b)%prime
    weights=(residue(sp.Rational(1,8)),residue(sp.Rational(mu**2,8)),2*mu,2*mu)
    var=sp.symbols("m")
    records=[]
    for sign in (-1,1):
        a=residue(sign*sp.Rational(199,201))
        assert (a*a+mu*b*b)%prime==1
        W=(F-weights[0]*pow(a,-3,prime)-weights[1]*pow(b,-3,prime))*pow(2*mu,-1,prime)%prime
        # (1/c^3+1/d^3) m^3 = (c+d)(2S-m), with m=cd.
        H=sp.Poly(W**2*var**6-2*(S+var)*(2*S-var)**2,var,modulus=prime).monic()
        assert H.degree()==6 and sp.gcd(H,H.diff()).degree()==0
        m=sp.zeros(6)
        for i in range(5):
            m[i+1,i]=1
        for i in range(6):
            m[i,5]=-int(H.nth(i))%prime
        total=rem(W*m**3*(2*S*I6-m).inv_mod(prime))
        assert int((total**2-4*m).det())%prime!=0
        c=sp.zeros(6).row_join(-m).col_join(I6.row_join(total))
        d=sp.diag(total,total)-c
        assert rem(c*c+d*d-2*S*I)==zero and rem(c*d-sp.diag(m,m))==zero
        lengths=(a*I,b*I,c,d)
        inverse=[l.inv_mod(prime) for l in lengths]
        w5=[rem(w*l**5) for w,l in zip(weights,inverse)]
        w7=[rem(w*l**7) for w,l in zip(weights,inverse)]
        gram=((a*a*I,rem(half*(S*I-c*c))),(rem(half*(S*I-c*c)),b*b*I))
        normal=[[rem((3*F*I if i==j else zero)-3*pow((1,mu)[i],-1,prime)*
                     sum((l*r[i]*r[j] for l,r in zip(w5,ROWS)),zero))
                 for j in range(2)] for i in range(2)]
        def inner(x,y):
            return rem(sum((x[i]*gram[i][j]*y[j] for i in range(2) for j in range(2)),zero))
        D=rem(sum((w*inner(v,v) for w,v in zip((1,mu),normal)),zero))
        E=zero
        for r,c5,c7 in zip(ROWS,w5,w7):
            n=[rem(r[0]*normal[0][j]+r[1]*normal[1][j]) for j in range(2)]
            E=rem(E+3*(4*c5*inner(n,n)-5*c7*inner(r,n)**2))
        h2=(3*F*half-omega2)%prime
        base=rem(half*D**2+h2*(3*F*D+E))
        K=rem(base**2-4*omega2*h2*D**3)
        six=K[:6,:6]
        assert K==sp.diag(six,six)
        det=int(six.det())%prime
        kernel=sum(six[j,0]*var**j for j in range(6))
        resultant=int(sp.resultant(H.as_expr(),kernel,var))%prime
        assert resultant==det and det!=0
        records.append(dict(a_sign=sign,monic_m_polynomial=str(H.as_expr()),
                            reduced_K_coefficients=[int(six[j,0]) for j in range(6)],
                            determinant_6_mod_p=det,resultant_mod_p=resultant))
    return dict(alpha=3,mu=mu,F=F,omega2="9/16",a_abs="199/201",b="20/201",prime=prime,
                factors=records,norm12_mod_p=records[0]["determinant_6_mod_p"]*records[1]["determinant_6_mod_p"]%prime)
