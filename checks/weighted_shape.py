"""Mass-metric shape invariants for q=(u,v,-u,-v), masses (1,mu,1,mu)."""
from __future__ import annotations

import sympy as sp


ROWS = ((1, 0), (0, 1), (1, -1), (1, 1))


def invariants(mu, alpha, squared_lengths, inverse_powers, potential, omega2):
    """Use bilinear products throughout. On a complex sheet z_j is an independent lift."""
    q_a, q_b, q_c, _ = squared_lengths
    gram = ((q_a, (q_a + q_b - q_c)/2), ((q_a + q_b - q_c)/2, q_b))
    masses = (1, mu)
    weights = (2**(-alpha), mu**2 * 2**(-alpha), 2*mu, 2*mu)
    f = alpha * potential
    h2 = f/2 - omega2

    def inner(left, right):
        return sum(left[i]*gram[i][j]*right[j] for i in range(2) for j in range(2))

    normal = []
    for i in range(2):
        row = []
        for j in range(2):
            value = sum(w*z*r[i]*r[j]/ell2 for w,z,r,ell2 in
                        zip(weights, inverse_powers, ROWS, squared_lengths))
            row.append(-alpha*value/masses[i] + (f if i == j else 0))
        normal.append(row)
    D = sum(mass*inner(n,n) for mass,n in zip(masses,normal))
    E = 0
    for w,z,r,ell2 in zip(weights,inverse_powers,ROWS,squared_lengths):
        n = [sum(r[i]*normal[i][j] for i in range(2)) for j in range(2)]
        E += alpha*w*z*((alpha+1)*inner(n,n)/ell2 - (alpha+2)*inner(r,n)**2/ell2**2)
    K = (D**2/2 + h2*(f*D+E))**2 - 4*omega2*h2*D**3
    return D, E, K


def symbolic_checks():
    alpha, mu, B, rho = sp.symbols("alpha mu B rho", nonzero=True)
    mass = sp.diag(1,mu)
    small_pair, short_diagonal = sp.Matrix([[1,-1]]), sp.Matrix([[0,1]])
    gram0 = sp.Matrix([[1,sp.S.Half],[sp.S.Half,0]])
    force0 = -alpha*mass.inv()*B*(short_diagonal.T*short_diagonal
                                  - small_pair.T*small_pair/rho)
    d0 = sp.factor(sp.trace(mass*force0*gram0*force0.T))
    assert sp.cancel(d0-alpha**2*B**2/(mu*rho)) == 0
    newton_d0 = sp.factor(d0.subs({alpha:1, B:mu**2/2, rho:16/mu**2}))
    newton_k0 = sp.factor(newton_d0**4/4)
    assert newton_d0 == mu**5/64 and newton_k0**4 == mu**80/2**104
    x,y = sp.symbols("x y", real=True)
    squared = x*x + y*y
    pair = squared**(-alpha/2)
    grad = sp.Matrix([sp.diff(pair,v) for v in (x,y)])
    J = sp.Matrix([[0,-1],[1,0]])
    v = sp.Matrix([x,y])
    assert sp.simplify(v.dot(grad) + alpha*pair) == 0
    assert all(sp.factor(z) == 0 for z in sp.hessian(pair,(x,y))*J*v-J*grad)
    c,d,m,W,S = sp.symbols("c d m W S")
    basis = sp.groebner((c*c+d*d-2*S, c+d-W*m, c*d-m), c,d,m,
                        domain=sp.QQ.frac_field(W,S),order="lex")
    assert basis.reduce(W**2*m**2-2*m-2*S)[1] == 0
    mu_pos=sp.symbols("m",positive=True)
    a=1/sp.sqrt(1+mu_pos)
    U2=(1+mu_pos**2+8*mu_pos)/(4*a*a)
    rate=sp.sqrt(U2/(mu_pos**2*a*a+mu_pos*a*a))
    du,dv=-mu_pos*a*rate,a*rate
    assert sp.simplify(du**2+mu_pos*dv**2-U2)==0
    assert sp.simplify(4*(a*du+mu_pos*a*dv))==0
    assert sp.simplify((2*du).subs(mu_pos,2)+sp.sqrt(42))==0
    theta=sp.symbols("theta",real=True)
    cutoff_integral=sp.integrate(4*sp.cos(theta)**2,(theta,sp.pi/2,3*sp.pi/2))
    assert cutoff_integral==2*sp.pi
    # At the square initial shape only the two independent radial velocities are nonzero.
    radius,k,exponent=sp.symbols("radius k exponent",positive=True)
    unit_A=2**(-exponent)
    unit_C=2*mu_pos
    u,v=sp.symbols("u v",positive=True)
    square_potential=unit_A*u**(-exponent)+mu_pos**2*unit_A*v**(-exponent)+2*unit_C*(u*u+v*v)**(-exponent/2)
    measured=(sp.diff(square_potential,u)*(-mu_pos*radius*k)+
              sp.diff(square_potential,v)*radius*k).subs({u:radius,v:radius})
    predicted=-exponent*radius**(-exponent)*k*mu_pos*(mu_pos-1)*(unit_A-2**(1-exponent/2))
    assert sp.simplify(sp.expand(measured-predicted))==0
    return dict(gram_leading=str(d0), newton_b6D=str(newton_d0),
                newton_b24K=str(newton_k0), newton_b96N4=str(sp.factor(newton_k0**4)),
                newton_b192N8=str(sp.factor(newton_k0**8)), distance_basis=[str(v.as_expr()) for v in basis.polys],
                homogeneous_identity_residual="0",rotation_hessian_residual=["0","0"],
                exponent2_example=dict(H="0",Iprime="0",I="2",d13_prime_mu2="-sqrt(42)"),
                cutoff_integral=str(cutoff_integral),square_radial_Udot_residual="0")
