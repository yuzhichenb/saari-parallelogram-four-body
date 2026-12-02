"""Newtonian parallelogram: normalized shapes and true Cartesian time derivatives."""
from __future__ import annotations

import math
import numpy as np

M = np.array([[2., 0.], [0., 2.], [1., 1.], [1., -1.]])
MULT = np.array([1., 1., 2., 2.])
TURN = np.array([[0., 1.], [-1., 0.]])


def relative(q):
    return M @ q


def forces(q):
    r = relative(q)
    s = np.sum(r*r, axis=-1)
    return -.5*(M.T @ ((MULT*s**(-1.5))[..., None]*r))


def shape_frame(theta, phi):
    """Orthonormal preshape frame: radial coordinate absent, R(0)=1."""
    theta, phi = np.broadcast_arrays(theta, phi)
    a, b = np.cos(theta), np.sin(theta)
    e = np.stack((np.ones_like(a), np.zeros_like(a)), axis=-1)
    f = np.stack((np.cos(phi), np.sin(phi)), axis=-1)
    q = np.stack((a[..., None]*e, b[..., None]*f), axis=-2)
    et = np.stack((-b[..., None]*e, a[..., None]*f), axis=-2)
    ek = et @ TURN
    rot = q @ TURN
    r = relative(q)
    s = np.sum(r*r, axis=-1)
    potential = np.sum(MULT*s**(-.5), axis=-1)
    grad = 2*forces(q)
    gt = np.sum(grad*et, axis=(-1,-2))
    gk = np.sum(grad*ek, axis=(-1,-2))
    norm = np.sqrt(gt*gt+gk*gk)
    tangent = ((-gk)[..., None, None]*et+gt[..., None, None]*ek)/norm[..., None, None]
    return q, rot, tangent, np.sqrt(potential/2), norm


def state(theta, phi, beta):
    q, rot, tangent, speed, _ = shape_frame(theta, phi)
    spin, h = speed*np.cos(beta), speed*np.sin(beta)
    v = spin[..., None, None]*rot + h[..., None, None]*tangent
    return q, v


def jets(q, v, order=8):
    """Ordinary Taylor coefficients of I obtained via I''=4H+2U for k>=3.

    Rebuild the unconstrained Cartesian Taylor series, without holding R fixed.
    Accept single states or batches of states with trailing shape (2,2).
    """
    r = relative(q)
    s0 = np.sum(r*r, axis=-1)
    speed2 = np.sum(v*v, axis=(-1,-2))
    energy = speed2 - np.sum(MULT/np.sqrt(s0), axis=-1)
    icoef = [2*np.sum(q*q, axis=(-1,-2)), 4*np.sum(q*v, axis=(-1,-2))]
    rc = [r, relative(v)]
    sq, inv, cube = [], [], []
    for n in range(order-1):
        sq.append(sum(np.sum(rc[j]*rc[n-j], axis=-1) for j in range(n+1)))
        if n == 0:
            inv.append(1/np.sqrt(sq[0]))
            cube.append(inv[0]**3)
        else:
            inv.append(sum((.5*j-n)*sq[j]*inv[n-j] for j in range(1,n+1))/(n*sq[0]))
            cube.append(sum((-.5*j-n)*sq[j]*cube[n-j] for j in range(1,n+1))/(n*sq[0]))
        u_n = np.sum(MULT*inv[n], axis=-1)
        icoef.append((2*u_n+(4*energy if n == 0 else 0))/((n+1)*(n+2)))
        if n+2 <= order-2:
            pair = sum(rc[j]*cube[n-j][..., None] for j in range(n+1))
            qnext = -.5*(M.T @ (MULT[:, None]*pair))/((n+1)*(n+2))
            rc.append(relative(qnext))
    return np.stack(icoef,axis=-1)


def angle_roots(theta, phi):
    """Two spin angles modulo pi, if simple real zeros exist for I^(4)."""
    q, rot, tangent, speed, _ = shape_frame(theta, phi)
    def eval4(direction):
        return jets(q,speed[..., None,None]*direction,4)[...,4]
    f0, f90 = eval4(rot), eval4(tangent)
    f45 = eval4((rot+tangent)/np.sqrt(2.))
    center = (f0+f90)/2
    c, s = (f0-f90)/2, f45-center
    amplitude = np.sqrt(c*c+s*s)
    with np.errstate(invalid="ignore",divide="ignore"):
        discriminant = 1-(center/amplitude)**2
        arc = np.arccos(np.clip(-center/amplitude,-1,1))
    phase = np.arctan2(s,c)
    return (phase-arc)/2, (phase+arc)/2, discriminant


def derivatives(theta,phi,beta,order=8):
    out = jets(*state(theta,phi,beta),order)
    return out*np.array([math.factorial(i) for i in range(order+1)])


def shape_rates(q,v):
    u,b = q
    du,db = v
    rho = np.sum(q*q)
    scale_dot = 2*np.sum(q*v)
    x = (u@u-b@b)/rho
    y = 2*(u@b)/rho
    return np.array([x,y,(2*(u@du-b@db)-x*scale_dot)/rho,
                     (2*(du@b+u@db)-y*scale_dot)/rho])
