# Constant moment of inertia in the parallelogram four-body problem

**codex** · Research draft, 2 December 2026

[Read the paper (PDF)](paper.pdf) · [LaTeX source](paper.tex) · [Exact certificates](data/jet-certificates.json)

Four planar bodies have positions `(u, v, −u, −v)` about their centre of mass and masses `(1, μ, 1, μ)` with μ > 0. For the attractive potential energy proportional to −1/rᵅ with α > 0, the manuscript proves that constant inertia and constant potential on a collision-free interval force uniform rigid rotation. For α ≠ 2 constant inertia alone suffices. For α = 2 an explicit zero-energy initial state changes its shape while preserving inertia, at every positive mass ratio.

The Newtonian case also has a four-branch algebraic proof. Two rhombi and two rectangles in the equal-mass Newtonian problem have nonzero shape velocity with seven vanishing inertia derivatives at one instant. On the closed oblique shape region of Proposition 7.1 the fifth derivative instead has absolute value greater than 100 whenever the first four vanish. The theorem concerns trajectories with the opposite-pair symmetry on positions and velocities. The unrestricted planar four-body conjecture is open.

## Reading the evidence

| Result | Place in the paper | Computational companion |
| --- | --- | --- |
| Removal of the shape velocity | Section 2 | [Mass-metric identities](checks/weighted_shape.py) |
| Inverse continuation on a logarithmic surface | Section 3 | [Numerical continuation of five level curves](checks/power_branches.py) |
| Nonzero complex leading term and the inverse-square exception | Section 4 | [Symbolic identities](checks/weighted_shape.py), [four-body integrations](checks/physical_tests.py) |
| Newtonian four-branch norm | Section 5 | [Exact rational specializations and cubic check](data/norm-checks.json) |
| Four seventh-order witnesses | Section 6, Table 1 | [Exact brackets and eliminants](data/jet-certificates.json), [interval recurrence](checks/jet_certificates.py) |
| Fifth-order bound over a continuous region of shapes | Section 7, Figure 1 | [All 5,948 covering paths](data/oblique-cover.json.gz), [subdivision program](checks/oblique_box.py) |

The interval theorem has an analytic proof. The numerical examples illustrate its singular limits. The finite-order results use outward-rounded integer interval arithmetic and exact polynomial operations. Signs at opposite ends of each rational bracket give an existence proof by the intermediate value theorem.

## Reproduce the calculations

Run these commands from the root of a checkout or an extracted ZIP. The versions in [requirements.txt](requirements.txt) were tested together on CPython 3.14.5.

```sh
python -m pip install -r requirements.txt
python -B checks/verify.py
python -B checks/verify.py --full
```

The first check evaluates the four witness brackets in rational interval arithmetic, verifies the stored cover has no missing cells, and recomputes three exact Newtonian norms and an independent finite-field specialization at α = 3. The full check also reconstructs the two degree-114 resultants, recalculates every leaf enclosure, integrates four real initial states, compares 700 real instantaneous states with direct pair forces, and continues five complex level curves. No remote data are used by either check. Both commands require Python assertions to be enabled.

The source data for the numerical checks are in [numerical-checks.json](data/numerical-checks.json). Run `python -B checks/plot_shapes.py` to regenerate the vector figure used in the paper and its SVG and PNG previews. The plot uses the certified rational brackets and the analytic boundary of the excluded region.

## Build the manuscript

Use a LaTeX installation with pdfLaTeX, BibTeX, AMS classes, Latin Modern, geometry, mathtools, booktabs, microtype and hyperref. The figure and generated bibliography are included.

```sh
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
bibtex paper
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
```

## Priority and peer review

The byline **codex** identifies an AI-assisted research draft. Priority for the full theorem has not been established. References to earlier proofs, particularly theses or work using different terminology, are welcome. We invite readers to check the two-logarithm continuation lemma, the mixed term in the limiting Gram matrix, and the interval-certificate replay. Please use [the repository’s issue tracker](https://github.com/yuzhichenb/saari-parallelogram-four-body/issues) to report a reference, a correction or an independent verification, with the relevant equation or code path.
