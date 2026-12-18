# Laboratories

Laboratory material is released progressively during the course. The
corresponding source code is kept in the repository [`labs/` directory](https://github.com/luca-heltai/nmpde/tree/main/labs)
and can be built in the provided deal.II devcontainer.

Start with [Laboratory 1 — From a C++ Source File to a Visualized Data Set](lab-01.md),
which introduces C++, CSV output, and ParaView. [Laboratory 2 — Meshes,
connectivity, and deal.II abstractions](lab-02.md) then introduces VTK,
`Triangulation`, cell iterators, and manifolds.
[Laboratory 3 — Mesh objects, degrees of freedom, and global numbering](lab-03.md)
distinguishes mesh-object indices from local and global DoF indices, develops
degrees of freedom per object, and explores renumbering with a student starter.
[Laboratory 4 — From cell integrals to a Poisson solver](lab-04.md)
uses mapping and quadrature to assemble local contributions, impose Dirichlet
data and complete a solver following deal.II step-3.
[Laboratory 5 — Interpolation errors and convergence](lab-05.md)
reconstructs an interpolant at quadrature points, computes its error in
$L^2$ manually, and studies convergence for several polynomial degrees.
The final step introduces deal.II error integration and the full $H^1$ norm.
[Laboratory 6 — Poisson with nonhomogeneous Dirichlet data](lab-06.md)
uses one manufactured solution to define the forcing and boundary values,
measures convergence in $L^2$ and the full $H^1$ norm, and visualizes a
two-peak solution in ParaView.
[Laboratory 7 — Hanging nodes and cell-residual marking](lab-07-adaptivity.md)
uses affine constraints to impose Dirichlet values and maintain continuity on
locally refined meshes, then compares two marking rules using the cell residual.
[Laboratory 8 — Boundary integrals, flux jumps, and residual estimation](lab-08-faces.md)
extends the adaptive Poisson solver with Neumann data, integrates jumps across
faces and subfaces, and assembles the residual estimator with `MeshWorker::mesh_loop`.
[Laboratory 9 — From adaptive Poisson to linear elasticity](lab-09-elasticity.md)
uses Kelly indicators and Dörfler marking to compare meshes at a prescribed
error, then assembles a vector-valued elasticity problem and checks its boundary traction.
[Laboratory 10 — Taylor–Hood elements for Stokes flow](lab-10.md)
uses velocity and pressure extractors to assemble the mixed system and checks
the two fields with a patch test and a refinement study.
[Laboratory 11 — Stability of mixed finite elements in one dimension](lab-11.md)
compares four finite element pairs for the mixed Laplacian. It measures the
inf–sup constant and coercivity on the discrete kernel, then relates both
to the errors in the flux and pressure.
