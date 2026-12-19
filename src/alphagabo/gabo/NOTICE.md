# Vendored code: BoManifolds (MaternGaBO)

This folder contains a subset of the `BoManifolds` package from

- **MaternGaBO** — https://github.com/NoemieJaquier/MaternGaBO (commit `84bffda`, MIT License, © 2021 Noémie Jaquier)
- which extends **GaBOtorch** — https://github.com/NoemieJaquier/GaBOtorch (MIT License, © 2020 Noémie Jaquier)

The folder layout and file names follow upstream, so each file can be compared with its original.

| File | Content kept |
|---|---|
| `kernel_utils/kernels_sphere.py` | `SphereRiemannianGaussianKernel`, `SphereRiemannianMaternKernel` |
| `math_utils/gegenbauer_polynomials.py` | Gegenbauer polynomials (unchanged) |
| `Riemannian_utils/sphere_utils_torch.py` | `sphere_distance_torch` |
| `manifold_optimization/manifold_optimize.py` | multi-start acquisition optimization on a manifold |
| `manifold_optimization/robust_trust_regions.py` | `TrustRegions` |
| `manifold_optimization/constrained_trust_regions.py` | `StrictConstrainedTrustRegions` |
| `euclidean_optimization/euclidean_constrained_optimize.py` | constrained Euclidean (SLSQP) acquisition optimization |

## Changes with respect to upstream

| Change | Reason |
|---|---|
| Ported from the pymanopt fork used upstream (0.2.x API) to pymanopt 2.2.1: `solve` → `run`, `rand` → `random_point`, `inner` → `inner_product`, `retr` → `retraction`, `zerovec` → `zero_vector`, `problem.grad/hess` → `problem.riemannian_gradient/riemannian_hessian`, new logging and stopping API | works with the released pymanopt, no patched copy needed |
| The acquisition cost returns a detached CPU value when pymanopt only evaluates it, and keeps the autograd graph when pymanopt differentiates it | replaces the local patch of `pymanopt/autodiff/backends/_pytorch.py` |
| No module-level `torch.set_default_dtype` or device selection; the device comes from `alphagabo.utils.get_device()` | importing the package has no global side effects |
| `joint_optimize(..., project_candidates=...)` | optional projection of SLSQP solutions back onto the search domain (`safe_joint_optimize` of the robotics experiment) |
| Unused code removed (other manifolds and kernels, finite-difference Hessian, pre/post-processing hooks of the manifold optimizer, `ConstrainedTrustRegions`) | only what alpha-GaBO uses is kept |
