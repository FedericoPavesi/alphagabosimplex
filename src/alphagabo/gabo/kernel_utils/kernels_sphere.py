"""
This file is part of the MaternGaBO library.
Authors: Noemie Jaquier, Viacheslav Borovitskiy, Andrei Smolensky, Alexander Terenin, Tamim Asfour, Leonel Rozo, 2021
License: MIT
Contact: noemie.jaquier@kit.edu

Vendored in alphagabo (see alphagabo/gabo/NOTICE.md). Only the Riemannian squared-exponential and Matérn kernels on
the sphere are kept.
"""

import math
import torch
import gpytorch
from gpytorch.constraints import Positive

from alphagabo.gabo.Riemannian_utils.sphere_utils_torch import sphere_distance_torch
from alphagabo.gabo.math_utils.gegenbauer_polynomials import gegenbauer_polynomial


class SphereRiemannianMaternKernel(gpytorch.kernels.Kernel):
    """
    Instances of this class represent a Matérn covariance matrix between input points on the sphere manifold.

    Attributes
    ----------
    self.nu, smoothness parameter
    self.dim, dimension of the sphere S^d on which the data handled by the kernel are living
    self.serie_nb_terms, number of terms used to compute the summation formula of the kernel
    self.cst_nd, precomputed constant term of the summation formula of the kernel (term n, dimension d)
    self.zero_gpolynomials, precompute Gegenbauer polynomial for 0-distance (for the normalizing term of the kernel)
    """
    def __init__(self, dim, nu=None, serie_nb_terms=10, nu_prior=None, **kwargs):
        """
        :param dim: dimension of the sphere S^d on which the data handled by the kernel are living
        :param nu: smoothness parameter, it will be selected automatically (optimized) if it is not given.
        :param serie_nb_terms: number of terms used to compute the summation formula of the kernel
        :param nu_prior: prior function on the smoothness parameter
        :param kwargs: additional arguments passed to gpytorch.kernels.Kernel
        """
        self.has_lengthscale = True
        super(SphereRiemannianMaternKernel, self).__init__(has_lengthscale=True, ard_num_dims=None, **kwargs)

        # Register smoothness parameter
        self.register_parameter(name="raw_nu", parameter=torch.nn.Parameter(torch.zeros(*self.batch_shape, 1, 1)))

        if nu_prior is not None:
            self.register_prior("nu_prior", nu_prior, lambda module: module.nu,
                                lambda module, value: module._set_nu(value))

        # A Positive constraint is defined on the smoothness parameter.
        self.register_constraint("raw_nu", Positive())

        # If the smoothness parameter is given, set it and deactivate its optimization by setting requires_grad false
        if nu is not None:
            self.nu = nu
            self.raw_nu.requires_grad = False

        # Dimension of sphere data
        self.dim = dim

        # Number of term used to approximate the infinite serie approximating the kernel
        self.serie_nb_terms = serie_nb_terms

        # Precompute constant terms in the sum of the serie defining the kernel
        self.cst_nd = [compute_riemannian_matern_kernel_constant(n, self.dim) for n in range(self.serie_nb_terms)]

        # Precompute Gegenbauer polynomial for 0-distance (used to compute the normalizing term of the kernel)
        self.zero_gpolynomials = [gegenbauer_polynomial(n, (self.dim-1.)/2., torch.ones(1))
                                  for n in range(self.serie_nb_terms)]

    @property
    def nu(self):
        return self.raw_nu_constraint.transform(self.raw_nu)

    @nu.setter
    def nu(self, value):
        self._set_nu(value)

    def _set_nu(self, value):
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_nu)
        self.initialize(raw_nu=self.raw_nu_constraint.inverse_transform(value))

    def forward(self, x1, x2, diag=False, **params):
        """
        Computes the Matérn kernel matrix between inputs x1 and x2 belonging to a sphere manifold.

        :param x1: input points on the sphere
        :param x2: input points on the sphere
        :param diag: Should we return the whole distance matrix, or just the diagonal? If True, we must have `x1 == x2`
        :return: kernel matrix between x1 and x2
        """
        device = x1.device
        # Compute cos of distance
        cos_distance = torch.cos(sphere_distance_torch(x1, x2, diag=diag))

        # Compute serie and normalization factor
        kernel = torch.zeros_like(cos_distance)
        norm_factor = torch.zeros((1, 1)).to(device)
        exp_term0 = torch.pow(2*self.nu/self.lengthscale**2, -(self.nu + self.dim/2))
        for n in range(self.serie_nb_terms):
            # Compute exponential term normalized by exp_term0 to avoid too small values and numerical errors
            exp_term = torch.pow(2*self.nu/self.lengthscale**2 + n*(n+self.dim-1), -(self.nu + self.dim/2)) / exp_term0
            # Compute Gegenbauer polynomial
            gpolynomial = gegenbauer_polynomial(n, (self.dim - 1.) / 2., cos_distance)

            # Kernel serie's n-th term
            kernel += exp_term * self.cst_nd[n].to(device) * gpolynomial
            # Normalization factor serie's n-th term
            norm_factor += exp_term * self.cst_nd[n].to(device) * self.zero_gpolynomials[n].to(device)

        # Kernel
        return kernel / norm_factor


class SphereRiemannianGaussianKernel(gpytorch.kernels.Kernel):
    """
    Instances of this class represent a Gaussian (RBF) covariance matrix between input points on the sphere manifold.

    Attributes
    ----------
    self.dim, dimension of the sphere S^d on which the data handled by the kernel are living
    self.serie_nb_terms, number of terms used to compute the summation formula of the kernel
    self.cst_nd, precomputed constant term of the summation formula of the kernel (term n, dimension d)
    self.zero_gpolynomials, precompute Gegenbauer polynomial for 0-distance (for the normalizing term of the kernel)
    """
    def __init__(self, dim, serie_nb_terms=10, **kwargs):
        """
        :param dim: dimension of the sphere S^d on which the data handled by the kernel are living
        :param serie_nb_terms: number of terms used to compute the summation formula of the kernel
        :param kwargs: additional arguments passed to gpytorch.kernels.Kernel
        """
        self.has_lengthscale = True
        super(SphereRiemannianGaussianKernel, self).__init__(has_lengthscale=True, ard_num_dims=None, **kwargs)

        # Dimension of sphere data
        self.dim = dim

        # Number of term used to approximate the infinite serie approximating the kernel
        self.serie_nb_terms = serie_nb_terms

        # Precompute constant terms in the sum of the serie defining the kernel
        self.cst_nd = [compute_riemannian_matern_kernel_constant(n, self.dim) for n in range(self.serie_nb_terms)]

        # Precompute Gegenbauer polynomial for 0-distance (used to compute the normalizing term of the kernel)
        self.zero_gpolynomials = [gegenbauer_polynomial(n, (self.dim-1.)/2., torch.ones(1))
                                  for n in range(self.serie_nb_terms)]

    def forward(self, x1, x2, diag=False, **params):
        """
        Computes the Gaussian kernel matrix between inputs x1 and x2 belonging to a sphere manifold.

        :param x1: input points on the sphere
        :param x2: input points on the sphere
        :param diag: Should we return the whole distance matrix, or just the diagonal? If True, we must have `x1 == x2`
        :return: kernel matrix between x1 and x2
        """
        device = x1.device
        # Compute cos of distance
        cos_distance = torch.cos(sphere_distance_torch(x1, x2, diag=diag))

        # Compute serie and normalization factor
        kernel = torch.zeros_like(cos_distance)
        norm_factor = torch.zeros((1, 1)).to(device)
        for n in range(self.serie_nb_terms):
            # Compute exponential term
            exp_term = torch.exp(-self.lengthscale**2/2. * n * (n+self.dim-1))
            # Compute Gegenbauer polynomial
            gpolynomial = gegenbauer_polynomial(n, (self.dim-1.)/2., cos_distance)

            # Kernel serie's n-th term
            kernel += exp_term * self.cst_nd[n].to(device) * gpolynomial
            # Normalization factor serie's n-th term
            norm_factor += exp_term * self.cst_nd[n].to(device) * self.zero_gpolynomials[n].to(device)

        # Kernel
        return kernel / norm_factor


def compute_riemannian_matern_kernel_constant(n, d):
    """
    This function computes the constant terms of the summation formula for the Matérn kernel on the sphere.

    :param n: term n of the summation serie
    :param d: dimension of sphere S^d
    :return: constant term c_nd
    """
    dn = (2*n+d-1) * math.gamma(n+d-1) / math.gamma(d) / math.gamma(n+1)
    # Compute Gegenbauer polynomial
    gpolynomial = gegenbauer_polynomial(n, (d-1.)/2., torch.ones(1))
    # Constant value
    cnd = dn * math.gamma((d-1.)/2.) / (2*math.pow(math.pi, (d-1.)/2.) * gpolynomial)
    return cnd
