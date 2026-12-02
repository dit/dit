"""
Base classes for secret key agreement rate optimizers.

Supports pluggable optimization backends (``'numpy'``, ``'jax'``, ``'torch'``)
via the ``backend`` parameter on :meth:`functional` and on the standalone
public functions.

Each public base class is composed of a **Mixin** (containing all the
problem-specific logic and ``super()`` calls) and a concrete optimizer base.
This allows :func:`_make_backend_subclass` to substitute the optimizer base
while preserving the mixin logic — ``super()`` inside the mixin resolves to
whichever backend base is composed with it.
"""

import threading
from abc import abstractmethod

import numpy as np

from ...algorithms import BaseAuxVarOptimizer
from ...algorithms.optimization import parallel_sweep
from ...distribution import Distribution
from ...exceptions import ditException
from ...math import prod
from ...utils import unitful
from .._backend import _make_backend_subclass

__all__ = (
    "BaseIntrinsicMutualInformation",
    "BaseMoreIntrinsicMutualInformation",
    "BaseOneWaySKAR",
)


# ── Mixin classes (backend-agnostic logic) ────────────────────────────────


class OneWaySKARMixin:
    """
    Mixin containing one-way SKAR optimizer logic.

    Must be composed with a ``BaseAuxVarOptimizer``-compatible base class.
    """

    def __init__(self, dist, rv_x=None, rv_y=None, rv_z=None, bound_u=None, bound_v=None):
        """
        Initialize the optimizer.

        Parameters
        ----------
        dist : Distribution
            The distribution to compute the intrinsic mutual information of.
        rv_x : iterable
            The variables to consider `X`.
        rv_y : iterable
            The variables to consider `Y`.
        rv_z : iterable
            The variables to consider `Z`.
        bound_u : int, None
            Specifies a bound on the size of the auxiliary random variable. If
            None, then the theoretical bound is used.
        bound_v : int, None
            Specifies a bound on the size of the auxiliary random variable. If
            None, then the theoretical bound is used.
        """
        super().__init__(dist, [rv_x, rv_y], rv_z)

        theoretical_bound_u = self._get_u_bound()
        bound_u = min(bound_u, theoretical_bound_u) if bound_u else theoretical_bound_u

        theoretical_bound_v = self._get_v_bound()
        bound_v = min(bound_v, theoretical_bound_v) if bound_v else theoretical_bound_v

        self._construct_auxvars([({0}, bound_u), ({3}, bound_v)])
        self._x = {0}
        self._y = {1}
        self._z = {2}
        self._u = {3}
        self._v = {4}
        self._default_hops *= 2

    @abstractmethod
    def _get_u_bound(self):
        """
        Bound of |U|

        Returns
        -------
        bound : int
            The bound
        """
        pass

    @abstractmethod
    def _get_v_bound(self):
        """
        Bound of |V|

        Returns
        -------
        bound : int
            The bound
        """
        pass


class IntrinsicMIMixin:
    """
    Mixin containing intrinsic mutual information optimizer logic.

    Must be composed with a ``BaseAuxVarOptimizer``-compatible base class.
    """

    name = ""

    # The intrinsic measures are non-convex minimizations whose global optimum
    # often requires a particular coarse-graining of the conditional variable.
    # A single basin-hopping run from a random start lands in a local minimum
    # too often (see flaky test_itc*). Use a multi-start "shotgun"; combined
    # with ``_objective_bound = 0.0`` it early-stops as soon as the true optimum
    # is reached, so the added starts cost little on the common zero cases.
    _shotgun = 10

    def __init__(self, dist, rvs=None, crvs=None, bound=None):
        """
        Initialize the optimizer.

        Parameters
        ----------
        dist : Distribution
            The distribution to compute the intrinsic mutual information of.
        rvs : list, None
            A list of lists. Each inner list specifies the indexes of the random
            variables used to calculate the intrinsic mutual information. If None,
            then it is calculated over all random variables, which is equivalent
            to passing `rvs=dist.rvs`.
        crvs : list
            A single list of indexes specifying the random variables to
            condition on.
        bound : int, None
            Specifies a bound on the size of the auxiliary random variable. If None,
            then the theoretical bound is used.
        """
        if not crvs:
            msg = "Intrinsic mutual informations require a conditional variable."
            raise ditException(msg)

        super().__init__(dist, rvs, crvs)

        crv_index = len(self._shape) - 1
        crv_size = self._shape[crv_index]
        bound = min([bound, crv_size]) if bound is not None else crv_size

        self._construct_auxvars([({crv_index}, bound)])

        self._objective_bound = 0.0

    def _seed_initials(self):
        """
        Seed the search with the constant and identity corruptions, whose
        objectives are the mutual information and the conditional mutual
        information, the two trivial upper bounds on the intrinsic mutual
        information :cite:`maurer1997intrinsic`.

        Returns
        -------
        seeds : list of np.ndarray
            The constant and identity optimization vectors.
        """
        return [self.construct_constant_initial(), self.construct_copy_initial()]

    def optimize(self, *args, **kwargs):
        """
        Perform the optimization.

        The multi-start search that seeds basin hopping always includes the
        constant and identity corruptions (see :meth:`_seed_initials`).

        Parameters
        ----------
        x0 : np.ndarray, None
            Initial optimization vector. If None, use a random vector.
        niter : int, None
            The number of basin hops to perform while optimizing. If None,
            hop a number of times equal to the dimension of the conditioning
            variable(s).
        """
        result = super().optimize(*args, **kwargs)

        # test against known upper bounds as well, in case space wasn't well sampled.
        options = [
            self.construct_constant_initial(),  # mutual information
            self.construct_copy_initial(),  # conditional mutual information
            result.x,  # found optima
        ]

        self._optima = min(options, key=lambda opt: self.objective(opt))

    @classmethod
    def functional(cls):
        """
        Construct a functional form of the optimizer.
        """

        @unitful
        def intrinsic(dist, rvs=None, crvs=None, niter=None, bound=None, backend="numpy", rng=None):
            actual_cls = _make_backend_subclass(cls, backend)
            opt = actual_cls(dist, rvs=rvs, crvs=crvs, bound=bound)
            opt.optimize(rng=rng, niter=niter)
            val = opt.objective(opt._optima)
            return float(val.detach().cpu().item()) if hasattr(val, "detach") else float(val)

        intrinsic.__doc__ = f"""
        Compute the intrinsic {cls.name}.

        Parameters
        ----------
        dist : Distribution
            The distribution to compute the intrinsic {cls.name} of.
        rvs : list, None
            A list of lists. Each inner list specifies the indexes of the random
            variables used to calculate the intrinsic {cls.name}. If None,
            then it is calculated over all random variables, which is equivalent
            to passing `rvs=dist.rvs`.
        crvs : list
            A single list of indexes specifying the random variables to
            condition on.
        niter : int
            The number of optimization iterations to perform.
        bound : int, None
            Bound on the size of the auxiliary variable. If None, use the
            theoretical bound.
        backend : str
            The optimization backend. One of ``'numpy'`` (default),
            ``'jax'``, or ``'torch'``.
        rng : np.random.Generator, int, None
            Source of randomness for the optimizer.

        """

        return intrinsic


class MoreIntrinsicMIMixin:
    """
    Mixin containing reduced/minimal intrinsic MI optimizer logic.

    Must be composed with a ``BaseAuxVarOptimizer``-compatible base class.
    """

    name = ""

    # The optimizer of the matching intrinsic measure, if any. Taking U to be its optimal
    # corruption of Z makes I[XY:U|Z] vanish, so the objective is then the intrinsic measure,
    # which bounds this one from above; the functional starts one run from there.
    _intrinsic = None

    def __init__(self, dist, rvs=None, crvs=None, bound=None):
        """
        Initialize the optimizer.

        Parameters
        ----------
        dist : Distribution
            The distribution to compute the intrinsic mutual information of.
        rvs : list, None
            A list of lists. Each inner list specifies the indexes of the random
            variables used to calculate the intrinsic mutual information. If None,
            then it is calculated over all random variables, which is equivalent
            to passing `rvs=dist.rvs`.
        crvs : list
            A single list of indexes specifying the random variables to
            condition on.
        bound : int, None
            Specifies a bound on the size of the auxiliary random variable. If None,
            then the theoretical bound is used.
        """
        if not crvs:
            msg = "Intrinsic mutual informations require a conditional variable."
            raise ditException(msg)

        super().__init__(dist, rvs, crvs)

        theoretical_bound = prod(self._shape)
        bound = min([bound, theoretical_bound]) if bound else theoretical_bound

        self._construct_auxvars([(self._rvs | self._crvs, bound)])

    @abstractmethod
    def measure(self, rvs, crvs):
        """
        Abstract method for computing the appropriate measure of generalized
        mutual information.

        Parameters
        ----------
        rvs : set
            The set of random variables.
        crvs : set
            The set of conditional random variables.

        Returns
        -------
        gmi : func
            The generalized mutual information.
        """
        pass

    @classmethod
    def _intrinsic_corruption(cls, dist, rvs, crvs, niter=None, backend="numpy", rng=None):
        """
        The optimal corruption p(zbar | z) for the intrinsic measure, without the outcomes
        of zbar it never uses.

        Returns
        -------
        channel : np.ndarray
            The corruption, of shape (|Z|, |Zbar|).
        """
        intrinsic = _make_backend_subclass(cls._intrinsic, backend)(dist, rvs=rvs, crvs=crvs)
        intrinsic.optimize(niter=niter, rng=rng)
        x = intrinsic._optima
        x = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, dtype=float)
        channel = x.reshape(intrinsic._aux_vars[0].shape)
        sums = channel.sum(axis=-1, keepdims=True)
        channel = np.divide(channel, sums, out=np.full_like(channel, 1 / channel.shape[-1]), where=sums > 0)
        return channel[:, channel.sum(axis=0) > 0]

    def _corruption_initial(self, channel):
        """
        The optimization vector taking U to be the corruption `channel` of Z.

        Parameters
        ----------
        channel : np.ndarray
            A corruption p(zbar | z), with no more outcomes than U.

        Returns
        -------
        x : np.ndarray
            The optimization vector.
        """
        # the channel of U has one axis for each variable it depends on, ending with Z, then one for U
        x = np.zeros(self._aux_vars[0].shape)
        x[..., : channel.shape[1]] = channel
        return x.ravel()

    def optimize(self, x0=None, *args, **kwargs):
        """
        Perform the optimization, keeping the initial vector `x0` if nothing found is better.
        """
        result = super().optimize(x0, *args, **kwargs)
        if x0 is not None:
            self._optima = min((self._optima, x0), key=self.objective)
        return result

    @classmethod
    def functional(cls):
        """
        Construct a functional form of the optimizer.
        """

        @unitful
        def intrinsic(dist, rvs=None, crvs=None, niter=None, bounds=None, backend="numpy", rng=None):
            if bounds is None:
                bounds = (2, 3, 4, None)

            actual_cls = _make_backend_subclass(cls, backend)

            def _run(task, task_rng):
                if task == "intrinsic":
                    channel = cls._intrinsic_corruption(dist, rvs, crvs, niter=niter, backend=backend, rng=task_rng)
                    opt = actual_cls(dist, rvs=rvs, crvs=crvs, bound=max(2, channel.shape[1]))
                    x0 = opt._corruption_initial(channel)
                else:
                    opt = actual_cls(dist, rvs=rvs, crvs=crvs, bound=task)
                    x0 = None
                opt.optimize(x0=x0, niter=niter, rng=task_rng)
                val = opt.objective(opt._optima)
                return float(val.detach().cpu().item()) if hasattr(val, "detach") else float(val)

            tasks = list(bounds) + (["intrinsic"] if cls._intrinsic is not None else [])
            candidates = parallel_sweep(_run, tasks, base_seed=rng)
            return min(candidates)

        intrinsic.__doc__ = f"""
            Compute the {cls.style} intrinsic {cls.name}.

            Parameters
            ----------
            dist : Distribution
                The distribution to compute the {cls.style} intrinsic {cls.name} of.
            rvs : list, None
                A list of lists. Each inner list specifies the indexes of the random
                variables used to calculate the intrinsic {cls.name}. If None,
                then it is calculated over all random variables, which is equivalent
                to passing `rvs=dist.rvs`.
            crvs : list
                A single list of indexes specifying the random variables to
                condition on.
            niter : int
                The number of optimization iterations to perform.
            bounds : [int], None
                Bounds on the size of the auxiliary variable. If None, use the
                theoretical bound. This is used to better sample smaller subspaces.
                When there is a matching intrinsic measure, one more run starts
                from its optimal corruption of the conditional variable, so the
                result never exceeds the intrinsic {cls.name} found; with
                ``bounds=()``, that run is the only one.
            backend : str
                The optimization backend. One of ``'numpy'`` (default),
                ``'jax'``, or ``'torch'``.
            rng : np.random.Generator, int, None
                Source of randomness for the optimizer.

            """

        return intrinsic


class ReducedIntrinsicMIMixin:
    """
    Mixin containing reduced intrinsic MI optimizer logic.

    The reduced intrinsic mutual information is defined as a nested
    minimization,

    .. math::
        I[X:Y \\Downarrow Z] = \\min_{U} I[X:Y \\downarrow ZU] + H[U]
                            = \\min_{U} \\min_{\\bar{Z}} I[X:Y|\\bar{Z}] + H[U],

    with ``U`` drawn from ``p(u|xyz)`` and ``\\bar{Z}`` from ``p(\\bar{z}|zu)``.
    Since ``H[U]`` does not depend on ``\\bar{Z}``, the two minimizations
    combine into a single joint minimization over both channels, so ``U`` and
    ``\\bar{Z}`` are registered as two chained auxiliary variables.

    Must be composed with a ``BaseAuxVarOptimizer``-compatible base class.
    """

    name = ""
    style = "reduced"

    # The objective ``I[X:Y|Zbar] + H[U]`` is non-negative, so the optimizer
    # can early-stop once it reaches zero.
    _objective_bound = 0.0

    # The joint minimization over ``U`` and ``Zbar`` is non-convex; a single
    # basin-hopping run stalls in a poor basin (e.g. 1.0 or 1.39 on
    # intrinsic_3, where 0.98 is reachable) about one time in five. The 0.98
    # basin needs a stochastic, low-entropy ``U``; 10 starts still missed it in
    # 4 of 30 seeded runs, 20 starts in none.
    _shotgun = 20

    def __init__(self, dist, rvs=None, crvs=None, bound=None):
        """
        Initialize the optimizer.

        Parameters
        ----------
        dist : Distribution
            The distribution to compute the reduced intrinsic mutual
            information of.
        rvs : list, None
            A list of lists. Each inner list specifies the indexes of the random
            variables used to calculate the intrinsic mutual information. If None,
            then it is calculated over all random variables, which is equivalent
            to passing `rvs=dist.rvs`.
        crvs : list
            A single list of indexes specifying the random variables to
            condition on.
        bound : int, None
            Specifies a bound on the size of the auxiliary random variable `U`.
            If None, then the theoretical bound is used. The bound on
            :math:`\\bar{Z}` is then :math:`|Z| \\cdot |U|`.
        """
        if not crvs:
            msg = "Intrinsic mutual informations require a conditional variable."
            raise ditException(msg)

        super().__init__(dist, rvs, crvs)

        theoretical_bound = prod(self._shape)
        bound_u = min([bound, theoretical_bound]) if bound else theoretical_bound

        crv_index = len(self._shape) - 1
        u_index = crv_index + 1
        bound_zbar = self._shape[crv_index] * bound_u

        self._construct_auxvars(
            [
                (self._rvs | self._crvs, bound_u),
                ({crv_index, u_index}, bound_zbar),
            ]
        )
        self._u = {u_index}
        self._zbar = {u_index + 1}

    @abstractmethod
    def measure(self, rvs, crvs):
        """
        Abstract method for computing the appropriate measure of generalized
        mutual information.

        Parameters
        ----------
        rvs : set
            The set of random variables.
        crvs : set
            The set of conditional random variables.

        Returns
        -------
        gmi : func
            The generalized mutual information.
        """
        pass

    def _objective(self):
        """
        Minimize :math:`I[X:Y|\\bar{Z}] + H[U]`, or its multivariate analog.

        Returns
        -------
        obj : func
            The objective function.
        """
        mmi = self.measure(self._rvs, self._zbar)
        h = self._entropy(self._u)

        def objective(self, x):
            """
            Compute :math:`I[X:Y|\\bar{Z}] + H[U]`

            Parameters
            ----------
            x : np.ndarray
                An optimization vector.

            Returns
            -------
            obj : float
                The value of the objective.
            """
            pmf = self.construct_joint(x)
            return mmi(pmf) + h(pmf)

        return objective

    def optimize(self, *args, **kwargs):
        """
        Perform the optimization, then compare against known feasible points
        and keep whichever yields the lowest objective.
        """
        super().optimize(*args, **kwargs)

        constant = self.construct_constant_initial()
        copy = self.construct_copy_initial()

        # Constant U with Zbar a copy of Z gives the conditional mutual information.
        a, b = self._parts[1]
        conditional = constant.copy()
        conditional[a:b] = copy[a:b]

        options = [
            constant,  # the unconditioned mutual information
            conditional,
            self._optima,  # found optima
        ]

        self._optima = min(options, key=lambda opt: self.objective(opt))

    @classmethod
    def functional(cls):
        """
        Construct a functional form of the optimizer.
        """

        @unitful
        def reduced_intrinsic(dist, rvs=None, crvs=None, niter=None, bounds=None, backend="numpy", rng=None):
            if bounds is None:
                bounds = (2, 3, 4, None)

            actual_cls = _make_backend_subclass(cls, backend)

            def _run(bound, task_rng):
                opt = actual_cls(dist, rvs=rvs, crvs=crvs, bound=bound)
                opt.optimize(niter=niter, rng=task_rng)
                val = opt.objective(opt._optima)
                return float(val.detach().cpu().item()) if hasattr(val, "detach") else float(val)

            candidates = parallel_sweep(_run, bounds, base_seed=rng)
            return min(candidates)

        reduced_intrinsic.__doc__ = f"""
            Compute the reduced intrinsic {cls.name}.

            Parameters
            ----------
            dist : Distribution
                The distribution to compute the reduced intrinsic {cls.name} of.
            rvs : list, None
                A list of lists. Each inner list specifies the indexes of the random
                variables used to calculate the intrinsic {cls.name}. If None,
                then it is calculated over all random variables, which is equivalent
                to passing `rvs=dist.rvs`.
            crvs : list
                A single list of indexes specifying the random variables to
                condition on.
            niter : int
                The number of optimization iterations to perform.
            bounds : [int], None
                Bounds on the size of the auxiliary variable `U`. If None, use the
                theoretical bound. This is used to better sample smaller subspaces.
            backend : str
                The optimization backend. One of ``'numpy'`` (default),
                ``'jax'``, or ``'torch'``.
            rng : np.random.Generator, int, None
                Source of randomness for the optimizer.

            """

        return reduced_intrinsic


class InnerTwoPartIMIMixin:
    """
    Mixin containing inner two-part intrinsic MI optimizer logic.

    Must be composed with a ``BaseAuxVarOptimizer``-compatible base class.
    """

    name = ""

    def __init__(self, dist, rvs=None, crvs=None, j=None, bound_u=None, bound_v=None):
        """
        Initialize the optimizer.

        Parameters
        ----------
        dist : Distribution
            The distribution to compute the intrinsic mutual information of.
        rvs : list, None
            A list of lists. Each inner list specifies the indexes of the random
            variables used to calculate the intrinsic mutual information. If
            None, then it is calculated over all random variables, which is
            equivalent to passing `rvs=dist.rvs`.
        crvs : list
            A single list of indexes specifying the random variables to
            condition on.
        j : list
            A list with a single index specifying the random variable to
            consider as J.
        bound_u : int, None
            Specifies a bound on the size of the U auxiliary random variable. If
            None, then the theoretical bound is used.
        bound_v : int, None
            Specifies a bound on the size of the V auxiliary random variable. If
            None, then the theoretical bound is used.
        """
        if not crvs:
            msg = "Intrinsic mutual informations require a conditional variable."
            raise ditException(msg)

        super().__init__(dist, rvs + [j], crvs)

        # U is a channel from X, Y only (V - U - XY - ZJ), so it excludes J.
        self._j = {max(self._rvs)}
        xy = self._rvs - self._j

        theoretical_bound_u = prod(self._shape[rv] for rv in xy)
        bound_u = min([bound_u, theoretical_bound_u]) if bound_u else theoretical_bound_u

        theoretical_bound_v = prod(self._shape[rv] for rv in xy) ** 2
        bound_v = min([bound_v, theoretical_bound_v]) if bound_v else theoretical_bound_v

        self._construct_auxvars(
            [
                (xy, bound_u),
                ({len(self._shape)}, bound_v),
            ]
        )
        idx = min(self._arvs)
        self._u = {idx}
        self._v = {idx + 1}

    def _objective(self):
        """
        Maximize I[X:Y|J] + I[U:J|V] - I[U:Z|V], or its multivariate analog.

        Returns
        -------
        obj : func
            The objective function.
        """
        cmi1 = self._conditional_mutual_information(self._u, self._j, self._v)
        cmi2 = self._conditional_mutual_information(self._u, self._crvs, self._v)

        def objective(self, x):
            """
            Compute :math:`I[X:Y|J] + I[U:J|V] - I[U:Z|V]`

            Parameters
            ----------
            x : np.ndarray
                An optimization vector.

            Returns
            -------
            obj : float
                The value of the objective.
            """
            pmf = self.construct_joint(x)

            # I[U:J|V]
            b = cmi1(pmf)

            # I[U:Z|V]
            c = cmi2(pmf)

            return -(b - c)

        return objective

    def _objective_gradient(self):
        """Gradient of ``-(I[U:J|V] - I[U:Z|V])`` w.r.t. the joint."""
        cmi1_grad = self._conditional_mutual_information_grad(self._u, self._j, self._v)
        cmi2_grad = self._conditional_mutual_information_grad(self._u, self._crvs, self._v)

        def grad(pmf):
            return -(cmi1_grad(pmf) - cmi2_grad(pmf))

        return grad


class TwoPartIMIMixin:
    """
    Mixin containing two-part intrinsic MI optimizer logic.

    Must be composed with a ``BaseAuxVarOptimizer``-compatible base class.
    """

    name = ""

    def __init__(self, dist, rvs=None, crvs=None, bound_j=None, bound_u=None, bound_v=None):
        """
        Initialize the optimizer.

        Parameters
        ----------
        dist : Distribution
            The distribution to compute the intrinsic mutual information of.
        rvs : list, None
            A list of lists. Each inner list specifies the indexes of the random
            variables used to calculate the intrinsic mutual information. If
            None, then it is calculated over all random variables, which is
            equivalent to passing `rvs=dist.rvs`.
        crvs : list
            A single list of indexes specifying the random variables to
            condition on.
        bound_j : int, None
            Specifies a bound on the size of the J auxiliary random variable. If
            None, then the theoretical bound is used.
        bound_u : int, None
            Specifies a bound on the size of the U auxiliary random variable. If
            None, then the theoretical bound is used.
        bound_v : int, None
            Specifies a bound on the size of the V auxiliary random variable. If
            None, then the theoretical bound is used.
        """
        if not crvs:
            msg = "Intrinsic mutual informations require a conditional variable."
            raise ditException(msg)

        from .skar_lower_bounds import necessary_intrinsic_mutual_information

        self._objective_bound = necessary_intrinsic_mutual_information(dist, rvs, crvs)

        super().__init__(dist, rvs, crvs)

        theoretical_bound_j = prod(self._shape)
        bound_j = min([bound_j, theoretical_bound_j]) if bound_j else theoretical_bound_j

        self._construct_auxvars([(self._rvs | self._crvs, bound_j)])
        self._j = self._arvs

        self._bound_u = bound_u
        self._bound_v = bound_v

    # Maximum number of distinct inner-solve results to memoize per thread.
    _inner_cache_size = 64

    def _inner_cache_dict(self):
        """Return this thread's inner-solve cache (thread-local, see construct_joint cache)."""
        store = self.__dict__.get("_inner_cache")
        if store is None:
            store = self._inner_cache = threading.local()
        cache = getattr(store, "cache", None)
        if cache is None:
            cache = store.cache = {}
        return cache

    def _inner_cache_lookup(self, joint_np):
        """Return ``(key, cached_value_or_None)`` for the marginalized joint."""
        cache = self._inner_cache_dict()
        key = joint_np.tobytes()
        return key, cache.get(key)

    def _inner_cache_store(self, key, value):
        """Store *value* under *key*, evicting the oldest entry when full."""
        cache = self._inner_cache_dict()
        if len(cache) >= self._inner_cache_size:
            cache.pop(next(iter(cache)))
        cache[key] = value

    def _objective(self):
        """
        Mimimize :math:`max(I[X:Y|J] + I[U:J|V] - I[U:Z|V])`, or its
        multivariate analog.

        Returns
        -------
        obj : func
            The objective function.
        """
        mmi = self.measure(self._rvs, self._j)

        def objective(self, x):
            """
            Compute max(I[X:Y|J] + I[U:J|V] - I[U:Z|V])

            Parameters
            ----------
            x : np.ndarray
                An optimization vector.

            Returns
            -------
            obj : float
                The value of the objective.

            TODO
            ----
            Save the optimal inner, so that full achieving joint can be constructed.
            """
            joint = self.construct_joint(x)
            joint_np = joint.detach().cpu().numpy() if hasattr(joint, "detach") else np.asarray(joint)

            # The inner two-part solve depends only on the marginalized joint, so
            # memoize its (scalar) result keyed on the joint bytes. This skips a
            # full inner optimization whenever an outer iterate revisits the same
            # joint (thread-local, mirroring the construct_joint cache).
            cache_key, cached = self._inner_cache_lookup(joint_np)
            if cached is not None:
                opt = cached
            else:
                outcomes, pmf = zip(*[(o, p) for o, p in np.ndenumerate(joint_np)], strict=True)
                dist = Distribution(outcomes, pmf)

                inner_cls = _make_backend_subclass(
                    InnerTwoPartIntrinsicMutualInformation,
                    getattr(self, "_backend", "numpy"),
                )
                inner = inner_cls(
                    dist=dist,
                    rvs=[[rv] for rv in self._rvs],
                    crvs=self._crvs,
                    j=self._j,
                    bound_u=self._bound_u,
                    bound_v=self._bound_v,
                )
                inner.optimize(rng=self._rng)
                opt = -inner.objective(inner._optima)
                self._inner_cache_store(cache_key, opt)

            a = mmi(joint)

            return a + opt

        return objective

    @classmethod
    def functional(cls):
        """
        Construct a functional form of the optimizer.
        """

        @unitful
        def two_part_intrinsic(
            dist,
            rvs=None,
            crvs=None,
            niter=None,
            bound_j=None,
            bound_u=None,
            bound_v=None,
            backend="numpy",
            rng=None,
        ):
            bounds = {
                (2, 2, 2),
                (bound_j, bound_u, bound_v),
            }

            actual_cls = _make_backend_subclass(cls, backend)

            def _run(triple, task_rng):
                b_j, b_u, b_v = triple
                opt = actual_cls(dist, rvs=rvs, crvs=crvs, bound_j=b_j, bound_u=b_u, bound_v=b_v)
                opt._backend = backend
                opt.optimize(niter=niter, rng=task_rng)
                val = opt.objective(opt._optima)
                return float(val.detach().cpu().item()) if hasattr(val, "detach") else float(val)

            candidates = parallel_sweep(
                _run, sorted(bounds, key=lambda t: tuple((c is None, c) for c in t)), base_seed=rng
            )

            return min(candidates)

        two_part_intrinsic.__doc__ = f"""
            Compute the two-part intrinsic {cls.name}.

            Parameters
            ----------
            dist : Distribution
                The distribution to compute the two-part intrinsic {cls.name} of.
            rvs : list, None
                A list of lists. Each inner list specifies the indexes of the
                random variables used to calculate the intrinsic {cls.name}. If
                None, then it is calculated over all random variables, which is
                equivalent to passing `rvs=dist.rvs`.
            crvs : list
                A single list of indexes specifying the random variables to
                condition on.
            niter : int
                The number of optimization iterations to perform.
            bound_j : int, None
                Specifies a bound on the size of the J auxiliary random
                variable. If None, then the theoretical bound is used.
            bound_u : int, None
                Specifies a bound on the size of the U auxiliary random
                variable. If None, then the theoretical bound is used.
            bound_v : int, None
                Specifies a bound on the size of the V auxiliary random
                variable. If None, then the theoretical bound is used.
            backend : str
                The optimization backend. One of ``'numpy'`` (default),
                ``'jax'``, or ``'torch'``.
            rng : np.random.Generator, int, None
                Source of randomness for the optimizer.

            """

        return two_part_intrinsic


# ── Backward-compatible composed classes (numpy backend) ──────────────────


class BaseOneWaySKAR(OneWaySKARMixin, BaseAuxVarOptimizer):
    """
    Compute lower bounds on the secret key agreement rate of the form:

    .. math::
        max_{V - U - X - YZ} objective()

    Uses the default NumPy / SciPy optimization backend.
    """

    construct_initial = BaseAuxVarOptimizer.construct_copy_initial


class BaseIntrinsicMutualInformation(IntrinsicMIMixin, BaseAuxVarOptimizer):
    """
    Compute a generalized intrinsic mutual information:

    .. math::
        IMI[X:Y|Z] = min_{p(z_bar|z)} I[X:Y|Z]

    Uses the default NumPy / SciPy optimization backend.
    """

    pass


class BaseMoreIntrinsicMutualInformation(MoreIntrinsicMIMixin, BaseAuxVarOptimizer):
    """
    Compute the reduced and minimal intrinsic mutual informations, upper bounds
    on the secret key agreement rate:

    .. math::
        I[X : Y \\downarrow\\downarrow\\downarrow Z] = min_U I[X:Y|U] + I[XY:U|Z]

    Uses the default NumPy / SciPy optimization backend.
    """

    pass


class BaseReducedIntrinsicMutualInformation(ReducedIntrinsicMIMixin, BaseAuxVarOptimizer):
    """
    Compute the reduced intrinsic mutual information, an upper bound on the
    secret key agreement rate:

    .. math::
        I[X : Y \\Downarrow Z] = min_U I[X : Y \\downarrow ZU] + H[U]
                              = min_{U, \\bar{Z}} I[X : Y | \\bar{Z}] + H[U]

    Uses the default NumPy / SciPy optimization backend.
    """

    pass


class BaseMinimalIntrinsicMutualInformation(BaseMoreIntrinsicMutualInformation):
    """
    Compute the minimal intrinsic mutual information, a upper bound on the
    secret key agreement rate:

    .. math::
        I[X : Y \\downarrow\\downarrow\\downarrow Z] = min_U I[X:Y|U] + I[XY:U|Z]
    """

    style = "minimal"

    def _objective(self):
        """
        Compute I[X:Y|U] + I[XY:U|Z], or its multivariate analog.

        Returns
        -------
        obj : func
            The objective function.
        """
        mmi = self.measure(self._rvs, self._arvs)
        cmi = self._conditional_mutual_information(self._rvs, self._arvs, self._crvs)

        def objective(self, x):
            """
            Compute :math:`I[X:Y|U] + I[XY:U|Z]`

            Parameters
            ----------
            x : np.ndarray
                An optimization vector.

            Returns
            -------
            obj : float
                The value of the objective.
            """
            pmf = self.construct_joint(x)

            # I[X:Y|U]
            a = mmi(pmf)

            # I[XY:U|Z]
            b = cmi(pmf)

            return a + b

        return objective


class InnerTwoPartIntrinsicMutualInformation(InnerTwoPartIMIMixin, BaseAuxVarOptimizer):
    """
    Compute the two-part intrinsic mutual informations, an upper bound on the
    secret key agreement rate:

    .. math::
        I[X : Y \\downarrow\\downarrow\\downarrow\\downarrow Z] =
          inf_{J} max_{V - U - XY - ZJ} I[X:Y|J] + I[U:J|V] - I[U:Z|V]

    Uses the default NumPy / SciPy optimization backend.
    """

    pass


class BaseTwoPartIntrinsicMutualInformation(TwoPartIMIMixin, BaseAuxVarOptimizer):
    """
    Compute the two-part intrinsic mutual informations, an upper bound on the
    secret key agreement rate:

    .. math::
        I[X : Y \\downarrow\\downarrow\\downarrow\\downarrow Z] =
          inf_{J} max_{V - U - XY - ZJ} I[X:Y|J] + I[U:J|V] - I[U:Z|V]

    Uses the default NumPy / SciPy optimization backend.
    """

    pass
