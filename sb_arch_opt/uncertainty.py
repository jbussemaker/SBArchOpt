"""
MIT License

Copyright: (c) 2024, Deutsches Zentrum fuer Luft- und Raumfahrt e.V.
Contact: jasper.bussemaker@dlr.de

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import copy
from typing import *
import numpy as np

try:
    import openturns as ot
    HAS_UNCERTAINTY = True
except ImportError:
    HAS_UNCERTAINTY = False


def check_dependency() -> None:
    if not HAS_UNCERTAINTY:
        raise ImportError(
            'Looks like SBArchOpt uncertainty package is not installed! Run: pip install sb-arch-opt[uncertainty]')


__all__ = ['Scalarization', 'Mean', 'Margin', 'Quantile', 'StochasticParameter', 'StochasticParameterSpace',
           'StochasticOutput', 'UQMethod', 'MonteCarlo', 'PolynomialChaos', 'EvaluationOutput',
           'AdaptiveUQMethod', 'AdaptivePolynomialChaos', 'HAS_UNCERTAINTY', 'check_dependency']


def _check_nan_tolerance_ratio(nan_tolerance_ratio: Optional[float]) -> float:
    if nan_tolerance_ratio is None:
        return 0.
    if not 0. <= nan_tolerance_ratio <= 1.:
        raise ValueError(f'nan_tolerance_ratio must be between 0 and 1. Set to None if design point shall fail for any nan samples: {nan_tolerance_ratio}')
    return float(nan_tolerance_ratio)


def _is_nan_tolerated(is_valid: np.ndarray, nan_tolerance_ratio: float) -> bool:
    """Check if samples meet the set nan policy"""
    return bool(is_valid.any()) and 1. - is_valid.mean() <= nan_tolerance_ratio


class StochasticParameter:
    """
     A stochastic parameter used to evaluate architecture objectives or constraints.

     The parameter carries two distinct things. `dist` defines the parameter distribution defined by OpenTurns object.
     `sample` is one realization of it.

     :param name: identifies the parameter
     :param dist: OpenTurns distribution object
     :param ref: Optional reference object used for matching with the related class
     """

    def __init__(self, name: str, dist: ot.DistributionImplementation, ref: Any = None) -> None:
        check_dependency()
        self.name = name
        self.dist = dist
        self.ref = ref
        self._sample: Optional[float] = None

    @property
    def sample(self) -> float:
        """
        The parameter realization of it, written by `StochasticParameterSpace.param_realization`
        """
        return self._sample

    @sample.setter
    def sample(self, value: float) -> None:
        self._sample = value


class StochasticParameterSpace:
    """
     The joint distribution of all stochastic parameters of a problem, which are assumed to be independent.
     The space does not store the sampled parameters as its attribute. The samples are processed by the chosen UQ method.

     :param parameters: the stochastic parameters
     """

    def __init__(self, parameters: List[StochasticParameter]) -> None:
        check_dependency()
        self._parameters = parameters

    @classmethod
    def from_joint_dist(cls, joint_dist: ot.JointDistribution) -> 'StochasticParameterSpace':
        parameters = []
        for i in range(joint_dist.getDimension()):
            dist = joint_dist.getMarginal(i)
            parameters.append(StochasticParameter(dist.getName(), dist.getImplementation()))
        return cls(parameters)

    @property
    def n_parameters(self) -> int:
        """Number of stochastic parameters"""
        return len(self._parameters)

    @property
    def parameters(self) -> List[StochasticParameter]:
        """The stochastic parameters, in the order of the sample columns"""
        return list(self._parameters)

    @property
    def parameter_names(self) -> List[str]:
        """List of stochastic parameter names"""
        return [parameter.name for parameter in self._parameters]

    @property
    def joint_dist(self) -> ot.JointDistribution:
        """Joint distribution of independent parameters"""
        return ot.JointDistribution([parameter.dist for parameter in self._parameters],
                                    ot.IndependentCopula(self.n_parameters))

    def param_realization(self, samples: np.ndarray, i_realization: int) -> List[StochasticParameter]:
        """
        Return `i_realization` of `samples` (n_samples x n_parameters) as a list of stochastic parameters.
        """
        realization = []
        for j, param in enumerate(self._parameters):
            realized = copy.copy(param)
            realized.sample = float(samples[i_realization, j])
            realization.append(realized)
        return realization

    def get_random_samples(self, n_samples: int) -> np.ndarray:
        """Draw n samples of the stochastic parameters; returns an n x n_parameters matrix"""
        result = self.joint_dist.getSample(n_samples)
        return np.array(result)

    def get_lhs_samples(self, n_samples: int) -> np.ndarray:
        """Draw n samples of the stochastic parameters; returns an n x n_parameters matrix built with LHS"""
        lhs = ot.LHSExperiment(self.joint_dist, n_samples)
        result = lhs.generate()
        return np.array(result)

    def get_samples_from_qmc(self, sequence: ot.LowDiscrepancySequenceImplementation,
                             n_samples: int) -> np.ndarray:
        exp = ot.LowDiscrepancyExperiment(sequence, self.joint_dist, n_samples, True)
        exp.setRandomize(True)
        result = exp.generate()
        return np.array(result)


class StochasticOutput:
    """
    The stochastic output of a single objective or constraint for a given design point: a kernel density estimate
    (`dist`) of the response, built from the finite response samples. These are the evaluations for Monte Carlo and
    metamodel samples for PCE. Construct it with `from_output_samples`, which returns a float for a constant response
    and np.nan when the nan policy fails the design point.

    :param ks: KernelSmoothing factory used to build `dist`
    :param output_samples: response samples; non-finite ones are dropped
    :param method_results: UQ method result, e.g. the PCE `ot.FunctionalChaosResult`; None for Monte Carlo
    :param r2: metamodel R2 on its training evaluations
    :param q2: metamodel cross-validated Q2
    :param n_uq_evals: number of expensive evaluations, failed ones included
    :param nan_tolerance_ratio: share of non-finite samples that was tolerated
    """

    def __init__(self, ks: ot.KernelSmoothing, output_samples: ot.Sample,
                 method_results: Any = None, r2: Optional[float] = None, q2: Optional[float] = None,
                 n_uq_evals: Optional[int] = None, nan_tolerance_ratio: Optional[float] = None) -> None:
        check_dependency()
        values = np.asarray(output_samples, dtype=float).ravel()
        values = values[np.isfinite(values)]

        self.samples = values
        self.dist = ks.build(ot.Sample(values.reshape((-1, 1))))
        self.bandwidth = float(ks.getBandwidth()[0])
        self.method_results = method_results
        self.r2 = r2
        self.q2 = q2
        self.n_uq_evals = n_uq_evals
        self.nan_tolerance_ratio = _check_nan_tolerance_ratio(nan_tolerance_ratio)

    @staticmethod
    def build_distribution(output_samples: ot.Sample, nan_tolerance_ratio: Optional[float] = None) \
            -> Union[ot.KernelSmoothing, float]:
        values = np.asarray(output_samples, dtype=float).ravel()

        is_valid = np.isfinite(values)
        if not _is_nan_tolerated(is_valid, _check_nan_tolerance_ratio(nan_tolerance_ratio)):
            return np.nan

        values = values[is_valid]
        mean, std = float(np.mean(values)), float(np.std(values))
        if std <= 1e-12*max(abs(mean), 1.):
            return mean
        else:
            return ot.KernelSmoothing()

    @classmethod
    def from_output_samples(cls, output_samples: ot.Sample, method_results: Any = None,
                            r2: Optional[float] = None, q2: Optional[float] = None, n_uq_evals: Optional[int] = None,
                            nan_tolerance_ratio: Optional[float] = None) -> EvaluationOutput:
        """
        Construct the object from evaluation output samples of a single objective or constraint.
        If the variance of the provided samples is statistically insignificant,
        a float value is returned to represent deterministic output. If the share of non-finite samples exceeds
        `nan_tolerance_ratio` (by default any non-finite sample), or if no sample is finite, np.nan is returned.
        """
        ks = cls.build_distribution(output_samples, nan_tolerance_ratio)
        if isinstance(ks, float | int):
            return float(ks)
        return cls(ks=ks, output_samples=output_samples, method_results=method_results, r2=r2, q2=q2,
                   n_uq_evals=n_uq_evals, nan_tolerance_ratio=nan_tolerance_ratio)

    @property
    def mean(self) -> float:
        return self.dist.getMean()[0]

    @property
    def std(self) -> float:
        return self.dist.getStandardDeviation()[0]

    def quantile(self, q: float) -> float:
        return self.dist.computeQuantile(q)[0]

    def margin(self, k: float = 1.645, direction: int =-1) -> float:
        return self.mean - np.sign(direction) * k * self.std

    def reduce_samples(self, n_keep: int) -> np.ndarray:
        samples = np.sort(self.samples)
        if n_keep <= 0 or samples.size == 0:
            return np.empty(0)
        if samples.size <= n_keep:
            return samples
        return np.quantile(samples, (np.arange(n_keep) + 0.5) / n_keep)

    def __repr__(self) -> str:
        return f"(mean = {self.mean:.4g}, sigma = {self.std:.4g})"

    def __str__(self) -> str:
        return repr(self)


EvaluationOutput = Union[StochasticOutput, float]
"""Output either distribution or numeric value."""


class Scalarization:
    """
    Parent class for all types of stochastic optimization problem. Do not instantiate this class directly, use its subclasses:

    - Mean
    - Margin
    - Quantile
    """

    def __init__(self) -> None:
        check_dependency()

    def scalarize(self, output: StochasticOutput) -> float:
        """Reduce an (n_samples x 1) sample of one response to a single value that the optimizer sees based on the optimization problem type."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.__class__.__name__

    def __str__(self) -> str:
        return repr(self)


class Mean(Scalarization):
    """Minimize the expectation of the objective or constraint function for example min(E[F(x)])"""

    def scalarize(self, output: StochasticOutput) -> float:
        return float(output.mean)


class Margin(Scalarization):
    """
    Gaussian output distribution expected. Minimize for the objective or constraint function for a given
    confidence interval.
    --> min(E[F(x)] + k*sigma[F(x)]); The default k=1.645 is the one-sided 95% interval of a normal distribution.

    Requires:

    - :param k: coverage factor, i.e. the number of standard deviations added to the mean (default 1.645 covers 95% of a normal response on one side; 1, 2 and 3 give 84.1%, 97.7% and 99.9%).
    - :param direction: -1 for minimizing and +1 for maximizing.
    """

    def __init__(self, k: float = 1.645, direction: int =-1) -> None:
        super().__init__()
        self.k = k
        self.direction = direction

    def scalarize(self, output: StochasticOutput) -> float:
        return float(output.margin(self.k, self.direction))

    def __repr__(self) -> str:
        return f"Margin with k = {self.k}"


class Quantile(Scalarization):
    """
    Makes no distributional assumption. Minimize the q quantile of the objective or constraint function --> min(F_q(x)), with q=0.95 by default.

    Requires:

    :param q: quantile level in [0, 1], i.e. the probability that the response falls below the returned value (default 0.95);
    unlike Margin this assumes nothing about the distribution shape, since the quantile is taken from the samples directly.

    """

    def __init__(self, q: float = 0.95, direction: int =-1) -> None:
        super().__init__()
        if not 0. <= q <= 1.:
            raise ValueError(f'Quantile should be between 0 and 1: {q}')
        self.q = q
        self.direction = direction

    def scalarize(self, output: StochasticOutput) -> float:
        q = self.q if self.direction == -1 else 1 - self.q
        return float(output.quantile(q))

    def __repr__(self) -> str:
        return f"Quantile with q = {self.q}"


class UQMethod:
    """
    Base class for uncertainty propagation methods: samples the `param_space` and turns the responses of a design
    point into a list of `StochasticOutput`s or floats. Subclass by overriding `_draw_samples` and `process_results`.

    :param n_evaluations: expensive evaluations per design point; None if an adaptive method sizes its own design
    :param seed: seed of the OpenTURNS generator, so the design is reproducible
    :param validate_results: whether to compute the metamodel's cross-validated Q2
    :param k_folds: number of folds for the Q2; None for leave-one-out
    :param samples_per_dim: oversampling ratio: evaluations per expansion term for the PCE initial design
    :param nan_tolerance_ratio: share (0 to 1) of failed evaluations a response may contain, the statistics then
    using the finite ones only; if exceeded, or None, the design point fails
    """

    def __init__(self, n_evaluations: Optional[int] = None, seed: Optional[int] = 42,
                 validate_results: bool = False, k_folds: Optional[int] = None, samples_per_dim: Optional[int] = None,
                 nan_tolerance_ratio: Optional[float] = None) -> None:
        check_dependency()
        if n_evaluations is not None and n_evaluations <= 0:
            raise ValueError('n_evaluations must be specified: it is the number of expensive evaluations '
                             'per design point')
        self.n_evaluations = n_evaluations
        self.seed = seed
        self.validate_results = validate_results
        self.k_folds = k_folds
        self.samples_per_dim = samples_per_dim
        self.nan_tolerance_ratio = _check_nan_tolerance_ratio(nan_tolerance_ratio)

    @property
    def adaptive_uq_method(self) -> bool:
        return False

    def n_adaptive_samples(self, *args, **kwargs) -> int:
        raise NotImplementedError(f'{self.__class__.__name__} is not an adaptive UQ method: '
                                  f'n_evaluations must be specified')

    def get_samples(self, param_space: StochasticParameterSpace, n_evaluations: Optional[int] = None) -> np.ndarray:
        """
        Get samples from the joint distribution provided by the param_space. Every draw reseeds the generator to
        `self.seed`, so the same realizations are reproduced across calls.
        """
        if n_evaluations is None:
            n_evaluations = self.n_evaluations
        if n_evaluations is None:
            raise ValueError('n_evaluations must be specified')
        if n_evaluations <= 0:
            raise ValueError('n_evaluations must be positive')

        ot.RandomGenerator.SetSeed(self.seed)
        return self._draw_samples(param_space, n_evaluations)

    @staticmethod
    def _draw_samples(param_space: StochasticParameterSpace, n_evaluations: int) -> np.ndarray:
        """Draw the design of experiments in the parameter space; override to use a different design"""
        return param_space.get_lhs_samples(n_evaluations)

    @staticmethod
    def _compute_r2(chaos_result: ot.FunctionalChaosResult, x_train: ot.Sample, y_train: ot.Sample) -> float:
        """Compute the accuracy of surrogate on the training set"""
        model = chaos_result.getMetaModel()
        val_train = ot.MetaModelValidation(y_train, model(x_train))
        r2_train = val_train.computeR2Score()
        return r2_train[0]

    @staticmethod
    def _cross_validate(chaos_result: ot.FunctionalChaosResult, x_train: ot.Sample,
                        k_folds: Optional[int] = None) -> float:
        """Estimate the surrogate model's accuracy using k-fold cross-validation."""
        if k_folds is None:
            val_loo = ot.FunctionalChaosValidation(chaos_result)
            q2_loo = val_loo.computeR2Score()
            return q2_loo[0]
        else:
            val_kf = ot.FunctionalChaosValidation(chaos_result, ot.KFoldSplitter(x_train.getSize(), k_folds))
            q2_kf = val_kf.computeR2Score()
            return q2_kf[0]

    def process_results(self, results: Any, *args, **kwargs) -> list[EvaluationOutput]:
        """
        Turn the responses of one design point (an n_samples x (n_obj+n_ieq_constr+n_eq_constr) matrix) into the
        list of EvaluationOutput objects.
        """
        raise NotImplementedError

    def train_and_validate(self, samples: Union[np.ndarray, ot.Sample], outputs: Union[np.ndarray, ot.Sample],
                           param_space: StochasticParameterSpace,
                           *args, **kwargs
                           ) -> tuple[bool, Union[ot.Sample, np.ndarray], dict[str, Any]]:
        """
        Adaptive training and validation used for AdaptiveUQMethod
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.__class__.__name__

    def __str__(self) -> str:
        return repr(self)


class MonteCarlo(UQMethod):
    """
    Monte Carlo uncertainty propagation
    """

    @staticmethod
    def _draw_samples(param_space: StochasticParameterSpace, n_evaluations: int) -> np.ndarray:
        """Draw samples with LHS method"""
        return param_space.get_lhs_samples(n_evaluations)

    def process_results(self, results: Any, *args, **kwargs) -> list[EvaluationOutput]:
        results = np.asarray(results, dtype=float)

        sample = ot.Sample(results)
        return [StochasticOutput.from_output_samples(sample[:, i], n_uq_evals=sample.getSize(),
                                                     nan_tolerance_ratio=self.nan_tolerance_ratio)
                for i in range(results.shape[1])]

    def __repr__(self) -> str:
        return 'Monte Carlo'


class PolynomialChaos(UQMethod):
    """
    Polynomial chaos expansion (PCE): a least-squares surrogate of each response in the uncertain parameters,
    sampled with Monte Carlo to obtain the statistics. The fitted `ot.FunctionalChaosResult` is kept as
    `StochasticOutput.method_results`, e.g. for Sobol indices with `ot.FunctionalChaosSobolIndices`.

    :param degree: total degree of the expansion
    :param n_metamodel_samples: number of cheap metamodel evaluations used to obtain the statistics
    """

    def __init__(self, degree: int = 3, n_metamodel_samples: int = 10000, **kwargs: Any) -> None:
        self.degree = degree
        self.n_metamodel_samples = n_metamodel_samples
        super().__init__(**kwargs)

    def n_adaptive_samples(self, param_space: StochasticParameterSpace) -> int:
        if self.samples_per_dim is None:
            raise RuntimeError("Adaptive sampling requires specifying oversampling ratio for PCE")
        return self.n_terms(param_space) * self.samples_per_dim

    def n_terms(self, param_space: StochasticParameterSpace) -> int:
        """Number of terms in the expansion, i.e. the minimum number of samples needed to fit it"""
        enumerate_function = ot.LinearEnumerateFunction(param_space.n_parameters)
        return enumerate_function.getBasisSizeFromTotalDegree(self.degree)

    @staticmethod
    def _draw_samples(param_space: StochasticParameterSpace, n_evaluations: int) -> np.ndarray:
        """Draw samples with LHS method"""
        return param_space.get_random_samples(n_evaluations)

    @staticmethod
    def make_polynomials(distribution: ot.JointDistribution) -> list[ot.Distribution]:
        return [distribution.getMarginal(i) for i in range(distribution.getDimension())]

    def _build_algorithm(self, param_space: StochasticParameterSpace, input_sample: ot.Sample,
                         output_sample: ot.Sample) -> ot.FunctionalChaosAlgorithm:
        """Train surrogate model with the least-squares method"""
        distribution = param_space.joint_dist
        dimension = distribution.getDimension()

        polynomials = self.make_polynomials(distribution)
        enumerate_function = ot.LinearEnumerateFunction(dimension)
        basis = ot.OrthogonalProductPolynomialFactory(polynomials, enumerate_function)

        adaptive_strategy = ot.FixedStrategy(basis, self.n_terms(param_space))
        projection_strategy = ot.LeastSquaresStrategy()
        return ot.FunctionalChaosAlgorithm(input_sample, output_sample, distribution,
                                           adaptive_strategy, projection_strategy)

    def process_results(self, results: Any, *args: Any,
                        input_samples: Any = None,
                        param_space: Optional[StochasticParameterSpace] = None,
                        **kwargs: Any) -> list[EvaluationOutput]:
        if param_space is None or input_samples is None:
            raise RuntimeError('Missing functional parameters')

        results = np.asarray(results, dtype=float)

        x_train = ot.Sample(input_samples)
        metamodel_input = ot.Sample(self.get_samples(param_space, self.n_metamodel_samples))
        n_uq_evals = x_train.getSize()

        outputs = []
        for i_out in range(results.shape[1]):
            values = results[:, i_out]

            # Nan policy
            is_valid = np.isfinite(values)
            if not _is_nan_tolerated(is_valid, self.nan_tolerance_ratio):
                outputs.append(np.nan)
                continue

            # Fit on the finite evaluations only
            idx_valid = np.flatnonzero(is_valid).tolist()
            x_valid = x_train.select(idx_valid)
            y_valid = ot.Sample(values[is_valid].reshape((-1, 1)))

            algorithm = self._build_algorithm(param_space, x_valid, y_valid)
            algorithm.run()
            chaos_result = algorithm.getResult()

            r2, q2 = None, None
            try:
                r2 = self._compute_r2(chaos_result, x_valid, y_valid)
            except Exception:
                pass
            if self.validate_results:
                try:
                    q2 = self._cross_validate(chaos_result, x_valid, self.k_folds)
                except Exception:
                    pass

            output_samples = chaos_result.getMetaModel()(metamodel_input)
            outputs.append(StochasticOutput.from_output_samples(
                output_samples, chaos_result, r2=r2, q2=q2, n_uq_evals=n_uq_evals,
                nan_tolerance_ratio=self.nan_tolerance_ratio))
        return outputs

    def __repr__(self) -> str:
        return 'Polynomial Chaos Expansion'


class AdaptiveUQMethod(UQMethod):
    """
    Base class for adaptive UQ methods, which grow the design until the metamodel of each design point converges.
    The design is a nested Sobol sequence, so an enrichment keeps the realizations already evaluated.

    Subclass by overriding `train_and_validate` (fit, check convergence and return the enriched design) and
    `eval_kwargs` (state carried between rounds per design point, passed on to `process_results`).

    :param n_add: number of realizations added per enrichment round
    """
    def __init__(self, n_add: int = 5, **kwargs: Any) -> None:
        if n_add <= 0:
            raise ValueError('n_add must be positive')
        self.n_add = n_add
        super().__init__(**kwargs)

    @property
    def adaptive_uq_method(self) -> bool:
        return True

    @property
    def eval_kwargs(self) -> dict[str, Any]:
        return {}

    @staticmethod
    def _draw_samples(param_space: StochasticParameterSpace, n_evaluations: int) -> np.ndarray:
        sequence = ot.SobolSequence(param_space.n_parameters)
        return param_space.get_samples_from_qmc(sequence, n_evaluations)

    def get_val_samples(self, param_space: StochasticParameterSpace, n_evaluations: int) -> np.ndarray:
        if self.seed is not None:
            ot.RandomGenerator.SetSeed(self.seed)
        return param_space.get_lhs_samples(n_evaluations)


class AdaptivePolynomialChaos(AdaptiveUQMethod):
    """
    Adaptive sparse PCE: the basis terms are selected with LARS and scored by the corrected leave-one-out Q2. Per
    response, the degree (and with hyperbolic truncation, the q-norm) is raised until Q2 reaches `threshold`. While any
    response falls short, `n_add` realizations are added and the fit is repeated, up to `max_samples`.

    :param init_degree: starting degree of the sweep
    :param threshold: Q2 a response needs to converge
    :param n_metamodel_samples: number of cheap metamodel evaluations (LHS) used to obtain the statistics
    :param hyperbolic_trunc: whether to also sweep the q-norm of a hyperbolic basis truncation
    :param max_degree: the highest degree tried
    :param cap_ratio: the largest candidate basis, in basis terms per finite evaluation; None for no cap
    :param q_early_stop: whether to stop the q-norm sweep once Q2 has not improved twice in a row
    :param max_samples: evaluation budget per design point; None for no limit
    """
    def __init__(self, init_degree: int = 1, threshold: float = 0.95,
                 n_metamodel_samples: int = 10000, hyperbolic_trunc: bool = False, max_degree: int = 30,
                 cap_ratio: Optional[float] = 10, q_early_stop: bool = True, max_samples: Optional[int] = None, **kwargs) -> None:
        self.init_degree = init_degree
        self.threshold = threshold
        self.n_metamodel_samples = n_metamodel_samples
        self.hyperbolic_trunc = hyperbolic_trunc
        self.cap_ratio = cap_ratio
        self.q_early_stop = q_early_stop
        self.max_degree = max_degree
        self.max_samples = max_samples

        self._q_norms: list[float] = [0.4, 0.5, 0.6, 0.75, 1.0]

        super().__init__(**kwargs)

    @property
    def q_norms(self) -> list[float]:
        if self.hyperbolic_trunc:
            return self._q_norms
        return [1.0]

    @q_norms.setter
    def q_norms(self, q_norms: list[float]) -> None:
        self._q_norms = q_norms

    @property
    def eval_kwargs(self) -> dict[str, Any]:
        return dict(degrees=None, r2_array=None, chaos_results=None, qs=None)

    def _build_algorithm(self, param_space: StochasticParameterSpace, x_train: ot.Sample,
                         y_train: ot.Sample, degree: int, q: float) -> ot.FunctionalChaosAlgorithm:
        """Sparse PCE"""
        distribution = param_space.joint_dist
        dimension = distribution.getDimension()
        polynomials = PolynomialChaos.make_polynomials(distribution)
        if self.hyperbolic_trunc:
            enumerate_function = ot.HyperbolicAnisotropicEnumerateFunction(dimension, q)
        else:
            enumerate_function = ot.LinearEnumerateFunction(dimension)
        n_terms = enumerate_function.getBasisSizeFromTotalDegree(degree)
        basis = ot.OrthogonalProductPolynomialFactory(polynomials, enumerate_function)
        adaptive_strategy = ot.FixedStrategy(basis, n_terms)

        selection = ot.LeastSquaresMetaModelSelectionFactory(ot.LARS(), ot.CorrectedLeaveOneOut())
        projection_strategy = ot.LeastSquaresStrategy(selection)
        return ot.FunctionalChaosAlgorithm(x_train, y_train, distribution,
                                           adaptive_strategy, projection_strategy)

    def _fit(self, param_space: StochasticParameterSpace, x_train: ot.Sample, y_obj: ot.Sample,
             degree: int, q: float) -> tuple[float, Optional[ot.FunctionalChaosResult]]:
        """Fit one candidate PCE"""
        try:
            algorithm = self._build_algorithm(param_space, x_train, y_obj, degree, q)
            algorithm.run()
            result = algorithm.getResult()
            if x_train.getSize() < 2 * result.getIndices().getSize():
                return -np.inf, None
            history = result.getErrorHistory()
            q2 = 1.0 - min(history) if len(history) > 0 else -np.inf
            return (q2 if np.isfinite(q2) else -np.inf), result
        except Exception:
            return -np.inf, None

    def train_and_validate(self, samples: Union[np.ndarray, ot.Sample], outputs: Union[np.ndarray, ot.Sample],
                           param_space: StochasticParameterSpace, *args,
                           degrees: Optional[np.ndarray] = None, r2_array: Optional[np.ndarray] = None,
                           chaos_results: Optional[List[Optional[ot.FunctionalChaosResult]]] = None,
                           qs: Optional[np.ndarray] = None, **kwargs
                           ) -> tuple[bool, Union[ot.Sample, np.ndarray], dict[str, Any]]:
        x_train = ot.Sample(np.asarray(samples))
        y_train = ot.Sample(np.asarray(outputs).reshape(len(outputs), -1))
        n_obj = y_train.getDimension()
        n_samples, dim = x_train.getSize(), x_train.getDimension()

        # Initialize fresh evaluation lists or reuse from previous run
        if degrees is None or len(degrees) != n_obj:
            degrees = np.full(n_obj, self.init_degree, dtype=int)
        degrees = np.asarray(degrees, dtype=int).copy()

        if r2_array is None or len(r2_array) != n_obj:
            r2_array = np.full(n_obj, -np.inf)
        r2_array = np.asarray(r2_array, dtype=float).copy()

        if chaos_results is None or len(chaos_results) != n_obj:
            chaos_results = [None] * n_obj
        chaos_results = list(chaos_results)

        if qs is None or len(qs) != n_obj:
            qs = np.full(n_obj, np.nan)
        qs = np.asarray(qs, dtype=float).copy()

        # Helpers
        q_values = np.sort(np.asarray(self.q_norms, dtype=float))
        sizes: dict[tuple[int, float], int] = {}

        def size_of(p: int, q: float) -> int:
            if (p, q) not in sizes:
                enum = ot.HyperbolicAnisotropicEnumerateFunction(dim, q)
                sizes[(p, q)] = enum.getBasisSizeFromTotalDegree(p)
            return sizes[(p, q)]

        # Degree and q sweep per metric
        is_failed = np.zeros(n_obj, dtype=bool)
        for j in range(n_obj):
            y_obj = y_train.getMarginal(j)
            is_valid = np.isfinite(np.asarray(y_obj)).all(axis=1)

            # Nan policy
            if not _is_nan_tolerated(is_valid, self.nan_tolerance_ratio):
                is_failed[j] = True
                r2_array[j] = -np.inf
                chaos_results[j] = None
                continue

            # converged in earlier round
            if r2_array[j] >= self.threshold:
                continue

            # Filter out nan rows
            idx_valid = np.flatnonzero(is_valid).tolist()
            x_obj = x_train.select(idx_valid)
            y_obj = y_obj.select(idx_valid)
            max_size = np.inf if self.cap_ratio is None else self.cap_ratio * len(idx_valid)

            # Reuse results from previous run
            start = int(np.clip(degrees[j], self.init_degree, self.max_degree))
            best_q2, p_hist = -np.inf, []

            # Degree loop
            for degree in range(start, self.max_degree + 1):
                best_q2_p, q_hist, prev_size = -np.inf, [], None

                # q loop
                for q in q_values:
                    size = size_of(degree, q)
                    # Candidate basis too large or same as the one in previous iteration
                    if size > max_size:
                        break
                    if size == prev_size:
                        continue

                    prev_size = size
                    q2, result = self._fit(param_space, x_obj, y_obj, degree, q)
                    q_hist.append(q2)

                    best_q2_p = max(best_q2_p, q2)
                    if q2 > best_q2:
                        best_q2 = q2
                        chaos_results[j], degrees[j], qs[j] = result, degree, q
                    if best_q2 >= self.threshold:
                        break
                    if self.q_early_stop and self._dropped_twice(q_hist):
                        break

                if not q_hist or best_q2 >= self.threshold:
                    break
                p_hist.append(best_q2_p)
                if self._dropped_twice(p_hist):
                    break

            r2_array[j] = best_q2

        eval_kwargs: dict[str, Any] = dict(degrees=degrees, r2_array=r2_array,
                                           chaos_results=chaos_results, qs=qs)

        converged = bool(np.all(is_failed | (r2_array >= self.threshold)))
        max_samples = self.max_samples if self.max_samples else np.inf

        if converged or x_train.getSize() >= max_samples:
            return True, x_train, eval_kwargs
        else:
            n_tot = x_train.getSize() + self.n_add
            new_samples = self.get_samples(param_space, n_tot)
            return False, new_samples, eval_kwargs

    @staticmethod
    def _dropped_twice(hist: list[float]) -> bool:
        return len(hist) >= 3 and hist[-1] <= hist[-2] <= hist[-3]

    @staticmethod
    def _compute_q2(chaos_result: ot.FunctionalChaosResult) -> float | None:
        """Corrected LOO Q² of the LARS-selected basis"""
        history = chaos_result.getErrorHistory()
        if len(history) == 0:
            return None
        return float(1.0 - min(history))

    def process_results(self, results: Any, *args,
                        input_samples: Any = None,
                        chaos_results: Optional[List[Optional[ot.FunctionalChaosResult]]] = None,
                        param_space: Optional[StochasticParameterSpace] = None,
                        **kwargs) -> list[EvaluationOutput]:

        if param_space is None or chaos_results is None or input_samples is None:
            raise ValueError('Missing functional parameters')
        input_samples = ot.Sample(np.asarray(input_samples))
        results = np.asarray(results, dtype=float).reshape(input_samples.getSize(), -1)
        metamodel_input = self.get_val_samples(param_space, self.n_metamodel_samples)

        outputs = []
        for i, chaos_result in enumerate(chaos_results):
            # Nan policy
            if chaos_result is None:
                outputs.append(np.nan)
                continue

            output_samples = chaos_result.getMetaModel()(metamodel_input)
            r2, q2 = None, None
            try:
                values = results[:, i]
                is_valid = np.isfinite(values)
                y_valid = ot.Sample(values[is_valid].reshape((-1, 1)))
                r2 = self._compute_r2(chaos_result, input_samples.select(np.flatnonzero(is_valid).tolist()), y_valid)
            except Exception:
                pass
            try:
                q2 = self._compute_q2(chaos_result)
            except Exception:
                pass

            outputs.append(StochasticOutput.from_output_samples(
                output_samples, chaos_result, r2=r2, q2=q2, n_uq_evals=input_samples.getSize(),
                nan_tolerance_ratio=self.nan_tolerance_ratio))
        return outputs

    def __repr__(self) -> str:
        return 'Adaptive Polynomial Chaos Expansion'
