from collections.abc import Callable
from dataclasses import dataclass, field, replace

from numpy import ndarray

from ..crossover import CrossoverExecutorFactory
from ..evaluation import EvaluationBackend, NumpyBackend, fast_f1_score
from ..evaluation.scorers import ScoreFn
from ..mutations.mutation_factory import MutationExecutorFactory
from ..populations import SamplingStrategy
from ..populations.populations_factory import PopulationGeneratorFactory
from ..rules import Literal, Rule
from ..selections import BaseSelection
from ..utils.validation import (
    BOOL_TYPES,
    check_isinstance,
    check_X_y,
    validate_callable,
)


@dataclass
class BooleanGPConfig:
    """
    Configuration for BooleanGP.

    Attributes:
        score_fn (ScoreFn): Fitness function `(y_true, y_pred) -> float`. It must return a
            finite float for every prediction. Backends replace `fast_f1_score` and
            `fast_accuracy_score` with their own kernels; any other function receives
            the backend's arrays (tensors with `TorchBackend`). Default: `fast_f1_score`.
        train_data (ndarray | None): Training data (2-D boolean array). Can be `None` when
            used as a template in `BenchmarkerConfig` (data provided at benchmarker level).
            Default: `None`.
        train_labels (ndarray | None): Training labels (1-D array of booleans, or of
            integers 0 and 1, which are converted to booleans when the config is
            validated). Can be `None` when used as a template in
            `BenchmarkerConfig`. Default: `None`.
        population_factory (PopulationGeneratorFactory): Factory that creates the
            `PopulationGenerator` at runtime. Override `create_strategies` on the
            factory to use custom strategies (e.g., `BestLiteralStrategy`).
            Default: `PopulationGeneratorFactory()` (population_size=100, RandomStrategy).
        mutation_factory (MutationExecutorFactory): Factory that creates the
            `MutationExecutor` at runtime. Override `create_literal_mutations` /
            `create_operator_mutations` on the factory to use custom mutations.
            Default: `MutationExecutorFactory()` (`mutation_p=0.1`, `num_tries=1`,
            `operator_p=0.5`).
        crossover_factory (CrossoverExecutorFactory): Factory that creates the
            `CrossoverExecutor` at runtime. Default: `CrossoverExecutorFactory()`
            (`crossover_p=0.7`, `crossover_strategy="random"`, `num_tries=1`, `operator_p=0.9`).
        selection (BaseSelection | None): Optional; default `TournamentSelection()`.
            Default: `None`.
        optimize_scorer (bool | None): Whether duplicate rows may be merged into sample
            weights, so rules are scored on fewer rows with the same results. ``None``
            merges rows for the built-in scorers (`fast_f1_score`,
            `fast_accuracy_score`) and never for custom ones. ``True`` also merges rows
            for a custom ``score_fn``, which must then accept ``sample_weight`` (a
            ``ValueError`` is raised if it does not). ``False`` never merges rows.
            Default: `None`.
        backend (EvaluationBackend): Backend that evaluates rules during training,
            validation and prediction. Default: `NumpyBackend()`.
        regeneration (bool): Whether to regenerate population on plateau. Default: `False`.
        regeneration_patience (int): Epochs without improvement before regeneration.
            Default: `100`.
        check_valid (Callable[[Rule], bool] | None): Optional rule validator for
            mutation/crossover. If a callable is passed, the callable will be called
            once for validation. Default: `None`.
        num_child_populations (int): Number of child populations for hierarchical GP.
            Default: `0`.
        max_depth (int): Maximum hierarchical depth; `0` means no children.
            Root population has current_depth=0, its children have current_depth=1, etc.
            Default: `0`.
        sampling_strategy (SamplingStrategy | None): Strategy for sampling data/features
            for children. Required when `max_depth > 0`. Default: `None`.
        top_k_transfer (int): Number of top rules to transfer from each child to parent.
            Default: `10`.
        feedback_type (str): How to apply parent feedback: `"additive"` or
            `"multiplicative"`. Default: `"multiplicative"`.
        feedback_strength (float): Coefficient for feedback signal. Must be > 0.
            Default: `0.1`.

    Examples:
        >>> import numpy as np
        >>> from hgp_lib.configs import BooleanGPConfig
        >>> data = np.array([[True, False], [False, True], [True, True], [False, False]])
        >>> labels = np.array([1, 0, 1, 0])
        >>> config = BooleanGPConfig(train_data=data, train_labels=labels)
        >>> config.train_data.shape
        (4, 2)
        >>> config.optimize_scorer is None
        True
        >>> config.backend
        NumpyBackend(order='F', evaluation='fused', batched=False, batch_size=None, dtype=dtype('float32'))
        >>> config.population_factory.population_size
        100
        >>> config.mutation_factory.mutation_p
        0.1
    """

    score_fn: ScoreFn = fast_f1_score
    complexity_penalty: float = 0.0
    train_data: ndarray | None = None
    train_labels: ndarray | None = None
    population_factory: PopulationGeneratorFactory = field(
        default_factory=PopulationGeneratorFactory
    )
    mutation_factory: MutationExecutorFactory = field(
        default_factory=MutationExecutorFactory
    )
    crossover_factory: CrossoverExecutorFactory = field(
        default_factory=CrossoverExecutorFactory
    )
    selection: BaseSelection | None = None
    optimize_scorer: bool | None = None
    regeneration: bool = False
    regeneration_patience: int = 100
    check_valid: Callable[[Rule], bool] | None = None
    num_child_populations: int = 0
    max_depth: int = 0
    sampling_strategy: SamplingStrategy | None = None
    top_k_transfer: int = 10
    feedback_type: str = "multiplicative"
    feedback_strength: float = 0.1
    backend: EvaluationBackend = field(default_factory=NumpyBackend)


def validate_gp_config(config: BooleanGPConfig, require_data: bool = True) -> None:
    """
    Validate `BooleanGPConfig`.

    Args:
        config (BooleanGPConfig): Configuration to validate.
        require_data (bool): If `True`, validates that `train_data` and
            `train_labels` are provided. Set to `False` when validating a template
            config (e.g., inside `BenchmarkerConfig` where data is provided
            separately). Default: `True`.

    Raises:
        TypeError: If any field has incorrect type.
        ValueError: If any field has invalid value.

    Examples:
        >>> import numpy as np
        >>> from hgp_lib.configs import BooleanGPConfig
        >>> from hgp_lib.configs.boolean_gp_config import validate_gp_config
        >>> data = np.array([[True, False], [False, True]])
        >>> labels = np.array([1, 0])
        >>> config = BooleanGPConfig(train_data=data, train_labels=labels)
        >>> validate_gp_config(config)  # No error
    """
    if hasattr(config, "_validated_with_data"):
        return

    if require_data:
        if config.train_data is None or config.train_labels is None:
            raise ValueError("train_data and train_labels are required")
        config.train_labels = check_X_y(config.train_data, config.train_labels)

    if hasattr(config, "_validated_without_data"):
        if require_data:
            config._validated_with_data = True
        return

    if config.score_fn is None:
        raise TypeError(
            "score_fn must be callable, is None. Leave score_fn unset to use the "
            "default, fast_f1_score."
        )
    validate_callable(config.score_fn)

    check_isinstance(config.population_factory, PopulationGeneratorFactory)
    check_isinstance(config.mutation_factory, MutationExecutorFactory)
    check_isinstance(config.crossover_factory, CrossoverExecutorFactory)

    if config.selection is not None:
        check_isinstance(config.selection, BaseSelection)

    if config.optimize_scorer is not None:
        check_isinstance(config.optimize_scorer, BOOL_TYPES, "optimize_scorer")
    check_isinstance(config.backend, EvaluationBackend)

    if config.check_valid is not None:
        error_msg = f"check_valid must be a callable that accepts a Rule and returns bool, is {type(config.check_valid)}"
        validate_callable(config.check_valid, error_msg)
        try:
            boolean = config.check_valid(Literal(value=0))
            if not isinstance(boolean, BOOL_TYPES):
                raise TypeError(error_msg)
        except Exception as e:
            raise TypeError(error_msg) from e

    check_isinstance(config.regeneration, BOOL_TYPES, "regeneration")
    check_isinstance(config.regeneration_patience, int)
    if config.regeneration and config.regeneration_patience < 1:
        raise ValueError(
            f"regeneration_patience must be a positive integer, is {config.regeneration_patience}"
        )

    check_isinstance(config.num_child_populations, int)
    check_isinstance(config.max_depth, int)
    if config.num_child_populations < 0:
        raise ValueError(
            f"num_child_populations must be non-negative, is {config.num_child_populations}"
        )
    if config.max_depth < 0:
        raise ValueError(f"max_depth must be non-negative, is {config.max_depth}")
    if config.max_depth > 0 and config.sampling_strategy is None:
        raise ValueError("sampling_strategy is required when max_depth > 0")
    if config.max_depth > 0 and config.num_child_populations == 0:
        raise ValueError("max_depth > 0 requires num_child_populations > 0")
    if config.sampling_strategy is not None:
        check_isinstance(config.sampling_strategy, SamplingStrategy)
    check_isinstance(config.top_k_transfer, int)
    if config.top_k_transfer < 1:
        raise ValueError(
            f"top_k_transfer must be at least 1, is {config.top_k_transfer}"
        )
    if config.top_k_transfer > config.population_factory.population_size:
        raise ValueError(
            f"top_k_transfer ({config.top_k_transfer}) must be less than"
            f" or equal to population_size ({config.population_factory.population_size})"
        )

    check_isinstance(config.feedback_type, str)
    if config.feedback_type not in ("additive", "multiplicative"):
        raise ValueError(
            f"feedback_type must be 'additive' or 'multiplicative', got {config.feedback_type}"
        )
    check_isinstance(config.feedback_strength, (int, float))
    if config.feedback_strength < 0:
        raise ValueError(
            f"feedback_strength must be >= 0, is {config.feedback_strength}"
        )

    # Complexity penalty validation
    check_isinstance(config.complexity_penalty, (int, float))
    if config.complexity_penalty < 0:
        raise ValueError(
            f"complexity_penalty must be non-negative, is {config.complexity_penalty}"
        )

    if require_data:
        config._validated_with_data = True
    else:
        config._validated_without_data = True


def replace_data(
    config: BooleanGPConfig,
    train_data: ndarray | None,
    train_labels: ndarray | None,
) -> BooleanGPConfig:
    """
    Return a copy of ``config`` with new training data.

    If ``config`` was validated, the copy is marked as validated without data, so
    validating it only checks the new data.

    Args:
        config (BooleanGPConfig): The config to copy.
        train_data (ndarray | None): The new training data.
        train_labels (ndarray | None): The new training labels.

    Returns:
        BooleanGPConfig: The copy.

    Examples:
        >>> import numpy as np
        >>> from hgp_lib.configs import BooleanGPConfig
        >>> from hgp_lib.configs.boolean_gp_config import replace_data
        >>> template = BooleanGPConfig()
        >>> validate_gp_config(template, require_data=False)
        >>> data = np.array([[True, False], [False, True]])
        >>> config = replace_data(template, data, np.array([1, 0]))
        >>> validate_gp_config(config)  # only checks the data
        >>> config.train_labels.tolist()
        [True, False]
    """
    copy = replace(config, train_data=train_data, train_labels=train_labels)
    if hasattr(config, "_validated_with_data") or hasattr(
        config, "_validated_without_data"
    ):
        copy._validated_without_data = True
    return copy
