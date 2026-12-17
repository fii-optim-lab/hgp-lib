from collections.abc import Callable
from dataclasses import dataclass, field

from numpy import ndarray

from ..utils.validation import (
    BOOL_TYPES,
    check_isinstance,
    check_X_y,
    validate_callable,
)
from .boolean_gp_config import BooleanGPConfig, validate_gp_config


@dataclass
class TrainerConfig:
    """
    Configuration for GPTrainer. Wraps BooleanGPConfig.

    Attributes:
        gp_config (BooleanGPConfig): Configuration for the underlying BooleanGP.
            Default: `BooleanGPConfig()`.
        num_epochs (int): Number of training epochs. Default: `1000`.
        val_data (ndarray | None): Validation data (2-D boolean array); optional.
        val_labels (ndarray | None): Validation labels (booleans, or integers 0 and 1,
            which are converted to booleans when the config is validated); optional.
        val_every (int): Validate every N epochs.
        progress_bar (bool): Whether to show progress bar.
        leave_progress_bar (bool): Whether to leave progress bar.
        progress_callback (Callable[[int], None] | None): Optional callback for progress updates.
            Called every `progress_update_interval` epochs with the number of epochs completed.
            Useful for external progress tracking (e.g., multiprocessing progress bars).
        progress_update_interval (int): How often to call progress_callback (in epochs).

    Examples:
        >>> import numpy as np
        >>> from hgp_lib.configs import BooleanGPConfig, TrainerConfig
        >>> data = np.array([[True, False], [False, True], [True, True], [False, False]])
        >>> labels = np.array([1, 0, 1, 0])
        >>> gp_config = BooleanGPConfig(train_data=data, train_labels=labels)
        >>> config = TrainerConfig(gp_config=gp_config, num_epochs=10)
        >>> config.num_epochs
        10
        >>> config.val_every
        100
        >>> TrainerConfig().num_epochs
        1000
    """

    gp_config: BooleanGPConfig = field(default_factory=BooleanGPConfig)
    num_epochs: int = 1000
    val_data: ndarray | None = None
    val_labels: ndarray | None = None
    val_every: int = 100
    progress_bar: bool = True
    leave_progress_bar: bool = True
    progress_callback: Callable[[int], None] | None = None
    progress_update_interval: int = 100


def validate_trainer_config(config: TrainerConfig, require_data: bool = True) -> None:
    """
    Validate TrainerConfig. Also validates the nested BooleanGPConfig.

    Args:
        config (TrainerConfig): Configuration to validate.
        require_data (bool): If True, validates that train_data and train_labels are
            provided in the nested gp_config. Set to False when validating a template
            config inside BenchmarkerConfig. Default: `True`.

    Raises:
        TypeError: If any field has incorrect type.
        ValueError: If any field has invalid value.

    Examples:
        >>> import numpy as np
        >>> from hgp_lib.configs import BooleanGPConfig, TrainerConfig
        >>> from hgp_lib.configs.trainer_config import validate_trainer_config
        >>> data = np.array([[True, False], [False, True]])
        >>> labels = np.array([1, 0])
        >>> gp_config = BooleanGPConfig(train_data=data, train_labels=labels)
        >>> config = TrainerConfig(gp_config=gp_config, num_epochs=10)
        >>> validate_trainer_config(config)  # No error
    """
    if hasattr(config, "_validated_with_data"):
        return

    validate_gp_config(config.gp_config, require_data=require_data)

    if hasattr(config, "_validated_without_data"):
        return

    check_isinstance(config.num_epochs, int)
    if config.num_epochs < 1:
        raise ValueError(
            f"num_epochs must be a positive integer, is {config.num_epochs}"
        )
    check_isinstance(config.val_every, int)
    if config.val_every < 1:
        raise ValueError(f"val_every must be a positive integer, is {config.val_every}")
    if (config.val_data is None) != (config.val_labels is None):
        raise ValueError(
            "val_data and val_labels must both be provided or both be None"
        )
    if config.val_data is not None:
        config.val_labels = check_X_y(config.val_data, config.val_labels)
    check_isinstance(config.progress_bar, BOOL_TYPES, "progress_bar")
    check_isinstance(config.leave_progress_bar, BOOL_TYPES, "leave_progress_bar")
    if config.progress_callback is not None:
        validate_callable(
            config.progress_callback, "progress_callback must be callable"
        )
    check_isinstance(config.progress_update_interval, int)
    if config.progress_update_interval < 1:
        raise ValueError(
            f"progress_update_interval must be a positive integer, is {config.progress_update_interval}"
        )

    if require_data:
        config._validated_with_data = True
    else:
        config._validated_without_data = True
