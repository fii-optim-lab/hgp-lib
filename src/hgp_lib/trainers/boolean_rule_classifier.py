from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from ..configs import TrainerConfig, validate_trainer_config
from ..configs.boolean_gp_config import replace_data
from ..evaluation import predict
from ..postprocessing import CanonicalForm, postprocess, postprocess_to_str
from ..preprocessing import Binarizer, StandardBinarizer
from ..results import PopulationHistory
from ..rules import Rule
from ..utils.validation import check_isinstance, to_bool_labels
from .gp_trainer import GPTrainer


class BooleanRuleClassifier:
    """
    End-to-end classifier that binarizes raw tabular data and evolves a Boolean rule.

    This is the easiest way to go from a raw ``pandas.DataFrame`` to a trained,
    human-readable rule. It owns a :class:`Binarizer` and a :class:`GPTrainer`:
    ``fit`` binarizes the raw features (label-aware) and evolves a rule on them, and
    ``predict`` binarizes new raw data with the same fitted binarizer before evaluating
    the rule. It mirrors the scikit-learn estimator API (``fit``/``predict``) so it can
    be dropped into places that expect an estimator.

    Args:
        trainer_config (TrainerConfig | None):
            Training configuration (epochs, scorer, evolutionary operators, ...). Its
            nested ``gp_config`` does not need ``train_data``/``train_labels``; they are
            filled from the data passed to ``fit``. When ``None`` (default),
            ``TrainerConfig()`` is used: 1000 epochs with the default `BooleanGPConfig`.
        binarizer (Binarizer | None):
            Binarizer used to turn raw features into boolean columns. When ``None``
            (default), a :class:`StandardBinarizer` with default settings is used. The
            binarizer must not be already fitted.

    Examples:
        >>> from sklearn.datasets import load_breast_cancer
        >>> from sklearn.model_selection import train_test_split
        >>> from hgp_lib import BooleanRuleClassifier
        >>> from hgp_lib.configs import BooleanGPConfig, TrainerConfig
        >>> X, y = load_breast_cancer(return_X_y=True, as_frame=True)
        >>> X_train, X_test, y_train, y_test = train_test_split(
        ...     X, y, test_size=0.2, stratify=y, random_state=0
        ... )
        >>> X_train, X_val, y_train, y_val = train_test_split(
        ...     X_train, y_train, test_size=0.25, stratify=y_train, random_state=0
        ... )
        >>> config = TrainerConfig(
        ...     gp_config=BooleanGPConfig(),
        ...     num_epochs=10,
        ...     val_every=5,
        ...     progress_bar=False,
        ... )
        >>> clf = BooleanRuleClassifier(config)
        >>> history = clf.fit(X_train, y_train, X_val, y_val)
        >>> predictions = clf.predict(X_test)
        >>> predictions.shape
        (114,)
        >>> history.best_val_score is not None
        True

        The evolved rule, simplified without changing a prediction, as a rule and as a
        string over the original columns:

        >>> len(clf.postprocess()) <= len(clf.rule)
        True
        >>> isinstance(clf.postprocess_to_str(), str)
        True

        The rule as evolved, written with the feature names:

        >>> clf.postprocess_to_str(optimize=False) == clf.rule.to_str(clf.feature_names)
        True

        All configurations have defaults, so ``BooleanRuleClassifier()`` trains for 1000
        epochs with the default settings:

        >>> BooleanRuleClassifier().trainer_config.num_epochs
        1000
    """

    def __init__(
        self,
        trainer_config: TrainerConfig | None = None,
        binarizer: Binarizer | None = None,
    ):
        if trainer_config is None:
            trainer_config = TrainerConfig()
        validate_trainer_config(trainer_config, require_data=False)
        if binarizer is None:
            binarizer = StandardBinarizer()
        else:
            check_isinstance(binarizer, Binarizer)
            if binarizer.is_fitted:
                raise ValueError(
                    "binarizer must not be fitted before passing to BooleanRuleClassifier"
                )

        self.trainer_config = trainer_config
        self.binarizer = binarizer
        self._history: PopulationHistory | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: "np.ndarray | pd.Series",
        X_val: pd.DataFrame | None = None,
        y_val: "np.ndarray | pd.Series | None" = None,
    ) -> PopulationHistory:
        """
        Binarize raw features and evolve a Boolean rule on them.

        The binarizer is fitted on ``X`` (with labels ``y``, enabling supervised binning
        of numeric columns) and the resulting boolean matrix is used to train a
        :class:`GPTrainer`.

        Optionally, a raw validation set ``(X_val, y_val)`` can be supplied. It is
        transformed with the *same* fitted binarizer (no leakage) and used to track a
        validation score during training (every ``val_every`` epochs, as configured in
        the ``TrainerConfig``). The validation set passed here fully controls validation:
        when supplied it overrides any ``val_data`` already set on the trainer
        configuration, and when omitted any pre-existing ``val_data`` is cleared so no
        stale (and un-binarized) validation set leaks in.

        Args:
            X (pd.DataFrame): Raw (non-binarized) training features. Columns may be
                boolean, categorical, or numeric.
            y (np.ndarray | pd.Series): Binary training labels, one per row of ``X``.
            X_val (pd.DataFrame | None): Optional raw validation features, with the same
                schema as ``X``. Default: `None`.
            y_val (np.ndarray | pd.Series | None): Optional validation labels. Must be
                provided if and only if ``X_val`` is. Default: `None`.

        Returns:
            PopulationHistory: The training history, whose ``global_best_rule`` is the
                rule used for prediction. When validation data is supplied,
                ``history.best_val_score`` reports the best validation score.

        Raises:
            TypeError: If ``X`` (or ``X_val``, when given) is not a ``pandas.DataFrame``,
                if the labels are neither boolean nor integer, or if the binarizer does
                not return boolean columns.
            ValueError: If exactly one of ``X_val`` / ``y_val`` is provided, or if
                integer labels contain values other than 0 and 1.
        """
        check_isinstance(X, pd.DataFrame)
        if (X_val is None) != (y_val is None):
            raise ValueError("X_val and y_val must both be provided or both be None")
        y = to_bool_labels(np.asarray(y))

        train_bin = self.binarizer.fit_transform(X, y).to_numpy()
        gp_config = replace_data(self.trainer_config.gp_config, train_bin, y)

        if X_val is not None:
            check_isinstance(X_val, pd.DataFrame)
            val_bin = self.binarizer.transform(X_val).to_numpy()
            val_kwargs = {
                "val_data": val_bin,
                # Converted to bool when the config is validated.
                "val_labels": np.asarray(y_val),
            }
        else:
            # No validation set here: clear any val_data from the config so a stale,
            # un-binarized validation set can't leak into training.
            val_kwargs = {"val_data": None, "val_labels": None}

        fit_config = replace(self.trainer_config, gp_config=gp_config, **val_kwargs)

        self._history = GPTrainer(fit_config).fit()
        return self._history

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict labels for raw ``X`` using the evolved rule.

        The raw features are binarized with the fitted binarizer, then the best rule
        found during ``fit`` is evaluated on them. Must be called after ``fit``.

        Args:
            X (pd.DataFrame): Raw features with the same columns, in the same order and
                dtypes, as the data used to fit.

        Returns:
            np.ndarray: 1-D boolean array with one prediction per input row.

        Raises:
            TypeError: If ``X`` is not a ``pandas.DataFrame``.
            NotFittedError: If called before ``fit``.
        """
        check_isinstance(X, pd.DataFrame)
        self._check_fitted("predict")
        data = self.binarizer.transform(X).to_numpy()
        return predict(
            self._history.global_best_rule,
            data,
            backend=self.trainer_config.gp_config.backend,
        )

    @property
    def rule(self) -> Rule:
        """The best rule found during ``fit``. Requires a fitted classifier."""
        self._check_fitted("rule")
        return self._history.global_best_rule

    @property
    def feature_names(self) -> list[str]:
        """
        The binarized feature names in order (from the fitted binarizer), so that
        ``feature_names[i]`` names the feature a literal references with index ``i``.
        """
        self._check_fitted("feature_names")
        return self.binarizer.get_feature_names_out()

    def postprocess(
        self,
        optimize: bool = True,
        canonical: CanonicalForm | str | None = None,
    ) -> Rule:
        """
        Return the evolved rule postprocessed by `hgp_lib.postprocessing.postprocess`,
        with the binarizer's features. Requires a fitted classifier.

        The result makes the same predictions as `rule` and can be evaluated on
        ``self.binarizer.transform(X).to_numpy()``. The classifier keeps using `rule`.

        Args:
            optimize (bool): Whether to simplify the rule. Default: `True`.
            canonical (CanonicalForm | str | None): ``None`` keeps the structure of the
                rule; ``"dnf"`` or ``"cnf"`` returns that normal form. Default: `None`.

        Returns:
            Rule: The postprocessed rule, over the same features as `rule`.
        """
        return postprocess(
            self.rule, self.binarizer, optimize=optimize, canonical=canonical
        )

    def postprocess_to_str(
        self,
        optimize: bool = True,
        canonical: CanonicalForm | str | None = None,
        indent: int = -1,
    ) -> str:
        """
        Return the evolved rule postprocessed and written over the original columns by
        `hgp_lib.postprocessing.postprocess_to_str`. Requires a fitted classifier.

        With ``optimize=False`` and ``canonical=None``, this is the rule as evolved,
        written with the feature names, as ``self.rule.to_str(self.feature_names)``.

        Args:
            optimize (bool): Whether to simplify the rule. Default: `True`.
            canonical (CanonicalForm | str | None): ``None`` keeps the structure of the
                rule; ``"dnf"`` or ``"cnf"`` returns that normal form. Default: `None`.
            indent (int): The indentation level, as in `Rule.to_str`. Default: `-1`.

        Returns:
            str: The postprocessed rule, for example
                ``And(mean radius < 15.0, 880.0 <= worst area)``.
        """
        return postprocess_to_str(
            self.rule,
            self.binarizer,
            optimize=optimize,
            canonical=canonical,
            indent=indent,
        )

    def _check_fitted(self, attr: str) -> None:
        if self._history is None:
            raise NotFittedError(
                f"BooleanRuleClassifier must be fit before accessing '{attr}'"
            )
