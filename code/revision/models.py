"""Outcome-aware learners with development-only preprocessing and grouped cross-fitting."""
import warnings
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import StratifiedGroupKFold
from econml.grf import CausalForest
from common import config
from data import FEATURES


def preprocessor(dataset):
    if dataset == 'hillstrom':
        return ColumnTransformer([
            ('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), ['recency', 'history']),
            ('binary', SimpleImputer(strategy='most_frequent'), ['mens', 'womens', 'newbie']),
            ('category', make_pipeline(SimpleImputer(strategy='most_frequent'),
                                      OneHotEncoder(handle_unknown='ignore', sparse_output=False)), ['zip_code', 'channel']),
        ], remainder='drop')
    return ColumnTransformer([
        ('numeric', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), [f'f{i}' for i in range(12)])
    ], remainder='drop')


def estimator(kind, binary, y, seed=42, depth=3):
    if len(np.unique(y)) < 2:
        return DummyClassifier(strategy='prior') if binary else DummyRegressor(strategy='mean')
    if kind == 'linear':
        return LogisticRegression(C=1., solver='lbfgs', max_iter=2000) if binary else Ridge(alpha=1.)
    cls = DecisionTreeClassifier if binary else DecisionTreeRegressor
    return cls(max_depth=depth, min_samples_leaf=200, random_state=seed)


def predict(model, X, binary):
    if not binary:
        return model.predict(X)
    p = model.predict_proba(X)
    positive = np.flatnonzero(model.classes_ == 1)
    return p[:, positive[0]] if len(positive) else np.zeros(len(X))


def fit_arm_predictions(X, action, y, Xeval, kind, binary, seed, n_actions):
    out = np.empty((len(Xeval), n_actions))
    for a in range(n_actions):
        use = action == a
        if not use.any():
            raise ValueError('Every treatment arm must be represented in training.')
        m = estimator(kind, binary, y[use], seed)
        m.fit(X[use], y[use])
        out[:, a] = predict(m, Xeval, binary)
    return out


def transformed_target(action, y, p):
    """Unbiased transformed outcome for a binary trial, including continuous Y."""
    return action * y / p - (1 - action) * y / (1 - p)


def dr_target(action, y, mu, e):
    """Multi-action augmented inverse-propensity pseudo-outcomes vs control."""
    correction = (action[:, None] == np.arange(len(e))) * (y[:, None] - mu) / e
    potential = mu + correction
    return potential[:, 1:] - potential[:, [0]]


def fit_all(train, evaluation, dataset, outcome, seed):
    cfg = config()
    binary = outcome != 'spend'
    y = train[outcome].to_numpy(float)
    action = train.action.to_numpy(int)
    e = np.asarray(cfg['propensities'][dataset])
    n_actions = len(e)
    prep = preprocessor(dataset)
    X = prep.fit_transform(train)
    Xeval = prep.transform(evaluation)
    output = {}
    for kind, suffix in [('linear', 'logistic'), ('tree', 'tree')]:
        # Names retain comparable family labels; 'logistic' means Ridge for spend.
        p = fit_arm_predictions(X, action, y, Xeval, kind, binary, seed, n_actions)
        output['response_' + suffix] = p[:, 1:]
        output['t_' + suffix] = p[:, 1:] - p[:, [0]]

    # A pooled shallow tree permits treatment-feature interactions.
    augmented = np.column_stack([X, np.eye(n_actions)[action, 1:]])
    s = estimator('tree', binary, y, seed, depth=5).fit(augmented, y)
    potential = np.column_stack([
        predict(s, np.column_stack([Xeval, np.tile(np.eye(n_actions)[a, 1:], (len(Xeval), 1))]), binary)
        for a in range(n_actions)
    ])
    output['s_learner'] = potential[:, 1:] - potential[:, [0]]

    transformed = []
    for a in range(1, n_actions):
        use = (action == 0) | (action == a)
        w = (action[use] == a).astype(int)
        pair_p = e[a] / (e[0] + e[a])
        if binary:
            # Inverse assignment weights make the class transformation valid
            # for Criteo's unequal allocation, without altering outcome classes.
            z = (w == y[use]).astype(int)
            weights = np.where(w == 1, 0.5 / pair_p, 0.5 / (1 - pair_p))
            m = estimator('linear', True, z, seed).fit(X[use], z, sample_weight=weights)
            transformed.append(2 * predict(m, Xeval, True) - 1)
        else:
            z = transformed_target(w, y[use], pair_p)
            transformed.append(Ridge(alpha=1.).fit(X[use], z).predict(Xeval))
    output['class_transformation' if binary else 'transformed_outcome'] = np.column_stack(transformed)

    # Keep repeated bootstrap copies of a person in one nuisance fold.
    mu = np.empty((len(train), n_actions))
    folds = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    for fit, valid in folds.split(train, action, groups=train.source_row):
        fold_prep = preprocessor(dataset)
        xf = fold_prep.fit_transform(train.iloc[fit])
        xv = fold_prep.transform(train.iloc[valid])
        mu[valid] = fit_arm_predictions(xf, action[fit], y[fit], xv, 'linear', binary, seed, n_actions)
    pseudo = dr_target(action, y, mu, e)
    # Fixed shallow regression final stage, no evaluation-driven tuning.
    dr = DecisionTreeRegressor(max_depth=3, min_samples_leaf=200, random_state=seed)
    dr.fit(X, pseudo)
    output['dr_learner'] = np.asarray(dr.predict(Xeval)).reshape(len(Xeval), n_actions - 1)

    residual_y = y - mu @ e
    residual_t = np.eye(n_actions)[action, 1:] - e[1:]
    forest = CausalForest(n_estimators=cfg['forest_trees'], max_depth=cfg['forest_depth'],
                         min_samples_leaf=cfg['forest_min_leaf'], max_samples=0.45,
                         honest=True, inference=False, fit_intercept=True,
                         min_var_fraction_leaf=0.01, random_state=seed, n_jobs=1)
    forest.fit(X, residual_t, residual_y)
    output['causal_forest'] = forest.predict(Xeval).reshape(len(Xeval), n_actions - 1)
    output['ensemble'] = np.mean([output[m] for m in cfg['ensemble_members']], axis=0)
    if any(not np.isfinite(v).all() for v in output.values()):
        raise RuntimeError('Nonfinite prediction; no output will be silently substituted.')
    return output
