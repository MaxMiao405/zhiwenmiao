import numpy as np
from common import classifier

def balanced_log_loss(y_true, prob):
    prob = np.clip(prob, 1e-15, 1 - 1e-15)
    loss_0 = -np.mean(np.log(1 - prob[y_true == 0]))
    loss_1 = -np.mean(np.log(prob[y_true == 1]))
    return (loss_0 + loss_1) / 2


def rank(X_train, y_observed,
         X_validation, y_validation,
         p_oof, seed):

    n = len(y_observed)

    error_score = np.abs(y_observed - p_oof)

    original_model = classifier().fit(
        X_train.T, y_observed
    )

    original_prob = original_model.predict_proba(
        X_validation.T
    )[:, 1]

    original_loss = balanced_log_loss(
        y_validation, original_prob
    )

    benefits = np.zeros(n)

    for i in range(n):

        y_flipped = y_observed.copy()
        y_flipped[i] = 1 - y_flipped[i]

        model = classifier().fit(
            X_train.T, y_flipped
        )

        prob_val = model.predict_proba(
            X_validation.T
        )[:, 1]

        flipped_loss = balanced_log_loss(
            y_validation, prob_val
        )

        benefits[i] = original_loss - flipped_loss

    scores = error_score * benefits

    return np.argsort(-scores, kind="stable")
