"""
Models Module - Machine Learning Models for Price Prediction
"""

import numpy as np


class LinReg:
    """
    Linear regression model supporting single or multiple features.

    Single feature:  y_hat = weight * x + bias
    Multi-feature:   y_hat = dot(weights, x) + bias

    Args:
        weight: Float (single feature) or list/array (multiple features)
        bias:   Float intercept term
    """

    def __init__(self, weight, bias: float):
        self.weight = np.array(weight) if isinstance(weight, list) else weight
        self.bias = bias
        self.multi = isinstance(weight, (list, np.ndarray))

    def predict(self, x) -> float:
        """
        Predict the next return given a feature value.

        Args:
            x: Single float or list/array of feature values.
               Returns 0.0 if x is None (not enough data yet).

        Returns:
            Predicted log return (float)
        """
        if x is None:
            return 0.0
        if self.multi:
            x_arr = np.array(x) if not isinstance(x, np.ndarray) else x
            return float(np.dot(self.weight, x_arr) + self.bias)
        return float(self.weight * x + self.bias)
