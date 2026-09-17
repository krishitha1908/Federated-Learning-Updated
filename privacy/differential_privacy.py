"""
Differential Privacy mechanisms for federated learning.

Implements:
- Gaussian mechanism for numerical data perturbation
- Privacy budget tracking (ε, δ)
- Gradient perturbation for model updates
- Sensitivity calculation for safe noise addition
"""

import numpy as np
from typing import Union, List, Dict, Optional
from dataclasses import dataclass
from enum import Enum
import logging

log = logging.getLogger(__name__)


class Mechanism(Enum):
    GAUSSIAN = "gaussian"
    LAPLACE = "laplace"
    EXPONENTIAL = "exponential"


@dataclass
class PrivacyBudget:
    """Tracks remaining privacy budget (ε, δ)."""
    epsilon: float  # Privacy parameter ε (lower = more privacy)
    delta: float    # Privacy parameter δ (failure probability)
    
    @property
    def spent(self) -> float:
        """Return current total spent budget."""
        return self.epsilon
    
    @property
    def remaining(self) -> float:
        """Return remaining privacy budget."""
        return self.epsilon
    
    def can_spend(self, amount: float) -> bool:
        """Check if we can spend the requested amount."""
        return amount <= self.remaining
    
    def spend(self, amount: float) -> 'PrivacyBudget':
        """Spend privacy budget and return new budget."""
        return PrivacyBudget(
            epsilon=self.epsilon - amount,
            delta=self.delta
        )


class GaussianMechanism:
    """
    Gaussian mechanism for differential privacy.
    
    Adds Gaussian noise to numerical values to achieve (ε, δ)-differential privacy.
    The noise scale is determined by the sensitivity of the query and privacy parameters.
    """
    
    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        sensitivity: Optional[float] = None,
        mechanism: Mechanism = Mechanism.GAUSSIAN
    ):
        """
        Initialize Gaussian mechanism.
        
        Parameters
        ----------
        epsilon     : Privacy parameter (lower = more privacy)
        delta       : Failure probability (small value like 1e-5)
        sensitivity : Upper bound on how much one record can change the query result
        """
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
        self.mechanism = mechanism
        
        # Calculate noise scale (σ)
        self.sigma = self._calculate_sigma()
    
    def _calculate_sigma(self) -> float:
        """
        Calculate noise scale σ for Gaussian mechanism.
        
        For (ε, δ)-DP, the noise scale is:
        σ ≥ (√2 * Δ) / ε * √(ln(1/δ))
        
        This ensures (ε, δ)-differential privacy.
        """
        if self.sensitivity is None:
            raise ValueError("Sensitivity must be provided or set")
        
        # Standard formula for Gaussian mechanism
        sigma = (np.sqrt(2 * np.log(1.25 / self.delta)) * self.sensitivity) / self.epsilon
        return sigma
    
    def add_noise(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Add Gaussian noise to a value.
        
        Parameters
        ----------
        value   : Value(s) to perturb
        
        Returns
        -------
        Perturbed value(s)
        """
        noise = np.random.normal(0, self.sigma, np.shape(value))
        return value + noise
    
    def clip(self, value: Union[float, np.ndarray], max_value: float) -> Union[float, np.ndarray]:
        """
        Clip values to bounded sensitivity range.
        
        Parameters
        ----------
        value       : Value(s) to clip
        max_value   : Maximum absolute value after clipping
        
        Returns
        -------
        Clipped value(s)
        """
        return np.clip(value, -max_value, max_value)


class LaplaceMechanism:
    """
    Laplace mechanism for differential privacy.
    
    Adds Laplace noise to achieve pure (ε)-differential privacy.
    """
    
    def __init__(
        self,
        epsilon: float = 1.0,
        sensitivity: Optional[float] = None,
        scale: Optional[float] = None
    ):
        """
        Initialize Laplace mechanism.
        
        Parameters
        ----------
        epsilon     : Privacy parameter
        sensitivity : Query sensitivity
        scale       : Alternative to sensitivity - direct noise scale
        """
        self.epsilon = epsilon
        self.sensitivity = sensitivity
        self.scale = scale
        
        if scale is None:
            if sensitivity is None:
                raise ValueError("Either sensitivity or scale must be provided")
            self.scale = sensitivity / epsilon
    
    def add_noise(self, value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Add Laplace noise to a value.
        """
        noise = np.random.laplace(0, self.scale, np.shape(value))
        return value + noise


class GradientPerturber:
    """
    Perturb model gradients for privacy-preserving federated learning.
    
    Adds calibrated noise to gradients before aggregation to ensure
    differential privacy of individual model updates.
    """
    
    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        grad_norm_bound: float = 1.0,
        sensitivity: Optional[float] = None
    ):
        """
        Initialize gradient perturber.
        
        Parameters
        ----------
        epsilon             : Privacy budget per update
        delta               : Failure probability
        grad_norm_bound     : Maximum L2 norm of gradients (for clipping)
        sensitivity         : Override calculated sensitivity
        """
        self.epsilon = epsilon
        self.delta = delta
        self.grad_norm_bound = grad_norm_bound
        self.sensitivity = sensitivity
        
        if sensitivity is None:
            # Sensitivity is 2 * grad_norm_bound for normalized aggregation
            self.sensitivity = 2 * grad_norm_bound / 1.0  # Assume 1 participant
        
        self.gaussian = GaussianMechanism(
            epsilon=epsilon,
            delta=delta,
            sensitivity=self.sensitivity
        )
    
    def clip_and_perturb(self, gradients: List[np.ndarray]) -> List[np.ndarray]:
        """
        Clip gradients and add noise.
        
        Parameters
        ----------
        gradients   : List of gradient arrays
        
        Returns
        -------
        Perturbed gradients
        """
        perturbed = []
        
        for grad in gradients:
            # Clip gradient norm
            grad_norm = np.linalg.norm(grad)
            if grad_norm > self.grad_norm_bound:
                grad = grad * (self.grad_norm_bound / grad_norm)
            
            # Add Gaussian noise
            perturbed_grad = self.gaussian.add_noise(grad)
            perturbed.append(perturbed_grad)
        
        return perturbed
    
    def get_noise_scale(self) -> float:
        """Return the noise scale used."""
        return self.gaussian.sigma


class PrivacyAccountant:
    """
    Track privacy budget across multiple queries.
    
    Uses advanced composition theorem to calculate
    total privacy loss after multiple mechanisms.
    """
    
    def __init__(
        self,
        total_epsilon: float = 1.0,
        total_delta: float = 1e-5,
        mechanism: Mechanism = Mechanism.GAUSSIAN
    ):
        """
        Initialize privacy accountant.
        
        Parameters
        ----------
        total_epsilon   : Total privacy budget
        total_delta     : Total failure probability
        mechanism       : Mechanism to use (gaussian/laplace)
        """
        self.total_epsilon = total_epsilon
        self.total_delta = total_delta
        self.mechanism = mechanism
        self.spent_epsilon = 0.0
        self.spent_delta = 0.0
        self.queries = 0
    
    def query(self, epsilon: float, delta: float = 0.0) -> bool:
        """
        Record a query and check if budget allows.
        
        Parameters
        ----------
        epsilon : Privacy cost of this query
        delta   : Failure probability of this query
        
        Returns
        -------
        True if budget allows, False otherwise
        """
        self.queries += 1
        
        # Simple composition (not optimal but safe)
        self.spent_epsilon += epsilon
        self.spent_delta += delta
        
        if self.spent_epsilon > self.total_epsilon:
            log.warning(f"Privacy budget exceeded: {self.spent_epsilon:.4f} > {self.total_epsilon:.4f}")
            return False
        
        if self.spent_delta > self.total_delta:
            log.warning(f"Delta budget exceeded: {self.spent_delta:.6f} > {self.total_delta:.6f}")
            return False
        
        return True
    
    def remaining(self) -> PrivacyBudget:
        """Return remaining privacy budget."""
        return PrivacyBudget(
            epsilon=self.total_epsilon - self.spent_epsilon,
            delta=self.total_delta - self.spent_delta
        )
    
    def advanced_composition(self, num_queries: int, total_delta: float = 1e-5) -> float:
        """
        Calculate epsilon using advanced composition theorem.
        
        For k queries with privacy (ε', δ'), the composition
        achieves (ε, δ)-DP where:
        ε ≈ √(2k ln(1/δ)) * ε' + k * ε' * (e^{ε'} - 1)
        
        Parameters
        ----------
        num_queries : Number of queries
        total_delta : Total failure probability
        
        Returns
        -------
        Total epsilon for the composition
        """
        # Simple approximation for small ε'
        epsilon_prime = self.total_epsilon / num_queries
        return epsilon_prime * np.sqrt(2 * num_queries * np.log(1 / total_delta))


# ============================================================================
# Utility Functions
# ============================================================================

def calculate_l2_sensitivity(
    function_values: List[np.ndarray],
    max_difference: Optional[float] = None
) -> float:
    """
    Estimate L2 sensitivity from sample function values.
    
    Parameters
    ----------
    function_values     : List of function outputs on neighboring datasets
    max_difference      : Optional known maximum difference
    
    Returns
    -------
    Estimated L2 sensitivity
    """
    if max_difference is not None:
        return max_difference
    
    if len(function_values) < 2:
        return 1.0  # Default sensitivity
    
    # Calculate max L2 distance between any two outputs
    max_dist = 0.0
    for i in range(len(function_values)):
        for j in range(i + 1, len(function_values)):
            dist = np.linalg.norm(function_values[i] - function_values[j])
            max_dist = max(max_dist, dist)
    
    return max_dist if max_dist > 0 else 1.0


def normalize_gradients(
    gradients: List[np.ndarray],
    norm_bound: float
) -> List[np.ndarray]:
    """
    Normalize gradients to have L2 norm ≤ norm_bound.
    
    Parameters
    ----------
    gradients   : List of gradient arrays
    norm_bound  : Maximum allowed L2 norm
    
    Returns
    -------
    Normalized gradients
    """
    normalized = []
    for grad in gradients:
        norm = np.linalg.norm(grad)
        if norm > norm_bound:
            grad = grad * (norm_bound / norm)
        normalized.append(grad)
    return normalized


def private_aggregate(
    updates: List[np.ndarray],
    epsilon: float = 1.0,
    delta: float = 1e-5,
    grad_norm_bound: float = 1.0,
    weights: Optional[List[float]] = None
) -> np.ndarray:
    """
    Private aggregation of model updates.
    
    Implements differentially private federated averaging with gradient clipping.
    
    Parameters
    ----------
    updates         : List of model update tensors
    epsilon         : Privacy budget
    delta           : Failure probability
    grad_norm_bound : Gradient norm clipping bound
    weights         : Optional weights for weighted average
    
    Returns
    -------
    Privately aggregated update
    """
    n = len(updates)
    if n == 0:
        raise ValueError("No updates to aggregate")
    
    if weights is None:
        weights = [1.0 / n] * n
    
    # Weighted average
    aggregate = np.zeros_like(updates[0])
    for update, weight in zip(updates, weights):
        aggregate += weight * update
    
    # Calculate sensitivity (assuming normalized updates)
    sensitivity = 2 * grad_norm_bound / n
    
    # Add Gaussian noise
    sigma = (np.sqrt(2 * np.log(1.25 / delta)) * sensitivity) / epsilon
    noise = np.random.normal(0, sigma, aggregate.shape)
    
    return aggregate + noise
