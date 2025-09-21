

from typing import Sequence

import numpy as np
from scipy import sparse 
from scipy.sparse import csr_matrix
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_distances


def get_vector(dim: int) -> np.ndarray:
    """Create random column vector with dimension dim."""
    return np.random.randn(dim, 1)


def get_sparse_vector(dim: int) -> sparse.coo_matrix:
    """Create random sparse column vector with dimension dim."""
    density = 0.2
    return sparse.random(dim, 1, density=density, format="coo", data_rvs=np.random.randn)


def add(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vector addition."""
    return np.add(x, y)


def scalar_multiplication(x: np.ndarray, a: float) -> np.ndarray:
    """Vector multiplication by scalar."""
    return np.multiply(x, a)


def linear_combination(vectors: Sequence[np.ndarray], coeffs: Sequence[float]) -> np.ndarray:
    """Linear combination of vectors."""
    if len(vectors) != len(coeffs):
        raise ValueError("Vectors and coefficients must have the same length.")
    matrix = np.hstack(vectors)  
    coeffs = np.array(coeffs).reshape(-1, 1)
    return matrix @ coeffs


def dot_product(x: np.ndarray, y: np.ndarray) -> float:
    """Vectors dot product."""
    return float(np.dot(x.ravel(), y.ravel()))


def norm(x: np.ndarray, order: int | float) -> float:
    """Vector norm: Manhattan, Euclidean or Max."""
    return float(np.linalg.norm(x, ord=order))


def distance(x: np.ndarray, y: np.ndarray) -> float:
    """L2 distance between vectors."""
    return float(pairwise_distances(x.reshape(1, -1), y.reshape(1, -1), metric="euclidean")[0, 0])


def cos_between_vectors(x: np.ndarray, y: np.ndarray) -> float:
    """Cosine between vectors in deg."""
    cos_dist = cosine_distances(x.reshape(1, -1), y.reshape(1, -1))[0, 0]
    cos_sim = 1 - cos_dist
    cos_sim = np.clip(cos_sim, -1.0, 1.0)  
    return float(np.degrees(np.arccos(cos_sim)))


def is_orthogonal(x: np.ndarray, y: np.ndarray) -> bool:
    """Check if vectors are orthogonal."""
    return bool(np.isclose(dot_product(x, y), 0.0))



def solves_linear_systems(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve system of linear equations."""
    return np.linalg.solve(a, b)
