import numpy as np
from lab1 import (
    get_vector,
    get_sparse_vector,
    add,
    scalar_multiplication,
    linear_combination,
    dot_product,
    norm,
    distance,
    cos_between_vectors,
    is_orthogonal,
    solves_linear_systems,
)

def main():
    print("=== DEMO OF ALL FUNCTIONS ===\n")

    # 1. Random vector
    v1 = get_vector(3)
    v2 = get_vector(3)
    print("Vector v1:\n", v1)
    print("Vector v2:\n", v2)

    # 2. Sparse vector
    sv = get_sparse_vector(5)
    print("Sparse vector:\n", sv.toarray())

    # 3. Addition
    print("v1 + v2:\n", add(v1, v2))

    # 4. Scalar multiplication
    print("2 * v1:\n", scalar_multiplication(v1, 2))

    # 5. Linear combination
    print("2*v1 + 3*v2:\n", linear_combination([v1, v2], [2, 3]))

    # 6. Dot product
    print("Dot product v1·v2:", dot_product(v1, v2))

    # 7. Norms
    print("||v1||_1:", norm(v1, 1))
    print("||v1||_2:", norm(v1, 2))
    print("||v1||_∞:", norm(v1, np.inf))

    # 8. Distance
    print("L2 distance between v1 and v2:", distance(v1, v2))

    # 9. Cosine between vectors
    print("Cosine angle (deg) between v1 and v2:", cos_between_vectors(v1, v2))

    # 10. Orthogonality
    ortho_test1 = np.array([[1], [0]])
    ortho_test2 = np.array([[0], [1]])
    print("Are [1,0] and [0,1] orthogonal?", is_orthogonal(ortho_test1, ortho_test2))

    # 11. Solve linear system
    A = np.array([[2, 1], [1, -1]])
    b = np.array([1, 0])
    print("Solution of system Ax = b:", solves_linear_systems(A, b))

if __name__ == "__main__":
    main()
