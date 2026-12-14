import numpy as np

from usel.linalg import eigenvectors
from usel.math import Matrix


def test_complex_eigenvectors_keep_imaginary_part():
    a = Matrix([[0, -1], [1, 0]])

    values, vectors = eigenvectors(a)

    assert np.iscomplexobj(vectors.data)
    np.testing.assert_allclose(a.data @ vectors.data, vectors.data * values, atol=1e-12)


def test_complex_input_is_preserved():
    a = Matrix([[1j, 0], [0, 2]])

    assert a.data.dtype == np.complex128
    assert a.trace() == 2 + 1j
    assert np.isclose(a.determinant(), 2j)


def test_real_input_defaults_to_float64():
    a = Matrix([[1, 2], [3, 4]])

    assert a.data.dtype == np.float64
    assert isinstance(a.trace(), float)
