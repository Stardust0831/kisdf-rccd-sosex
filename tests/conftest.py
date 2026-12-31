import pytest


@pytest.fixture(scope="module")
def cp():
    cp = pytest.importorskip("cupy", exc_type=ImportError)
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CUDA unavailable ({exc})")
    if not available:
        pytest.skip("No CUDA device")
    return cp
