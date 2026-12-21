import pytest

from shipping import config as cfg


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    """A private registry and a small simulated portfolio for the whole test session."""
    root = tmp_path_factory.mktemp("ship")
    cfg.TRACKING_URI = f"sqlite:///{(root / 'mlruns.db').as_posix()}"
    cfg.ARTIFACT_DIR = str(root / "mlartifacts")
    from shipping.data import load
    P = load(raw=str(root / "raw"), n_requests=6000, seed=3)
    return root, P


@pytest.fixture(scope="session")
def two_versions(workspace):
    from shipping.train import train
    _, P = workspace
    m1, _ = train("2026-02-01", "2026-04-01", "2026-10-01", alias="champion", P=P)
    m2, _ = train("2026-04-01", "2026-06-01", "2026-10-01", alias="challenger", P=P)
    return m1, m2
