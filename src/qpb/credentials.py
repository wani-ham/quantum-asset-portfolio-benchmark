"""Load cloud credentials from .env. The only module that reads secrets."""
import os
from dotenv import load_dotenv

load_dotenv()  # reads .env from the repo root; does nothing if it's missing


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Copy .env.example to .env and fill it in.")
    return value


def _optional(name: str) -> str | None:
    """Return the value, or None if it's unset or still a template placeholder."""
    value = os.getenv(name)
    if not value or "..." in value:
        return None
    return value


def ibm_service():
    """IBM Quantum service from .env, or from the account saved with
    QiskitRuntimeService.save_account() if IBM_QUANTUM_TOKEN is not set."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    # Instance CRN is optional: with "auto", Qiskit picks one the account can use.
    instance = _optional("IBM_QUANTUM_INSTANCE") or "auto"
    token = _optional("IBM_QUANTUM_TOKEN")
    if token is None:
        return QiskitRuntimeService(instance=instance)  # saved default account
    return QiskitRuntimeService(
        channel="ibm_quantum_platform", token=token, instance=instance
    )


def pasqal_connection():
    from pasqal_cloud import PasqalCloudConnection
    return PasqalCloudConnection(
        username=_require("PASQAL_USERNAME"),
        password=_require("PASQAL_PASSWORD"),
        project_id=_require("PASQAL_PROJECT_ID"),
    )