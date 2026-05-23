"""Shared pytest configuration.

The only thing here is a collection-order hack: ``test_simulation_app.py``
tears down a module-scoped ``SimulationApp`` fixture, and Isaac Sim's
shutdown sequence terminates the host Python process (calls into
``omni.kit.app`` that ultimately do ``os._exit``). Anything collected after
``test_simulation_app`` therefore never gets the chance to run.

To keep the suite deterministic regardless of how new test files sort
alphabetically, we explicitly push ``test_simulation_app.py`` to the end of
the run-order.
"""

from __future__ import annotations


def pytest_collection_modifyitems(config, items):
    """Run ``test_simulation_app.py`` last — its teardown hard-exits the process."""
    items.sort(key=lambda item: 1 if "test_simulation_app" in str(item.fspath) else 0)
