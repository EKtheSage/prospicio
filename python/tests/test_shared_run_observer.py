"""Deliver a pending Python interrupt without changing later simulations."""

import _thread
import threading

import pytest

from helpers import dataset
from prospicio.reserving import OdpBootstrap


def test_bootstrap_delivers_keyboard_interrupt():
    raa = dataset("raa")
    boot = OdpBootstrap(n_sims=257, seed=11)
    expected = boot.fit(raa, "values").reserves.draw_matrix()
    long_run = OdpBootstrap(n_sims=100_000, seed=11)
    # CPython queues the same interrupt as Ctrl+C on the main thread.
    timer = threading.Timer(0.01, _thread.interrupt_main)
    try:
        with pytest.raises(KeyboardInterrupt):
            timer.start()
            long_run.fit(raa, "values")
    finally:
        timer.cancel()
        timer.join()
    assert boot.fit(raa, "values").reserves.draw_matrix() == expected
