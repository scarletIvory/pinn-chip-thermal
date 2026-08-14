from src.experiment_utils import PeakRSSMonitor, loss_weights_for_epoch, timed_call


def test_phased_loss_weights_are_resolved_by_epoch() -> None:
    training = {
        "loss_weights": {"pde": 1.0, "ic": 10.0, "bc": 10.0, "data": 0.0},
        "loss_weight_schedule": [
            {"start_epoch": 1, "weights": {"pde": 0.1}},
            {"start_epoch": 1001, "weights": {"pde": 1.0}},
        ],
    }

    assert loss_weights_for_epoch(training, 1)["pde"] == 0.1
    assert loss_weights_for_epoch(training, 1000)["pde"] == 0.1
    assert loss_weights_for_epoch(training, 1001)["pde"] == 1.0


def test_peak_rss_monitor_and_timed_call_return_real_measurements() -> None:
    monitor = PeakRSSMonitor(interval_seconds=0.001)
    monitor.start()
    payload, elapsed = timed_call(lambda: bytearray(1024))
    peak_mb = monitor.stop()

    assert len(payload) == 1024
    assert elapsed >= 0.0
    assert peak_mb > 0.0
