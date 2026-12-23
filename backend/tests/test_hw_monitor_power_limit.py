"""hw-monitor keeps ``gpu:set_power_limit`` requests inside the GPU's range (seguridad#4).

NVML is mocked: nothing here touches a real card.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pynvml
import pytest

MIN_MW = 100_000
MAX_MW = 350_000


def _load_hw_monitor() -> ModuleType:
    path = Path(__file__).parents[2] / "hw-monitor" / "hw_monitor.py"
    spec = importlib.util.spec_from_file_location("ocabra_hw_monitor_power", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def monitor() -> ModuleType:
    return _load_hw_monitor()


@pytest.fixture
def nvml(monitor):
    """Two fake GPUs with a 100–350 W range; yields the setter mock."""
    setter = MagicMock()
    with (
        patch.object(monitor.pynvml, "nvmlDeviceGetCount", return_value=2),
        patch.object(monitor.pynvml, "nvmlDeviceGetHandleByIndex", return_value=MagicMock()),
        patch.object(
            monitor.pynvml,
            "nvmlDeviceGetPowerManagementLimitConstraints",
            return_value=[MIN_MW, MAX_MW],
        ),
        patch.object(monitor.pynvml, "nvmlDeviceSetPowerManagementLimit", setter),
    ):
        yield setter


def _msg(gpu_index, limit_w) -> str:
    return json.dumps({"gpu_index": gpu_index, "limit_w": limit_w})


def test_in_range_limit_is_applied_unchanged(monitor, nvml) -> None:
    assert monitor._apply_power_limit_request(_msg(0, 250)) == 250_000
    nvml.assert_called_once()
    assert nvml.call_args.args[1] == 250_000


@pytest.mark.parametrize(
    ("limit_w", "expected_mw"), [(5000, MAX_MW), (1e9, MAX_MW), (10, MIN_MW), (0.5, MIN_MW)]
)
def test_out_of_range_limit_is_clamped(monitor, nvml, limit_w, expected_mw) -> None:
    assert monitor._apply_power_limit_request(_msg(1, limit_w)) == expected_mw
    assert nvml.call_args.args[1] == expected_mw


@pytest.mark.parametrize(
    "raw",
    [
        _msg(0, "250"),
        _msg(0, "abc"),
        _msg(0, None),
        _msg(0, True),
        _msg(0, -100),
        _msg(0, 0),
        '{"gpu_index": 0, "limit_w": NaN}',
        '{"gpu_index": 0, "limit_w": Infinity}',
        '{"gpu_index": 0, "limit_w": -Infinity}',
        _msg(5, 250),
        _msg(-1, 250),
        _msg("0", 250),
        _msg(True, 250),
        '{"gpu_index": 0}',
        '"just a string"',
        "not json",
    ],
)
def test_invalid_requests_never_reach_the_card(monitor, nvml, raw) -> None:
    assert monitor._apply_power_limit_request(raw) is None
    nvml.assert_not_called()


def test_missing_range_refuses_instead_of_applying_blind(monitor, nvml) -> None:
    with patch.object(
        monitor.pynvml,
        "nvmlDeviceGetPowerManagementLimitConstraints",
        side_effect=pynvml.NVMLError_NotSupported(),
    ):
        assert monitor._apply_power_limit_request(_msg(0, 250)) is None
    nvml.assert_not_called()


def test_nvml_set_failure_does_not_raise(monitor, nvml) -> None:
    nvml.side_effect = pynvml.NVMLError_NoPermission()
    assert monitor._apply_power_limit_request(_msg(0, 250)) is None


@pytest.mark.asyncio
async def test_listener_survives_bad_messages_and_applies_the_next(monitor, nvml) -> None:
    """A garbage message must not kill the subscriber loop."""
    import asyncio

    messages = [
        {"type": "message", "data": '{"gpu_index": 0, "limit_w": NaN}'},
        {"type": "message", "data": _msg(9, 250)},
        {"type": "message", "data": _msg(0, 9999)},
    ]
    done = asyncio.Event()

    async def get_message(**_kwargs):
        if messages:
            return messages.pop(0)
        done.set()
        await asyncio.sleep(0.01)
        return None

    pubsub = MagicMock()
    pubsub.subscribe = MagicMock(side_effect=lambda *_a: asyncio.sleep(0))
    pubsub.unsubscribe = MagicMock(side_effect=lambda *_a: asyncio.sleep(0))
    pubsub.aclose = MagicMock(side_effect=lambda: asyncio.sleep(0))
    pubsub.get_message = get_message
    redis = MagicMock()
    redis.pubsub.return_value = pubsub

    async def get_redis():
        return redis

    with patch.object(monitor, "_get_redis", get_redis):
        task = asyncio.create_task(monitor._power_limit_listener())
        await asyncio.wait_for(done.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    nvml.assert_called_once()
    assert nvml.call_args.args[1] == MAX_MW
