"""Shared resources: server cores, uplink sub-channels, transfer of task outputs, and signalling delay."""
from dataclasses import dataclass

from dagmec.equations import distance, shannon_rate


@dataclass(frozen=True)
class ResourceConfig:
    """The defaults switch every shared-resource effect off (the basic model)."""
    cores: int = 1               # non-preemptive cores per server, one task per core
    channels: int = None         # uplink sub-channels, i.e. simultaneous uploads (None = no limit)
    output_ratio: float = 0.0    # output size / input size of a task
    delta: float = 0.0           # signalling delay before every upload (s)
    bs_power: float = 10.0       # base-station transmit power (W)
    dl_bandwidth: float = 5e6    # downlink bandwidth (Hz)
    rx_power: float = 0.1        # receive power of a device (W)
    backbone_rate: float = 1e9   # rate between edge servers (bit/s)


def downlink_rate(app, task, server, cfg):
    """Same distance and fading coefficient as the uplink of the task."""
    return shannon_rate(distance(app.loc, server.loc), task.H, bandwidth=cfg.dl_bandwidth, power=cfg.bs_power)
