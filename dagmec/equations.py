"""Closed-form equations of the system model: computation, communication, energy and cost of one task."""
import math

BANDWIDTH_HZ = 5e6       # uplink bandwidth W of one sub-channel
TX_POWER_W = 5.0         # device transmit power P
MEAN_GAIN = 1e-3         # target mean power gain E[|H|^2]
RAYLEIGH_SIGMA = math.sqrt(MEAN_GAIN / 2.0)  # scale for amplitude H so E[|H|^2] = 2*sigma^2 = MEAN_GAIN
NO_FADING_AMP = math.sqrt(MEAN_GAIN)         # fixed amplitude when fading is off (|H|^2 = MEAN_GAIN)
PATH_LOSS_EXP = 3.0      # path-loss exponent omega
NOISE_W = 1e-9           # noise power
MIN_DISTANCE_M = 1.0     # distances are bounded below by 1 m


def distance(loc1, loc2):
    return math.sqrt((loc1[0] - loc2[0]) ** 2 + (loc1[1] - loc2[1]) ** 2)


def shannon_rate(dist, H, bandwidth=BANDWIDTH_HZ, power=TX_POWER_W):
    """Achievable rate (bit/s) over a link of length `dist`; H is fading amplitude so SNR uses |H|^2."""
    snr = (power * (abs(H) ** 2)) / ((max(dist, MIN_DISTANCE_M) ** PATH_LOSS_EXP) * NOISE_W)
    return bandwidth * math.log2(1 + snr)


def local_energy(kappa, load, f_dev):
    """Energy (J) of computing `load` cycles on a device with frequency f_dev."""
    return kappa * load * (f_dev ** 2)


def task_durations(app, n, m, servers):
    """(upload time, computation time) of task n of `app` on processor m (0 = the device, m > 0 = edge server m)."""
    task = app.tasks[n - 1]
    if m == 0:
        return 0.0, task.load / app.f_dev
    server = servers[m]
    rate = shannon_rate(distance(app.loc, server.loc), task.H)
    return task.size / rate, task.load / server.speed[task.service]
