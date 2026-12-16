"""
Run time of the decoder in the centre scenario for 10, 20 and 40 applications. Run it on an otherwise idle machine.

Usage: python -m experiments.decode_time
"""
import random
import time

import numpy as np

from dagmec.problem import Encoding
from dagmec.scheduling import Decoder
from experiments.runner import report
from experiments.scenarios import CENTRE, SEED_TIMING, instance, resources

N_PROFILES = 50


def main():
    tasks, times, lines = [], [], ["tasks  ms per decoded profile"]
    for apps in (10, 20, 40):
        decoder = Decoder(*instance(dict(CENTRE, apps=apps), SEED_TIMING), resources(CENTRE))
        enc, rng = Encoding(decoder.apps), random.Random(0)
        profiles = [enc.decode([rng.randint(0, u) for u in enc.upper.tolist()]) for _ in range(N_PROFILES)]
        decoder.schedule(profiles[0])
        start = time.perf_counter()
        for X in profiles:
            decoder.schedule(X)
        tasks.append(enc.n_var)
        times.append(1000 * (time.perf_counter() - start) / N_PROFILES)
        lines.append(f"{tasks[-1]:5d}  {times[-1]:.2f}")
    lines.append(f"growth: tasks^{np.polyfit(np.log(tasks), np.log(times), 1)[0]:.2f}")
    report("decode_time", lines)


if __name__ == "__main__":
    main()
