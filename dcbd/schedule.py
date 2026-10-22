"""Image and kernel noise schedules and their merged sequence of events (Sec. 3.2).

Each schedule has ``num_levels`` EDM noise levels from sigma_max towards sigma_min (the DAPS discretisation:
``EDMScheduler(num_steps=N)`` visits ``sigma_steps[0..N-1]``, then 0) spread over the shared axis t in [0, 1]: its
transition j (level j -> j + 1) is at t = (j + 1) / N, and both schedules reach 0 at t = 1.  The kernel schedule
restarts: at t = ``restart_at`` it jumps to ``restart_sigma`` and descends again with ``restart_levels`` levels.

The union of both schedules' transition times defines the events.  At every event the clean image and kernel are
updated; only the schedules with a transition at that event advance (re-noise to their next level).
"""

from dataclasses import dataclass
from fractions import Fraction

from cores.scheduler import EDMScheduler


def _frac(value):
    """Exact rational time (event times are compared exactly)."""
    return Fraction(value).limit_denominator(10 ** 6)


@dataclass
class Schedule:
    """One noise schedule: EDM levels from sigma_max towards sigma_min, optionally with one restart."""

    num_levels: int                # levels of the first descent
    sigma_max: float = 100.0
    sigma_min: float = 0.1
    timestep: str = 'poly-7'       # EDM spacing, rho = 7
    restart_at: float = None       # time in (0, 1) of the restart (None: no restart)
    restart_sigma: float = None    # level the schedule jumps up to
    restart_levels: int = 0        # levels of the second descent

    def _segments(self):
        """(levels, sigma_max, start time, end time) of each descent."""
        if self.restart_at is None:
            return [(self.num_levels, self.sigma_max, 0, 1)]
        return [(self.num_levels, self.sigma_max, 0, self.restart_at),
                (self.restart_levels, self.restart_sigma, self.restart_at, 1)]

    def levels(self):
        """Positive noise levels in visiting order."""
        out = []
        for n, smax, _, _ in self._segments():
            scheduler = EDMScheduler(num_steps=n, sigma_max=smax, sigma_min=self.sigma_min, timestep=self.timestep)
            out += [float(s) for s in scheduler.sigma_steps[:-1]]
        return out

    def transition_times(self):
        """Times in [0, 1) at which the schedule moves to its next level (the final move to 0 is at t = 1)."""
        times = []
        segments = self._segments()
        for index, (n, _, start, end) in enumerate(segments):
            start, end = _frac(start), _frac(end)
            last = n if index < len(segments) - 1 else n - 1   # the restart is a transition too
            times += [start + (end - start) * Fraction(j + 1, n) for j in range(last)]
        return times

    @property
    def total_levels(self):
        """Number of positive levels over both descents."""
        return sum(n for n, _, _, _ in self._segments())

    def validate(self):
        """Raise ValueError on an inconsistent schedule."""
        if self.num_levels < 1:
            raise ValueError('num_levels must be >= 1')
        if self.restart_at is not None and not (0 < self.restart_at < 1 and self.restart_levels >= 1):
            raise ValueError('restart_at must lie in (0, 1) with restart_levels >= 1')
        if not 0 < self.sigma_min < self.sigma_max:
            raise ValueError('need 0 < sigma_min < sigma_max')


@dataclass
class Event:
    """One event: current / next level of each schedule and which schedules advance."""

    index: int
    time: float
    sigma_x: float
    sigma_k: float
    next_x: float
    next_k: float
    advance_x: bool
    advance_k: bool


class MergedSchedules:
    """The image schedule and the kernel schedule merged into one sorted list of events (``self.events``)."""

    def __init__(self, image, kernel):
        self.specs = {'x': image, 'k': kernel}
        for spec in self.specs.values():
            spec.validate()
        levels = {name: spec.levels() for name, spec in self.specs.items()}
        transitions = {name: spec.transition_times() for name, spec in self.specs.items()}
        times = sorted(set(transitions['x']) | set(transitions['k']) | {Fraction(1)})
        # per event and schedule: current level, next level, whether the schedule advances
        self.events = []
        for index, time in enumerate(times):
            state = {}
            for name in ('x', 'k'):
                done = sum(t < time for t in transitions[name])
                advance = time == 1 or time in transitions[name]
                current = levels[name][done]
                following = 0.0 if time == 1 else (levels[name][done + 1] if advance else current)
                state[name] = (current, following, advance)
            self.events.append(Event(index, float(time), state['x'][0], state['k'][0], state['x'][1],
                                     state['k'][1], state['x'][2], state['k'][2]))

    def __len__(self):
        return len(self.events)

    def counts(self):
        """Number of distinct noisy states (= reference evaluations) per schedule."""
        return {'x': self.specs['x'].total_levels, 'k': self.specs['k'].total_levels, 'events': len(self.events)}
