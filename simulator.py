"""Simulator core: Track, Car, Simulator

This is a simple, intentionally small and readable simulator used to generate data
for modeling. Tracks are centerlines (polyline) with a width. Cars follow a sequence
of steering commands (-1 left, 0 straight, +1 right). A car crashes if it goes
outside the track width.
"""
import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

import numpy as np

Vector = Tuple[float, float]


def dist(a: Vector, b: Vector) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def lerp(a: Vector, b: Vector, t: float) -> Vector:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


@dataclass
class Track:
    center: List[Vector]
    width: float = 40.0

    def closest_distance(self, p: Vector) -> float:
        # compute distance from p to polyline center
        best = float("inf")
        for i in range(len(self.center) - 1):
            a = self.center[i]
            b = self.center[i + 1]
            # project p onto segment ab
            ax, ay = a
            bx, by = b
            dx, dy = bx - ax, by - ay
            if dx == 0 and dy == 0:
                d = dist(p, a)
            else:
                t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
                t = max(0.0, min(1.0, t))
                proj = (ax + dx * t, ay + dy * t)
                d = dist(p, proj)
            best = min(best, d)
        return best


@dataclass
class Car:
    id: int
    path: Tuple[int, ...]  # steering commands sequence
    pos: Vector
    heading: float
    speed: float = 2.0
    alive: bool = True
    step_idx: int = 0
    steps_taken: int = 0
    steer_gain: float = 0.25

    def step(self):
        if not self.alive:
            return
    # steering affects heading incrementally; steer_gain controls responsiveness
    steer = self.path[self.step_idx % len(self.path)]
    self.heading += steer * self.steer_gain
        dx = math.cos(self.heading) * self.speed
        dy = math.sin(self.heading) * self.speed
        self.pos = (self.pos[0] + dx, self.pos[1] + dy)
        self.step_idx += 1
        self.steps_taken += 1


class Simulator:
    def __init__(self, num_cars: int = 1000, track: Optional[Track] = None, seed: int = 1,
                 steer_gain: float = 0.25, path_length: int = 30, path_choices: Optional[Tuple[int, ...]] = None):
        random.seed(seed)
        np.random.seed(seed)
        self.num_cars = num_cars
        self.track = track or self._gen_track()
        self.cars: List[Car] = []
        self.used_paths = set()
        self.data = []  # list of dicts to save
        # steering and path generation parameters
        self.steer_gain = steer_gain
        self.path_length = path_length
        self.path_choices = path_choices if path_choices is not None else (-2, -1, 0, 1, 2)
        self._init_cars()

    def _gen_track(self) -> Track:
        # simple S-like polyline
        w, h = 800, 600
        points = [(50, h // 2), (w // 3, h // 4), (2 * w // 3, 3 * h // 4), (w - 50, h // 2)]
        return Track(center=points, width=40.0)

    def _random_path(self, length: Optional[int] = None) -> Tuple[int, ...]:
        # generate a random steering sequence not already used
        length = length if length is not None else self.path_length
        tries = 0
        while True:
            path = tuple(random.choices(self.path_choices, k=length))
            if path not in self.used_paths:
                self.used_paths.add(path)
                return path
            tries += 1
            if tries > 10000:
                # fallback: allow reuse if the unique-space is exhausted (shouldn't happen normally)
                return path

    def _init_cars(self):
        start = self.track.center[0]
        heading = math.atan2(self.track.center[1][1] - start[1], self.track.center[1][0] - start[0])
        for i in range(self.num_cars):
            path = self._random_path()
            # add slight random offset so cars don't overlap exactly
            jitter = (random.uniform(-5, 5), random.uniform(-5, 5))
            pos = (start[0] + jitter[0], start[1] + jitter[1])
            car = Car(id=i, path=path, pos=pos, heading=heading, steer_gain=self.steer_gain)
            self.cars.append(car)

    def step(self):
        for car in self.cars:
            if not car.alive:
                # assign new unique path and respawn at start
                car.path = self._random_path()
                car.pos = self.track.center[0]
                car.heading = math.atan2(self.track.center[1][1] - car.pos[1], self.track.center[1][0] - car.pos[0])
                car.alive = True
                car.step_idx = 0
                car.steps_taken = 0
                continue

            car.step()
            d = self.track.closest_distance(car.pos)
            if d > self.track.width:
                # crashed
                car.alive = False
                # record crash data
                record = {
                    "car_id": car.id,
                    "path": ",".join(map(str, car.path)),
                    "steps": car.steps_taken,
                    "crashed": 1,
                    "track_width": self.track.width,
                }
                self.data.append(record)

        # occasional diagnostics: detect duplicate active paths (low-frequency to avoid overhead)
        if random.random() < 0.02:  # ~2% of steps
            active_paths = [c.path for c in self.cars if c.alive]
            if len(active_paths) != len(set(active_paths)):
                # log a brief diagnostic showing counts
                total = len(active_paths)
                unique = len(set(active_paths))
                print(f"[simulator] WARNING: duplicate active paths detected: {total - unique} duplicates among {total} active cars")

    def run(self, steps: int = 1000, headless: bool = True, save_every: int = 10000, out_csv: Optional[str] = None):
        for s in range(steps):
            self.step()
            if (s + 1) % save_every == 0 and out_csv:
                self.save_data(out_csv)
        if out_csv:
            self.save_data(out_csv)

    def save_data(self, out_csv: str):
        if not self.data:
            return
        # import pandas lazily to avoid hard dependency at module import time
        import pandas as pd
        import os
        df = pd.DataFrame(self.data)
        # append mode
        header = not os.path.exists(out_csv)
        df.to_csv(out_csv, mode="a", index=False, header=header)
