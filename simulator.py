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

    def start_line(self) -> Tuple[Vector, Vector]:
        """Returns (p1, p2) perpendicular to track at start, extending ±width."""
        if len(self.center) < 2:
            return ((0, 0), (0, 0))
        p = self.center[0]
        next_p = self.center[1]
        dx, dy = next_p[0] - p[0], next_p[1] - p[1]
        length = math.hypot(dx, dy)
        if length == 0:
            return (p, p)
        # perpendicular direction
        px, py = -dy / length, dx / length
        return (
            (p[0] - px * self.width, p[1] - py * self.width),
            (p[0] + px * self.width, p[1] + py * self.width)
        )

    def finish_line(self) -> Tuple[Vector, Vector]:
        """Returns (p1, p2) perpendicular to track at finish, extending ±width."""
        if len(self.center) < 2:
            return ((0, 0), (0, 0))
        p = self.center[-1]
        prev_p = self.center[-2]
        dx, dy = p[0] - prev_p[0], p[1] - prev_p[1]
        length = math.hypot(dx, dy)
        if length == 0:
            return (p, p)
        # perpendicular direction
        px, py = -dy / length, dx / length
        return (
            (p[0] - px * self.width, p[1] - py * self.width),
            (p[0] + px * self.width, p[1] + py * self.width)
        )

    def total_length(self) -> float:
        s = 0.0
        for i in range(len(self.center) - 1):
            s += dist(self.center[i], self.center[i + 1])
        return s

    def progress_along(self, p: Vector) -> float:
        # returns progress in [0,1] along the polyline where 0=start, 1=end
        best_t = 0.0
        best_len = 0.0
        cum = 0.0
        for i in range(len(self.center) - 1):
            a = self.center[i]
            b = self.center[i + 1]
            ax, ay = a
            bx, by = b
            dx, dy = bx - ax, by - ay
            seg_len = math.hypot(dx, dy)
            if seg_len == 0:
                continue
            t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (seg_len * seg_len)
            t = max(0.0, min(1.0, t))
            proj = (ax + dx * t, ay + dy * t)
            d = dist(p, proj)
            # choose projection with smallest lateral distance
            if i == 0 or d < best_len:
                best_len = d
                best_t = cum + seg_len * t
            cum += seg_len
        total = self.total_length()
        if total == 0:
            return 0.0
        return max(0.0, min(1.0, best_t / total))

    def closest_point_on_centerline(self, p: Vector) -> Vector:
        """Returns the closest point on the centerline to position p."""
        best_point = self.center[0]
        best_dist = dist(p, best_point)
        
        for i in range(len(self.center) - 1):
            a = self.center[i]
            b = self.center[i + 1]
            ax, ay = a
            bx, by = b
            dx, dy = bx - ax, by - ay
            seg_len = math.hypot(dx, dy)
            if seg_len == 0:
                continue
            t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (seg_len * seg_len)
            t = max(0.0, min(1.0, t))
            proj = (ax + dx * t, ay + dy * t)
            d = dist(p, proj)
            if d < best_dist:
                best_dist = d
                best_point = proj
        
        return best_point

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

    def point_crosses_line(self, p1: Vector, p2: Vector, line_p1: Vector, line_p2: Vector) -> bool:
        """Check if line segment p1->p2 crosses the finish line (line_p1 to line_p2)."""
        # simple: check if p2 is closer to finish line than p1
        def dist_to_line(p: Vector, lp1: Vector, lp2: Vector) -> float:
            x, y = p
            x1, y1 = lp1
            x2, y2 = lp2
            dx, dy = x2 - x1, y2 - y1
            if dx == 0 and dy == 0:
                return dist(p, lp1)
            t = ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)
            t = max(0, min(1, t))
            closest = (x1 + t * dx, y1 + t * dy)
            return dist(p, closest)
        
        d1 = dist_to_line(p1, line_p1, line_p2)
        d2 = dist_to_line(p2, line_p1, line_p2)
        # crossed if we went from far to close (within width)
        return d1 > self.width and d2 <= self.width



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
    prev_pos: Optional[Vector] = None  # track previous position for line crossing detection
    track: Optional['Track'] = None  # reference to track for closed-loop steering


    def step(self):
        if not self.alive:
            return
        
        # Closed-loop steering: steer toward the centerline look-ahead point
        if self.track is not None:
            # Find closest point on centerline
            closest = self.track.closest_point_on_centerline(self.pos)
            
            # Calculate error angle (angle to closest point)
            dx_to_center = closest[0] - self.pos[0]
            dy_to_center = closest[1] - self.pos[1]
            angle_to_center = math.atan2(dy_to_center, dx_to_center)
            
            # Current heading angle
            current_heading = self.heading
            
            # Calculate angle error (shortest turn)
            angle_error = angle_to_center - current_heading
            
            # Normalize angle error to [-pi, pi]
            while angle_error > math.pi:
                angle_error -= 2 * math.pi
            while angle_error < -math.pi:
                angle_error += 2 * math.pi
            
            # P-controller: steer proportional to angle error
            steer = angle_error * self.steer_gain
            
            # Clamp steering to reasonable range
            steer = max(-0.5, min(0.5, steer))
        else:
            # Fallback to open-loop if no track reference
            steer = self.path[self.step_idx % len(self.path)] * 0.01
        
        # Apply steering to heading
        self.heading += steer
        
        # Move car in direction of heading
        dx = math.cos(self.heading) * self.speed
        dy = math.sin(self.heading) * self.speed
        self.prev_pos = self.pos  # save position before moving
        self.pos = (self.pos[0] + dx, self.pos[1] + dy)
        self.step_idx += 1
        self.steps_taken += 1


class Simulator:
    def __init__(self, num_cars: int = 1000, track: Optional[Track] = None, seed: int = 1,
                 steer_gain: float = 0.25, path_length: int = 30, path_choices: Optional[Tuple[int, ...]] = None,
                 respawn_policy: str = 'avoid_active', respawn_mutation: float = 0.0):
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
        # respawn behavior: 'avoid_active' (default), 'exploit_best' (assign best path), 'random_unique'
        self.respawn_policy = respawn_policy
        self.respawn_mutation = float(respawn_mutation)
        # best recorded path (highest progress seen so far) for 'exploit_recorded_best' policy
        self.best_path = None
        self.best_progress = -1.0
        self._init_cars()

    def _gen_track(self) -> Track:
        # simple S-like polyline
        w, h = 800, 600
        points = [(50, h // 2), (w // 3, h // 4), (2 * w // 3, 3 * h // 4), (w - 50, h // 2)]
        return Track(center=points, width=40.0)

    def _random_path(self, length: Optional[int] = None, avoid: Optional[set] = None) -> Tuple[int, ...]:
        # generate a random steering sequence avoiding any in `avoid`
        length = length if length is not None else self.path_length
        avoid = avoid or set()
        tries = 0
        while True:
            path = tuple(random.choices(self.path_choices, k=length))
            if path not in avoid:
                # track used paths for diagnostics but allow reuse across time
                self.used_paths.add(path)
                return path
            tries += 1
            if tries > 10000:
                # fallback: return last generated path
                return path

    def _init_cars(self):
        start = self.track.center[0]
        heading = math.atan2(self.track.center[1][1] - start[1], self.track.center[1][0] - start[0])
        for i in range(self.num_cars):
            # ensure initial active paths are unique among cars
            avoid = {c.path for c in self.cars}
            path = self._random_path(avoid=avoid)
            # add slight random offset so cars don't overlap exactly
            jitter = (random.uniform(-5, 5), random.uniform(-5, 5))
            pos = (start[0] + jitter[0], start[1] + jitter[1])
            car = Car(id=i, path=path, pos=pos, heading=heading, steer_gain=self.steer_gain, track=self.track)
            self.cars.append(car)

    def step(self):
        for car in self.cars:
            if not car.alive:
                # assign new path according to respawn policy
                avoid = {c.path for c in self.cars if c.alive}
                if self.respawn_policy == 'avoid_active':
                    car.path = self._random_path(avoid=avoid)
                elif self.respawn_policy == 'random_unique':
                    car.path = self._random_path()
                elif self.respawn_policy == 'exploit_best':
                    # Prefer the best recorded path (historical best_progress). If none, fall back to best alive car.
                    if self.best_path is not None:
                        new_path = list(self.best_path)
                        if self.respawn_mutation > 0 and random.random() < self.respawn_mutation:
                            idx = random.randrange(len(new_path))
                            new_path[idx] = random.choice(self.path_choices)
                        car.path = tuple(new_path)
                    else:
                        # find the car with the maximum progress and reuse its path (optionally mutate)
                        best = None
                        best_prog = -1.0
                        for c in self.cars:
                            prog = self.track.progress_along(c.pos)
                            if prog > best_prog:
                                best_prog = prog
                                best = c
                        if best is not None and best.path is not None:
                            new_path = list(best.path)
                            # mutation: randomly change a few commands if mutation rate > 0
                            if self.respawn_mutation > 0 and random.random() < self.respawn_mutation:
                                idx = random.randrange(len(new_path))
                                new_path[idx] = random.choice(self.path_choices)
                            car.path = tuple(new_path)
                        else:
                            car.path = self._random_path(avoid=avoid)
                else:
                    # fallback
                    car.path = self._random_path(avoid=avoid)
                car.pos = self.track.center[0]
                car.heading = math.atan2(self.track.center[1][1] - car.pos[1], self.track.center[1][0] - car.pos[0])
                car.alive = True
                car.step_idx = 0
                car.steps_taken = 0
                continue

            car.step()
            d = self.track.closest_distance(car.pos)
            progress = self.track.progress_along(car.pos)
            
            # check for finish line crossing first
            if car.prev_pos is not None:
                finish_line = self.track.finish_line()
                if self.track.point_crosses_line(car.prev_pos, car.pos, finish_line[0], finish_line[1]):
                    # finished the track!
                    car.alive = False
                    record = {
                        "car_id": car.id,
                        "path": ",".join(map(str, car.path)),
                        "steps": car.steps_taken,
                        "crashed": 0,
                        "success": 1,
                        "progress": 1.0,
                        "track_width": self.track.width,
                    }
                    self.data.append(record)
                    # update best recorded path
                    if 1.0 > self.best_progress:
                        self.best_progress = 1.0
                        self.best_path = car.path
                    continue
            
            # check for crash (off track)
            if d > self.track.width:
                # crashed
                car.alive = False
                record = {
                    "car_id": car.id,
                    "path": ",".join(map(str, car.path)),
                    "steps": car.steps_taken,
                    "crashed": 1,
                    "success": 0,
                    "progress": progress,
                    "track_width": self.track.width,
                }
                self.data.append(record)
                # also update best progress if this crash made more progress than previous best
                if progress > self.best_progress:
                    self.best_progress = progress
                    self.best_path = car.path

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
