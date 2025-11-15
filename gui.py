"""Simple pygame GUI to visualize track and cars.

The GUI draws the track centerline and each car as a single pixel (colored).
Controls:
- Space: pause/unpause
- Esc or close window: exit
"""
import pygame
from typing import Tuple
from simulator import Simulator


class GUI:
    def __init__(self, sim: Simulator, size: Tuple[int, int] = (900, 700)):
        pygame.init()
        self.sim = sim
        self.screen = pygame.display.set_mode(size)
        pygame.display.set_caption("Car Tracker 2")
        self.clock = pygame.time.Clock()
        self.running = True
        self.paused = False

    def draw_track(self):
        pts = [(int(x), int(y)) for (x, y) in self.sim.track.center]
        if len(pts) >= 2:
            pygame.draw.lines(self.screen, (200, 200, 200), False, pts, int(self.sim.track.width))
            pygame.draw.lines(self.screen, (50, 50, 50), False, pts, 2)

    def draw_cars(self):
        for car in self.sim.cars:
            x, y = int(car.pos[0]), int(car.pos[1])
            color = (0, 255, 0) if car.alive else (255, 0, 0)
            # draw as single pixel for performance
            if 0 <= x < self.screen.get_width() and 0 <= y < self.screen.get_height():
                self.screen.set_at((x, y), color)

    def run(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.paused = not self.paused
                    elif event.key == pygame.K_ESCAPE:
                        self.running = False

            if not self.paused:
                # step simulation a few times per frame for speed
                for _ in range(2):
                    self.sim.step()

            self.screen.fill((30, 30, 30))
            self.draw_track()
            self.draw_cars()

            # flip
            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()
