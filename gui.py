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
    def __init__(self, sim: Simulator, size: Tuple[int, int] = (1000, 700)):
        pygame.init()
        pygame.font.init()
        self.sim = sim
        self.screen = pygame.display.set_mode(size)
        pygame.display.set_caption("Car Tracker 2")
        self.clock = pygame.time.Clock()
        self.running = True
        self.paused = False
        self.font = pygame.font.SysFont('Arial', 16)

    def draw_track(self):
        pts = [(int(x), int(y)) for (x, y) in self.sim.track.center]
        if len(pts) >= 2:
            pygame.draw.lines(self.screen, (180, 180, 180), False, pts, int(self.sim.track.width))
            pygame.draw.lines(self.screen, (80, 80, 80), False, pts, 3)
        
        # draw start line (green)
        start_line = self.sim.track.start_line()
        start_pts = [(int(start_line[0][0]), int(start_line[0][1])), (int(start_line[1][0]), int(start_line[1][1]))]
        pygame.draw.line(self.screen, (0, 255, 0), start_pts[0], start_pts[1], 5)
        
        # draw finish line (red)
        finish_line = self.sim.track.finish_line()
        finish_pts = [(int(finish_line[0][0]), int(finish_line[0][1])), (int(finish_line[1][0]), int(finish_line[1][1]))]
        pygame.draw.line(self.screen, (255, 0, 0), finish_pts[0], finish_pts[1], 5)

    def draw_cars(self):
        for car in self.sim.cars:
            x, y = int(car.pos[0]), int(car.pos[1])
            if not (0 <= x < self.screen.get_width() and 0 <= y < self.screen.get_height()):
                continue
            # color by progress: blue -> green
            progress = self.sim.track.progress_along(car.pos)
            r = int(50 * (1 - progress))
            g = int(200 * progress)
            b = 150
            color = (r, g, b) if car.alive else (255, 60, 60)
            # draw small circle for car
            pygame.draw.circle(self.screen, color, (x, y), 3)

    def draw_ui(self):
        alive = sum(1 for c in self.sim.cars if c.alive)
        successes = sum(1 for c in self.sim.cars if not c.alive and any(d.get('success', 0) == 1 for d in self.sim.data))
        texts = [f"Cars: {len(self.sim.cars)}", f"Alive: {alive}", f"Data records: {len(self.sim.data)}"]
        for i, t in enumerate(texts):
            surf = self.font.render(t, True, (240, 240, 240))
            self.screen.blit(surf, (10, 10 + i * 20))

    def run(self):
        steps_per_frame = 3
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
                for _ in range(steps_per_frame):
                    self.sim.step()

            self.screen.fill((24, 24, 28))
            self.draw_track()
            self.draw_cars()
            self.draw_ui()

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()
