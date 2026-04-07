import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import math


# Voxel Geometry Setup
vertices = [(1,0,0), (1,1,0), (0,1,0), (0,0,0), (1,0,1), (1,1,1), (0,0,1), (0,1,1)]
surfaces = [(0,1,2,3), (3,2,7,6), (6,7,5,4), (4,5,1,0), (1,5,7,2), (4,0,3,6)]


def draw_voxel(position):
    glPushMatrix()
    glTranslatef(*position)
    glBegin(GL_QUADS)
    for surface in surfaces:
        for vertex in surface:
            glColor3fv((0.1, 0.7, 0.2))
            glVertex3fv(vertices[vertex])
    glEnd()
    glPopMatrix()


def main():
    pygame.init()
    display = (800, 600)
    pygame.display.set_mode(display, DOUBLEBUF | OPENGL)
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, (display[0]/display[1]), 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)

    # Initial Camera State
    cam_pos = [0.0, 0.0, -10.0]
    yaw, pitch = 0.0, 0.0
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
                pygame.quit()
                return

        # 1. Mouse Look (Yaw & Pitch)
        mouse_dx, mouse_dy = pygame.mouse.get_rel()
        yaw += mouse_dx * 0.1
        pitch += mouse_dy * 0.1
        pitch = max(-89, min(89, pitch)) # Prevent camera flip

        # 2. Calculate Directional Vectors
        yaw_rad = math.radians(yaw)
        pitch_rad = math.radians(pitch)

        # Forward Vector: Where the camera is looking
        forward = [
            -math.sin(yaw_rad) * math.cos(pitch_rad),
            math.sin(pitch_rad),
            math.cos(yaw_rad) * math.cos(pitch_rad)
        ]
        
        # Right Vector: 90 degrees to the side for strafing
        right = [
            -math.cos(yaw_rad),
            0,
            -math.sin(yaw_rad)
        ]
        
        # Up Vector: Points "up" relative to the camera's current tilt
        up = [
            -math.sin(yaw_rad) * math.sin(pitch_rad),
            -math.cos(pitch_rad),
            math.cos(yaw_rad) * math.sin(pitch_rad)
        ]

        # 3. Handle WASD Movement
        keys = pygame.key.get_pressed()
        speed = 0.2
        if keys[K_w]:
            for i in range(3): cam_pos[i] += forward[i] * speed
        if keys[K_s]:
            for i in range(3): cam_pos[i] -= forward[i] * speed
        if keys[K_d]:
            for i in range(3): cam_pos[i] += right[i] * speed
        if keys[K_a]:
            for i in range(3): cam_pos[i] -= right[i] * speed
        if keys[K_SPACE]:
            for i in range(3): cam_pos[i] += up[i] * speed
        if keys[K_LCTRL]:
            for i in range(3): cam_pos[i] -= up[i] * speed

        # 4. Rendering logic
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glEnable(GL_DEPTH_TEST)
        glLoadIdentity()

        # Apply transformations (Rotate then Translate)
        glRotatef(pitch, 1, 0, 0)
        glRotatef(yaw, 0, 1, 0)
        glTranslatef(*cam_pos)

        # Draw a floor of voxels
        for x in range(10):
            for y in range(0, 4):
                for z in range(10):
                    draw_voxel((x, y, z))

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
