import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import random
import ctypes
import math

VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aOffset;
layout(location = 2) in float aHeat;
uniform mat4 uMVP;
uniform int uHiddenLayers;
out float vHeat;
void main() {
    vHeat = aHeat;
    if (aOffset.y > float(uHiddenLayers)) {
        gl_Position = vec4(1e10, 1e10, 1e10, 1.0);
        return;
    }
    gl_Position = uMVP * vec4(aPos + aOffset, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330 core
in float vHeat;
out vec4 FragColor;
void main() {
    float red = min(1.0, 0.1 * log2(vHeat));
    FragColor = vec4(red, 0.0, 0.0, 1.0);
}
"""

PROBE_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uMVP;
void main() {
    gl_Position = uMVP * vec4(aPos, 1.0);
}
"""

PROBE_FRAGMENT_SHADER = """
#version 330 core
out vec4 FragColor;
void main() {
    FragColor = vec4(1.0, 0.0, 1.0, 1.0);
}
"""

def compile_shader(source, shader_type):
    shader = glCreateShader(shader_type)
    glShaderSource(shader, source)
    glCompileShader(shader)
    if glGetShaderiv(shader, GL_COMPILE_STATUS) != GL_TRUE:
        raise Exception(f"Shader compile error: {glGetShaderInfoLog(shader)}")
    return shader

def create_shader_program(vs_source, fs_source):
    vs = compile_shader(vs_source, GL_VERTEX_SHADER)
    fs = compile_shader(fs_source, GL_FRAGMENT_SHADER)
    program = glCreateProgram()
    glAttachShader(program, vs)
    glAttachShader(program, fs)
    glLinkProgram(program)
    if glGetProgramiv(program, GL_LINK_STATUS) != GL_TRUE:
        raise Exception(f"Program link error: {glGetProgramInfoLog(program)}")
    return program

def create_probe_cube():
    s = 0.25
    return np.array([
        -s, -s,  s,   s, -s,  s,   s,  s,  s,
         s,  s,  s,  -s,  s,  s,  -s, -s,  s,
         s, -s, -s,  -s, -s, -s,  -s,  s, -s,
        -s,  s, -s,   s,  s, -s,   s, -s, -s,
        -s,  s, -s,  -s,  s,  s,   s,  s,  s,
         s,  s,  s,   s,  s, -s,  -s,  s, -s,
         s, -s, -s,   s, -s,  s,  -s, -s,  s,
        -s, -s,  s,  -s, -s, -s,   s, -s, -s,
         s, -s,  s,   s, -s, -s,   s,  s, -s,
         s,  s, -s,   s,  s,  s,   s, -s,  s,
        -s, -s, -s,  -s, -s,  s,  -s,  s,  s,
        -s,  s,  s,  -s,  s, -s,  -s, -s, -s,
    ], dtype='float32')

def create_probe_vao(program):
    cube = create_probe_cube()

    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)
    
    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, cube.nbytes, cube, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
    glEnableVertexAttribArray(0)

    glBindVertexArray(0)
    return vao

def create_cube():
    return np.array([
        -0.5, -0.5,  0.5,   0.5, -0.5,  0.5,   0.5,  0.5,  0.5,
         0.5,  0.5,  0.5,  -0.5,  0.5,  0.5,  -0.5, -0.5,  0.5,
         0.5, -0.5, -0.5,  -0.5, -0.5, -0.5,  -0.5,  0.5, -0.5,
        -0.5,  0.5, -0.5,   0.5,  0.5, -0.5,   0.5, -0.5, -0.5,
        -0.5,  0.5, -0.5,  -0.5,  0.5,  0.5,   0.5,  0.5,  0.5,
         0.5,  0.5,  0.5,   0.5,  0.5, -0.5,  -0.5,  0.5, -0.5,
         0.5, -0.5, -0.5,   0.5, -0.5,  0.5,  -0.5, -0.5,  0.5,
        -0.5, -0.5,  0.5,  -0.5, -0.5, -0.5,   0.5, -0.5, -0.5,
         0.5, -0.5,  0.5,   0.5, -0.5, -0.5,   0.5,  0.5, -0.5,
         0.5,  0.5, -0.5,   0.5,  0.5,  0.5,   0.5, -0.5,  0.5,
        -0.5, -0.5, -0.5,  -0.5, -0.5,  0.5,  -0.5,  0.5,  0.5,
        -0.5,  0.5,  0.5,  -0.5,  0.5, -0.5,  -0.5, -0.5, -0.5,
    ], dtype='float32')

def generate_voxel_data():
    positions = []
    heats = []
    n_layers = 20
    for x in range(20):
        for y in range(n_layers):
            for z in range(20):
                positions.extend([x, y, z])
                heats.append(1.0 + random.random() * 255.0)
    return np.array(positions, dtype='float32'), np.array(heats, dtype='float32'), n_layers

def create_voxel_vao(program):
    cube = create_cube()
    positions, heats, n_layers = generate_voxel_data()
    instance_count = len(positions) // 3

    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)

    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, cube.nbytes, cube, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
    glEnableVertexAttribArray(0)

    instance_vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, instance_vbo)
    glBufferData(GL_ARRAY_BUFFER, positions.nbytes, positions, GL_STATIC_DRAW)
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, None)
    glEnableVertexAttribArray(1)
    glVertexAttribDivisor(1, 1)

    heat_vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, heat_vbo)
    glBufferData(GL_ARRAY_BUFFER, heats.nbytes, heats, GL_STATIC_DRAW)
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, 0, None)
    glEnableVertexAttribArray(2)
    glVertexAttribDivisor(2, 1)

    glBindVertexArray(0)
    return vao, instance_count, n_layers

def get_mvp():
    mv = (ctypes.c_float * 16)()
    glGetFloatv(GL_MODELVIEW_MATRIX, mv)
    proj = (ctypes.c_float * 16)()
    glGetFloatv(GL_PROJECTION_MATRIX, proj)
    mv_mat = np.array(mv, dtype='float32').reshape(4, 4, order='F')
    proj_mat = np.array(proj, dtype='float32').reshape(4, 4, order='F')
    mvp = np.dot(proj_mat, mv_mat)
    return mvp.flatten(order='F').ctypes.data_as(ctypes.POINTER(ctypes.c_float))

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
    glEnable(GL_DEPTH_TEST)

    program = create_shader_program(VERTEX_SHADER, FRAGMENT_SHADER)
    vao, instance_count, n_layers = create_voxel_vao(program)
    mvp_loc = glGetUniformLocation(program, "uMVP")
    hidden_loc = glGetUniformLocation(program, "uHiddenLayers")

    probe_program = create_shader_program(PROBE_VERTEX_SHADER, PROBE_FRAGMENT_SHADER)
    probe_vao = create_probe_vao(probe_program)
    probe_mvp_loc = glGetUniformLocation(probe_program, "uMVP")

    cam_pos = [0.0, 0.0, -10.0]
    probe_pos = [0.0, 0.0, 0.0]
    yaw, pitch = 0.0, 0.0
    hidden_layers = 0
    clock = pygame.time.Clock()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == K_UP:
                    hidden_layers = max(0, hidden_layers - 1)
                if event.key == K_DOWN:
                    hidden_layers = min(n_layers - 1, hidden_layers + 1)

        mouse_dx, mouse_dy = pygame.mouse.get_rel()
        yaw += mouse_dx * 0.1
        pitch += mouse_dy * 0.1
        pitch = max(-89, min(89, pitch))

        yaw_rad = math.radians(yaw)
        pitch_rad = math.radians(pitch)

        forward = [
            -math.sin(yaw_rad) * math.cos(pitch_rad),
            math.sin(pitch_rad),
            math.cos(yaw_rad) * math.cos(pitch_rad)
        ]
        right = [-math.cos(yaw_rad), 0, -math.sin(yaw_rad)]
        up = [
            -math.sin(yaw_rad) * math.sin(pitch_rad),
            -math.cos(pitch_rad),
            math.cos(yaw_rad) * math.sin(pitch_rad)
        ]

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

        cube_speed = 0.5
        if keys[K_i]: probe_pos[1] += cube_speed
        if keys[K_k]: probe_pos[1] -= cube_speed
        if keys[K_j]: probe_pos[0] -= cube_speed
        if keys[K_l]: probe_pos[0] += cube_speed
        if keys[K_u]: probe_pos[2] -= cube_speed
        if keys[K_o]: probe_pos[2] += cube_speed

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glRotatef(pitch, 1, 0, 0)
        glRotatef(yaw, 0, 1, 0)
        glTranslatef(*cam_pos)

        glUseProgram(program)
        glUniformMatrix4fv(mvp_loc, 1, GL_FALSE, get_mvp())
        glUniform1i(hidden_loc, hidden_layers)
        glBindVertexArray(vao)
        glDrawArraysInstanced(GL_TRIANGLES, 0, 36, instance_count)

        glUseProgram(probe_program)
        glPushMatrix()
        glTranslatef(*probe_pos)
        glUniformMatrix4fv(probe_mvp_loc, 1, GL_FALSE, get_mvp())
        glBindVertexArray(probe_vao)
        glDrawArrays(GL_TRIANGLES, 0, 36)
        glPopMatrix()

        pygame.display.flip()
        clock.tick(60)

if __name__ == "__main__":
    main()
