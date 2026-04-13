import sys
import ctypes
import math
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import torch
from fem import setup_fem_solver


VERTEX_SHADER = """
#version 330 core

uniform mat4 uMVP;
uniform int uShownLayers;
uniform sampler3D uHeatTex;
uniform vec3 uGridSize;

layout(location = 0) in vec3 aVertexPos;
layout(location = 1) in vec3 aInstancePos;

out float vHeat;
out vec3 vFragPos;

void main() {
    vFragPos = aVertexPos;
    vec3 pos = aVertexPos + aInstancePos + 0.5;
    vec3 texCoord = pos / (uGridSize - 1.0);
    vHeat = texture(uHeatTex, texCoord).r;
    if (aInstancePos.y > float(uShownLayers - 0.1)) {
        gl_Position = vec4(1e10, 1e10, 1e10, 1.0);
        return;
    }
    gl_Position = uMVP * vec4(pos, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330 core

in float vHeat;
in vec3 vFragPos;

out vec4 FragColor;

void main() {
    vec3 b = vFragPos * vFragPos * 1.0;
    //float b2 = b.x + b.y + b.z;
    float b2 = 0;
    float heat = vHeat * (1.0 - b2);
    float red = max(0.0, min(1.0, (1.0 / 11.0) * log2(heat + 1.0)));
    //float red = max(0.0, min(1.0, heat / 2048));
    FragColor = vec4(red, 0.0, 0.0, 1.0);
}
"""

LASER_VERTEX_SHADER = """
#version 330 core

uniform mat4 uMVP;
uniform vec3 uLaserPos;

layout(location = 0) in vec3 aVertexPos;

void main() {
    gl_Position = uMVP * vec4(aVertexPos + uLaserPos, 1.0);
}
"""

LASER_FRAGMENT_SHADER = """
#version 330 core

uniform bool uLaserOn;

out vec4 FragColor;

void main() {
    float laserOn = float(uLaserOn);
    vec4 laserOnColor = vec4(1.0, 0.8, 0.8, 1.0);
    vec4 laserOffColor = vec4(0.0, 0.0, 0.0, 1.0);
    FragColor = laserOn * laserOnColor + (1 - laserOn) * laserOffColor;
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


def create_cuboid(sx, sy, sz):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    return np.array([
        -hx, -hy,  hz,   hx, -hy,  hz,   hx,  hy,  hz,
         hx,  hy,  hz,  -hx,  hy,  hz,  -hx, -hy,  hz,
         hx, -hy, -hz,  -hx, -hy, -hz,  -hx,  hy, -hz,
        -hx,  hy, -hz,   hx,  hy, -hz,   hx, -hy, -hz,
        -hx,  hy, -hz,  -hx,  hy,  hz,   hx,  hy,  hz,
         hx,  hy,  hz,   hx,  hy, -hz,  -hx,  hy, -hz,
         hx, -hy, -hz,   hx, -hy,  hz,  -hx, -hy,  hz,
        -hx, -hy,  hz,  -hx, -hy, -hz,   hx, -hy, -hz,
         hx, -hy,  hz,   hx, -hy, -hz,   hx,  hy, -hz,
         hx,  hy, -hz,   hx,  hy,  hz,   hx, -hy,  hz,
        -hx, -hy, -hz,  -hx, -hy,  hz,  -hx,  hy,  hz,
        -hx,  hy,  hz,  -hx,  hy, -hz,  -hx, -hy, -hz,
    ], dtype='float32')


def create_laser_vao(program, height, length):
    cube = create_cuboid(length, height, length)

    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)
    
    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, cube.nbytes, cube, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
    glEnableVertexAttribArray(0)

    glBindVertexArray(0)
    return vao


def generate_voxel_data(grid_size):
    x = [np.arange(grid_size[i] - 1) for i in range(3)]
    grid = np.meshgrid(*x, indexing='ij')
    positions = np.stack(grid, axis=-1).astype('float32')
    return positions


def create_voxel_vao(program, grid_size):
    cube = create_cuboid(1.0, 1.0, 1.0)
    positions = generate_voxel_data(grid_size)
    instance_count = positions.size // 3
    n_layers = grid_size[1]

    vao = glGenVertexArrays(1)
    glBindVertexArray(vao)

    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, cube.nbytes, cube, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, None)
    glEnableVertexAttribArray(0)

    instance_vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, instance_vbo)
    glBufferData(GL_ARRAY_BUFFER, positions.nbytes, positions.reshape(-1), GL_STATIC_DRAW)
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, None)
    glEnableVertexAttribArray(1)
    glVertexAttribDivisor(1, 1)

    glBindVertexArray(0)
    return vao, instance_count, n_layers


def get_mvp():
    mv = (ctypes.c_float * 16)()
    glGetFloatv(GL_MODELVIEW_MATRIX, mv)
    proj = (ctypes.c_float * 16)()
    glGetFloatv(GL_PROJECTION_MATRIX, proj)
    mv_mat = np.array(mv, dtype='float32').reshape(4, 4).T
    proj_mat = np.array(proj, dtype='float32').reshape(4, 4).T
    mvp = np.dot(proj_mat, mv_mat)
    return mvp.T.flatten().ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def wrong_args_err():
    print(f'Wrong arguments: {sys.argv}')
    print('Usage: python main.py <grid_x> <grid_y> <grid_z>')
    print('Example: python main.py 4 3 4')


def main():
    if len(sys.argv) != 4:
        wrong_args_err()
    try:
        grid_size = [int(i) for i in sys.argv[1:]]
    except ValueError:
        wrong_args_err()
        return

    pygame.init()
    display = (800, 600)
    pygame.display.set_mode(display, DOUBLEBUF | OPENGL)
    pygame.mouse.set_visible(False)
    pygame.event.set_grab(True)

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45, (display[0] / display[1]), 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)
    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    # Init FEM stuff

    laser_height = 2.0
    laser_side_length = 0.5
    grid_size = tuple(grid_size)
    data_points_interval = 0.01 # 1cm
    device = torch.device("cuda:0")
    u_ext = 300.0
    u_start = 300.0
    heat_data = torch.full(grid_size, u_start, device=device) # room temp in K
    c, update_fem = setup_fem_solver(2, heat_data, data_points_interval, u_ext)

    program = create_shader_program(VERTEX_SHADER, FRAGMENT_SHADER)
    vao, instance_count, n_layers = create_voxel_vao(program, grid_size)
    mvp_loc = glGetUniformLocation(program, "uMVP")
    shown_layers_loc = glGetUniformLocation(program, "uShownLayers")
    heat_tex_loc = glGetUniformLocation(program, "uHeatTex")
    grid_size_loc = glGetUniformLocation(program, "uGridSize")

    heat_tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_3D, heat_tex)
    heat_arr = np.ascontiguousarray(heat_data.detach().cpu().numpy().astype(np.float32))
    glTexImage3D(GL_TEXTURE_3D, 0, GL_R32F, grid_size[0], grid_size[1], grid_size[2], 0, GL_RED, GL_FLOAT, heat_arr)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER)
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_BORDER)
    glTexParameterfv(GL_TEXTURE_3D, GL_TEXTURE_BORDER_COLOR, (0.0, 0.0, 0.0, 0.0))

    laser_program = create_shader_program(LASER_VERTEX_SHADER, LASER_FRAGMENT_SHADER)
    laser_vao = create_laser_vao(laser_program, laser_height, laser_side_length)
    laser_mvp_loc = glGetUniformLocation(laser_program, "uMVP")
    laser_pos_loc = glGetUniformLocation(laser_program, "uLaserPos")
    laser_on_loc = glGetUniformLocation(laser_program, "uLaserOn")

    cam_pos = [0.0, 0.0, -10.0]
    laser_pos = [0.0, grid_size[1] - 1.0, 0.0]
    laser_on = False
    yaw, pitch = 0.0, 0.0
    hidden_layers = 0
    clock = pygame.time.Clock()

    while True:
        delta_t = clock.tick(60) / 1000 # converts ms to s

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == KEYDOWN and event.key == K_ESCAPE):
                pygame.quit()
                return
            if event.type == pygame.KEYDOWN:
                if event.key == K_UP:
                    hidden_layers = max(0, hidden_layers - 1)
                if event.key == K_DOWN:
                    hidden_layers = min(n_layers - 1, hidden_layers + 1)
                if event.key == K_SEMICOLON:
                    laser_on = not laser_on
                    print(f'laser {'on' if laser_on else 'off'}')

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
        speed = 10.0 * delta_t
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

        cube_speed = 10.0 * delta_t
        if keys[K_i]: laser_pos[2] -= cube_speed
        if keys[K_k]: laser_pos[2] += cube_speed
        if keys[K_j]: laser_pos[0] -= cube_speed
        if keys[K_l]: laser_pos[0] += cube_speed

        # Update FEM stuff

        heat_data, c = update_fem([i * data_points_interval for i in laser_pos], laser_on, c, delta_t)
        heat_arr = np.ascontiguousarray(heat_data.detach().cpu().numpy().astype(np.float32))
        print('temp mean min max: ', heat_arr.mean(), heat_arr.min(), heat_arr.max())
        print('temp start middle end: ', heat_arr[0, 0, 0], heat_arr[grid_size[0] // 2, grid_size[1] // 2, grid_size[2] // 2], heat_arr[-1, -1, -1])

        glBindTexture(GL_TEXTURE_3D, heat_tex)
        glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, grid_size[0], grid_size[1], grid_size[2], GL_RED, GL_FLOAT, heat_arr)

        # Draw

        glClearColor(0.15, 0.15, 0.16, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glRotatef(pitch, 1, 0, 0)
        glRotatef(yaw, 0, 1, 0)
        glTranslatef(*cam_pos)

        glUseProgram(program)
        glUniformMatrix4fv(mvp_loc, 1, GL_FALSE, get_mvp())
        glUniform1i(shown_layers_loc, n_layers - hidden_layers)
        glUniform1i(heat_tex_loc, 0)
        glUniform3f(grid_size_loc, *[float(i) for i in grid_size])
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_3D, heat_tex)
        glBindVertexArray(vao)
        glDrawArraysInstanced(GL_TRIANGLES, 0, 36, instance_count)

        glUseProgram(laser_program)
        glUniformMatrix4fv(laser_mvp_loc, 1, GL_FALSE, get_mvp())
        laser_pos_gl = [*laser_pos]
        laser_pos_gl[1] += laser_height / 2
        glUniform3f(laser_pos_loc, *laser_pos_gl)
        glUniform1i(laser_on_loc, laser_on)
        glBindVertexArray(laser_vao)
        glDrawArrays(GL_TRIANGLES, 0, 36)

        pygame.display.flip()


if __name__ == "__main__":
    main()
