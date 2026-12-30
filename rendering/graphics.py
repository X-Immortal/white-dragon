"""Camera basis and full-screen vertex shader for the OpenGL renderers."""

import numpy as np
from numpy import cos, sin


def camera(yaw, pitch):
    a, b = np.radians([yaw, pitch])
    return np.array(
        [
            [cos(a), 0, -sin(a)],
            [-sin(a) * sin(b), cos(b), -cos(a) * sin(b)],
            [sin(a) * cos(b), sin(b), cos(a) * cos(b)],
        ],
        dtype="f",
    )


rect = """
#version 430
out vec2 uv;
void main(){
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
"""
