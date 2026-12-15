#version 430

in vec3 position, normal, pigment, delta;
in float finish, part;
in vec4 joints, weights;
uniform mat4 bones[34];
uniform vec3 fingers;
uniform vec4 voice, emotion;
uniform float blink;
uniform mat3 rotation;
uniform vec3 center;
uniform vec2 size, pan;
uniform float distanceToTarget;

out vec3 paint, n, original;
out float depth;
flat out float style, region;

void main() {
    mat4 m=bones[int(joints.x)]*weights.x+bones[int(joints.y)]*weights.y
          +bones[int(joints.z)]*weights.z+bones[int(joints.w)]*weights.w;
    original=position;
    vec3 p=position+delta;
    if (part==3.) {
        vec3 h=vec3(abs(position.x)-716.,position.y+1336.,position.z+45.);
        float along=dot(h,vec3(.563,-.824,.018));
        float lateral=dot(h,vec3(.676,.449,-.584));
        float f=smoothstep(151.,310.,along)*smoothstep(-70.,-44.,lateral);
        float wave=position.x>0.?fingers.y:fingers.z;
        float curl=wave*f*(11.+6.*sin(fingers.x*6.-lateral*.029)+lateral*.158);
        p-=vec3(.473*sign(p.x),.341,.81)*curl;
        p-=vec3(.676*sign(p.x),.449,-.584)*lateral*f*wave*.136;
    }
    if (part==1. && p.z>0.) {
        float chin=smoothstep(-136.,-76.,p.y);
        float jaw=(1.-chin)*smoothstep(0.,110.,p.z);
        p.y-=jaw*voice.x*6.1;
        p.z-=jaw*voice.x*3.7;
    }
    if (part==2.) {
        float inside=1.-smoothstep(54.,143.,abs(p.x));
        float lift=voice.w*9.5+emotion.x*(inside*10.-4.)-emotion.y*(inside*12.-4.);
        if (p.x>0.) lift+=emotion.z*4.;
        p.y+=lift;
        p.z+=lift*.10;
    }
    if (finish==8.) {
        float edge=smoothstep(0.,17.,23.-abs(p.y-1.)) * (1.-smoothstep(24.,52.,abs(abs(p.x)-94.)));
        float dy=emotion.w*edge*5.7*(1.-smoothstep(0.,.45,blink));
        p.y-=dy;
        p.z-=dy*.08;
    }
    vec3 q=rotation*((m*vec4(p,1.)).xyz-center);
    float w=1.-q.z/distanceToTarget;
    gl_Position=vec4(q.xy/size+pan*w,-q.z/10500.,w);
    n=mat3(m)*normal;
    paint=pigment;
    depth=q.z;
    style=finish;
    region=part;
}
