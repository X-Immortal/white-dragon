#version 430
in vec3 rest;
in float part;
out vec3 world, local;
flat out float section;
uniform float time, lengthPx;
uniform mat3 orientation;
uniform vec2 anchor;

void main(){
    vec3 p=rest;
    if(part==1.) {
        float flap=smoothstep(.077,.24,abs(p.z));
        p.y+=flap*(.052*cos(2.1*time-.9*sign(p.z))-.016);
        p.x+=flap*.027*sin(2.1*time-.9*sign(p.z));
    }
    if(part==2.) {
        float a=.243+.141*sin(time*1.92);
        p.y-=p.z*a;
        p.z*=.986;
    }
    float t=1.92*(time-36.)-5.4*(p.x-.9);
    float y=.095*pow(clamp(p.x,0.,1.2),2.34)*sin(t)+.014*cos(2.02*time-1.1*p.x);
    p.z+=.031*p.x*p.x*sin(t*.77+.6);
    p.y+=y;
    p.x-=.50;
    p=orientation*p;
    vec2 q=p.xy*lengthPx/(1.-.35*p.z);
    gl_Position=vec4((q+vec2(anchor.x-960.,540.-anchor.y))/vec2(960.,540.),-p.z,1.);
    world=p;
    local=rest;
    section=part;
}
