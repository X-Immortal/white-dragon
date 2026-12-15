#version 430

in vec3 paint, n, original;
in float depth;
flat in float style, region;
uniform mat3 rotation;
uniform vec4 voice, emotion, spark;
uniform float gold, dawn;
layout(location=0) out vec4 color;
layout(location=1) out vec4 geometry;
#include shade

// Coordinates stay on the curved facial surface when the lower jaw drops.
vec3 speech(vec3 skin,vec2 q) {
    float amount=voice.x, wide=voice.y, happy=voice.z;
    float surprised=voice.w;
    float open=amount*(28.+6.*happy-4.*wide)+4.*surprised;
    float radius=19.4+14.*happy+7.*amount+5.2*wide-2.1*surprised;
    float u=q.x/radius;
    float curve=clamp(1.-u*u,0.,1.);
    float corners=(8.6*happy-1.0-1.35*emotion.y)*u*u + 1.15*u*emotion.x;
    float y=q.y+corners;
    float top=-open*.34*pow(curve,.86)-.47*curve;
    float bottom=open*.66*pow(curve,.70)+.48*curve;
    float outer=min((radius-abs(q.x))*.84,min(y-top,bottom-y));
    float aa=max(.18, fwidth(q.y)*.62);
    float along=smoothstep(.02,.47,curve);
    float lid=1.33*(.34+.66*along);
    float light=exp(-pow(abs(y-bottom-4.4)/1.75,2.)-u*u*9.);
    skin=mix(skin,vec3(1.,.982,.961),light*.74);
    skin=mix(skin,vec3(.814,.382,.416),.14*exp(-abs(outer)*.41)*along);
    vec3 ink=vec3(.502,.189,.235);
    skin=mix(skin,ink,smoothstep(-lid-aa,-lid+aa,outer)*(.61+.31*smoothstep(0.,7.,open)));
    float tongue=smoothstep(-1.1,1.1,y-(.21*open+open*.32*u*u));
    vec3 inside=mix(vec3(.292,.081,.139),vec3(.71,.254,.32),smoothstep(top,bottom,y));
    inside=mix(inside,vec3(.966,.508,.519)-.13*abs(u),tongue);
    float tooth=top+max(0.,min(.26*open,5.8))*smoothstep(.03,.54,curve);
    float white=smoothstep(3.,11.,open)*(1.-smoothstep(tooth-aa,tooth+aa,y));
    inside=mix(inside,vec3(1.,.941,.902),white);
    return mix(skin,inside,smoothstep(-aa,aa,outer)*smoothstep(1.,4.4,open));
}

void main() {
    vec3 N=normalize(n);
    vec3 v=rotation*N;
    vec3 V=transpose(rotation)*vec3(0.,0.,1.);
    vec3 c=shade(paint,N,V,style,.78);
    if(region==1. && original.z>112. && abs(original.x)<58. && original.y< -88.)
        c=speech(c,vec2(original.x,-original.y-119.65));
    if(style==8.) {
        float d=length(vec2((abs(original.x)-94.6)/33.8,(original.y+1.-sign(original.x)*4.)/36.4));
        float h=dot(c,vec3(.285,.48,.235));
        vec3 amber=mix(vec3(.218,.081,.104),vec3(1.,.612,.116),smoothstep(.12,.68,h));
        amber=mix(amber,vec3(1.0,.946,.589),smoothstep(.65,.91,h));
        amber=mix(amber,vec3(1.),smoothstep(.90,.96,h));
        c=mix(c,amber,gold*(1.-smoothstep(.929,1.04,d)));
    }

    // Blue skylight and a warmer edge from the horizon. The cursor is a moving key.
    float rim=pow(1.-abs(v.z),2.1);
    float key=dot(v,normalize(vec3(-.55,.54,.65)));
    float side=smoothstep(-.6,.57,key);
    vec3 moon=mix(vec3(.669,.689,.873),vec3(.897,.902,.976),side);
    vec3 sun=mix(vec3(.752,.608,.76),vec3(.991,.865,.856),side);
    float material=style==1.?.73:style==8.||style==2.?.18:1.;
    c*=mix(vec3(1.),mix(moon,sun,dawn),material);
    vec3 bounce=mix(vec3(.475,.67,1.),vec3(1.1,.505,.235),dawn);
    c+=bounce*rim*material*(.099+.23*smoothstep(-.27,.88,-v.x+.56*v.y));
    if (style==3.) c+=.073*pow(max(0.,v.y),3.)*bounce;
    vec3 point=vec3(gl_FragCoord.xy/spark.xy,depth);
    vec2 toLight=spark.zw-point.xy;
    float shine=exp(-dot(toLight*vec2(1.78,1.),toLight*vec2(1.78,1.))*7.);
    c+=vec3(.38,.213,.044)*material*shine*(.46+.54*max(0.,dot(v,normalize(vec3(toLight,.23)))));
    color=vec4(c,1.);
    geometry=vec4(N,depth);
}
