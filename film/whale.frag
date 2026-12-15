#version 430
in vec3 local,world;
flat in float section;
out vec4 color;
uniform float time,progress,form,fade;

float hash(vec2 p){
    vec3 a=fract(p.xyx*vec3(.1327,.1131,.1771));
    a+=dot(a,a.yzx+19.3);
    return fract((a.x+a.y)*a.z);
}
float dotField(vec2 p,float rate,float minPower) {
    vec2 g=p*rate;
    vec2 id=floor(g);
    float power=hash(id);
    vec2 q=fract(g)-.14-.72*vec2(hash(id+132.),hash(id-23.8));
    float r=length(q);
    float radius=(.032+.052*power);
    float aa=min(.102,max(fwidth(g.x),fwidth(g.y)));
    return (1.-smoothstep(.65*radius,radius+aa,r))*step(minPower,power)*
            (.69+.29*sin(power*1000.+time*3.));
}
float line(float d,float w){
    return 1.-smoothstep(w,w+max(.0003,.68*fwidth(d)),abs(d));
}
void main(){
    vec3 N=normalize(cross(dFdx(world),dFdy(world)));
    float fresnel=pow(1.-abs(N.z),1.47);
    vec3 p=local;
    vec2 uv=vec2(p.x,p.y);
    if(section==2.) uv.y=p.z;
    float sideLight=.5+.5*dot(N,normalize(vec3(-.38,.74,.47)));
    float under=.008-.057*smoothstep(.06,.24,p.x)+.044*smoothstep(.29,.73,p.x);
    float lower=p.y-under;
    float belly=1.-smoothstep(-.004,.006,lower);
    float pattern=sin(92.*p.x+22.*p.z+sin(27.*p.z+23.*p.y*3.7+sin(time))+12.*p.y);
    float curls=sin(91.*p.y-22.*p.z+4.*sin(31.*p.x+.65*time));
    float swirls=pow(clamp(.5+.25*pattern+.25*curls,0.,1.),5.);
    float dust=dotField(uv,97.,.65)+dotField(uv+47.,43.,.79);
    if(section!=2.) {
        vec2 xz=p.xz;
        float side=abs(N.y);
        dust=mix(dust,dotField(xz,115.,.57)+dotField(xz-36.,42.,.82),smoothstep(.51,.85,side));
    }
    float edge=smoothstep(.61,.99,fresnel);
    vec3 midnight=vec3(.025,.049,.195),sky=vec3(.064,.457,.834);
    vec3 glow=vec3(.225,.899,1.38), gold=vec3(1.68,1.12,.534);
    vec3 base=mix(midnight,sky,pow(sideLight,2.18));
    base+=vec3(.245,.106,.364)*(.5+.5*sin(26.*p.x+10.*p.z+time));
    base+=vec3(.084,.212,.33)*swirls;
    vec3 ice=mix(vec3(.202,.326,.667),vec3(.805,.965,1.07),sideLight);
    float lip=.0;
    if(section==0.) {
        float seam=.021-.023*smoothstep(0.,.176,p.x)+.005*smoothstep(.176,.235,p.x);
        float mouth=p.y-seam;
        belly=mix(1.-smoothstep(-.012,-.009,mouth),belly,smoothstep(.14,.27,p.x));
        float angle=atan(p.y+.004,abs(p.z));
        float ruffles=(angle+.164)*33.+8.*p.x;
        float pleats=pow(max(0.,cos(ruffles)),12.)*smoothstep(.06,.16,p.x)*(1.-smoothstep(.35,.61,p.x));
        ice*=1.-.27*pleats;
        base=mix(base,ice,.93*belly);
        base+=.2*glow*line(lower-.003,.0009)*smoothstep(.19,.33,p.x);
        lip=line(mouth,.00183)*(1.-smoothstep(.144,.213,p.x));
        base=mix(base,midnight,.97*lip);
        base+=gold*line(mouth-.0035,.00052)*(1.-smoothstep(.104,.184,p.x));
        vec2 eye=(p.xy-vec2(.190,.002))*vec2(.88,1.);
        base=mix(base,vec3(.017,.018,.081),1.-smoothstep(.007,.009,length(eye)));
        base+=gold*(1.-smoothstep(.004,.006,length(eye)));
        base+=gold*.34*exp(-length(eye)*71.);
        base+=vec3(1.72)*exp(-length(eye+vec2(.002,-.001))*496.);
    } else {
        float ridge=section==2.?smoothstep(.057,.201,abs(p.z)):smoothstep(.191,.45,p.x);
        base=mix(base,ice, .24*ridge+.52*pow(1.-sideLight,2.));
        base+=glow*(.06+.42*ridge)*(.5+swirls);
    }
    float trail=.038+.021*sin(12.*p.x-1.65)+.021*sin(21.*p.x+1.9);
    float filigree=line(p.y-trail,.00038)*smoothstep(.23,.47,p.x);
    float knots=1.-smoothstep(.0021,.00348,length(vec2(fract(p.x*12.)-.5,(p.y-trail)*12.))/12.);
    if(section!=0.) {
        filigree=0.;
        knots=0.;
    }
    base+=gold*(.58*filigree+knots*smoothstep(.23,.47,p.x));
    base+=dust*mix(vec3(.98,1.39,1.61),gold*1.36,step(.811,hash(floor(uv*97.))));
    base+=glow*(fresnel*.79+edge*.46);
    base+=vec3(1.19,.952,.726)*pow(max(0.,dot(N,normalize(vec3(-.38,.87,-.1)))),4.);
    float wave=progress-p.x;
    float trace=max(smoothstep(.35,.86,fresnel),.85*lip);
    trace=max(trace,max(filigree,knots));
    trace=max(trace,smoothstep(.47,1.,dust));
    trace=max(trace,.24*line(sin(157.*p.x+12.*p.z),.028));
    float leading=exp(-abs(wave)*68.);
    vec3 net=glow*(.81+trace)+gold*(.32+1.93*leading)+vec3(.34,.04,.41);
    float opacity=mix(.31+.69*trace,.995,form);
    vec3 ink=mix(mix(vec3(.024,.082,.29),net,trace),base,form)+gold*leading;
    color=vec4(ink,fade*opacity*smoothstep(-.004,.008,wave));
}
