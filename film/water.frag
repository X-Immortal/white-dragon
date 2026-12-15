#version 430
in vec2 uv;
out vec4 result;
uniform sampler2D source;
uniform vec2 feet;
uniform float time, lift;
void main(){
    vec2 px=vec2(uv.x,1.-uv.y)*vec2(1920.,1080.);
    vec2 d=px-feet;
    float s=dot(d/vec2(233.,28.),d/vec2(233.,28.));
    float shade=exp(-s)*clamp(.58-.006*lift,0.,.65);
    if(d.y<0.) {
        result=vec4(.025,.01,.107,shade);
        return;
    }
    float ripple=sin(d.y*1.3+time*2.56)+.6*sin(d.y*.433-time*3.5+d.x*.024)
      +.42*sin(d.y*2.67-time*1.42+d.x*.031);
    vec2 delta=vec2(ripple*(1.7+d.y*.175),-d.y*1.26+ripple*1.87);
    vec2 q=(vec2(px.x,feet.y)+delta)/vec2(1920.,1080.);
    vec4 reflection=texture(source,vec2(q.x,1.-q.y));
    // Uncovered pixels share the geometry buffer's negative depth clear value.
    float opacity=exp(-d.y/93.)*.412*clamp(reflection.a,0.,1.);
    result=vec4(mix(reflection.rgb,vec3(.025,.017,.142),shade),shade+opacity);
}
