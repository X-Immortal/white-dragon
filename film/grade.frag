#version 430
uniform sampler2D source, sharp, bloom, mist;
uniform float time, sun;
in vec2 uv;
out vec4 result;
float sweep(float t,float width) {
    float d=(time-t)/width;
    return exp(-d*d);
}
void main(){
    vec2 p=uv-.5;
    vec2 px=1./vec2(textureSize(source,0));
    vec3 start=texture(source,uv).rgb;
    vec3 local=(texture(source,uv+vec2(px.x,0.)).rgb+texture(source,uv-vec2(px.x,0.)).rgb
                +texture(source,uv+vec2(0.,px.y)).rgb+texture(source,uv-vec2(0.,px.y)).rgb)*.25;
    vec3 c=start+clamp((start-local)*.32,-.04,.04);
    vec3 light=texture(sharp,uv).rgb*.11+texture(bloom,uv).rgb*.153+texture(mist,uv).rgb*.247;
    c+=light*(1.0-.89*clamp(c,0.,1.))*(1.+.12*sun);
    c*=1.021-.46*dot(p,p)*smoothstep(.05,.49,length(p));
    c=c*1.064-.018;
    c+=vec3(.009,.014,.032)*pow(1.-clamp(c.r,0.,1.),2.);
    c=mix(c,vec3(1.)-.112*exp(-max(vec3(0.),c-.889)*9.),smoothstep(.887,.9,c));
    float flash=.26*sweep(1.82,.119)+.54*sweep(8.,.123)+.36*sweep(16.,.11)+.34*sweep(20.,.077)
        +.61*sweep(24.,.097)+.36*sweep(28.,.1)+.58*sweep(30.66,.147)+.49*sweep(32.,.116)
        +.91*sweep(36.,.132)+.53*sweep(40.,.124)+.34*sweep(44.,.064)+.73*sweep(50.,.126)
        +.74*sweep(56.,.193)+.64*sweep(64.,.17);
    c=mix(c,vec3(1.,.978,.948),flash);
    float grain=fract(52.982*fract(dot(gl_FragCoord.xy+floor(time*24.),vec2(.06711,.005837))));
    c+=(grain-.5)*.008;
    c*=smoothstep(0.,.26,time)*(1.-smoothstep(67.39,67.97,time));
    result=vec4(c,1.);
}
