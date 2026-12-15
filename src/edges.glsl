uniform sampler2D source;
uniform sampler2D geometry;
uniform vec2 texel;
uniform float scale;
uniform float widthPx;

vec4 drawInk(vec2 uv){
    vec4 s=texture(source,uv);
    vec4 g=texture(geometry,uv);
    if(s.a<.1)return vec4(0.);
    float edge=0.;
    float outer=0.;
    float border=0.;
    float inkRadius=max(1.,widthPx);
    for (int i=0;i<8;i++){
        float t=float(i)*.785398163;
        vec2 delta=vec2(cos(t),sin(t))*texel*inkRadius;
        vec4 a=texture(geometry,uv+delta);
        float stepZ=g.w-a.w;
        float strength=smoothstep(3.5*scale*inkRadius,9.*scale*inkRadius,stepZ);
        float crease=1.-abs(dot(g.xyz,a.xyz));
        edge=max(edge,max(strength*.84,smoothstep(.68,.97,crease)*.32*smoothstep(.6,3.5,stepZ)));
        outer=max(outer,stepZ>850.?1.:0.);
        border=max(border,smoothstep(35.,105.,stepZ));
    }
    vec3 ink=mix(vec3(.115,.074,.17),s.rgb,.105);
    float strength=max(outer*.97,max(border*.79,edge*.56));
    return vec4(mix(s.rgb, min(s.rgb,ink),strength),1.);
}
