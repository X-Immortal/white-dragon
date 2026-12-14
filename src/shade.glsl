vec3 shade(vec3 base,vec3 normal,vec3 view,float style, float metalLight){
    float facing = abs(dot(normal,view));
    float glancing=1.-smoothstep(.08,.4,facing);
    vec3 color=base;
    if(style==6. || style==7. || style==10.){
        vec3 v=reflect(-view,normal);
        float gloss=dot(v,normalize(vec3(-.35,.4,.8)));
        float fleck=.28*pow(max(0.,gloss),12.)+.43*pow(max(0.,gloss),90.);
        float band=.4*pow(max(0.,dot(v,normalize(vec3(.58,-.42,.6)))),24.);
        color+= (fleck+band+.15*glancing)*metalLight;
    }
    if(style==3. || style==4.){
        float soft=pow(max(dot(normal,normalize(view+vec3(-.52,.8,.45))),0.),5.);
        color+=.032*soft*metalLight;
    }
    if(style!=2. && style!=8. && style!=9.){
        float amount=style==1.?.05:.15;
        color=mix(color,vec3(.22,.13,.35),glancing*amount);
    }
    return clamp(color,0.,1.);
}
