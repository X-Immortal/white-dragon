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
    if(style==3.){
        // Broken streaks are painted on the hair. A cool rim moves with the camera.
        float rim=smoothstep(.08,.27,facing)*(1.-smoothstep(.27,.53,facing));
        float sky=smoothstep(-.4,.86,dot(normal,normalize(vec3(.54,.66,-.53))));
        color=mix(color,vec3(.985,.965,1.),rim*(.14+.26*sky)*metalLight);
    }
    if(style==4. || style==5.){
        float halfLight=dot(normal,normalize(view+vec3(-.52,.8,.45)));
        float soft=smoothstep(.68,.99,halfLight);
        float glint=smoothstep(.958,.99,halfLight);
        color+=(.014*soft+.018*glint)*metalLight;
    }
    if(style!=2. && style!=8. && style!=9.){
        float amount=style==1.?.054:style==3.?.095:.135;
        color=mix(color,vec3(.23,.13,.35),glancing*amount);
    }
    return clamp(color,0.,1.);
}
