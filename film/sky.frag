#version 430
in vec2 uv;
out vec4 color;
uniform sampler2D cells;
uniform float time, sun, horizon, panorama, space, dusk, comedy;
uniform vec2 luminary;

float sq(float x) {return x*x;}
float hash(vec2 p) {
    vec3 p3=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    p3+=dot(p3,p3.yzx+33.33);
    return fract((p3.x+p3.y)*p3.z);
}
float noise(vec2 p) {
    vec2 i=floor(p), f=fract(p);
    return texture(cells,(i+.5+f*f*(3.-2.*f))/1024.).x;
}
float fbm(vec2 p) {
    float a=0., s=.52;
    mat2 r=mat2(1.65,1.26,-1.26,1.65);
    for(int i=0;i<6;i++){
        a+=s*noise(p); p=r*p+vec2(24.31,9.02); s*=.5;
    }
    return a;
}
float cloud(vec2 p) {
    float a=fbm(p*vec2(3.6,6.7));
    return .54*a+.46*fbm(p*vec2(6.,12.)+vec2(a*4.8,a*2.8));
}
vec3 stars(vec2 q,float scale,float rare) {
    vec2 v=q*scale, id=floor(v);
    float choose=hash(id);
    vec2 c=vec2(hash(id-211.),hash(id+337.));
    vec2 z=(fract(v)-.15-.7*c)*1080./scale;
    float r=length(z);
    float glare=.17+.93*pow(choose,4.);
    float power=.59+.34*sin(2.3*time+c.x*572.)+.23*sin(1.27*time+c.y*96.);
    float k=glare*(.42+power)*(1.62*exp(-sq(r/(.52+.57*glare)))+.19*exp(-.69*r));
    if(rare>.76) {
        k+=(.6*exp(-abs(z.x)*4.-abs(z.y)*.45)+.35*exp(-abs(z.y)*4.-abs(z.x)*.69)+.14*exp(-r*.16))*power;
    }
    return step(rare,choose)*k*mix(vec3(.43,.64,1.),vec3(1.,.88,.73),c.x);
}
vec3 city(vec2 p,vec3 air,float golden) {
    // Haze between mountain ridges, then lit apartment blocks and rooftop aerials.
    vec3 col=air;
    float edge=abs(p.x);
    for(int i=0;i<3;i++) {
        float l=float(i);
        float x=p.x*(2.6+.87*l)+panorama*(.05+.18*l)+17.4*l;
        float y=(.104+.153*fbm(vec2(1.48*x,6.1))-l*.037)
             *(.47+.51*smoothstep(.02,.85,abs(p.x+.27)));
        float below=1.-smoothstep(y-.001,y+.001,p.y);
        vec3 ridge=mix(vec3(.165,.165,.37),vec3(.47,.26,.42),golden)*(.94-.16*l);
        ridge+=vec3(.16,.106,.14)*exp(-max(0.,p.y)*14.);
        col=mix(col,ridge,below*(.52+.14*l));
    }
    for(int j=0;j<4;j++){
        float l=float(j);
        float x=(p.x+panorama*(.4+l*.19))*(71.-l*15.)+31.62*l;
        float index=floor(x);
        float id=hash(vec2(index,l+.34)), u=fract(x);
        float ridge=noise(vec2(index*.13,l*13.31));
        float roof=(.022+.017*l+.116*pow(id,4.))*(.73+ridge*.6)*(1.-.074*l);
        roof*=.5+.68*smoothstep(.08,.75,abs(p.x+.21));
        roof+=.009*step(0.2,u)*step(u,.77)*step(.58,id);
        float wt=1./(71.-l*15.);
        float window=hash(vec2(floor(x*9.),floor(p.y*163.)+l*195.));
        float band=smoothstep(.12,.2,fract(p.y*169.))*(1.-smoothstep(.58,.95,fract(p.y*169.)));
        float lights=step(.68,window)*band*step(.3,fract(x*9.))*smoothstep(.09,.2,u)*step(u,.91);
        vec3 facade=mix(vec3(.081,.093,.206),vec3(.241,.14,.254),golden)*(.9+.8*id-.12*l);
        facade+=.03*step(.29,u);
        vec3 tint=mix(vec3(.93,.488,.293),vec3(.21,.573,1.),step(.64,id+.26*window-.55*golden));
        facade+=tint*lights*(.4+id*.58);
        float aerial=step(.72,id)*step(abs(u-.53)*wt,.00087)*step(p.y,roof+.027);
        float main=(1.-smoothstep(roof-.0008,roof+.0007,p.y))*step(.025,u);
        col=mix(col,facade,max(main,aerial)*(.54+.15*l));
        col+=vec3(.96,.188,.096)*step(.81,id)*exp(-length(vec2((u-.54)*wt,p.y-roof-.028))*474.)
             *smoothstep(-.7,.6,sin(3.24*time+id*72.));
    }
    col+=mix(vec3(.635,.32,.21),vec3(.95,.394,.18),sun)*exp(-abs(p.y-.006)*276.)*
         (.26+.82*noise(vec2((p.x+panorama)*321.,7.)));
    return col;
}
void main(){
    vec2 screen=vec2(uv.x,1.-uv.y);
    vec2 q=vec2((uv.x-.5)*16./9.,horizon-screen.y);
    vec2 sky=vec2(q.x+panorama*.4,q.y);
    vec2 orb=vec2((uv.x-luminary.x)*16./9.,luminary.y-screen.y);
    float r=length(orb);
    float h=max(q.y,(1.-screen.y)*.035);
    float amber=clamp(sun+.55*comedy,0.,1.);
    vec3 zenith=mix(vec3(.016,.032,.137),vec3(.093,.169,.404),sun);
    vec3 mid=mix(vec3(.107,.254,.559),vec3(.661,.353,.564),sun);
    vec3 bottom=mix(vec3(.931,.475,.557),vec3(1.1,.562,.265),sun);
    vec3 base=mix(zenith,mid,exp(-sq(h*1.97)));
    base=mix(base,bottom,exp(-sq(h*4.75)));
    base+=mix(vec3(.186,.085,.235),vec3(.47,.261,.082),sun)*exp(-sq((h-.202)/.135));
    base+=.21*vec3(1.,.59,.53)*exp(-sq((h-.078)*32.));
    base=mix(base,vec3(.017,.042,.165)+vec3(.072,.05,.228)*smoothstep(.12,.88,screen.y),space*.89);
    base+=mix(vec3(.106,.217,.342),vec3(.65,.305,.13),sun)*exp(-r*3.7);
    // A bent dust lane across the sky with a scattering of blue emission nebulae.
    vec2 galaxy=vec2(sky.x,sky.y-.48+.278*sky.x+.094*sin(sky.x*3.9+.7));
    vec2 p=galaxy*vec2(3.72,6.39);
    float nebula=fbm(p+vec2(74.1,-27.));
    float clumps=fbm(p*2.6+vec2(-nebula*2.,10.8));
    float belt=exp(-sq((galaxy.y+.16*(nebula-.5))/.156));
    float strength=(1.-sun*.75)*(1.-comedy)*(.69+.58*space);
    vec3 mist=mix(vec3(.182,.34,.71),vec3(.132,.637,.679),smoothstep(.28,.73,nebula));
    base+=strength*mist*(.105+.895*belt)*smoothstep(.216,.717,(nebula+clumps)*.5)*(.52+.51*clumps);
    base+=strength*vec3(.57,.251,.399)*belt*pow(nebula,3.);
    base+=strength*vec3(.72,.87,1.)*belt*pow(noise(p*172.),10.)*clumps*.66;
    base+=strength*(stars(sky,38.,.25)+stars(sky,72.,.56)+stars(sky,13.,.795)) * smoothstep(.085,.42,h);
    vec3 lightColor=mix(vec3(.677,.874,1.),vec3(1.,.686,.336),sun);
    float day=smoothstep(.55,.93,sun);
    float radius=.067+.028*day;
    if(r<radius*1.02){
        vec2 n=orb/radius;
        float fade=1.-smoothstep(1.-.012,1.005,length(n));
        vec3 rock=vec3(.049,.081,.208)+.082*noise(7.*n);
        float crescent=smoothstep(.902,.924,length(n-vec2(.403,.252)));
        float albedo=fbm(n*4.5);
        vec3 moon=mix(rock,vec3(.768,.918,1.12)*(.91+.35*albedo),crescent);
        base=mix(base,mix(moon,vec3(1.63,1.32,.808),day),fade*(1.-dusk*.38));
    }
    base+=lightColor*(.097*exp(-abs(r-radius)*52.)+.112*exp(-r*4.8));
    base+=vec3(1.,.512,.155)*day*(.174*exp(-abs(orb.y)*150.)*exp(-abs(orb.x)*4.)+1.26*exp(-r*9.17));
    // Broken clouds: dense side banks and slices of warm light at the horizon.
    vec2 air=vec2(sky.x+time*.0054,h);
    float edge=smoothstep(.044,.84,abs(q.x));
    float vapor=cloud(air*vec2(1.08,1.45));
    float field=vapor-.62+.128*edge+.26*exp(-sq((h-.102)/.11))-.177*h;
    float rain=fbm(air*vec2(4.7,51.)+vec2(.15*time,0.));
    field+=.111*(rain-.4);
    float opacity=smoothstep(-.042,.033,field);
    vec3 shadow=mix(vec3(.156,.135,.353),vec3(.485,.226,.373),sun);
    vec3 cloudTop=mix(vec3(.369,.373,.683),vec3(.974,.445,.454),sun);
    vec3 bank=mix(cloudTop,shadow,smoothstep(.018,.186,field));
    bank+=vec3(.54,.28,.24)*exp(-sq((h-.118)/.108));
    bank+=vec3(.7,.363,.21)*exp(-sq((field-.008)*37.))*(.18+.7*sun+.41*exp(-h*7.));
    base=mix(base,bank,opacity*(.91-.74*space)*(.41+.59*smoothstep(.35,.73,rain+.13)));
    base+=.16*vec3(1.,.587,.32)*(1.+sun)*smoothstep(.557,.73,rain)*exp(-sq((h-.175)/.12));
    base+=sun*vec3(.243,.126,.052)*exp(-r*2.);
    if(q.y<.28) {
        float sea=max(0.,-q.y);
        vec2 ripple=vec2(q.x*9.+panorama*.11,271.*sea/(1.+4.*sea));
        float wave=(noise(ripple+vec2(time*.39,-time*.81))-.5);
        float w2=noise(ripple*vec2(3.,3.7)-vec2(time*.53,-time))-.5;
        vec2 shore=q;
        if(q.y<0.) shore=vec2(q.x+(wave+.41*w2)*(.007+.174*sea),abs(q.y)*.69+.022*w2);
        vec3 town=city(shore,base,amber);
        if(q.y<0.) {
            vec3 water=mix(vec3(.115,.152,.356),vec3(.386,.197,.312),amber)*(.82+.42*wave);
            town=mix(town,water,smoothstep(.0,.18,sea)*.79+.13);
            town+=vec3(.224,.167,.287)*max(0.,wave+w2)*exp(-sea*4.);
            float band=exp(-sq((orb.x+.073*wave)/(.042+sea*.58)))*sun;
            town+=vec3(1.26,.657,.236)*band*(.28+smoothstep(-.1,.63,wave+w2));
            town+=vec3(.87,.68,.57)*smoothstep(.68,.937,wave+w2)*(.3+.73*band);
        }
        base=mix(base,town,1.-space);
        base=mix(base,vec3(.029,.041,.151),space*(1.-smoothstep(-.022,.197,q.y))*.92);
    }
    if(comedy>0.) {
        vec2 p=(screen-vec2(.49,.441))*vec2(1.78,1.);
        float theta=atan(p.y,p.x);
        float burst=pow(.5+.5*cos(theta*64.+sin(theta*17.)*3.-time*1.9),14.);
        vec3 bg=mix(vec3(.33,.057,.216),vec3(1.,.546,.336),exp(-dot(p,p)*1.64));
        bg+=vec3(.36,.203,.152)*burst*smoothstep(.135,.75,length(p));
        base=mix(base,bg,.86*comedy);
    }
    color=vec4(base*mix(1.,.32,dusk),1.);
}
