// The embedded GLB comes from src/export.py. It uses a single primitive per object,
// linear 16-bit vertex colors, one skin and local facial shape keys.
function readSculpture(encoded) {
  const bytes = typeof Uint8Array.fromBase64 === 'function'
    ? Uint8Array.fromBase64(encoded)
    : Uint8Array.from(atob(encoded), c => c.charCodeAt(0))
  const dv = new DataView(bytes.buffer)
  const jsonLength = dv.getUint32(12, true)
  const gltf = JSON.parse(new TextDecoder().decode(bytes.subarray(20,20+jsonLength)))
  const start = 28 + jsonLength
  function array(index) {
    const a = gltf.accessors[index], buffer = gltf.bufferViews[a.bufferView]
    const type = {5126:Float32Array,5123:Uint16Array,5121:Uint8Array}[a.componentType]
    return new type(bytes.buffer, start + buffer.byteOffset, buffer.byteLength / type.BYTES_PER_ELEMENT)
  }
  let n = 0, count = 0
  const parts = gltf.meshes.map(mesh => {
    const p = mesh.primitives[0]
    n += gltf.accessors[p.attributes.POSITION].count
    count += gltf.accessors[p.indices].count
    return p
  })
  const clip=idleClip(gltf,array,n)
  const vertices = new Float32Array(n*10)
  const indices = new Uint32Array(count)
  const srgb = new Float32Array(65536)
  for (let i = 0; i < srgb.length; i++) {
    const c = i/65535
    srgb[i] = c < .0031308 ? 12.92*c : 1.055*c**(1/2.4)-.055
  }
  let base = 0, at = 0
  for (const [index,p] of parts.entries()) {
    const pos = array(p.attributes.POSITION)
    clip.attach(index,p,base,pos.length/3)
    const normal = array(p.attributes.NORMAL)
    const color = array(p.attributes.COLOR_0)
    const faces = array(p.indices)
    for (let i=0; i<pos.length/3; ++i) {
      const k=(base+i)*10
      for(let j=0;j<3;j++) {
        vertices[k+j]=pos[3*i+j]/__UNIT__
        vertices[k+j+3]=normal[3*i+j]
        vertices[k+j+6]=srgb[color[4*i+j]]
      }
      vertices[k+1] -= __GROUND__ - 600
      vertices[k+9]=p.material+1
    }
    for (let i=0;i<faces.length;i++) indices[at++]=base+faces[i]
    base += pos.length / 3
  }
  return {vertices,indices,clip}
}

function makeRenderer(canvas) {
  const gl=canvas.getContext('webgl2',{alpha:true,premultipliedAlpha:false,antialias:false,
                                       preserveDrawingBuffer:true,powerPreference:'high-performance'})
  if(!gl) throw Error('浏览器未开启 WebGL 2。请开启硬件加速后重新打开。')
  function program(vertex,fragment) {
    const p=gl.createProgram()
    for(const [type,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
      const shader=gl.createShader(type)
      gl.shaderSource(shader,'#version 300 es\nprecision highp float;\nprecision highp sampler2D;\n'+source)
      gl.compileShader(shader)
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
      gl.attachShader(p,shader)
      gl.deleteShader(shader)
    }
    gl.linkProgram(p)
    if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p))
    const loc={}
    for(let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++){
      const key = gl.getActiveUniform(p,i).name
      loc[key]=gl.getUniformLocation(p,key)
    }
    return {p,loc}
  }
  const {vertices,indices,clip}=readSculpture(document.querySelector('#mesh-data').textContent.trim())
  const surface=program(`
    layout(location=0) in vec3 pt;
    layout(location=1) in vec3 normal;
    layout(location=2) in vec3 pigment;
    layout(location=3) in float finish;
    layout(location=4) in vec4 joints;
    layout(location=5) in vec4 weights;
    layout(location=6) in vec3 delta;
    uniform mat4 bones[${clip.jointCount}];
    uniform bool animated;
    uniform mat3 rotation;
    uniform vec3 center;
    uniform vec2 size;
    uniform vec2 pan;
    out vec3 n;
    out vec3 paint;
    flat out float style;
    void main(){
      vec3 p=pt;
      n=normal;
      if(animated){
        mat4 skin=bones[int(joints.x)]*weights.x+bones[int(joints.y)]*weights.y
                 +bones[int(joints.z)]*weights.z+bones[int(joints.w)]*weights.w;
        p=(skin*vec4(pt+delta,1.)).xyz;
        n=mat3(skin)*normal;
      }
      vec3 q=rotation*(p-center);
      gl_Position=vec4((q.xy+pan)/size,-q.z/5000.,1.);
      paint=pigment;style=finish;
    }
  `,`
    layout(location=0) out vec4 color;
    layout(location=1) out vec4 normals;
    in vec3 n;
    in vec3 paint;
    flat in float style;
    uniform vec3 view;
    uniform bool clay;
    uniform mat3 rotation;
    __SHADE__
    void main(){
      vec3 N=normalize(n);
      vec3 shaded=shade(paint,N,view,style,1.);
      if(clay){
        vec3 v=rotation*N;
        float m=dot(v,normalize(vec3(-.46,.56,.68)));
        float rim=pow(max(0.,1.-abs(v.z)),3.);
        vec3 diffuse=mix(vec3(.41,.38,.51),vec3(.99,.973,.952),smoothstep(-.7,1.,m));
        shaded=diffuse+.12*rim+.04*pow(max(0.,m),8.);
      }
      color=vec4(shaded,1.);
      normals=vec4(N*.5+.5,1.);
    }
  `)
  const post=program(`
    out vec2 uv;
    void main(){
      uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
      gl_Position=vec4(uv*2.-1.,0.,1.);
    }
  `,`
    in vec2 uv;
    uniform sampler2D depthMap;
    uniform bool clay;
    out vec4 result;
    vec4 atSurface(sampler2D geometryMap,vec2 v){
      return vec4(texture(geometryMap,v).xyz*2.-1.,5000.-texture(depthMap,v).r*10000.);
    }
    __EDGES__
    void main(){
      result=clay?texture(source,uv):drawInk(uv);
    }
  `)
  const vao=gl.createVertexArray()
  gl.bindVertexArray(vao)
  const count=indices.length
  function buffer(kind,arr){
    gl.bindBuffer(kind,gl.createBuffer())
    gl.bufferData(kind,arr,gl.STATIC_DRAW)
  }
  buffer(gl.ARRAY_BUFFER,vertices)
  buffer(gl.ELEMENT_ARRAY_BUFFER,indices)
  for(let i=0;i<4;i++){
    gl.enableVertexAttribArray(i)
    gl.vertexAttribPointer(i,i===3?1:3,gl.FLOAT,false,40,i*12)
  }
  buffer(gl.ARRAY_BUFFER,clip.indices)
  gl.enableVertexAttribArray(4)
  gl.vertexAttribPointer(4,4,gl.UNSIGNED_BYTE,false,0,0)
  buffer(gl.ARRAY_BUFFER,clip.weights)
  gl.enableVertexAttribArray(5)
  gl.vertexAttribPointer(5,4,gl.UNSIGNED_SHORT,true,0,0)
  const morph=gl.createBuffer()
  gl.bindBuffer(gl.ARRAY_BUFFER,morph)
  gl.bufferData(gl.ARRAY_BUFFER,vertices.length/10*12,gl.DYNAMIC_DRAW)
  gl.enableVertexAttribArray(6)
  gl.vertexAttribPointer(6,3,gl.FLOAT,false,0,0)
  gl.bindVertexArray(null)
  const fb=gl.createFramebuffer()
  const textures=Array.from({length:3},()=>gl.createTexture())
  let width=0,height=0
  function resize(w,h){
    canvas.width=width=w
    canvas.height=height=h
    gl.bindFramebuffer(gl.FRAMEBUFFER,fb)
    textures.forEach((tex,i)=>{
      const depth=i===2
      gl.activeTexture(gl.TEXTURE0+i)
      gl.bindTexture(gl.TEXTURE_2D,tex)
      gl.texImage2D(gl.TEXTURE_2D,0,depth?gl.DEPTH_COMPONENT24:gl.RGBA8,w,h,0,
                    depth?gl.DEPTH_COMPONENT:gl.RGBA,depth?gl.UNSIGNED_INT:gl.UNSIGNED_BYTE,null)
      for(const p of [gl.TEXTURE_MAG_FILTER,gl.TEXTURE_MIN_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.NEAREST)
      for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE)
      gl.framebufferTexture2D(gl.FRAMEBUFFER,depth?gl.DEPTH_ATTACHMENT:gl.COLOR_ATTACHMENT0+i,gl.TEXTURE_2D,tex,0)
    })
    gl.drawBuffers([gl.COLOR_ATTACHMENT0,gl.COLOR_ATTACHMENT1])
    if(gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE)throw Error('无法创建绘图缓冲区。')
    gl.viewport(0,0,width,height)
  }
  const maxSize=Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE),gl.getParameter(gl.MAX_RENDERBUFFER_SIZE))
  function render(state,fill,interactive=false,playing=false) {
    const w=canvas.clientWidth, h=canvas.clientHeight
    if(!w||!h)return
    const budget=interactive?2100000:playing?4250000:7100000
    const ratio=Math.min(interactive?1.2:Math.max(2,devicePixelRatio),
                         Math.sqrt(budget/(w*h)),maxSize/Math.max(w,h))
    const W=Math.floor(w*ratio),H=Math.floor(h*ratio)
    if(width!==W||height!==H)resize(W,H)
    const a=state.yaw*Math.PI/180,b=state.pitch*Math.PI/180
    const ca=Math.cos(a),sa=Math.sin(a),cb=Math.cos(b),sb=Math.sin(b)
    const rot=[ca,-sa*sb,sa*cb, 0,cb,sb, -sa,-ca*sb,ca*cb]
    const heightUnits=fill/state.zoom
    gl.bindFramebuffer(gl.FRAMEBUFFER,fb)
    gl.enable(gl.DEPTH_TEST)
    gl.clearColor(0,0,0,0)
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT)
    gl.bindVertexArray(vao)
    gl.useProgram(surface.p)
    const s=surface.loc
    const animated=state.time!=null && !state.compare
    gl.uniform1i(s.animated,animated)
    if(animated){
      const {start,delta}=clip.pose(state.time)
      gl.bindBuffer(gl.ARRAY_BUFFER,morph)
      gl.bufferSubData(gl.ARRAY_BUFFER,4*start,delta)
      gl.uniformMatrix4fv(s['bones[0]'],false,clip.palette)
    }
    gl.uniformMatrix3fv(s.rotation,false,rot)
    gl.uniform3f(s.view,sa*cb,sb,ca*cb)
    gl.uniform3f(s.center,state.x,600-state.y,state.z)
    gl.uniform2f(s.pan,state.panX,state.panY)
    gl.uniform2f(s.size,.5*heightUnits*w/h,.5*heightUnits)
    gl.uniform1i(s.clay,state.clay)
    gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_INT,0)
    gl.bindVertexArray(null)
    gl.disable(gl.DEPTH_TEST)
    gl.bindFramebuffer(gl.FRAMEBUFFER,null)
    gl.useProgram(post.p)
    const u=post.loc
    gl.uniform1i(u.source,0)
    gl.uniform1i(u.geometry,1)
    gl.uniform1i(u.depthMap,2)
    gl.uniform1i(u.clay,state.clay)
    gl.uniform2f(u.texel,1/W,1/H)
    gl.uniform1f(u.scale,heightUnits/H)
    gl.uniform1f(u.widthPx,Math.min(2.15*H/heightUnits,ratio*2.6))
    gl.drawArrays(gl.TRIANGLES,0,3)
  }
  render.duration=clip.duration
  return render
}
