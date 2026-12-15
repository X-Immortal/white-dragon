const one = selector => document.querySelector(selector)
const canvas=one('canvas')
const panel=one('#stage'), ref=one('#reference'), sheet=one('#sheet')
const body=document.body
const presets={
  whole:[12,1,0,2200,-648,4830,3400],
  front:[0,0,0,2200,0,4750,3370],
  profile:[90,0,0,2200,-161,4750,1930],
  back:[180,0,0,2200,0,4750,3370],
  portrait:[21,3,44,684,0,1460,1060],
  detail:[0,1,0,573,148,665,594]
}
// Model origin, pixels per drawing unit and crop boundaries on the original sheet.
const sourceViews={
  front:[396.75,16.6,.25,0,789],
  profile:[1001.25,15.4,.252,789,1268],
  back:[1644,16,.25,1268,2048]
}
const state={clay:false,compare:false,head:false,playing:false,time:null}
const play=one('#play'), seek=one('#seek')
let lastTick=null, dirty=true, lost=false
const views=[...document.querySelectorAll('[data-pose]')]
const clamp=(v,low,high)=>Math.min(high,Math.max(low,v))
const pressed=(node,on)=>node.setAttribute('aria-pressed', String(on))
let draw, frame=0, settle, moving=false, previous='whole'

function selectPose(id){
  if(state.compare && !(id in sourceViews)) id='front'
  const [yaw,pitch,x,y,z,height,width]=presets[id]
  Object.assign(state,{id,yaw,pitch,x,y,z,height,width,zoom:1,panX:0,panY:0,rotated:false})
  if(state.compare && state.head)Object.assign(state,{y:545,z:0,height:1110,width:1030})
  refresh()
}
function fit(){
  let width=state.rotated && state.id==='profile'?presets.whole[6]:state.width
  if(!state.compare && state.height>3000 && width>=presets.front[6])width=3730
  return Math.max(state.height, width*canvas.clientHeight/Math.max(canvas.clientWidth,1))
}
function drawReference(scale){
  const [x,offset,pixel,left,right]=sourceViews[state.id]
  const factor=scale/pixel
  const w=sheet.clientWidth,h=sheet.clientHeight
  const center=state.id==='profile'?x-state.z*pixel:x
  ref.style.width=2048*factor+'px'
  ref.style.left=w/2-center*factor+state.panX*scale+'px'
  ref.style.top=h/2-(offset+state.y*pixel)*factor-state.panY*scale+'px'
  // Restrict the visible area to the chosen figure on the original sheet.
  ref.style.clipPath='inset(0 '+(2048-right)*factor+'px 0 '+left*factor+'px)'
}
function layout(fill){
  const scale=state.zoom*canvas.clientHeight/fill
  if(state.compare) drawReference(scale)
  const close=!state.compare && (state.zoom>1.16 || state.id==='detail')
  body.classList.toggle('closeup',close)
  const orbit=one('#orbit'),shadow=one('#shadow')
  orbit.hidden=close
  shadow.hidden=close || state.height<3000 || state.rotated || state.panX!==0 || state.panY!==0
  shadow.style.top=(50+(__GROUND__-state.y)*state.zoom/fill*100)+'%'
  one('#reset').textContent=Math.round(state.zoom*100)+'%'
  one('#minus').disabled=state.zoom<=minZoom()
  one('#plus').disabled=state.zoom>=maxZoom()
  views.forEach(b=>pressed(b,state.id===b.dataset.pose&&!state.rotated))
}

function transport(playing, time=state.time){
  state.playing=playing
  state.time=time
  lastTick=null
  one('#transport').classList.toggle('playing',playing)
  one('#rest').disabled=time===null
  const label=playing?'暂停':'播放'
  play.querySelector('span').textContent=label
  play.title=label+'动画 (K)'
  play.setAttribute('aria-label',label+'动画')
  refresh()
}
function toggleMotion(){
  if(!state.compare)transport(!state.playing,state.time??0)
}
function paint(now){
  frame=0
  if(lost || document.hidden || !draw || !canvas.clientHeight)return
  const flowing=state.playing && !state.compare
  if(flowing){
    if(lastTick!==null)state.time=(state.time+(now-lastTick)/1000)%draw.duration
    lastTick=now
  }else lastTick=null
  const fill=fit()
  if(dirty){
    layout(fill)
    dirty=false
  }
  if(!state.compare){
    const t=state.time??0
    seek.value=t
    seek.style.setProperty('--elapsed',100*t/draw.duration+'%')
    const label=t.toFixed(1)+'s'
    if(one('#clock').value!==label)one('#clock').value=label
  }
  draw(state,fill,moving,flowing)
  if(flowing)frame=requestAnimationFrame(paint)
}
function refresh(fast=false) {
  dirty=true
  moving=fast
  clearTimeout(settle)
  if(fast)settle=setTimeout(()=>refresh(),155)
  if(!frame)frame=requestAnimationFrame(paint)
}
function compare(){
  lastTick=null
  state.compare=!state.compare
  if(state.compare){
    previous=state.id
    state.head=state.id==='portrait'||state.id==='detail'
    pressed(one('#head'),state.head)
    if(!ref.hasAttribute('src'))ref.src='data:image/png;base64,'+one('#sheet-data').textContent.trim()
  }
  body.classList.toggle('comparing',state.compare)
  sheet.hidden=!state.compare
  pressed(one('#compare'),state.compare)
  one('#hint').textContent=state.compare?'拖动同步平移　滚轮同步缩放':'拖动旋转　滚轮缩放　右键平移'
  selectPose(state.compare ? state.id : previous)
}
function clay(){
  state.clay=!state.clay
  pressed(one('#clay'),state.clay)
  refresh()
}
function fullscreen(){
  const action=document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()
  action.catch(()=>{one('#full').hidden=true})
}
function snapshot(){
  draw(state,fit())
  canvas.toBlob(blob=>{
    if(!blob)return
    const url=URL.createObjectURL(blob)
    const link=document.createElement('a')
    link.download='WhiteDragon-'+Math.round(state.yaw)+'-'+Math.round(state.pitch)+'.png'
    link.href=url
    link.click()
    setTimeout(()=>URL.revokeObjectURL(url),2000)
  })
}
function minZoom(){return state.compare?1:.58}
function maxZoom(){return state.height>3000?16:state.id==='detail'?3:5}
function pan(dx,dy){
  const units=fit()/state.zoom/canvas.clientHeight
  const full=state.height>3000
  const x=full?1700:555, y=full?2220:690
  state.panX=clamp(state.panX+dx*units,-x,x)
  state.panY=clamp(state.panY-dy*units,-y,y)
}
function zoom(factor,x=0,y=0,fast=false){
  const last=state.zoom
  state.zoom=clamp(state.zoom*factor,minZoom(),maxZoom())
  const fix=1-state.zoom/last
  pan(x*fix,y*fix)
  if(state.compare && state.zoom<=1) state.panX=state.panY=0
  refresh(fast)
}
function turn(dx,dy,fast=false){
  state.yaw=(state.yaw+dx+360)%360
  state.pitch=clamp(state.pitch+dy,-81,81)
  state.rotated=true
  refresh(fast)
}

const contacts=new Map()
function pair(){
  const [a,b]=[...contacts.values()]
  return [(a[0]+b[0])*.5,(a[1]+b[1])*.5,Math.max(1,Math.hypot(a[0]-b[0],a[1]-b[1]))]
}
function bind(area){
  area.addEventListener('contextmenu',e=>e.preventDefault())
  area.addEventListener('wheel',e=>{
    e.preventDefault()
    const box=area.getBoundingClientRect()
    const delta=e.deltaY*(e.deltaMode===1?18:1)
    zoom(Math.exp(-clamp(delta,-240,240)*.0017),e.clientX-box.left-box.width/2,e.clientY-box.top-box.height/2,true)
  },{passive:false})
  area.addEventListener('pointerdown',e=>{
    if(contacts.size>=2)return
    area.setPointerCapture(e.pointerId)
    contacts.set(e.pointerId,[e.clientX,e.clientY])
    canvas.classList.add('drag')
  })
  area.addEventListener('pointermove',e=>{
    const prior=contacts.get(e.pointerId)
    if(!prior)return
    const pinch=contacts.size===2?pair():null
    contacts.set(e.pointerId,[e.clientX,e.clientY])
    const dx=e.clientX-prior[0],dy=e.clientY-prior[1]
    if(pinch){
      const next=pair()
      pan(next[0]-pinch[0],next[1]-pinch[1])
      zoom(next[2]/pinch[2],0,0,true)
    }else if(e.buttons===2||e.buttons===4||e.shiftKey||state.compare){
      pan(dx,dy)
      refresh(true)
    }else turn(-dx*.4,dy*.32,true)
  })
  area.addEventListener('lostpointercapture',e=>{
    contacts.delete(e.pointerId)
    if(!contacts.size){canvas.classList.remove('drag'); refresh()}
  })
  area.addEventListener('dblclick',()=>selectPose(state.id))
}
function start(){
  draw=makeRenderer(canvas)
  seek.max=draw.duration
  const autoplay=!matchMedia('(prefers-reduced-motion: reduce)').matches
  transport(autoplay,autoplay?0:null)
  play.onclick=toggleMotion
  one('#rest').onclick=()=>transport(false,null)
  seek.oninput=()=>transport(false,seek.valueAsNumber)
  document.addEventListener('visibilitychange',()=>{
    lastTick=null
    if(!document.hidden)refresh()
  })
  bind(canvas)
  bind(sheet)
  views.forEach(b=>b.onclick=()=>selectPose(b.dataset.pose))
  one('#compare').onclick=compare
  one('#head').onclick=()=>{
    state.head=!state.head
    pressed(one('#head'),state.head)
    selectPose(state.id)
  }
  one('#clay').onclick=clay
  one('#full').hidden=!document.fullscreenEnabled
  one('#full').onclick=fullscreen
  one('#minus').onclick=()=>zoom(1/1.24)
  one('#plus').onclick=()=>zoom(1.24)
  one('#reset').onclick=()=>selectPose(state.id)
  one('#save').onclick=snapshot
  document.addEventListener('fullscreenchange',()=>{
    one('#full').title=document.fullscreenElement?'退出全屏 (F)':'全屏 (F)'
    one('#full').setAttribute('aria-label',one('#full').title)
  })
  window.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey)return
    const key=e.key.toLowerCase()
    if(key==='k' || (key===' ' && e.target.tagName!=='BUTTON')){
      e.preventDefault()
      if(!e.repeat)toggleMotion()
    }else if(key==='escape'){
      if(state.compare)compare()
      else if(!document.fullscreenElement)transport(false,null)
    }else if(e.target===seek && ['arrowleft','arrowright','arrowup','arrowdown'].includes(key)){
      return
    }else if(['+','=','-','0','m','f','c'].includes(key)){
      e.preventDefault()
      if(!e.repeat)({'+':()=>zoom(1.2),'=':()=>zoom(1.2),'-':()=>zoom(1/1.2),'0':()=>selectPose(state.id),
        m:clay,c:compare,f:()=>one('#full').click()})[key]()
    }else if(key.startsWith('arrow')){
      e.preventDefault()
      const dx=(key==='arrowright')-(key==='arrowleft'),dy=(key==='arrowup')-(key==='arrowdown')
      if(state.compare || e.shiftKey) {pan(23*dx,-23*dy);refresh(true)}
      else turn(6*dx,6*dy,true)
    }else if(/^[1-6]$/.test(key)&&!e.repeat){
      const target=views[Number(key)-1]
      if(target.offsetWidth)target.click()
    }
  })
  new ResizeObserver(()=>refresh()).observe(panel)
  selectPose('whole')
  one('#status').hidden=true
}
canvas.addEventListener('webglcontextlost',event=>{
  event.preventDefault()
  lost=true
  lastTick=null
  one('#status').textContent='图形设备已断开，正在恢复…'
  one('#status').hidden=false
})
canvas.addEventListener('webglcontextrestored',()=>{
  lost=false
  draw=makeRenderer(canvas)
  one('#status').hidden=true
  refresh()
})
try{start()}catch(err){
  console.error(err)
  one('#status').textContent='请在启用了 WebGL 2 的 Chrome 或 Edge 中打开，或查看 renders 目录下的图片。'
  document.querySelectorAll('button').forEach(b=>b.disabled=true)
}
