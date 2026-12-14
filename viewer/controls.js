const one = selector => document.querySelector(selector)
const canvas=one('canvas')
const panel=one('#stage'), ref=one('#reference'), sheet=one('#sheet')
const body=document.body
const presets={
  portrait:[21,3,44,684,0,1460,1060],
  front:[0,0,0,692,0,1460,1050],
  profile:[90,0,0,692,-6,1460,865],
  back:[180,0,0,692,0,1460,1050],
  detail:[0,1,0,573,148,665,594]
}
// Map eye level (y = 600) to the same row on the front and profile drawings.
const sourceViews={
  front:[396.75,16.6,.25],profile:[1001.25,15.4,.252],back:[1644,16,.25]
}
const state={clay:false,compare:false}
const views=[...document.querySelectorAll('[data-pose]')]
const clamp=(v,low,high)=>Math.min(high,Math.max(low,v))
const pressed=(node,on)=>node.setAttribute('aria-pressed', String(on))
let draw, frame=0, settle, moving=false, previous='portrait'

function selectPose(id){
  if(state.compare && !(id in sourceViews)) id='front'
  const [yaw,pitch,x,y,z,height,width]=presets[id]
  Object.assign(state,{id,yaw,pitch,x,y,z,height,width,zoom:1,panX:0,panY:0,rotated:false})
  if(state.compare)Object.assign(state,{y:545,z:0,height:1110,width:1030})
  refresh()
}
function fit(){
  return Math.max(state.height, state.width*canvas.clientHeight/Math.max(canvas.clientWidth,1))
}
function drawReference(scale){
  const [x,offset,pixel]=sourceViews[state.id]
  const factor=scale/pixel
  const w=sheet.clientWidth,h=sheet.clientHeight
  ref.style.width=2048*factor+'px'
  ref.style.left=w/2-x*factor+state.panX*scale+'px'
  ref.style.top=h/2-(offset+state.y*pixel)*factor-state.panY*scale+'px'
  // Restrict the visible area to the chosen figure on the original sheet.
  const half=state.id==='profile'?146:182
  ref.style.clipPath='inset(0 '+(2048-x-half)*factor+'px 0 '+(x-half)*factor+'px)'
}
function paint(){
  frame=0
  if(!draw || !canvas.clientHeight)return
  const fill=fit(), scale=state.zoom*canvas.clientHeight/fill
  if(state.compare) drawReference(scale)
  const close=!state.compare && (state.zoom>1.16 || state.id==='detail')
  body.classList.toggle('closeup',close)
  const orbit=one('#orbit'),shadow=one('#shadow')
  orbit.hidden=close
  shadow.hidden=close || state.rotated || state.panX!==0 || state.panY!==0 || state.pitch>6
  shadow.style.top=(50+(1344-state.y)*state.zoom/fill*100)+'%'
  one('#reset').textContent=Math.round(state.zoom*100)+'%'
  one('#minus').disabled=state.zoom<=minZoom()
  one('#plus').disabled=state.zoom>=maxZoom()
  views.forEach(b=>pressed(b,state.id===b.dataset.pose&&!state.rotated))
  draw(state,fill,moving)
}
function refresh(fast=false) {
  moving=fast
  clearTimeout(settle)
  if(fast)settle=setTimeout(()=>refresh(),155)
  if(!frame)frame=requestAnimationFrame(paint)
}
function compare(){
  state.compare=!state.compare
  if(state.compare){
    previous=state.id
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
  moving=false
  paint()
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
function maxZoom(){return state.id==='detail'?3:5}
function pan(dx,dy){
  const units=fit()/state.zoom/canvas.clientHeight
  state.panX=clamp(state.panX+dx*units,-460,460)
  state.panY=clamp(state.panY-dy*units,-650,650)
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
  bind(canvas)
  bind(sheet)
  views.forEach(b=>b.onclick=()=>selectPose(b.dataset.pose))
  one('#compare').onclick=compare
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
    if(['+','=','-','0','m','f','c'].includes(key)){
      e.preventDefault()
      if(!e.repeat)({'+':()=>zoom(1.2),'=':()=>zoom(1.2),'-':()=>zoom(1/1.2),'0':()=>selectPose(state.id),
        m:clay,c:compare,f:()=>one('#full').click()})[key]()
    }else if(key.startsWith('arrow')){
      e.preventDefault()
      const dx=(key==='arrowright')-(key==='arrowleft'),dy=(key==='arrowup')-(key==='arrowdown')
      if(state.compare || e.shiftKey) {pan(23*dx,-23*dy);refresh(true)}
      else turn(6*dx,6*dy,true)
    }else if(key==='escape'&&state.compare)compare()
    else if(/^[1-5]$/.test(key)&&!e.repeat){
      const target=views[Number(key)-1]
      if(target.offsetWidth)target.click()
    }
  })
  new ResizeObserver(()=>refresh()).observe(panel)
  selectPose('portrait')
  one('#status').hidden=true
}
canvas.addEventListener('webglcontextlost',event=>{
  event.preventDefault()
  one('#status').textContent='图形设备已断开，正在恢复…'
  one('#status').hidden=false
})
canvas.addEventListener('webglcontextrestored',()=>{
  draw=makeRenderer(canvas)
  one('#status').hidden=true
  refresh()
})
try{start()}catch(err){
  console.error(err)
  one('#status').textContent='请在启用了 WebGL 2 的 Chrome 或 Edge 中打开，或查看 renders 目录下的图片。'
  document.querySelectorAll('button').forEach(b=>b.disabled=true)
}
