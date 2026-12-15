// The exported Idle clip uses a single sample grid and parent-first joints.
// Keep the palette in the renderer's eye-centred coordinates.
function idleClip(gltf, array, count) {
  const skin=gltf.skins[0], clip=gltf.animations[0]
  const bind=array(skin.inverseBindMatrices)
  const tracks=new Map()
  for(const {sampler,target} of clip.channels){
    if(!tracks.has(target.node))tracks.set(target.node,{})
    tracks.get(target.node)[target.path]=array(clip.samplers[sampler].output)
  }
  const times=array(clip.samplers[0].input)
  const duration=times[times.length-1]
  const offset=__GROUND__-600
  const joints=skin.joints.map((id,i)=>{
    const node=gltf.nodes[id], at=i*16
    return {
      parent:-1, translation:node.translation, ...tracks.get(id),
      origin:[bind[at+12]/__UNIT__,bind[at+13]/__UNIT__+offset,bind[at+14]/__UNIT__]
    }
  })
  skin.joints.forEach((id,i)=>{
    for(const child of gltf.nodes[id].children||[]) joints[skin.joints.indexOf(child)].parent=i
  })
  const byMesh=[]
  gltf.nodes.forEach((node,id)=>{
    if(node.mesh!==undefined)byMesh[node.mesh]=tracks.get(id)?.weights
  })
  const indices=new Uint8Array(count*4)
  const weights=new Uint16Array(count*4)
  const shapes=[]
  let begin=count, end=0
  function attach(index,mesh,base,n){
    const {attributes:a,targets}=mesh
    if(a.JOINTS_0===undefined){
      for(let i=base;i<base+n;i++) weights[i*4]=65535
    }else{
      indices.set(array(a.JOINTS_0),base*4)
      weights.set(array(a.WEIGHTS_0),base*4)
    }
    if(!targets)return
    begin=Math.min(begin,base)
    end=Math.max(end,base+n)
    const deltas=targets.map(target=>array(target.POSITION))
    shapes.push({base,deltas,track:byMesh[index]})
  }

  const palette=new Float32Array(joints.length*16)
  const world=new Float64Array(palette.length)
  const local=new Float64Array(16)
  const shift=new Float32Array(count*3)
  function pose(seconds){
    const sample=seconds/duration*(times.length-1)
    const k=Math.min(Math.floor(sample),times.length-2), f=sample-k
    const read=(a,size,axis)=>a[k*size+axis]*(1-f)+a[(k+1)*size+axis]*f
    for(let i=0;i<joints.length;i++){
      const {rotation:q,translation:t,parent,origin}=joints[i]
      const x=q?read(q,4,0):0, y=q?read(q,4,1):0, z=q?read(q,4,2):0, w=q?read(q,4,3):1
      const r=2/(x*x+y*y+z*z+w*w)
      local[0]=1-r*(y*y+z*z); local[1]=r*(x*y+w*z); local[2]=r*(x*z-w*y)
      local[4]=r*(x*y-w*z); local[5]=1-r*(x*x+z*z); local[6]=r*(y*z+w*x)
      local[8]=r*(x*z+w*y); local[9]=r*(y*z-w*x); local[10]=1-r*(x*x+y*y)
      for(let j=0;j<3;j++)local[12+j]=(t.length===3?t[j]:read(t,3,j))/__UNIT__
      const b=i*16, a=parent*16
      if(parent<0){
        world.set(local,b)
        world[b+13]-=offset
      }else{
        for(let col=0;col<=12;col+=4)for(let row=0;row<3;row++){
          world[b+col+row]=world[a+row]*local[col]+world[a+4+row]*local[col+1]
            +world[a+8+row]*local[col+2]+(col===12?world[a+12+row]:0)
        }
      }
      for(let row=0;row<3;row++){
        const j=b+row
        palette[j]=world[j]
        palette[j+4]=world[j+4]
        palette[j+8]=world[j+8]
        palette[j+12]=world[j+12]+world[j]*origin[0]+world[j+4]*origin[1]+world[j+8]*origin[2]
      }
      palette[b+15]=1
    }

    // Only the face contains shape keys. Update that contiguous vertex range.
    shift.fill(0,begin*3,end*3)
    for(const {base,deltas,track} of shapes){
      for(let d=0;d<deltas.length;d++){
        const weight=read(track,deltas.length,d)/__UNIT__
        if(!weight)continue
        const delta=deltas[d]
        for(let i=0,j=base*3;i<delta.length;i++,j++) shift[j]+=delta[i]*weight
      }
    }
    return {start:begin*3,delta:shift.subarray(begin*3,end*3)}
  }
  return {attach,indices,weights,pose,palette,duration,jointCount:joints.length}
}
