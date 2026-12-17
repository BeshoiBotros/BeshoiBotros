import * as T from 'three'
import {clamp} from './vehicles.js'

function sample(face,u){
 const t=Math.min(1,Math.abs(u))
 return face[1]*(1-t)+face[u<0?0:2]*t
}
const smooth=t=>{t=clamp(t,0,1);return t*t*(3-2*t)}

// Work from undamaged body-space coordinates on every revision. Adjacent
// panel edges get identical coordinates even on separate material batches.
export function crushPoint(p,damage,half,width){
 const {x,y,z}=p,a=Math.abs(z),b=Math.abs(x),side=Math.sign(x),end=Math.sign(z)
 const axial=sample(z<0?damage.front:damage.rear,x/width)
 const lateral=sample(x<0?damage.left:damage.right,z/half)
 const t=clamp((a-half*.39)/(half*.61),0,1)
 const nose=t*axial
 const door=smooth((b-.1)/width)*lateral*(1-.72*smooth((y-.97)/.42))
 const fold=Math.sin(14*z+3*x+1.2*y)+.46*Math.sin(29*z-6*x+3*y)
 const ridge=smooth((y-.38)/.48)
 const wave=Math.sin(14*x+8*y+5*z)+.5*Math.sin(24*x-6*z+2*y)
 // Compress along the rails. The hood buckles up between the engine
 // and the surviving firewall, while the lower bumper folds underneath.
 const buckle=Math.max(0,1-Math.abs(t-.54+.034*x+.047*Math.sin(6*x))/.505)
 p.z-=end*nose*(.86+.025*wave+.012*fold)
 p.x-=side*(door*(.461+.024*fold)+nose*(.064+.027*wave))
 p.y+=axial*ridge*buckle*(.393+.046*wave+.027*fold)
 p.y+=nose*(.035*wave-.065*(1-ridge))+door*.029*(wave+fold)
 p.y=Math.max(.044,p.y)
 return Math.max(door,nose)
}

// Allocate a rest copy only after the first impact. Reset also restores
// original smoothed normals, decals, paint and bounding spheres.
const original=new WeakMap()
export function deform(geo,damage,half,width,matrix,paint=false){
 const pos=geo.attributes.position,normal=geo.attributes.normal
 let ref=original.get(geo)
 if(!ref){
  if(!damage.peak)return
  if(paint)geo.setAttribute('color',new T.BufferAttribute(new Float32Array(pos.count*3).fill(1),3))
  ref={pos:pos.clone(),normal:normal.clone(),color:geo.attributes.color?.clone()}
  original.set(geo,ref)
 }
 const color=geo.attributes.color
 if(!damage.peak){
  pos.copyArray(ref.pos.array);normal.copyArray(ref.normal.array)
  if(color)color.copyArray(ref.color.array)
 }else{
  const inv=matrix?.clone().invert(),p=new T.Vector3()
  const blend=new Float32Array(pos.count)
  for(let i=0;i<pos.count;i++){
   p.fromBufferAttribute(ref.pos,i)
   if(matrix)p.applyMatrix4(matrix)
   const crush=crushPoint(p,damage,half,width)
   blend[i]=Math.min(1,crush*2)
   if(color){
    const scratch=crush*clamp((Math.sin(52*p.y+11*p.z+7*p.x)+.26)*1.8,0,1)
    for(let j=3*i;j<3*i+3;j++)color.array[j]=ref.color.array[j]*(1-.39*crush-.49*scratch)
   }
   if(inv)p.applyMatrix4(inv)
   pos.setXYZ(i,p.x,p.y,p.z)
  }
  geo.computeVertexNormals()
  for(let i=0;i<normal.array.length;i++){
   normal.array[i]=T.MathUtils.lerp(ref.normal.array[i],normal.array[i],blend[Math.floor(i/3)])
  }
  geo.normalizeNormals()
 }
 if(color)color.needsUpdate=true
 pos.needsUpdate=normal.needsUpdate=true;geo.computeBoundingSphere()
}

export function updateBody(car,c){
 const d=c.damage
 if(car.state===d&&car.revision===d.revision)return
 const pristine=!car.revision&&!d.revision
 car.state=d;car.revision=d.revision
 if(pristine)return
 const [length,width]=c.spec.size??[4.92,1.96]
 for(const m of car.body.children){
  if(m.isSprite){
   m.userData.start??=m.position.clone()
   m.position.copy(m.userData.start)
   m.visible=crushPoint(m.position,d,length/2,width/2)<.39
  }
  if(!m.isMesh)continue
  if(m.material.isMeshBasicMaterial&&!m.material.map&&!m.userData.side){
   const lights=m.material===car.led?d.rear:d.front
   m.visible=lights[1]<.64
  }
  m.updateMatrix()
  deform(m.geometry,d,length/2,width/2,m.matrix,m.material===car.paint)
 }
 if(!car.paint.vertexColors){car.paint.vertexColors=true;car.paint.needsUpdate=true}
 for(const {hub} of car.wheels){
  const p=hub.userData.start??=hub.position.clone()
  const crush=sample(p.z<0?d.front:d.rear,p.x*1.16)
  const side=sample(p.x<0?d.left:d.right,p.z/(length/2))
  hub.position.copy(p)
  hub.position.z-=Math.sign(p.z)*.32*crush**2
  hub.position.x-=Math.sign(p.x)*(.21*side+.105*crush)
  hub.rotation.z=Math.sign(p.x)*(.48*side+.27*crush**2)
 }
}
