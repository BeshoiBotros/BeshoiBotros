import * as T from 'three'
import {canvas} from './geometry.js'
import {fleet} from './fleet.js'
import {deform} from './crush.js'
import {shell} from './commuter-body.js'

// Fictional identifiers, laid out like Egyptian private, taxi, commercial
// and passenger-transport plates. Share one texture per colour class.
function plate(color,number){
 const map=canvas(320,96,g=>{
  g.fillStyle='#f2efe5';g.fillRect(0,0,320,96)
  g.fillStyle=color;g.fillRect(0,0,320,33)
  g.fillStyle='#fff';g.font='bold 24px Arial';g.fillText('EGYPT',13,26)
  g.textAlign='right';g.fillText('مصر',302,23)
  g.fillStyle='#111723';g.fillRect(158,36,4,58)
  g.font='bold 47px Arial';g.fillText(['٧ ٣ ٨','٥ ٤ ٦','٩ ٣ ٤','٨ ١ ٢'][number],133,83)
  g.fillText(['س م ر','ط ن ل','د و ع','ب ك ف'][number],290,78,112)
 })
 return new T.MeshBasicMaterial({map,toneMapped:false})
}

export function commuters(scene,soft){
 const standard=new T.MeshStandardMaterial({vertexColors:true,roughness:.38,metalness:.37,side:T.DoubleSide})
 const make=(g,m,count,shadow=false)=>{
  const o=new T.InstancedMesh(g,m,count)
  o.frustumCulled=false;o.castShadow=shadow;o.receiveShadow=shadow;scene.add(o)
  return o
 }
 const near=fleet.map(s=>make(shell(s),standard,10,true))
 const distant=fleet.map(s=>make(shell(s,true),standard,10))
 const plates=['#1683c9','#df791d','#b4332a','#5a8889'].map((color,n)=>make(new T.PlaneGeometry(.484,.145),plate(color,n),120))
 const sign=(w,h,text,bg,color)=>{
  const map=canvas(512,108,g=>{
   g.fillStyle=bg;g.fillRect(0,0,512,108)
   g.fillStyle=color;g.font='bold 86px Arial';g.textAlign='center'
   g.fillText(text,256,82,487)
  })
  return make(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map,toneMapped:false}),14)
 }
 const taxi=sign(.386,.086,'T A X I','#ffdc47','#12100c')
 const route=sign(.85,.176,'رمسيس  —  الهرم','#f6f2df','#153269')
 const truckMark=sign(.996,.111,'C H E V R O L E T','#181c22','#d3d6dd')
 const damaged=new Map()
 const lights=color=>make(new T.BoxGeometry(),new T.MeshBasicMaterial({color,toneMapped:false}),160)
 const brake=lights(0xff1208),amber=lights(0xffac13),head=lights(0xfff9da)
 const texture=canvas(128,256,g=>{g.filter='blur(9px)';g.fillStyle='#000';g.fillRect(15,20,98,216)})
 const shade=make(new T.PlaneGeometry(2.74,5.6).rotateX(-Math.PI/2),new T.MeshBasicMaterial({map:texture,transparent:true,opacity:.76,depthWrite:false}),80)
 const all=[...near,...distant,...plates,taxi,route,truckMark,shade,brake,amber,head],obj=new T.Object3D(),local=new T.Matrix4(),world=new T.Matrix4()
 function put(group,matrix){group.setMatrixAt(group.count++,matrix)}
 let center=0
 function vehicle(id,x,z,angle,stop,blink,driver,dist=Math.abs(z-center)){
  if(dist>370)return
  obj.position.set(x,0,z);obj.rotation.y=angle;obj.updateMatrix()
  const n=id%fleet.length,s=fleet[n],damage=driver?.damage
  const close=dist<(soft?52:95)
  if(close&&damage?.peak){
   let wreck=damaged.get(damage)
   if(!wreck){
    wreck=new T.Mesh(near[n].geometry.clone(),standard)
    wreck.castShadow=true;wreck.receiveShadow=true
    scene.add(wreck);damaged.set(damage,wreck)
   }
   if(wreck.userData.revision!==damage.revision){
    deform(wreck.geometry,damage,s.length/2,s.width/2)
    wreck.userData.revision=damage.revision
   }
   wreck.visible=true;wreck.position.copy(obj.position);wreck.rotation.copy(obj.rotation)
  }else put((close?near:distant)[n],obj.matrix)
  function lamp(group,x,y,z,w,h,d){
   local.makeScale(w,h,d);local.setPosition(x,y,z)
   put(group,world.multiplyMatrices(obj.matrix,local))
  }
  lamp(shade,0,.02,0,1,1,1)
  const end=s.length*.5,van=s.type==='hiace',truck=s.type==='dababa'
  const offset=s.width/2-(van||truck?.118:.22)
  for(const side of [-1,1]){
   if((damage?.rear[1+side]||0)<.18){
    if(stop)lamp(brake,offset*side,s.light+.038,end+.074,van||truck?.132:.287,.049,.022)
    if(blink===side)lamp(amber,side*(s.width/2-.118),s.light,end+.081,.116,.073,.026)
   }
   if(!driver&&angle>2)lamp(head,.582*side,s.belt-.271,-end-.061,.358,.087,.04)
  }
  if(close){
   if(!damage?.peak){
    local.identity()
    if(s.taxi)put(taxi,world.multiplyMatrices(obj.matrix,local.setPosition(0,s.height+.094,.185)))
    if(van)put(route,world.multiplyMatrices(obj.matrix,local.setPosition(0,1.78,end-.084)))
    if(truck)put(truckMark,world.multiplyMatrices(obj.matrix,local.setPosition(0,.922,end+.027)))
   }
   const label=plates[s.taxi?1:truck?2:van?3:0]
   for(const sign of [-1,1]){
    if((sign>0?damage?.rear:damage?.front)?.[1]>.06)continue
    local.makeRotationY(sign===1?0:Math.PI)
    local.setPosition(0,.574,sign*(end+(sign>0?.052:.085)))
    put(label,world.multiplyMatrices(obj.matrix,local))
   }
  }
 }
 return (p,t,atlas)=>{
  center=p.z
  for(const mesh of damaged.values())mesh.visible=false
  for(const group of all)group.count=0
  for(const d of t.vehicles){
   if(Math.abs(d.z-p.z)>385)continue
   const angle=-Math.atan2(d.vx,Math.max(9,d.v)),blink=t.time%.68<.37?d.signal:0
   if(atlas){
    const pos=atlas.at(-d.z)
    vehicle(d.id,pos.x+(d.x-2)*Math.cos(pos.yaw),pos.z+(d.x-2)*Math.sin(pos.yaw),angle-pos.yaw,d.braking,blink,d,Math.abs(d.z-center))
   }else vehicle(d.id,d.x,d.z,angle,d.braking,blink,d)
  }
  for(const [damage,mesh] of damaged){
   if(mesh.visible)continue
   scene.remove(mesh);mesh.geometry.dispose();damaged.delete(damage)
  }
  // Opposing traffic is physically separated by the concrete median.
  if(!atlas&&t.vehicles.length)for(let i=0;i<17;i++){
   const z=i*167.7+t.time*(22+i%9)
   vehicle(i+7,-11.2-(i%3)*4,z-900*Math.round((z-p.z)/900),Math.PI,false,0)
  }
  for(const group of all)group.instanceMatrix.needsUpdate=true
 }
}
