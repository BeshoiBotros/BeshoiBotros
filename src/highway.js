import * as T from 'three'
import {V,canvas,mesh} from './car.js'
import {trees,instances} from './world.js'
import {commuters} from './commuters.js'
import {lanes,edges} from './traffic.js'

function board(ar,en,route){
 const map=canvas(1024,384,(g,w,h)=>{
  g.fillStyle='#006248';g.fillRect(0,0,w,h)
  g.strokeStyle='#fbfff3';g.lineWidth=10;g.strokeRect(9,9,w-18,h-18)
  g.fillStyle='#123879';g.fillRect(66,47,174,116)
  g.lineWidth=5;g.strokeRect(66,47,174,116)
  g.fillStyle='white';g.textAlign='center'
  g.font='bold 78px sans-serif';g.fillText(route,153,132)
  g.font='bold 81px sans-serif';g.fillText(ar,607,118)
  g.font='bold 74px sans-serif';g.fillText(en,606,208)
  for(const x of [238,786]){
   g.lineWidth=21;g.beginPath();g.moveTo(x,239);g.lineTo(x,340)
   g.moveTo(x-58,282);g.lineTo(x,340);g.lineTo(x+58,282);g.stroke()
  }
 })
 return new T.MeshBasicMaterial({map})
}
function offices(){
 const map=canvas(256,512,(g,w,h)=>{
  for(let j=0;j<32;j++){
   g.fillStyle='#536478';g.fillRect(0,j*16,w,16)
   for(let i=0;i<16;i++){
    g.fillStyle=['#778faa','#91a8b6','#45576e','#778896','#677c94'][Math.floor(Math.random()*5)]
    g.fillRect(i*16,j*16,15,11)
   }
   g.fillStyle='#abb2b2';g.fillRect(0,j*16+14,w,2)
  }
 })
 return new T.MeshStandardMaterial({map,roughness:.34,metalness:.39})
}
export function highway(scene,[sky,asphalt,normal],soft){
 sky.mapping=T.EquirectangularReflectionMapping
 scene.environment=sky;scene.environmentIntensity=.55
 scene.background=sky;scene.backgroundIntensity=.57
 scene.fog=new T.FogExp2(0xd5dce1,.00535)
 const sun=new T.DirectionalLight(0xffe4bd,3.35)
 sun.castShadow=true;sun.shadow.mapSize.set(2048,2048)
 Object.assign(sun.shadow.camera,{left:-40,right:40,top:40,bottom:-40,near:1,far:230})
 sun.shadow.normalBias=.017;sun.shadow.bias=-.00018
 scene.add(sun,sun.target,new T.HemisphereLight(0xe9f6ff,0xac987b,1.43))
 const road=asphalt.clone(),bump=normal.clone()
 road.colorSpace=T.SRGBColorSpace
 for(const tex of [road,bump]){
  tex.wrapS=tex.wrapT=T.RepeatWrapping
  tex.repeat.set(6,80);tex.anisotropy=8
 }
 const pavement=new T.MeshStandardMaterial({map:road,normalMap:bump,normalScale:new T.Vector2(.33,.33),roughness:.81,color:0xbabdc2})
 const woods=trees(),windows=offices(),box=new T.BoxGeometry()
 const solid=new T.MeshStandardMaterial({roughness:.79})
 const signs=[board('المدينة','NOVA CITY','M4'),board('الساحل','COAST','M4'),board('الميناء','HARBOR','M4'),board('المطار','AIRPORT','M4')]
 const paint=canvas(2048,1024,(g,w,h)=>{
  g.scale(w/36,h/24);g.translate(23,0)
  g.fillStyle='#fff9e9'
  for(const x of [-17.2,-13.2,-2,2,6])for(const z of [0,12]){
   g.fillRect(x-.084,z,.168,4.5)
   g.fillStyle='#ffffff';g.fillRect(x-.105,z+6,.21,.12);g.fillStyle='#fff9e9'
  }
  for(const x of [-21.5,10.35])g.fillRect(x,0,.17,24)
  g.fillStyle='#ffbc36'
  for(const x of [-8.95,-6.25])g.fillRect(x,0,.19,24)
  for(const x of lanes)for(const d of [-.9,.9]){
   const fade=g.createLinearGradient(x+d-.56,0,x+d+.56,0)
   fade.addColorStop(0,'#0000');fade.addColorStop(.5,'#14131c33');fade.addColorStop(1,'#0000')
   g.fillStyle=fade;g.fillRect(x+d-.56,0,1.12,24)
  }
 })
 paint.wrapT=T.RepeatWrapping;paint.repeat.y=20;paint.anisotropy=8
 const stripes=new T.MeshStandardMaterial({map:paint,transparent:true,depthWrite:false,roughness:.85})
 let seed=175
 const rng=()=>(seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296
 const chunks=[]
 for(let section=0;section<3;section++){
  const group=new T.Group();scene.add(group);chunks.push(group)
  const blocks=[],forest=[],buildings=[]
  function block(color,x,y,z,w,h,d,tilt=0){
   blocks.push([x,y,z,0,0,tilt,w,h,d,new T.Color(color)])
  }
  for(const [material,y] of [[pavement,0],[stripes,.011]]){
   const floor=mesh(group,new T.PlaneGeometry(36,480),material,-5,y,0)
   floor.rotation.x=-Math.PI/2;floor.receiveShadow=true
  }
  block(0x59633d,-5,-.46,0,1200,.73,480)
  for(const x of [-22.66,...edges]){
   block(0xafa99e,x,.28,0,.43,.56,480)
   block(0xc8c6c0,x,.78,0,.266,.52,480)
   block(0x777c83,x,1.096,0,.23,.12,480)
   for(let z=-240;z<240;z+=6){
    block(0x635f54,x,.54,z,.45,1.07,.034)
    block(0xffbe36,x,.812,z,.305,.116,.36)
   }
  }
  for(let z=-240;z<240;z+=40){
   const x=-7.94
   block(0x65707a,x,6.08,z,.193,12.16,.19)
   block(0x535960,x,1.2,z,.36,2.4,.34)
   for(const side of [-1,1]){
    block(0x74808b,x+side*1.94,12.56,z,4.18,.132,.136,side*.25)
    block(0x434951,x+side*4.3,13.08,z,1.4,.21,.5)
    block(0xfbf5e3,x+side*4.3,12.96,z,1.25,.037,.48)
   }
  }
  const gantry=section===0?-42:-102
  for(const x of [-7.05,11.96]){
   block(0x8b9396,x,4.65,gantry,.32,9.3,.46)
   block(0x606467,x,.8,gantry,.6,1.6,.72)
  }
  for(const h of [6.34,8.61])block(0x7f8788,2.45,h,gantry,19.2,.27,.55)
  for(let i=0;i<2;i++){
   const x=-2+i*8
   block(0x353f40,x,7.48,gantry,7.62,2.9,.18)
   mesh(group,new T.PlaneGeometry(7.6,2.86),signs[(section*2+i)%4],x,7.48,gantry+.31)
  }
  if(section!==1){
   const z=section===0?-186:94
   block(0xababaa,-5,6.8,z,172,1.24,14)
   block(0x414c54,-5,6.05,z,172,.31,12)
   for(const x of [-31,-8,19,46])block(0x96928d,x,3.09,z,1.5,6.2,11)
   for(const dz of [-6.9,6.9]){
    for(const h of [7.54,8.23])block(0x596272,0,h,z+dz,172,.154,.21)
    for(let x=-70;x<72;x+=4)block(0x596272,x,7.9,z+dz,.14,.81,.14)
   }
  }
  for(const side of [-1,1]){
   for(let i=0;i<65;i++){
    const z=rng()*477-239,x=-5+side*(47+rng()*192)
    const h=(20+Math.pow(rng(),3)*133)*(section===1?.53:1),w=12+rng()*22
    buildings.push([x,h/2,z,0,0,0,w,h,20+rng()*10,new T.Color().setScalar(.57+rng()*.57)])
    block(0x697477,x,h+1,z,w*.8,2.1,17)
    if(i%4===0)block(0x545a60,x,h+6,z,.55,12,.5)
   }
   for(let i=0;i<(soft?105:190);i++){
    const x=-5+side*(21+rng()*23),z=rng()*480-240,h=6+rng()*13
    for(const a of [0,Math.PI/2])forest.push([x,h/2-.23,z,0,a,0,h*.55,h,1])
   }
  }
  instances(group,box,solid,blocks)
  instances(group,box,windows,buildings,false)
  instances(group,new T.PlaneGeometry(),woods,forest,!soft)
 }
 const update=commuters(scene,soft)
 return (p,time,c)=>{
  chunks.forEach((g,i)=>{
   g.position.z=i*480+1440*Math.round((p.z-i*480)/1440)
   g.visible=Math.abs(g.position.z-p.z)<640
  })
  sun.target.position.copy(p);sun.position.copy(p).add(V(74,56,30))
  update(p,c.traffic)
 }
}
