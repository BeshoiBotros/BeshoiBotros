import {roadsideSpace} from './clearance.js'
import * as T from 'three'
import {instances} from './world.js'
import {shell} from './commuter-body.js'
import {fleet} from './fleet.js'

// A small working set around the driver, independent of the building tiles.
// All positions and colours derive from map coordinates to survive revisits.
export function roadside(scene,atlas,m,tree,plant){
 const root=new T.Group()
 scene.add(root)
 const steel=new T.MeshStandardMaterial({metalness:.47,roughness:.49,color:0xb1b4b6})
 const amber=new T.MeshBasicMaterial({color:0xff9e19})
 const paint=new T.MeshStandardMaterial({vertexColors:true,side:T.DoubleSide,metalness:.32,roughness:.4})
 const models=[0,1,2,3,5,7,14]
 const body=models.map(i=>shell(fleet[i],true))
 const detailed=models.map(i=>shell(fleet[i]))
 const concrete=new T.MeshLambertMaterial({color:0xc3b69d})
 const hedge=new T.MeshLambertMaterial({map:m.assets.grass,color:0xc4c98e})
 const bush=new T.IcosahedronGeometry(1,1)
 let last
 function desertRoad(distance,trees,blocks){
  const strips=[],posts=[],eyes=[],shade=[]
  const base=Math.floor(distance/8)*8
  const point=s=>{
   const p=atlas.at(s)
   return [p.x-8.65*Math.cos(p.yaw),p.z-8.65*Math.sin(p.yaw)]
  }
  for(let s=base-680;s<=base+680;s+=8){
   const [x,z]=point(s),[u,v]=point(s+8)
   const yaw=Math.atan2(u-x,v-z),len=Math.hypot(u-x,v-z)
   if(len>12||len<4)continue
   const mx=(x+u)/2,mz=(z+v)/2
   if(![[x,z],[mx,mz],[u,v]].every(([a,b])=>roadsideSpace(atlas,a,b,.35)))continue
   for(const y of [.46,.66])strips.push([mx,y,mz,0,yaw,0,.16,.133,len+.08])
   posts.push([mx,.56,mz,0,yaw,0,.115,.35,len],[x,.38,z,0,yaw,0,.19,1.08,.17],[mx,.38,mz,0,yaw,0,.19,1.08,.17])
   if(s%24===0)eyes.push([x,.82,z,0,yaw,0,.21,.16,.19])
   shade.push([mx,.027,mz,0,yaw,0,1.7,1,16])
   const a=atlas.at(s)
   for(let k=0;k<4;k++){
    const d=12+3*Math.sin(s+k)+k*1.45,h=.27+.22*Math.sin(s*7+k)
    if(roadsideSpace(atlas,a.x-d*Math.cos(a.yaw),a.z-d*Math.sin(a.yaw),1.35))blocks.push([a.x-d*Math.cos(a.yaw),.02,a.z-d*Math.sin(a.yaw),.2,s+k,.01,2*h,h,2.7*h])
   }
   if(s%96===0&&roadsideSpace(atlas,a.x-17*Math.cos(a.yaw),a.z-17*Math.sin(a.yaw),2.25))tree(trees,a.x-17*Math.cos(a.yaw),a.z-17*Math.sin(a.yaw),6.9+2*Math.sin(s),0,s)
  }
  instances(root,m.box,steel,strips)
  instances(root,m.box,m.steel,posts)
  instances(root,m.box,amber,eyes,false)
  instances(root,m.floor,m.ao,shade,false)
 }
 function city(x,z,t,trees,blocks){
  const near=atlas.nearby(x,z,310)
  const roads=near.filter(f=>f.kind===1)
  const shade=[],bases=[],parked=body.map(()=>[]),nearby=body.map(()=>[])
  // Broad phase for clearance tests. Only nearby road segments can
  // obstruct a bay, even when thousands of buildings share the tile.
  const cells=new Map()
  const cell=n=>Math.floor(n/24)
  const key=(i,j)=>i*100000+j
  function reserve(f,r){
   for(let i=cell(f.left-r);i<=cell(f.right+r);i++){
    for(let j=cell(f.top-r);j<=cell(f.bottom+r);j++){
     const id=key(i,j)
     if(!cells.has(id))cells.set(id,[])
     cells.get(id).push(f)
    }
   }
  }
  function segment(a,b,u,v,r){
   if(Math.min(a,u)>x+290||Math.min(b,v)>z+290||Math.max(a,u)<x-290||Math.max(b,v)<z-290)return
   const dx=u-a,dz=v-b
   reserve({left:Math.min(a,u),top:Math.min(b,v),right:Math.max(a,u),bottom:Math.max(b,v),
    a,b,dx,dz,r,inv:1/(dx*dx+dz*dz||1)},r+1.5)
  }
  for(const f of near){
   if(f.kind===1){
    for(let i=1;i<f.pts.length;i++)segment(...f.pts[i-1],...f.pts[i],f.attr/8)
   }else if(f.kind!==4)reserve(f,1.5)
  }
  for(let i=1;i<atlas.points.length;i++)segment(...atlas.points[i-1],...atlas.points[i],4.84)
  const clear=(px,pz,r)=>{
   if((px-41)**2+(pz+8)**2<33**2)return false
   for(const f of cells.get(key(cell(px),cell(pz)))??[]){
    if(f.inv){
     const x=px-f.a,z=pz-f.b
     const t=Math.min(1,Math.max(0,(x*f.dx+z*f.dz)*f.inv))
     if((x-f.dx*t)**2+(z-f.dz*t)**2<(r+f.r)**2)return false
    }else if(f.left<=px+r&&f.right>=px-r&&f.top<=pz+r&&f.bottom>=pz-r)return false
   }
   return true
  }
  for(const f of roads)for(let i=1;i<f.pts.length;i++){
   const [a,b]=f.pts[i-1],[u,v]=f.pts[i]
   const len=Math.hypot(u-a,v-b)
   if(len<9)continue
   const dx=(u-a)/len,dz=(v-b)/len,yaw=Math.atan2(-dx,-dz)
   const seed=Math.floor(Math.abs(a*17+b*29))
   for(const side of [-1,1])for(let l=5;l<len-3;l+=9.6){
    const hash=seed+Math.floor(l)*23+side*7
    if(hash%7===1||hash%7===3)continue
    const vehicle=hash%5<2&&f.attr<=56
    const d=side*(f.attr/8+(vehicle?1.53:2.37))
    const px=a+l*dx-d*dz,pz=b+l*dz+d*dx
    if((px-x)**2+(pz-z)**2>(vehicle?154**2:268**2))continue
    if(!clear(px,pz,vehicle?1.42:1.14))continue
    if(![0,-1.2,1.2].every(k=>roadsideSpace(atlas,px+k*dx,pz+k*dz,vehicle?1.45:2.12)))continue
    reserve({left:px-4,top:pz-4,right:px+4,bottom:pz+4},1.5)
    if(vehicle){
     const pool=(px-x)**2+(pz-z)**2<65**2?nearby:parked
     pool[hash%body.length].push([px,-.10,pz,0,side>0?yaw:yaw+Math.PI,0,1,1,1])
     shade.push([px,.028,pz,0,yaw,0,4.25,1,7.8])
     const pts=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([s,k])=>[px+2.22*s*dx-.88*k*dz,pz+2.22*s*dz+.88*k*dx])
     t.parked.push({pts,kind:2,left:px-3,right:px+3,top:pz-3,bottom:pz+3})
    }else{
     const height=5.6+(hash%17)*.29
     tree(trees,px,pz,height,hash%5===1?0:hash%5===3?2:1,hash)
     bases.push([px,.02,pz,0,yaw,0,2.1,.39,4.7])
     for(const k of [-1.35,-.65,.65,1.35]){
      blocks.push([px+k*dx,.32,pz+k*dz,0,hash+k,0,.96,.42+.13*Math.sin(k+hash),.91])
     }
    }
   }
  }
  instances(root,m.box,concrete,bases)
  instances(root,m.floor,m.ao,shade,false)
  parked.forEach((poses,i)=>instances(root,body[i],paint,poses,false))
  nearby.forEach((poses,i)=>instances(root,detailed[i],paint,poses))
 }
 return (p,t,desert,air=false)=>{
  root.visible=!air
  if(air)return
  const key=[Math.floor(p.x/40),Math.floor(p.z/40),desert].join()
  if(key===last&&t.parked)return
  last=key
  for(const o of root.children)o.dispose()
  root.clear()
  const trees=[],blocks=[]
  t.parked=[]
  if(desert)desertRoad(t.guide.s,trees,blocks)
  else city(p.x,p.z,t,trees,blocks)
  instances(root,bush,hedge,blocks)
  plant(root,m,trees)
 }
}
