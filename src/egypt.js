import {fields,haze} from './aerial.js'
import {verge,roadsideSpace,deckRadius} from './clearance.js'
import {roadside} from './roadside.js'
import {masonry,sea,horizon,treeMaterial,contactMaterial} from './egypt-materials.js'
import {commuters} from './commuters.js'
import * as T from 'three'
import {canvas,mesh,strip} from './geometry.js'
import {grid} from './atlas.js'
import {instances} from './world.js'

function promenade(scene,atlas,materials){
 const stone=new T.MeshStandardMaterial({color:0xd7c6a5,roughness:.87})
 const trim=new T.MeshStandardMaterial({color:0x374348})
 const chalk=new T.MeshStandardMaterial({color:0xf3ecd7,side:T.DoubleSide})
 const dark=new T.MeshStandardMaterial({color:0x195572})
 const wood=new T.MeshStandardMaterial({color:0x89482b})
 const lamps=[],pillars=[],rails=[],palms=[]
 const whiteBulb=new T.MeshBasicMaterial({color:0xffe7ab})
 const bulbs=[]
 const box=materials.box
 for(let s=220980;s<223055;s+=4){
  const p=atlas.at(s),q=atlas.at(s+4)
  const angle=Math.atan2(q.x-p.x,p.z-q.z),dx=Math.cos(angle),dz=Math.sin(angle)
  const x=p.x+dx*10.5,z=p.z+dz*10.5
  if(!roadsideSpace(atlas,x,z,1.05))continue
  rails.push([x,.92,z,0,-angle,0,.3,.16,4.4],[x,.155,z,0,-angle,0,.44,.31,4.4])
  for(const offset of [-1.5,-.5,.5,1.5])pillars.push([x+dz*offset,.56,z-dx*offset,0,0,0,.11,.64,.11])
  if(s%24===4){
   lamps.push([x,.55,z,0,0,0,.35,1.1,.35],[x,3.1,z,0,0,0,.095,5.1,.095],[x,5.48,z,0,-angle,0,1.55,.09,.11])
   for(const side of [-.67,.67])bulbs.push([x+side*dx,5.71,z+side*dz,0,0,0,.22,.29,.22])
  }
  if(s%36===0&&roadsideSpace(atlas,x+dx*1.4,z+dz*1.4,2.25))tree(palms,x+dx*1.4,z+dz*1.4,10.7+Math.cos(s)*1.3,2,s)
 }
 instances(scene,box,stone,rails,false)
 instances(scene,box,stone,pillars,false)
 instances(scene,box,trim,lamps,false)
 instances(scene,new T.SphereGeometry(1,8,6),whiteBulb,bulbs,false)
 plant(scene,materials,palms)
 // Harbour sailboats, with separate hulls, decks and cloth panels.
 // Sand sits below the mapped waterline and above the general city ground.
 const beach=batch()
 let previous
 for(let s=220980;s<=223052;s+=4){
  const p=atlas.at(s),dx=Math.cos(p.yaw),dz=Math.sin(p.yaw)
  const strip=[12.2,57].map(d=>[p.x+dx*d,-.124,p.z+dz*d])
  if(previous)beach.quad(...previous,strip[1],strip[0],white,7,.625,0,s*.15625)
  previous=strip
 }
 beach.finish(scene,new T.MeshStandardMaterial({map:materials.assets.sand,side:T.DoubleSide,color:0xf0c58b}))
 const boats=[]
 for(const [x,z,angle,scale] of [[-126661,-132592,.52,1.4],[-126715,-132607,-1.2,.82],[-126700,-132466,.27,.58],[-126754,-132678,.22,1.42],[-126067,-131142,.1,1.1],[-125987,-131124,-.67,.61],[-126112,-131186,.3,.87]]){
  const boat=new T.Group();scene.add(boat);boats.push(boat)
  boat.position.set(x,0,z);boat.rotation.y=angle;boat.scale.setScalar(scale)
  mesh(boat,new T.SphereGeometry(1,16,6),dark,0,.54,0).scale.set(7,.91,1.97)
  mesh(boat,box,wood,0,1.23,0).scale.set(9,.32,2.72)
  mesh(boat,box,trim,0,8,0).scale.set(.12,15,.12)
  mesh(boat,new T.SphereGeometry(1,24,6),chalk,0,1.01,0).scale.set(6.34,.29,1.84)
  mesh(boat,box,chalk,1.9,1.67,0).scale.set(2.7,.66,1.82)
  mesh(boat,box,dark,1.9,1.82,0).scale.set(2.77,.18,1.89)
  mesh(boat,materials.floor,materials.ao,0,.115,0).scale.set(18,1,7)
  for(const side of [-1,1]){
   const peak=side>0?15:12
   const rig=new T.BufferGeometry().setFromPoints([new T.Vector3(6.8*side,1.17,0),new T.Vector3(0,15.4,0)])
   boat.add(new T.Line(rig,new T.LineBasicMaterial({color:0x443d38})))
   mesh(boat,box,wood,side*3,2.17,0).scale.set(6,.14,.12)
   for(let r=0;r<3;r++){
    const rows=[]
    const bands=[0,.054,.084,1]
    for(let k=0;k<=5;k++){
     const v=T.MathUtils.lerp(bands[r],bands[r+1],k/5)
     const row=[]
     for(let j=0;j<=8;j++){
      const u=j/8
      row.push([(.14+5.8*(1-v)*u)*side,2.23+(peak-2.23)*v+.43*u*(1-v),
       Math.sin(u*Math.PI)*(1-v)*1.41+.27*u*(1-v)])
     }
     rows.push(row)
    }
    strip(boat,rows,r===1?dark:chalk)
   }
  }
 }
 // Follow the real harbour outline. Omit the straight clipping seams
 // introduced when the coastal polygon was split into atlas chunks.
 const rocks=[],foam=[],parapet=[]
 const coastMap=materials.rocks.clone();coastMap.colorSpace=T.SRGBColorSpace
 coastMap.wrapS=coastMap.wrapT=T.RepeatWrapping
 const facing=new T.MeshStandardMaterial({map:coastMap,roughness:.92})
 const harbor=[...atlas.nearby(-126675,-132450,240),...atlas.nearby(-126070,-131000,275)].filter(f=>f.kind===3)
 function inWater(x,z){
  return harbor.some(f=>{
   if(x<f.left||x>f.right||z<f.top||z>f.bottom)return false
   let inside=false
   for(let i=0,j=f.pts.length-1;i<f.pts.length;j=i++){
    const [u,v]=f.pts[i],[a,b]=f.pts[j]
    if((v>z)!==(b>z)&&x<u+(a-u)*(z-v)/(b-v))inside=!inside
   }
   return inside
  })
 }
 for(const f of harbor)for(let i=0,j=f.pts.length-1;i<f.pts.length;j=i++){
  const [x,z]=f.pts[j],[u,v]=f.pts[i],len=Math.hypot(u-x,v-z)
  if(len<.5)continue
  const dx=(u-x)/len,dz=(v-z)/len
  const mx=(x+u)/2,mz=(z+v)/2
  const right=inWater(mx-dz*.22,mz+dx*.22)
  if(right===inWater(mx+dz*.22,mz-dx*.22))continue
  const side=right?1:-1
  const corniche=Math.hypot(mx+126070,mz+131000)<270
  if(!corniche&&Math.hypot(mx+126675,mz+132450)>230)continue
  const yaw=Math.atan2(dx,dz)
  if(!corniche)parapet.push([mx+dz*side*2.15,.48,mz-dx*side*2.15,0,yaw,0,.74,1.48,len+.22])
  for(let l=0;l<len;l+=1.15){
   const a=x+l*dx,b=z+l*dz,n=a*31+b*17
   for(const k of corniche?[.05]:[-1.22,.25,1.66]){
    const d=(k+.54*Math.sin(n+k))*side
    const r=(corniche?.63:1.18)+.36*Math.cos(n*5+k)
    const shade=1.21+.27*Math.sin(n*k)
    rocks.push([a-dz*d,.29-k*.3,b+dx*d,n,n*.9,n*.31,r*1.24,r*.89,r,new T.Color().setRGB(shade,shade*.94,shade*.86)])
   }
   const edge=corniche?.81:2.6
   foam.push([a-dz*side*edge,-.051,b+dx*side*edge,0,yaw,0,3.4+1.3*Math.sin(n),1,3.8])
  }
 }
 instances(scene,new T.DodecahedronGeometry(1,0),facing,rocks,false)
 instances(scene,box,stone,parapet,false)
 const spray=canvas(128,128,g=>{
  for(let i=0;i<1600;i++){
   const x=64+47*Math.sin(i*843.7)*Math.cos(i*47.1),y=64+61*Math.cos(i*19.32)
   const a=Math.max(0,1-Math.hypot(x-64,y-64)/61)
   g.fillStyle='rgba(238,251,252,'+a*.49+')';g.fillRect(x,y,1+i%5,1+i%3)
  }
 })
 instances(scene,materials.floor,new T.MeshBasicMaterial({map:spray,transparent:true,depthWrite:false}),foam,false)
 // Tahrir's central island and stone obelisk.
 const plaza=new T.Group();scene.add(plaza);plaza.position.set(41,0,-8)
 for(const [rad,h,col] of [[32,.23,0xb7aa93],[30,.29,0x627339],[19,.38,0xc3af91],[9,.74,0x9c8776],[4,2,0x857467]]){
  mesh(plaza,new T.CylinderGeometry(rad,rad,h,64),new T.MeshStandardMaterial({color:col}),0,h/2,0)
 }
 const granite=new T.MeshStandardMaterial({color:0x996f5d})
 mesh(plaza,new T.CylinderGeometry(1.2,2,17,4),granite,0,10.5,0).rotation.y=.785
 mesh(plaza,new T.ConeGeometry(1.2,2,4),granite,0,20,0).rotation.y=.785
 const line=[]
 for(let i=0;i<32;i++){
  const theta=i*Math.PI/16
  line.push([41+31.8*Math.sin(theta),.32,-8+31.8*Math.cos(theta),0,theta,0,1.8,.29,.39])
 }
 instances(scene,box,stone,line)
 return time=>boats.forEach((o,i)=>{o.rotation.z=.027*Math.sin(time+i);o.position.y=Math.sin(time*1.4+i)*.12})
}

function landmarks(scene,materials){
 const stone=masonry(materials.assets.stone)
 const top=new T.MeshStandardMaterial({color:0x655844})
 const box=new T.BoxGeometry()
 const fort=new T.Group();scene.add(fort);fort.position.set(-126583,0,-132492);fort.rotation.y=-.37
 function wall(x,y,z,w,h,d,mat=stone){
  const block=mesh(fort,box,mat,x,y,z)
  block.scale.set(w,h,d);block.castShadow=block.receiveShadow=true
 }
 wall(0,11,0,31,22,31)
 wall(0,3,0,65,6,56)
 for(let k=-31;k<=31;k+=2)wall(k,6.4,27,1.25,1,1.3)
 for(let k=-25;k<=25;k+=2)wall(-32,6.4,k,1.3,1,1.25)
 for(let y=7;y<22;y+=3)wall(0,y,0,31.26,.15,31.26,top)
 for(const side of [-1,1]){
  for(let i=-13;i<=13;i+=2){
   wall(i,23,15*side,1,2,1);wall(15*side,23,i,1,2,1)
   if(i%4!==1)continue
   for(const y of [6,12,18]){
    wall(i,y,15.6*side,.7,1.6,.4,top)
    wall(15.6*side,y,i,.4,1.6,.7,top)
   }
  }
  for(const end of [-1,1]){
   mesh(fort,new T.CylinderGeometry(4,5,23,20),stone,side*15,11.5,end*15)
   mesh(fort,new T.CylinderGeometry(5,4,3,20),stone,side*15,23,end*15)
  }
 }
 // Crenellations, recessed arrow slits and the national flag.
 const dark=new T.MeshStandardMaterial({color:0x31271d})
 const caps=[],slots=[]
 for(const a of [-15,15])for(const b of [-15,15]){
  for(let k=0;k<18;k++){
   const theta=k*Math.PI/9,dx=Math.sin(theta),dz=Math.cos(theta)
   caps.push([a+4.6*dx,24.89,b+4.6*dz,0,theta,0,.89,.98,.82])
   if(k%2===0)for(const y of [10,16,20]){
    const d=5-y/23
    slots.push([a+d*dx,y,b+d*dz,0,theta,0,.26,1.21,.13])
   }
  }
 }
 instances(fort,box,new T.MeshStandardMaterial({color:0xc8ac84}),caps,false)
 instances(fort,box,dark,slots,false)
 wall(0,27,0,.16,12,.16,top)
 const flag=canvas(192,128,g=>{
  for(const [y,c] of [[0,'#b21c19'],[43,'#ffffff'],[86,'#151515']]){
   g.fillStyle=c;g.fillRect(0,y,192,43)
  }
  g.fillStyle='#bd912b';g.fillRect(88,51,16,25)
 })
 const cloth=new T.PlaneGeometry(6.3,4.2,16,1)
 const p=cloth.attributes.position
 for(let i=0;i<p.count;i++)p.setZ(i,.5*Math.sin(p.getX(i)*1.8))
 cloth.computeVertexNormals()
 mesh(fort,cloth,new T.MeshBasicMaterial({map:flag,side:T.DoubleSide}),-3.15,30.8,0).rotation.y=.57
 const tower=new T.Group();scene.add(tower);tower.position.set(-1059,0,-191)
 mesh(tower,new T.CylinderGeometry(7,11,151,28),stone,0,75,0)
 mesh(tower,new T.CylinderGeometry(15,7,13,32),stone,0,155,0)
 mesh(tower,new T.CylinderGeometry(14,14,8,32),top,0,165,0)
 mesh(tower,new T.CylinderGeometry(15,15,2,32),stone,0,170,0)
 mesh(tower,new T.CylinderGeometry(.35,2,22,8),top,0,180,0)
 for(const [x,z,w,h] of [[-9867,7063,230,138],[-10270,7420,215,136],[-10530,7870,105,63]]){
  const pyramid=mesh(scene,new T.ConeGeometry(w/Math.SQRT2,h,4),stone,x,h*.5,z)
  pyramid.rotation.y=Math.PI/4
 }
}
function batch(){
 const pos=[],uv=[],colors=[],indices=[]
 function add(x,y,z,u,v,c){
  pos.push(x,y,z);uv.push(u,v);colors.push(c.r,c.g,c.b)
 }
 function quad(a,b,c,d,tint,w=1,h=1,u=0,v=0){
  const n=pos.length/3
  add(...a,u,v,tint);add(...b,u+w,v,tint);add(...c,u+w,v+h,tint);add(...d,u,v+h,tint)
  indices.push(n,n+1,n+2,n,n+2,n+3)
 }
 function polygon(pts,y,tint){
  const n=pos.length/3
  const ring=pts.map(([x,z])=>new T.Vector2(x,z))
  for(const tri of T.ShapeUtils.triangulateShape(ring,[]))indices.push(...tri.map(i=>n+i))
  for(const [x,z] of pts)add(x,y,z,x/6,z/6,tint)
 }
 function finish(root,material,shadows=false){
  if(!indices.length)return
  // Bake tile-local vertices before converting to GPU floats. Keeping
  // 130 km coordinates in the vertex buffer loses centimetres in Alexandria.
  const ox=pos[0],oz=pos[2]
  for(let i=0;i<pos.length;i+=3){pos[i]-=ox;pos[i+2]-=oz}
  const g=new T.BufferGeometry()
  for(const [name,data,count] of [['position',pos,3],['uv',uv,2],['color',colors,3]])g.setAttribute(name,new T.Float32BufferAttribute(data,count))
  g.setIndex(indices);g.computeVertexNormals()
  const m=mesh(root,g,material,ox,0,oz);m.castShadow=shadows;m.receiveShadow=true
 }
 return {quad,polygon,finish}
}
const white=new T.Color(0xf4efdc),sand=new T.Color(0xb9a482),grass=new T.Color(0x82914d)
const tones=[0xede5e2,0xe4ecfc,0xf5ede6,0xfff1d5,0xc4ccda,0xeee5de,0xf3ecdd,0xe3d6cc].map(c=>new T.Color(c))
function tree(trees,x,z,height,kind,seed){
 const w=[.85,1.30,.755][kind]*height
 const light=.78+.21*Math.sin(seed)
 trees.push([x,height*.5-.18,z,0,0,0,w,height,1,new T.Color().setRGB(light,1,kind/2)])
}
function plant(root,m,trees){
 instances(root,m.plane,m.palm,trees,false)
 instances(root,m.floor,m.leafShade,trees.map(([x,,z,,,,w,h,,tint])=>
  [x+.32*h,.023,z+.94*h,0,Math.PI+.325,0,w,1,1.99*h,tint]),false)
 instances(root,m.floor,m.ao,trees.map(([x,,z,,,,w])=>[x,.018,z,0,0,0,w*.71,1,w*.69]),false)
}
function buildTile(features,materials,atlas,air){
 const group=new T.Group(),roads=batch(),walls=batch(),flat=batch(),water=batch(),green=batch(),walk=batch()
 const trees=[],blocks=[]
 for(const {kind,pts,attr,left,top,right,bottom} of features){
  if(kind===3){water.polygon(pts,-.086,white);continue}
  if(kind===4){green.polygon(pts,-.105,white);continue}
  const seed=Math.floor(Math.abs(left*11+top*29))
  if(kind===2){
   if(Math.hypot(left+126583,top+132492)<36||Math.hypot(left+1059,top+191)<26)continue
   const h=attr||(Math.min(right-left,bottom-top)<6?4.2:6+(seed%11)*3.15)
   const color=tones[seed%tones.length]
   if(air){
    const w=right-left,d=bottom-top
    if(w>2&&d>2)blocks.push([(left+right)/2,h/2,(top+bottom)/2,0,0,0,w*.87,h,d*.87,color])
    continue
   }
   const heritage=Math.hypot(left,top)<2100
   const style=heritage?[0,1,0,3,0,1,2][seed%7]:top< -128500?[3,0,3,1,3,2][seed%6]:seed%4
   const startV=style<2?.504:.004
   const startU=style%2?.504:.004
   const dir=pts.reduce((sum,[x,z],i)=>sum+x*pts[(i+1)%pts.length][1]-z*pts[(i+1)%pts.length][0],0)>0?1:-1
   for(let i=0,j=pts.length-1;i<pts.length;j=i++){
    const [x,z]=pts[j],[u,v]=pts[i]
    const length=Math.hypot(u-x,v-z)
    if(length<.01)continue
    const dx=(u-x)/length,dz=(v-z)/length
    const pt=(d,y,w=0)=>[x+d*dx+w*dir*dz,y,z+d*dz-w*dir*dx]
    const cols=Math.max(1,Math.round(length/18)),width=length/cols
    const rows=Math.max(1,Math.round(h/17.5))
    const cut=style===0?.23:style===1?.126:.11
    // Shops are confined to street level. Upper tiers reuse residential floors.
    for(let k=0;k<cols;k++)for(let r=0;r<rows;r++){
     const l=width*k,b=l+width,base=r===0?-.19:h*r/rows,cap=h*(r+1)/rows
     const crop=Math.min(1,width/13),fraction=Math.min(1,(cap-base)/13)
     const section=r?cut:0
     walls.quad(pt(l,base),pt(b,base),pt(b,cap),pt(l,cap),color,.492*crop,.492*fraction*(1-section),startU,startV+.492*section)
    }
    if(length>3.2){
     // Projecting cornice, deep lintel and pavement outside the facade.
     flat.quad(pt(0,h),pt(length,h),pt(length,h,.36),pt(0,h,.36),sand)
     flat.quad(pt(0,h-.36,.36),pt(length,h-.36,.36),pt(length,h,.36),pt(0,h,.36),color)
     walk.quad(pt(0,.07),pt(length,.07),pt(length,.07,1.53),pt(0,.07,1.53),white,length/3,.51)
     flat.quad(pt(0,-.19,1.53),pt(length,-.19,1.53),pt(length,.07,1.53),pt(0,.07,1.53),sand)
     if(h>6){
      const level=h/rows*cut
      flat.quad(pt(0,level),pt(length,level),pt(length,level-.1,.46),pt(0,level-.1,.46),sand)
      flat.quad(pt(0,level-.28,.46),pt(length,level-.28,.46),pt(length,level-.1,.46),pt(0,level-.1,.46),color)
     }
    }
   }
   flat.polygon(pts,h,sand)
   continue
  }
  const width=attr/4
  for(let i=1;i<pts.length;i++){
   const [x,z]=pts[i-1],[u,v]=pts[i],dx=u-x,dz=v-z,len=Math.hypot(dx,dz)
   if(len<.05)continue
   const a=dx/len,b=dz/len
   const at=(l,r,y)=>[x+a*l-b*r,y,z+b*l+a*r]
   roads.quad(at(-.6,-width/2,0),at(-.6,width/2,0),at(len+.6,width/2,0),at(len+.6,-width/2,0),white,width/6,(len+1.2)/6)
   if(air||width<6)continue
   const lanes=Math.max(2,Math.round(width/3.55))
   for(let j=1;j<lanes;j++){
    const r=width*(j/lanes-.5)
    for(let l=0;l<len-2;l+=10){
     const end=Math.min(l+3.4,len)
     flat.quad(at(l,r-.071,.015),at(l,r+.071,.015),at(end,r+.071,.015),at(end,r-.071,.015),white)
    }
   }
   if(width<9)continue
   for(const side of [-1,1]){
    const edge=side*(width/2-.24)
    flat.quad(at(0,edge-.07,.011),at(0,edge+.07,.011),at(len,edge+.07,.011),at(len,edge-.07,.011),side===1?white:sand)
   }
   for(let l=12;l<len;l+=44){
    for(const {type,x:px,z:pz} of verge(atlas,x+a*l,z+b*l,a,b,width)){
     if(type==='light'){
      blocks.push([px,4.1,pz,0,0,0,.108,8.2,.108])
      blocks.push([px-b,8.1,pz+a,0,Math.atan2(a,b),0,2.3,.14,.24])
     }else if(seed%3===0||z< -129000)tree(trees,px,pz,9.4+2*Math.sin(px),seed%3,px)
    }
   }
  }
 }
 roads.finish(group,materials.road)
 green.finish(group,materials.turf)
 walk.finish(group,materials.walk)
 flat.finish(group,materials.flat)
 walls.finish(group,materials.wall,true)
 water.finish(group,materials.water)
 instances(group,materials.box,air?materials.roofs:materials.steel,blocks,false)
 plant(group,materials,trees)
 return group
}
function guidance(scene,atlas){
 const arrow=canvas(128,128,g=>{
  g.fillStyle='#d4ff40';g.beginPath()
  for(const [x,y] of [[64,8],[126,75],[126,110],[64,48],[2,110],[2,75]])g.lineTo(x,y)
  g.fill()
 })
 const arrows=instances(scene,new T.PlaneGeometry(1.46,3.2),new T.MeshBasicMaterial({map:arrow,transparent:true,depthWrite:false,opacity:.76}),Array.from({length:28},()=>[0,0,0,0,0,0,1,1,1]),false)
 arrows.frustumCulled=false
 const dummy=new T.Object3D()
 // Keep a continuous driveable deck even where routing and extract dates differ.
 const deck=batch(),motorway=batch(),lines=batch()
 let prev
 for(let i=0;i<atlas.points.length;i++){
  const [x,z]=atlas.points[i],s=atlas.metres[i]
  const a=atlas.at(s-3),b=atlas.at(s+3),angle=Math.atan2(b.x-a.x,a.z-b.z)
  const w=deckRadius(s)
  const side=d=>[x+Math.cos(angle)*d,.004,z+Math.sin(angle)*d]
  const sides=[side(-w),side(w)]
  if(prev){
   const length=s-atlas.metres[i-1]
   const surface=w>7?motorway:deck
   surface.quad(...prev,sides[1],sides[0],white,w/3,length/6)
   if(w>7)for(const k of [0,1]){
    const v=prev[k],u=sides[k],dx=k?-.18:.18
    const edge=p=>[p[0],.02,p[2]],inside=p=>[p[0]+Math.cos(angle)*dx,.02,p[2]+Math.sin(angle)*dx]
    lines.quad(edge(u),inside(u),inside(v),edge(v),k?white:sand)
   }
  }
  prev=sides
 }
 const root=new T.Group();scene.add(root)
 lines.finish(root,new T.MeshLambertMaterial({vertexColors:true,side:T.DoubleSide}))
 const sign=canvas(1024,320,(g,w,h)=>{
  g.fillStyle='#025349';g.fillRect(0,0,w,h)
  g.lineWidth=9;g.strokeStyle='white';g.strokeRect(10,10,w-20,h-20)
  g.fillStyle='white';g.font='bold 103px Arial';g.textAlign='center'
  g.fillText('الإسكندرية',520,128);g.font='bold 75px Arial';g.fillText('ALEXANDRIA',520,227)
  for(const x of [100,920]){g.fillRect(x-8,94,16,138);g.beginPath();g.moveTo(x-40,124);g.lineTo(x,62);g.lineTo(x+40,124);g.fill()}
 })
 const board=new T.MeshStandardMaterial({map:sign})
 const metal=new T.MeshStandardMaterial({color:0x85898a})
 for(let s=22200;s<214000;s+=3000){
  const p=atlas.at(s),g=new T.Group()
  if(![-9.8,9.8].every(d=>roadsideSpace(atlas,p.x+d*Math.cos(p.yaw),p.z+d*Math.sin(p.yaw),.85)))continue
  g.position.set(p.x,0,p.z);g.rotation.y=-p.yaw;scene.add(g)
  mesh(g,new T.PlaneGeometry(10.5,3.3),board,0,8,0)
  for(const x of [-9.8,9.8])mesh(g,new T.BoxGeometry(.22,9,.22),metal,x,4.5,0)
  mesh(g,new T.BoxGeometry(19.6,.3,.27),metal,0,7.8,-.23)
 }
 const marker=atlas.at(atlas.length)
 const flag=canvas(768,208,(g,w,h)=>{
  g.fillStyle='#11344e';g.fillRect(0,0,w,h)
  g.fillStyle='#d4ff40';g.fillRect(0,h-11,w,11)
  g.fillStyle='white';g.font='bold 75px Arial';g.textAlign='center'
  g.fillText('الإسكندرية',384,84);g.font='bold 46px Arial';g.fillText('QAITBAY  •  0 KM',384,157)
 })
 const end=mesh(scene,new T.PlaneGeometry(5.3,1.44),new T.MeshStandardMaterial({map:flag,side:T.DoubleSide}),marker.x+3,3.35,marker.z-8)
 end.rotation.y=-marker.yaw
 const gap=[8,-8,12,-12,16,-16].find(d=>[-2,2].every(k=>roadsideSpace(atlas,
  marker.x+(d+k)*Math.cos(marker.yaw),marker.z+(d+k)*Math.sin(marker.yaw),.8)))
 end.visible=gap!==undefined
 if(end.visible){
  end.position.set(marker.x+gap*Math.cos(marker.yaw),3.35,marker.z+gap*Math.sin(marker.yaw))
  for(const k of [-1,1])mesh(scene,new T.BoxGeometry(.105,3.3,.105),metal,end.position.x+k*2*Math.cos(marker.yaw),1.65,end.position.z+k*2*Math.sin(marker.yaw))
 }
 return {deck,motorway,show(t){
  arrows.count=0
  if(t.guide.d>55)return
  const pitch=t.guide.s>22000&&t.guide.s<215000?42:13
  for(let s=Math.ceil((t.guide.s+5)/pitch)*pitch;s<atlas.length&&arrows.count<28;s+=pitch){
   const p=atlas.at(s)
   dummy.position.set(p.x,.055,p.z);dummy.rotation.set(-Math.PI/2,-p.yaw,0,'YXZ')
   dummy.updateMatrix();arrows.setMatrixAt(arrows.count++,dummy.matrix)
  }
  arrows.instanceMatrix.needsUpdate=true
 }}
}
export function egypt(scene,[sky,asphalt,normal,cliff,rocks],atlas,assets){
 sky.mapping=T.EquirectangularReflectionMapping
 scene.environment=sky;scene.environmentIntensity=.52
 scene.background=sky;scene.backgroundIntensity=.53
 scene.backgroundRotation.y=scene.environmentRotation.y=2.34
 scene.fog=new T.FogExp2(0xdacfc3,.00335)
 const sun=new T.DirectionalLight(0xffdeb0,4.65)
 sun.castShadow=true;sun.shadow.mapSize.set(2048,2048)
 Object.assign(sun.shadow.camera,{left:-43,right:43,top:43,bottom:-43,near:1,far:280})
 sun.shadow.normalBias=.02;sun.shadow.bias=-.00026
 scene.add(sun,sun.target,new T.HemisphereLight(0xcadeff,0xc19772,1.22))
 const map=asphalt.clone(),bump=normal.clone()
 map.colorSpace=T.SRGBColorSpace
 for(const t of [map,bump]){t.wrapS=t.wrapT=T.RepeatWrapping;t.anisotropy=8}
 const common={vertexColors:true,side:T.DoubleSide}
 const materials={
  road:new T.MeshStandardMaterial({...common,map,normalMap:bump,normalScale:new T.Vector2(.29,.29),roughness:.87,color:0xb5b3b0}),
  assets,rocks,
  wall:new T.MeshLambertMaterial({...common,map:assets.facades}),
  turf:new T.MeshLambertMaterial({...common,map:assets.grass,color:0xc6db9c}),
  walk:new T.MeshLambertMaterial({...common,map:assets.tiles}),
  ao:contactMaterial(),floor:new T.PlaneGeometry(1,1).rotateX(-Math.PI/2),
  flat:new T.MeshLambertMaterial(common),water:sea(sky),palm:treeMaterial(assets.trees),leafShade:treeMaterial(assets.trees,true),
  roofs:new T.MeshLambertMaterial({color:0xb59d87}),steel:new T.MeshStandardMaterial({color:0x676566}),box:new T.BoxGeometry(),plane:new T.PlaneGeometry()
 }
 // Low-contrast rubber paths and dusty lane edges on the four-lane deck.
 const highway=materials.road.clone()
 highway.onBeforeCompile=shader=>{
  shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',`
   #include <map_fragment>
   float across=vMapUv.x*6.;
   float tyre=abs(abs(mod(across-.1,4.)-2.)-.81);
   float blend=1.-smoothstep(.05,.48,tyre);
   float shoulder=smoothstep(7.4,8.1,abs(across-8.1));
   diffuseColor.rgb*=1.-.24*blend*(1.-smoothstep(42.,170.,length(vViewPosition)));
   diffuseColor.rgb+=vec3(.056,.036,.018)*shoulder;
  `)
 }
 const base=assets.tiles.clone();base.colorSpace=T.SRGBColorSpace
 base.wrapS=base.wrapT=T.RepeatWrapping;base.repeat.set(640,640)
 const desertMap=assets.sand.clone();desertMap.repeat.set(240,240)
 const skyline=horizon(scene,assets),mist=haze(scene)
 const details=roadside(scene,atlas,materials,tree,plant)
 const ground=mesh(scene,new T.PlaneGeometry(2600,2600),new T.MeshStandardMaterial({map:base,color:0xe8ceb0,roughness:.94}))
 const animate=promenade(scene,atlas,materials)
 ground.rotation.x=-Math.PI/2;ground.receiveShadow=true
 const gps=guidance(scene,atlas)
 gps.deck.finish(scene,materials.road)
 gps.motorway.finish(scene,highway)
 landmarks(scene,materials)
 const fleet=new T.Group();scene.add(fleet)
 let updateCars,plots
 const chunks=new Map()
 let last
 return (p,time,c)=>{
  const i=grid(p.x),j=grid(p.z)
  const air=!!c.flight&&p.y>138,radius=air?4:2
  const key=[i,j,air].join()
  if(last!==key){
   last=key
   for(const [k,g] of chunks){
    if(air===g.userData.air&&Math.abs(g.userData.x-i)<=radius&&Math.abs(g.userData.z-j)<=radius)continue
    scene.remove(g)
    for(const m of g.children){
     if(m.isInstancedMesh)m.dispose()
     else m.geometry.dispose()
    }
    chunks.delete(k)
   }
   for(let x=i-radius;x<=i+radius;x++)for(let z=j-radius;z<=j+radius;z++){
    const k=x+','+z
    if(chunks.has(k))continue
    const tile=buildTile(atlas.tile(x,z),materials,atlas,air)
    tile.userData={x,z,air};scene.add(tile);chunks.set(k,tile)
   }
  }
  if(c.flight&&c.flight.pose.remaining<6)c.trip.guide=atlas.nearest(p.x,p.z)
  const desert=!air&&c.trip.guide.s>24000&&c.trip.guide.s<197000&&c.trip.guide.d<3000
  skyline(p,desert);mist(p,!!c.flight&&p.y>25)
  details(p,c.trip,desert,air)
  const climb=c.flight?Math.min(p.y/285,1):0
  scene.fog.density=T.MathUtils.lerp(desert?.00285:.00335,.00134,climb)
  if(air){plots??=fields();plots.repeat.set(3,3)}
  ground.scale.setScalar(air?3:1)
  desertMap.repeat.setScalar(air?720:240)
  const farm=air&&p.z< -17000&&p.z> -115000
  ground.material.map=farm?plots:desert||air?desertMap:base
  ground.material.color.setHex(farm?0xc7c6ac:desert||air?0xc8a478:0xe3dfde)
  // Move only in whole texture periods so the pavement stays planted.
  const interval=650
  ground.position.set(Math.round(p.x/interval)*interval,air?-1.5:-.175,Math.round(p.z/interval)*interval)
  if(farm)plots.offset.set(ground.position.x/2600,-ground.position.z/2600)
  animate(time)
  materials.water.uniforms.time.value=time
  sun.position.set(p.x-28,64,p.z-128);sun.target.position.copy(p)
  const driver=c.trip.driver
  fleet.visible=!!driver
  if(driver){
   updateCars??=commuters(fleet,false)
   updateCars(driver,driver.traffic,atlas)
  }
  gps.show(c.flight?{guide:{d:Infinity}}:c.trip)
 }
}
