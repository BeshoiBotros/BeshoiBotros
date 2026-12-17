import * as T from 'three'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
import {canvas} from './car.js'

// Bake one coloured geometry per body and paint combination. Lights and
// contact shadows use separate instance buffers shared across the fleet.
function shell(type,paint,far=false){
 const parts=[],dark=0x101317,glass=0x263945,chrome=0xb5bdc3
 const suv=type===1,van=type===2
 const roof=van?1.99:suv?1.72:1.45,belt=van?1.12:suv?1.02:.92
 const end=van?2.33:suv?2.21:2.28
 function add(geo,col,x,y,z){
  const g=geo.index?geo.toNonIndexed():geo
  g.deleteAttribute('uv');g.translate(x,y,z)
  const colors=new Float32Array(g.attributes.position.count*3)
  const color=new T.Color(col)
  for(let i=0;i<colors.length;i+=3)color.toArray(colors,i)
  g.setAttribute('color',new T.BufferAttribute(colors,3));parts.push(g)
 }
 const box=(c,x,y,z,w,h,d,r=0)=>add(r&&!far?new RoundedBoxGeometry(w,h,d,1,r):new T.BoxGeometry(w,h,d),c,x,y,z)
 box(dark,0,.29,0,1.78,.22,2*end-.08,.09)
 box(paint,0,(belt+.25)/2,0,1.84,belt-.25,end*2,.136)
 box(paint,0,belt-.057,0,1.75,.15,end*2-.21,.072)
 const front=van?-.86:-.44,back=van?1.97:suv?1.59:.93
 const stations=[[-1.28,belt,.841],[front,roof-.04,.712],[back,roof-.04,.715],[van?2.26:suv?2.06:1.76,belt,.85]]
 for(let i=0;i<3;i++){
  const [a,h,w]=stations[i],[b,j,r]=stations[i+1]
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.Float32BufferAttribute([-w,h,a,w,h,a,-r,j,b,r,j,b,-.871,belt-.05,a,.871,belt-.05,a,-.871,belt-.05,b,.871,belt-.05,b],3))
  g.setIndex([0,2,1,2,3,1,0,4,2,4,6,2,1,3,5,3,7,5])
  g.computeVertexNormals()
  add(g,i===1?paint:glass,0,0,0)
 }
 box(paint,0,roof-.05,(front+back)*.5,1.49,.112,back-front+.1,.05)
 if(far){
  box(dark,0,.17,0,1.71,.28,3.35)
  box(0x920610,0,.76,end,.1,.1,.1)
  for(const side of [-1,1])box(0xaa0f0e,side*.627,.731,end,.459,.166,.11)
  return mergeGeometries(parts)
 }
 for(const side of [-1,1]){
  for(const [i,k] of [[0,1],[2,3]]){
   const [a,h,w]=stations[i],[b,j,r]=stations[k]
   const start=new T.Vector3(w*side,h,a),stop=new T.Vector3(r*side,j,b)
   const length=start.distanceTo(stop),mid=start.clone().lerp(stop,.5)
   const pillar=new T.BoxGeometry(.085,.096,length+.045)
   pillar.applyQuaternion(new T.Quaternion().setFromUnitVectors(new T.Vector3(0,0,1),stop.sub(start).normalize()))
   add(pillar,paint,mid.x,mid.y,mid.z)
  }
  for(const z of van?[.06,1.12]:[.27]){
   const post=new T.BoxGeometry(.08,roof-belt+.02,.092)
   post.rotateZ(side*.16);add(post,dark,side*.8,(roof+belt)/2,z)
  }
  box(chrome,side*.878,belt-.016,0,.04,.035,3.18)
  box(dark,side*.913,.32,0,.034,.112,2.52)
  box(paint,side*.962,belt+.102,-.77,.274,.133,.169,.05)
  for(const z of [.05,1.09])box(chrome,side*.922,belt-.159,z,.026,.038,.189)
  for(const z of [-1.39,1.39]){
   for(const [radius,x,c] of [[.358,.844,dark],[.228,.957,chrome],[.174,.966,0x333943],[.09,.973,chrome]]){
    const wheel=new T.CylinderGeometry(radius,radius,c===dark?.218:.021,18).rotateZ(Math.PI/2)
    add(wheel,c,x*side,.354,z)
   }
  }
  box(0x83090b,.62*side,.744,end-.03,.49,.173,.106,.037)
  box(0xd9efff,.6*side,.7,-end+.016,.48,.153,.095,.034)
  if(suv)box(dark,side*.582,roof+.035,.48,.05,.062,1.98)
 }
 box(dark,0,.567,-end,.749,.354,.057)
 box(chrome,0,.669,-end-.034,.74,.034,.031)
 box(dark,0,.518,end,.569,.17,.041)
 box(0xf5efde,0,.519,end+.027,.484,.122,.021)
 box(chrome,0,.717,end+.016,.629,.026,.02)
 box(dark,0,.296,end,1.62,.077,.031)
 return mergeGeometries(parts)
}
export function commuters(scene,soft){
 const standard=new T.MeshStandardMaterial({vertexColors:true,roughness:.38,metalness:.37,side:T.DoubleSide})
 const make=(g,m,count,shadow=false)=>{
  const o=new T.InstancedMesh(g,m,count)
  o.frustumCulled=false;o.castShadow=shadow;o.receiveShadow=shadow;scene.add(o)
  return o
 }
 const colors=[0xbfcace,0x53484a,0xf6f6f0,0x426180,0x788899,0x872a29,0xd3bd98,0x353744,0xa63524,0x668484,0xe5e5df,0x496077]
 const fleet=colors.map((color,i)=>make(shell(i%3,color),standard,12,true))
 const distant=colors.map((color,i)=>make(shell(i%3,color,true),standard,12))
 const lights=color=>make(new T.BoxGeometry(),new T.MeshBasicMaterial({color,toneMapped:false}),160)
 const brake=lights(0xff1208),amber=lights(0xffac13),head=lights(0xfff9da)
 const texture=canvas(128,256,g=>{g.filter='blur(9px)';g.fillStyle='#000';g.fillRect(15,20,98,216)})
 const shade=make(new T.PlaneGeometry(2.74,5.6).rotateX(-Math.PI/2),new T.MeshBasicMaterial({map:texture,transparent:true,opacity:.76,depthWrite:false}),80)
 const all=[...fleet,...distant,shade,brake,amber,head],obj=new T.Object3D(),local=new T.Matrix4(),world=new T.Matrix4()
 function put(group,matrix){group.setMatrixAt(group.count++,matrix)}
 let center=0
 function vehicle(id,x,z,angle,stop,blink){
  const dist=Math.abs(z-center)
  if(dist>370)return
  obj.position.set(x,0,z);obj.rotation.y=angle;obj.updateMatrix()
  put((dist>(soft?48:94)?distant:fleet)[id%12],obj.matrix)
  function lamp(group,x,y,z,w,h,d){
   local.makeScale(w,h,d);local.setPosition(x,y,z)
   put(group,world.multiplyMatrices(obj.matrix,local))
  }
  lamp(shade,0,.02,0,1,1,1)
  const end=[2.28,2.21,2.33][id%3]
  if(stop)for(const side of [-1,1])lamp(brake,.58*side,.753,end+.036,.37,.094,.05)
  if(blink)lamp(amber,.805*blink,.753,end+.04,.13,.117,.06)
  if(angle>2)for(const side of [-1,1])lamp(head,.63*side,.703,-end-.04,.37,.073,.04)
 }
 return (p,t)=>{
  center=p.z
  for(const group of all)group.count=0
  for(const d of t.vehicles){
   if(Math.abs(d.z-p.z)>385)continue
   vehicle(d.id,d.x,d.z,-Math.atan2(d.vx,Math.max(9,d.v)),d.braking,t.time%.68<.37?d.signal:0)
  }
  // Opposing traffic is physically separated by the concrete median.
  for(let i=0;i<17;i++){
   const z=i*167.7+t.time*(22+i%9)
   vehicle(i+7,-11.2-(i%3)*4,z-900*Math.round((z-p.z)/900),Math.PI,false,0)
  }
  for(const group of all)group.instanceMatrix.needsUpdate=true
 }
}
