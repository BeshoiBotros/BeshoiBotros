import {powerLabel} from './vehicles.js'
import * as T from 'three'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
import {canvas,mesh,V} from './car.js'
import {mirrorView,inBlindSpot} from './mirrors.js'

const pi=Math.PI
const lit=(color,roughness=.53,metalness=.12,extra={})=>new T.MeshStandardMaterial({color,roughness,metalness,...extra})
const flat=(color,map=null)=>new T.MeshBasicMaterial({color,map,toneMapped:false})
const box=(root,m,x,y,z,w,h,d,r=0)=>mesh(root,r?new RoundedBoxGeometry(w,h,d,3,r):new T.BoxGeometry(w,h,d),m,x,y,z)
const disc=(root,m,x,y,z,r)=>mesh(root,new T.CircleGeometry(r,64),m,x,y,z)
const band=(root,m,x,y,z,r,t,a=0,b=2*pi)=>mesh(root,new T.TorusGeometry(r,t,12,92,b),m,x,y,z).rotateZ(a)
function solid(root,m,points,z,depth,bevel=2){
 const outline=new T.Shape(points.map(([x,y])=>new T.Vector2(x,y)))
 return mesh(root,new T.ExtrudeGeometry(outline,{depth,bevelSize:bevel,bevelThickness:bevel,bevelSegments:4}),m,0,0,z)
}
function panel(root,material,x,y,z,w,h,r){
 const shape=new T.Shape(),l=-w/2,b=-h/2
 shape.moveTo(l+r,b);shape.lineTo(-l-r,b);shape.quadraticCurveTo(-l,b,-l,b+r)
 shape.lineTo(-l,-b-r);shape.quadraticCurveTo(-l,-b,-l-r,-b)
 shape.lineTo(l+r,-b);shape.quadraticCurveTo(l,-b,l,-b-r)
 shape.lineTo(l,b+r);shape.quadraticCurveTo(l,b,l+r,b)
 const geo=new T.ShapeGeometry(shape),{position,uv}=geo.attributes
 for(let i=0;i<uv.count;i++)uv.setXY(i,.5+position.getX(i)/w,.5+position.getY(i)/h)
 return mesh(root,geo,material,x,y,z)
}

function surfaces(){
 const grain=canvas(512,512,g=>{
  const pixels=g.createImageData(512,512)
  for(let i=0;i<pixels.data.length;i+=4){
   const value=128+Math.random()*126
   pixels.data.set([value,value,value,255],i)
  }
  g.putImageData(pixels,0,0)
 })
 grain.wrapS=grain.wrapT=T.RepeatWrapping
 grain.repeat.set(2.4,1.3)
 const leather=lit(0x252830,.55,.04,{map:grain,bumpMap:grain,bumpScale:.32})
 const metal=lit(0x939da7,.27,.77),black=lit(0x101116,.62,.06),plastic=lit(0x232630,.29,.34)
 const carbon=canvas(512,128,g=>{
  for(let x=0;x<512;x+=4)for(let y=0;y<128;y+=4){
   g.fillStyle=['#363944','#171821','#232630','#121318'][((x+y)/4)%4];g.fillRect(x,y,4,4)
  }
 })
 carbon.wrapS=T.RepeatWrapping;carbon.repeat.x=3
 return {black,leather,metal,plastic,carbon:lit(0xffffff,.38,.4,{map:carbon}),accent:flat(0x37baff),red:lit(0xc6211e,.3)}
}

function steering(root,{black,metal,leather,red,plastic}){
 const w=new T.Group();root.add(w)
 // Paddle shifters sit on the column behind the rim.
 for(const side of [-1,1]){
  box(root,metal,side*165,36,-48,46,140,12,6).rotation.z=-side*.18
  box(root,black,side*165,77,-40,16,3,2)
  if(side>0)box(root,black,side*165,77,-40,3,16,2)
  box(w,red,side*140,25,19,34,43,10,5).rotation.z=-side*.29
  solid(w,metal,[[side*67,8],[side*175,-14],[side*195,-3],[side*194,-40],[side*72,-74]],-19,26,5)
  solid(w,plastic,[[side*70,19],[side*178,3],[side*171,-32],[side*78,-51]],8,15,4)
  box(w,metal,side*127,-44,28,72,3,4).rotation.z=side*.18
  const keys=canvas(256,128,(g,x,y)=>{
   g.fillStyle='#13151b';g.fillRect(0,0,x,y)
   g.fillStyle='#e4edf7';g.font='bold 32px sans-serif';g.textAlign='center'
   g.fillText(side===1?'−    VOL    +':'SET    ◇    RES',128,45)
   g.fillStyle='#535966';g.fillRect(8,64,240,3)
   g.fillStyle='#cdd4e0';g.fillText(side===1?'◀      ♫      ▶':'−     LIM     +',128,109)
  })
  panel(w,flat(0xffffff,keys),side*131,-13,27,76,34,6).rotation.z=-side*.05
 }
 solid(w,metal,[[-55,-56],[-29,-193],[29,-193],[55,-56]],-20,24,6)
 solid(w,black,[[-36,-68],[-15,-175],[15,-175],[36,-68]],8,10,5)
 const hoop=band(w,leather,0,0,0,213,25)
 hoop.scale.y=.98
 for(const side of [-1,1]){
  const grip=mesh(w,new T.SphereGeometry(1,32,24),leather,side*190,31,2)
  grip.scale.set(25,53,23);grip.rotation.z=side*.25
 }
 band(w,red,0,0,0,213,25.5,pi/2-.038,.076).scale.y=.98
 for(const [r,col] of [[193,0x4983bb],[196,0xc04136]]){
  const ring=new T.EllipseCurve(0,0,r,r*.98,0,2*pi)
  const dashes=new T.Line(new T.BufferGeometry().setFromPoints(ring.getPoints(380)),new T.LineDashedMaterial({color:col,dashSize:4,gapSize:3}))
  dashes.computeLineDistances();dashes.position.z=17;w.add(dashes)
 }
 const center=mesh(w,new T.SphereGeometry(1,80,40),leather,0,-10,25)
 center.scale.set(97,88,36)
 band(w,black,0,-10,39,90,3).scale.y=.9
 disc(w,metal,0,0,62,35);disc(w,black,0,0,63,32)
 const emblem=canvas(192,192,g=>{
  g.fillStyle='#10131b';g.fillRect(0,0,192,192)
  for(let i=0;i<3;i++){
   g.fillStyle=['#38b2ff','#3948c8','#fb3944'][i]
   g.beginPath();g.moveTo(19+i*22,126);g.lineTo(45+i*22,66);g.lineTo(62+i*22,66);g.lineTo(36+i*22,126);g.fill()
  }
  g.font='italic 900 79px sans-serif';g.fillStyle='white';g.fillText('A',99,126)
 })
 disc(w,flat(0xffffff,emblem),0,0,64,30)
 return w
}

function cluster(g,c){
 const rpm=c.rpm/c.spec.redline,km=Math.round(c.speed*3.6)
 g.fillStyle='#080d14';g.fillRect(0,0,960,320)
 const bloom=g.createRadialGradient(480,260,10,480,170,495)
 bloom.addColorStop(0,'#253448');bloom.addColorStop(1,'#04060b')
 g.fillStyle=bloom;g.fillRect(0,0,960,320)
 function print(txt,x,y,size,color='#f6fbff'){
  g.font='italic 800 '+size+'px "Chakra Petch",sans-serif';g.fillStyle=color;g.textAlign='center';g.fillText(txt,x,y)
 }
 for(const side of [-1,1]){
  const load=side<0?km/(c.spec.aero?1000:260):rpm
  for(let j=0;j<51;j++){
   const t=j/50,a=t*2.06-.52,x=480+side*(193+164*Math.cos(a)),y=205-143*Math.sin(a)
   const l=j%5?14:27
   g.beginPath();g.moveTo(x,y);g.lineTo(x+side*l*Math.cos(a),y-l*Math.sin(a))
   g.strokeStyle=t<=load?(side===1&&t>.85?'#ff3434':'#42cbff'):t>.86&&side===1?'#ac3036':'#52657a'
   g.lineWidth=j%5?5:7;g.stroke()
  }
 }
 print(km,km>=1000?413:432,195,km>=1000?98:132);print('km/h',427,235,26,'#b3c9d9')
 print(c.gear<0?'R':(c.manual?'M':'D')+c.gear,599,181,62,'#60d4ff')
 print(Math.round(c.rpm/10)*10,729,190,39);print('RPM',729,222,22,'#b3c9d9')
 print((Math.abs(c.lat)/9.81).toFixed(2)+' G',232,190,33)
 print(c.spec.model||c.spec.drive,230,222,20,'#a6d8ff')
 print(c.mode==='road'?'COMFORT':c.mode==='sport'?'SPORT':'DSC OFF',480,56,24,c.mode==='road'?'#94cafa':'#ff814b')
 if(c.traffic?.blink)print(c.traffic.signal>0?'▶':'◀',480+c.traffic.signal*121,63,39,'#53f477')
 print(c.abs?'ABS':c.tc?'TC':c.esc?'DSC':'',605,228,22,'#ffbd64')
}
function display(width,height){
 const texture=canvas(width,height,()=>{})
 texture.generateMipmaps=false;texture.minFilter=T.LinearFilter
 return {texture,material:flat(0xffffff,texture),g:texture.image.getContext('2d')}
}
function navigation(g,c){
 g.fillStyle='#070c13';g.fillRect(0,0,680,320)
 g.fillStyle='#17202f';g.fillRect(358,10,307,300)
 g.drawImage(document.getElementById('map'),358,10,307,300)
 g.font='bold 34px "Chakra Petch",sans-serif';g.fillStyle='#edf6ff'
 g.fillText(c.spec.name,31,79,297)
 g.fillStyle='#77cdff';g.font='bold 24px "Chakra Petch",sans-serif'
 g.fillText(document.getElementById('mapName').textContent,31,130)
 g.fillStyle='#344352';g.fillRect(31,157,282,2)
 g.font='bold 29px "Chakra Petch",sans-serif';g.fillStyle='#e8f4ff'
 g.fillText(document.getElementById('timer').textContent,31,211)
 g.font='bold 22px "Chakra Petch",sans-serif';g.fillStyle='#a6b2c6'
 g.fillText(c.spec.drive+'    /    '+powerLabel(c.spec),31,263)
}

function dashboard(root,trim,s,meters,navi){
 const {leather,black,metal,carbon,accent,plastic}=s
 box(trim,black,800,75,-120,1700,355,80)
 box(root,leather,800,96,0,1800,400,90,37)
 box(root,carbon,800,156,46,1740,132,19,9)
 box(root,metal,800,224,47,1760,9,14,3)
 box(root,accent,800,216,48,1760,4,17,1)
 box(root,metal,800,93,48,1780,5,15,2)
 // Recessed vents with metal surrounds, blades and adjusters.
 for(const [x,width] of [[320,188],[1060,154],[1270,154]]){
  box(root,metal,x,153,63,width+16,91,20,10)
  box(root,black,x,153,76,width,77,10,5)
  for(let i=-3;i<=3;i++)box(root,plastic,x,153+i*10,85,width-9,6,9,2).rotation.x=.46
  box(root,metal,x+10,153,94,38,7,8,3)
 }
 const stitches=canvas(1024,32,g=>{
  for(let i=0;i<1024;i+=12){g.fillStyle='#738393';g.fillRect(i,11,8,2);g.fillStyle='#191e25';g.fillRect(i,14,8,2)}
 })
 panel(root,new T.MeshBasicMaterial({map:stitches,transparent:true}),800,245,49,1640,32,1)
 const rim=box(root,plastic,719,146,74,489,172,48,22)
 rim.rotation.x=-.06
 box(root,black,719,146,99,477,158,21,10)
 panel(root,meters,719,148,112,418,136,10)
 box(root,metal,1147,188,82,355,190,26,10)
 box(root,black,1147,189,94,349,183,21,9)
 panel(root,navi,1147,190,106,337,160,6)
 box(root,plastic,1164,58,75,370,49,15,7)
 for(let i=-4;i<=4;i++)box(root,i===0?s.red:black,1164+i*39,58,85,35,28,14,4)
 for(const side of [-1,1]){
  const x=800+side*800
  const p=(u,y)=>[x-side*u,y]
  solid(root,leather,[p(-40,417),p(240,278),p(278,0),p(-40,-30)],120,30,8)
  solid(root,metal,[p(0,325),p(204,231),p(201,221),p(0,301)],157,5,2)
  solid(root,accent,[p(0,295),p(201,217),p(202,213),p(0,289)],159,3,1)
  // Door pull, recessed grille and a bevel below the light strip.
  solid(root,plastic,[p(-12,276),p(204,192),p(188,130),p(-14,189)],152,10,7)
  solid(root,black,[p(36,239),p(174,187),p(168,150),p(40,183)],167,6,6)
  solid(root,metal,[p(52,207),p(161,181),p(157,166),p(75,178)],182,5,3)
  const speaker=disc(root,black,x-side*196,275,162,28)
  speaker.scale.y=.77
  band(root,plastic,x-side*196,275,163,28,2).scale.y=.77
  for(let n=1;n<6;n++)band(root,plastic,x-side*196,275,163,n*4,.8).scale.y=.77
  // Inclined windshield pillars leave a clear view through the side glass.
  solid(trim,black,[p(-65,880),p(5,940),p(310,289),p(237,269)],45,38,7)
  solid(trim,leather,[p(-90,885),p(-31,930),p(273,306),p(229,295)],92,22,7)
  solid(trim,plastic,[p(-100,359),p(49,356),p(247,326),p(265,278),p(-100,320)],156,15,6)
 }
 box(trim,leather,800,917,73,2000,110,58,26)
 box(trim,black,800,862,76,1990,9,43,4)
 const column=new T.Group();root.add(column)
 column.position.set(719,18,232)
 const wheel=steering(column,s)
 wheel.scale.setScalar(1.135)
 return {wheel,column}
}

function rearGlass(root,side,soft,s,type){
 const w=side?247:405,h=side?136:107
 const holder=new T.Group();root.add(holder)
 if(!side)box(holder,s.black,0,197,-22,54,316,39,17)
 else{
  solid(holder,s.black,[[side*-65,-49],[side*-131,-40],[side*-135,-82],[side*-30,-54]],-12,18,4)
  holder.rotation.z=-side*.032
 }
 const r=side?39:16
 box(holder,s.black,0,0,0,w+27,h+25,30,14)
 panel(holder,s.plastic,0,0,16,w+18,h+18,r+4)
 panel(holder,s.black,0,0,17,w+9,h+10,r+2)
 const scale=soft?1:1.7
 const target=new T.WebGLRenderTarget(Math.round(w*scale),Math.round(h*scale),{
  type,minFilter:T.LinearFilter,magFilter:T.LinearFilter
 })
 target.texture.repeat.x=-1;target.texture.offset.x=1
 const material=new T.MeshBasicMaterial({map:target.texture,color:side?0xf1f9ff:0xffffff})
 panel(holder,material,0,0,18,w,h,r)
 const view=mirrorView(side,w/h),eye=new T.PerspectiveCamera(view.fov,w/h,.08,4200)
 eye.userData.mirror=true
 const alert=side?disc(holder,flat(0xffaf22),-side*(w*.41),h*.3,20,6):null
 return {holder,side,target,eye,view,alert}
}

export function createCockpit(renderer,soft){
 // The cabin has its own camera so the road FOV can change without
 // affecting the size of the instruments or cropping a mirror.
 const interior=new T.Scene(),view=new T.OrthographicCamera(0,1600,900,0,.1,1700)
 view.position.z=1100
 const root=new T.Group(),trim=new T.Group(),s=surfaces(),meters=display(960,320),navi=display(680,320)
 interior.add(root,trim)
 const {wheel,column}=dashboard(root,trim,s,meters.material,navi.material)
 const type=renderer.extensions.has('EXT_color_buffer_float')?T.HalfFloatType:T.UnsignedByteType
 const mirrors=[-1,0,1].map(side=>rearGlass(interior,side,soft,s,type))
 const key=new T.DirectionalLight(0xfff0dd,3.45)
 key.position.set(-.45,1,.42)
 const fill=new T.HemisphereLight(0xe4efff,0x6b7793,1.42)
 interior.add(key,fill)
 const right=V(),forward=V(),up=V(),target=V()
 let last=-1,prev=null
 return function render(scene,camera,car,c,time){
  const small=camera.aspect<1.18,portrait=camera.aspect<1
  const width=900*camera.aspect
  view.right=width;view.updateProjectionMatrix()
  trim.scale.x=width/1600
  const sx=portrait?Math.min(1,width/630):width/1600
  const sy=portrait?sx:1
  root.scale.set(sx,sy,1)
  root.position.set(portrait?width/2-719*sx:0,portrait?295*(1-sy):0,0)
  // Translate the dash opposite the driver's lateral movement. Braking
  // moves the driver slightly closer to the instrument cluster.
  root.position.x+=Math.max(-13,Math.min(13,c.lat*1.15))*sx
  root.position.y-=Math.max(-9,Math.min(9,c.load*.66))*sy
  column.scale.x=portrait?1:Math.max(.86,Math.min(1.12,sy/sx))
  wheel.rotation.z=-c.rack*c.spec.steeringRatio
  const night=c.map==='city'
  key.intensity=night?1.18:3.3;fill.intensity=night?.73:1.62
  key.color.set(night?0x9fc3ff:0xffead7)
  interior.environment=scene.environment;interior.environmentIntensity=night?.5:.42
  cluster(meters.g,c);navigation(navi.g,c)
  meters.texture.needsUpdate=navi.texture.needsUpdate=true
  car.root.visible=false
  renderer.render(scene,camera)
  const shadows=renderer.shadowMap.autoUpdate
  renderer.shadowMap.autoUpdate=false
  right.set(1,0,0).applyQuaternion(car.root.quaternion)
  forward.set(0,0,-1).applyQuaternion(car.root.quaternion)
  up.set(0,1,0).applyQuaternion(car.root.quaternion)
  const refresh=prev!==scene||time-last>=1/36||time<last
  for(const {holder,side,target:buffer,eye,view:m,alert} of mirrors){
   const scale=side?Math.min(1.13,width*(portrait?.276:.166)/247):Math.min(1.19,width*(portrait?.55:small?.34:.26)/405)
   holder.scale.setScalar(scale)
   holder.position.set(side?width*.5+side*(width*.49-138*scale):width*(portrait?.5:.535),side?(portrait?420:383):portrait?759:792,210)
   if(alert)alert.visible=!!c.traffic?.vehicles.some(d=>inBlindSpot(c,side,d))
   if(!refresh)continue
   eye.position.copy(car.root.position).addScaledVector(right,m.x).addScaledVector(up,m.y).addScaledVector(forward,-m.z)
   target.copy(eye.position).addScaledVector(forward,-Math.cos(m.angle)).addScaledVector(right,Math.sin(m.angle)).addScaledVector(up,-m.pitch)
   eye.up.copy(up);eye.lookAt(target)
   car.root.visible=!!side
   renderer.setRenderTarget(buffer);renderer.render(scene,eye)
  }
  if(refresh){last=time;prev=scene}
  car.root.visible=true
  renderer.setRenderTarget(null)
  renderer.autoClear=false;renderer.clearDepth()
  renderer.render(interior,view)
  renderer.autoClear=true;renderer.shadowMap.autoUpdate=shadows
 }
}
