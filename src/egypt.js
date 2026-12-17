import {commuters} from './commuters.js'
import * as T from 'three'
import {canvas,mesh} from './geometry.js'
import {grid} from './atlas.js'
import {instances} from './world.js'

function masonry(){
 let seed=1223
 const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
 const texture=canvas(768,768,(g,w,h)=>{
  const fill=(col,...r)=>{g.fillStyle=col;g.fillRect(...r)}
  fill('#e4e0d6',0,0,w,h)
  for(let y=0;y<h;y+=128)for(let x=0;x<w;x+=128){
   fill('#30251e30',x,y,128,13)
   fill('#30251e1a',x+4,y+12,120,16)
   fill('#555046',x+24,y+25,82,83)
   fill(['#586169','#2a3036','#454549','#655f56','#849099'][Math.floor(rand()*5)],x+28,y+29,74,75)
   fill('#bbc4c6',x+63,y+28,3,77)
   fill('#e9dfce',x+22,y+23,86,5)
   if(rand()<.56){
    const shutter=1+Math.floor(rand()*11)
    for(let n=0;n<shutter;n++)fill('#a29b8a',x+26,y+28+n*6,78,5)
   }
   if(rand()<.52){
    fill('#dcd8d2',x+3,y+87,122,29)
    for(let k=10;k<120;k+=9)fill('#6d6d68',x+k,y+89,4,23)
    fill('#40403c',x+3,y+85,122,3)
   }else{
    fill('#656059',x+96,y+76,29,23);fill('#eceae8',x+94,y+73,29,23)
    g.fillStyle='#555';g.beginPath();g.arc(x+106,y+85,9,0,7);g.fill()
   }
   fill('#968d81',x,y+122,128,6);fill('#f8f2e6',x,y+115,128,7)
  }
  for(let i=0;i<45000;i++)fill('#130b030b',rand()*w,rand()*h,2,rand()*8)
 })
 texture.wrapS=texture.wrapT=T.RepeatWrapping
 return texture
}
function palms(){
 const tex=canvas(512,640,g=>{
  g.translate(255,147)
  g.fillStyle='#67492c';g.fillRect(-11,0,22,495)
  for(let i=0;i<85;i++){
   g.fillStyle=i%2?'#a48155':'#785439';g.fillRect(-12,i*6,19,5)
  }
  for(let i=0;i<21;i++){
   const length=104+Math.sin(i*39)*39+i*4.1
   g.save();g.rotate((i%2?1:-1)*(.17+.093*i))
   for(let k=0;k<72;k++){
    const t=k/72,x=t*t*length*.52,y=-t*length
    const a=Math.sin(Math.PI*t)*46
    g.strokeStyle=['#334322','#495629','#6b7330','#445627','#8f883c'][i%5];g.lineWidth=3
    for(const sign of [-1,1]){
     g.beginPath();g.moveTo(x,y);g.lineTo(x+sign*a*.68+t*a,y-a*.56+(k%4)*3);g.stroke()
    }
   }
   g.restore()
  }
 })
 return new T.MeshLambertMaterial({map:tex,side:T.DoubleSide,alphaTest:.44})
}
function sea(){
 return new T.ShaderMaterial({side:T.DoubleSide,uniforms:{time:{value:0}},
 vertexShader:`varying vec3 pos;
 void main(){pos=position-cameraPosition;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}`,
 fragmentShader:`varying vec3 pos;
 uniform float time;
 float noise(vec2 p){
  vec2 a=floor(p),b=fract(p);b=b*b*(3.-2.*b);
  vec4 r=fract(sin(mod(dot(a,vec2(17.7,13.1))+vec4(0.,17.7,13.1,30.8),6.28318))*1642.2);
  return mix(mix(r.x,r.y,b.x),mix(r.z,r.w,b.x),b.y);
 }
 void main(){
  vec2 p=pos.xz+(cameraPosition.xz+vec2(126000.,132000.));
  float t=time*.63;
  vec3 v=-pos; float d=length(v);v/=d;
  float crest=noise(p*vec2(.88,2.8)+vec2(t,-t))+.56*noise(p*vec2(1.2,3.7)-t);
  float a=sin(p.x*.64+p.y*1.4+t+crest)*.16;
  vec3 n=normalize(vec3(.2*crest-.16,1.,a+(.76-crest)*.39));
  float f=pow(1.-abs(dot(v,n)),4.);
  vec3 col=mix(vec3(.012,.145,.179),vec3(.114,.297,.464),f);
  col+=pow(max(0.,dot(reflect(-v,n),normalize(vec3(.46,.39,.81)))),110.)*1.75;
  col+=smoothstep(1.38,1.56,crest)*.49;
  gl_FragColor=vec4(mix(col,vec3(.63,.73,.82),smoothstep(185.,570.,d)),1.);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
 }`})
}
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
  rails.push([x,.92,z,0,-angle,0,.3,.16,4.4],[x,.155,z,0,-angle,0,.44,.31,4.4])
  for(const offset of [-1.5,-.5,.5,1.5])pillars.push([x+dz*offset,.56,z-dx*offset,0,0,0,.11,.64,.11])
  if(s%24===12){
   lamps.push([x,.55,z,0,0,0,.35,1.1,.35],[x,3.1,z,0,0,0,.095,5.1,.095],[x,5.48,z,0,-angle,0,1.55,.09,.11])
   for(const side of [-.67,.67])bulbs.push([x+side*dx,5.71,z+side*dz,0,0,0,.22,.29,.22])
  }
  if(s%36===0)for(const rot of [0,Math.PI/2])palms.push([x+dx*1.4,5.6,z+dz*1.4,0,rot,0,8,11.2,1])
 }
 instances(scene,box,stone,rails,false)
 instances(scene,box,stone,pillars,false)
 instances(scene,box,trim,lamps,false)
 instances(scene,new T.SphereGeometry(1,8,6),whiteBulb,bulbs,false)
 instances(scene,materials.plane,materials.palm,palms,false)
 // Harbour sailboats, with separate hulls, decks and cloth panels.
 const boats=[]
 for(const [x,z,angle,scale] of [[-126661,-132592,.52,1.4],[-126715,-132607,-1.2,.82],[-126703,-132460,.27,.51],[-126754,-132678,.22,1.42],[-126067,-131142,.1,1.1],[-125987,-131124,-.67,.61],[-126112,-131186,.3,.87]]){
  const boat=new T.Group();scene.add(boat);boats.push(boat)
  boat.position.set(x,0,z);boat.rotation.y=angle;boat.scale.setScalar(scale)
  mesh(boat,new T.SphereGeometry(1,16,6),dark,0,.54,0).scale.set(7,.91,1.97)
  mesh(boat,box,wood,0,1.23,0).scale.set(9,.32,2.72)
  mesh(boat,box,trim,0,8,0).scale.set(.12,15,.12)
  for(const side of [-1,1]){
   const geo=new T.BufferGeometry()
   geo.setAttribute('position',new T.Float32BufferAttribute([.25*side,2,0,6.1*side,2.2,.17,.25*side,side>0?15:12,0],3))
   geo.computeVertexNormals();mesh(boat,geo,chalk)
  }
 }
 // Low breakwater at the edge of the Qaitbay peninsula.
 const rocks=[]
 for(let j=0;j<145;j++){
  const x=-126729+Math.sin(j*37)*4+j*.61,z=-132420+Math.cos(j*23)*4-j*.15
  rocks.push([x,.12,z,j*.2,j*.65,j*.34,1.6,1.34,1.82,new T.Color(j%3===0?0x999389:0xc1ad94)])
 }
 instances(scene,new T.DodecahedronGeometry(1),new T.MeshStandardMaterial(),rocks)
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

function landmarks(scene){
 const stone=new T.MeshStandardMaterial({color:0xd4b282})
 const top=new T.MeshStandardMaterial({color:0x655844})
 const box=new T.BoxGeometry()
 const fort=new T.Group();scene.add(fort);fort.position.set(-126583,0,-132492);fort.rotation.y=-.37
 function wall(x,y,z,w,h,d,mat=stone){
  mesh(fort,box,mat,x,y,z).scale.set(w,h,d)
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
 function quad(a,b,c,d,tint,w=1,h=1){
  const n=pos.length/3
  add(...a,0,0,tint);add(...b,w,0,tint);add(...c,w,h,tint);add(...d,0,h,tint)
  indices.push(n,n+1,n+2,n,n+2,n+3)
 }
 function polygon(pts,y,tint){
  const n=pos.length/3
  const ring=pts.map(([x,z])=>new T.Vector2(x,z))
  for(const tri of T.ShapeUtils.triangulateShape(ring,[]))indices.push(...tri.map(i=>n+i))
  for(const [x,z] of pts)add(x,y,z,0,0,tint)
 }
 function finish(root,material,shadows=false){
  if(!indices.length)return
  const g=new T.BufferGeometry()
  for(const [name,data,count] of [['position',pos,3],['uv',uv,2],['color',colors,3]])g.setAttribute(name,new T.Float32BufferAttribute(data,count))
  g.setIndex(indices);g.computeVertexNormals()
  const m=mesh(root,g,material);m.castShadow=shadows;m.receiveShadow=true
 }
 return {quad,polygon,finish}
}
const white=new T.Color(0xf4efdc),sand=new T.Color(0xb9a482),grass=new T.Color(0x82914d)
const tones=[0xd3bda3,0xd8c7b7,0xeadbc6,0xdec5a1,0xb5aba0,0xf4e3c8,0xf4f0ec,0xccac9b].map(c=>new T.Color(c))
function buildTile(features,materials){
 const group=new T.Group(),roads=batch(),walls=batch(),flat=batch(),water=batch()
 const trees=[],blocks=[]
 for(const {kind,pts,attr,left,top,right,bottom} of features){
  if(kind===3){water.polygon(pts,-.086,white);continue}
  if(kind===4){flat.polygon(pts,-.105,grass);continue}
  const seed=Math.floor(Math.abs(left*11+top*29))
  if(kind===2){
   if(Math.hypot(left+126583,top+132492)<36||Math.hypot(left+1059,top+191)<26)continue
   const h=attr||(Math.min(right-left,bottom-top)<6?4.2:6+(seed%11)*3.15)
   const color=tones[seed%tones.length]
   for(let i=0,j=pts.length-1;i<pts.length;j=i++){
    const [x,z]=pts[j],[u,v]=pts[i]
    walls.quad([x,-.13,z],[u,-.13,v],[u,h,v],[x,h,z],color,Math.hypot(u-x,v-z)/19,h/18.9)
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
   if(width<6)continue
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
    const [tx,,tz]=at(l,-width/2-1.2,0)
    blocks.push([tx,4.1,tz,0,0,0,.108,8.2,.108])
    blocks.push([tx-b,8.1,tz+a,0,-Math.atan2(a,b),0,2.3,.14,.24])
    if(seed%3===0||z< -129000){
     const [px,,pz]=at(l,width/2+1.9,0)
     for(const tilt of [0,Math.PI/2])trees.push([px,5.2,pz,0,tilt,0,7.6,10.4,1])
    }
   }
  }
 }
 roads.finish(group,materials.road)
 flat.finish(group,materials.flat)
 walls.finish(group,materials.wall,true)
 water.finish(group,materials.water)
 instances(group,materials.box,materials.steel,blocks,false)
 instances(group,materials.plane,materials.palm,trees,false)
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
 const deck=batch(),lines=batch()
 let prev
 for(let i=0;i<atlas.points.length;i++){
  const [x,z]=atlas.points[i],s=atlas.metres[i]
  const a=atlas.at(s-3),b=atlas.at(s+3),angle=Math.atan2(b.x-a.x,a.z-b.z)
  const w=s>21500&&s<215300?8.1:s<2000||s>223110?3.5:4.9
  const side=d=>[x+Math.cos(angle)*d,.004,z+Math.sin(angle)*d]
  const sides=[side(-w),side(w)]
  if(prev){
   const length=s-atlas.metres[i-1]
   deck.quad(...prev,sides[1],sides[0],white,w/3,length/6)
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
  g.position.set(p.x,0,p.z);g.rotation.y=-p.yaw;scene.add(g)
  mesh(g,new T.PlaneGeometry(10.5,3.3),board,0,8,0)
  for(const x of [-8,8])mesh(g,new T.BoxGeometry(.22,9,.22),metal,x,4.5,0)
  mesh(g,new T.BoxGeometry(16,.3,.27),metal,0,7.8,-.23)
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
 for(const k of [-1,1])mesh(scene,new T.BoxGeometry(.105,3.3,.105),metal,end.position.x+k*2*Math.cos(marker.yaw),1.65,end.position.z+k*2*Math.sin(marker.yaw))
 return {deck,show(t){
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
export function egypt(scene,[sky,asphalt,normal],atlas){
 sky.mapping=T.EquirectangularReflectionMapping
 scene.environment=sky;scene.environmentIntensity=.61
 scene.background=sky;scene.backgroundIntensity=.62
 scene.fog=new T.FogExp2(0xd4dee6,.00365)
 const sun=new T.DirectionalLight(0xffe4c1,3.2)
 sun.castShadow=true;sun.shadow.mapSize.set(2048,2048)
 Object.assign(sun.shadow.camera,{left:-43,right:43,top:43,bottom:-43,near:1,far:280})
 sun.shadow.normalBias=.02;sun.shadow.bias=-.00026
 scene.add(sun,sun.target,new T.HemisphereLight(0xe6f6ff,0xaf9573,1.52))
 const map=asphalt.clone(),bump=normal.clone()
 map.colorSpace=T.SRGBColorSpace
 for(const t of [map,bump]){t.wrapS=t.wrapT=T.RepeatWrapping;t.anisotropy=8}
 const common={vertexColors:true,side:T.DoubleSide}
 const materials={
  road:new T.MeshStandardMaterial({...common,map,normalMap:bump,normalScale:new T.Vector2(.29,.29),roughness:.87,color:0xb5b3b0}),
  wall:new T.MeshLambertMaterial({...common,map:masonry()}),
  flat:new T.MeshLambertMaterial(common),water:sea(),palm:palms(),
  steel:new T.MeshStandardMaterial({color:0x676566}),box:new T.BoxGeometry(),plane:new T.PlaneGeometry()
 }
 const base=asphalt.clone();base.colorSpace=T.SRGBColorSpace
 base.wrapS=base.wrapT=T.RepeatWrapping;base.repeat.set(288,288)
 const ground=mesh(scene,new T.PlaneGeometry(2600,2600),new T.MeshStandardMaterial({map:base,color:0xe8ceb0,roughness:.94}))
 const animate=promenade(scene,atlas,materials)
 ground.rotation.x=-Math.PI/2;ground.receiveShadow=true
 const gps=guidance(scene,atlas)
 gps.deck.finish(scene,materials.road)
 landmarks(scene)
 const fleet=new T.Group();scene.add(fleet)
 let updateCars
 const chunks=new Map()
 let last
 return (p,time,c)=>{
  const i=grid(p.x),j=grid(p.z)
  if(last!==i+','+j){
   last=i+','+j
   for(const [k,g] of chunks){
    if(Math.abs(g.userData.x-i)<=2&&Math.abs(g.userData.z-j)<=2)continue
    scene.remove(g)
    for(const m of g.children){
     if(m.isInstancedMesh)m.dispose()
     else m.geometry.dispose()
    }
    chunks.delete(k)
   }
   for(let x=i-2;x<=i+2;x++)for(let z=j-2;z<=j+2;z++){
    const k=x+','+z
    if(chunks.has(k))continue
    const tile=buildTile(atlas.tile(x,z),materials)
    tile.userData={x,z};scene.add(tile);chunks.set(k,tile)
   }
  }
  ground.material.color.setHex(c.trip.guide.s>24000&&c.trip.guide.s<197000&&c.trip.guide.d<3000?0xffd299:0xd1c4b6)
  ground.position.set(Math.floor(p.x/650)*650,-.175,Math.floor(p.z/650)*650)
  animate(time)
  materials.water.uniforms.time.value=time
  sun.position.set(p.x+64,124,p.z+52);sun.target.position.copy(p)
  const driver=c.trip.driver
  fleet.visible=!!driver
  if(driver){
   updateCars??=commuters(fleet,false)
   updateCars(driver,driver.traffic,atlas)
  }
  gps.show(c.trip)
 }
}
