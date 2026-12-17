import * as T from 'three'
import {V,mesh,mat,canvas,strip} from './car.js'
import {N,ds,wrap,point,track,height} from './road.js'
let seed=941
const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
const lerp=(a,b,t)=>a+(b-a)*t
function noise(x,z){
 const f=(i,j)=>{let n=Math.sin(i*47.32+j*129.87)*42738.45;return n-Math.floor(n)}
 let i=Math.floor(x),j=Math.floor(z)
 return lerp(lerp(f(i,j),f(i+1,j),x-i),lerp(f(i,j+1),f(i+1,j+1),x-i),z-j)
}
function hills(x,z){
 return noise(x*.007,z*.007)*79+noise(x*.021,z*.021)*23+noise(x*.075,z*.075)*7+noise(x*.217,z*.217)*2
}
export function trees(){
 const tex=canvas(512,1024,(g,w,h)=>{
  g.translate(256,h)
  g.fillStyle='#30251e';g.beginPath();g.moveTo(-11,0);g.lineTo(0,-1010);g.lineTo(11,0);g.fill()
  for(let i=0;i<200;i++){
   let y=-145-i*4.27,dir=i%2?1:-1,len=(.45+rand()*.55)*(235-i*1.04),dy=len*(rand()*.49-.22)
   g.strokeStyle='#2b2319';g.lineWidth=3;g.beginPath();g.moveTo(0,y);g.lineTo(dir*len,y+dy);g.stroke()
   let tint=rand()*.6+.12+i*.001
   for(let j=0;j<42;j++){
    const t=j/42,x=len*t*dir,py=y+t*dy,twig=(1.3-t)*35*rand()
    for(let k=0;k<13;k++){
     let s=rand(),lit=(tint+.3*s)*(.61+.39*rand())
     g.fillStyle='rgb('+[78*lit,92*lit,48*lit].join(',')+')'
     g.fillRect(x+dir*s*twig+(rand()-.5)*14,py-twig*s+(rand()-.5)*24,rand()*8+1,rand()*14+2)
    }
   }
  }
 })
 return new T.MeshLambertMaterial({map:tex,alphaTest:.46,side:T.DoubleSide})
}
export function instances(scene,geo,material,poses,shadows=true){
 if(!poses.length)return
 const obj=new T.InstancedMesh(geo,material,poses.length),dummy=new T.Object3D()
 poses.forEach(([x,y,z,ax,ay,az,sx,sy,sz,tint],i)=>{
  dummy.position.set(x,y,z);dummy.rotation.set(ax,ay,az,'YXZ');dummy.scale.set(sx,sy,sz)
  dummy.updateMatrix();obj.setMatrixAt(i,dummy.matrix)
  if(tint)obj.setColorAt(i,tint)
 })
 obj.castShadow=shadows;obj.receiveShadow=true;scene.add(obj)
 return obj
}
function landscape(scene,rock,ground,soft){
 // Distance field keeps the terrain flush with both shoulders.
 const n=240,size=1440,cell=size/n,ox=-900,oz=-800
 const dist=new Float32Array((n+1)**2).fill(110)
 for(const p of track){
  let u=Math.round((p.x-ox)/cell),v=Math.round((p.z-oz)/cell)
  for(let j=v-27;j<=v+27;j++)for(let i=u-27;i<=u+27;i++){
   const k=i+j*(n+1)
   dist[k]=Math.min(dist[k],Math.hypot(ox+i*cell-p.x,oz+j*cell-p.z))
  }
 }
 const terrain=new T.PlaneGeometry(size,size,n,n).rotateX(-Math.PI/2).translate(ox+size/2,0,oz+size/2)
 const pos=terrain.attributes.position,colors=[],plants=[],stones=[]
 for(let k=0;k<pos.count;k++){
  const x=pos.getX(k),z=pos.getZ(k),d=dist[k],ridge=hills(x,z),edge=Math.min(1,Math.max(0,(d-12)/72))
  const mix=Math.max(0,Math.min(1,(x+55+Math.sin(z*.018)*29+(ridge-52)*.44)/97))
  const coast=mix>.48
  const y=height(x,z)-1.12+lerp(ridge*1.25-6,-104,mix)*edge+Math.max(0,d-65)*.31*(1-2*mix)
  pos.setY(k,y)
  const shade=rand()*.17+.52+noise(.09*x,.09*z)*.51
  colors.push(shade,shade,shade*.92)
  if(d>12&&d<103&&y>1){
   if(rand()<.26&&(!coast||rand()<.027)&&!(x>0&&z>-120&&z<40)){
    const h=(7+rand()*16)*(coast?.47:1)
    const tint=new T.Color().setScalar(rand()*.64+.47)
    for(let j=0;j<2;j++)plants.push([x,y+h*.45-1,z,0,j*Math.PI/2+rand()*.38,0,h*(.47+rand()*.17),h,1,tint])
   }
   if(rand()<.48&&d<48&&!(x>0&&z>-130&&z<40)){
    let r=coast?.65+rand()*1.32:2+rand()*Math.min(10,(d-8)*.65)
    stones.push([x,y-.4,z,rand(),rand()*6,rand(),r,r*(.5+rand()),r,new T.Color().setScalar(rand()*.4+.39)])
   }
  }
 }
 terrain.setAttribute('color',new T.Float32BufferAttribute(colors,3));terrain.computeVertexNormals()
 ground.repeat.set(125,125)
 const land=mesh(scene,terrain,new T.MeshLambertMaterial({map:ground,vertexColors:true}));land.receiveShadow=true
 const rockGeo=new T.DodecahedronGeometry(1,0)
 rock.repeat.set(3,2)
 // Spatial batches let the camera and shadow frusta reject entire hillsides.
 const patches=[]
 function partition(geo,material,poses){
  const cells=new Map()
  for(const pose of poses){
   const key=Math.floor(pose[0]/105)+':'+Math.floor(pose[2]/105)
   if(!cells.has(key))cells.set(key,[])
   cells.get(key).push(pose)
  }
  for(const list of cells.values()){
   const group=instances(scene,geo,material,list)
   group.computeBoundingSphere()
   patches.push(group)
  }
 }
 partition(rockGeo,new T.MeshLambertMaterial({map:rock,flatShading:true}),stones)
 partition(new T.PlaneGeometry(),trees(),plants)
 scene.userData.patches=patches
 // Layered headlands around the bay
 for(let ring=0;ring<3;ring++){
  let rows=[]
  for(let j=0;j<=500;j++){
   const a=j/500*Math.PI*2,r=770+ring*390
   const x=Math.sin(a)*r,z=-Math.cos(a)*r,low=Math.max(0,Math.cos(a-.64))
   let h=(ring*65+12+hills(x*.26,z*.26)*2.98)*(1-.86*low**4)
   rows.push([0,.22,.49,.72,.91,1].map(k=>[x*(1+k*.19)-174,k*(h+noise(x*.03,k*7)*34)-14,z*(1+k*.19)-70]))
  }
  strip(scene,rows,new T.MeshLambertMaterial({color:[0x514858,0x665c70,0x928294][ring],side:T.DoubleSide,flatShading:true}))
 }
}
function coastalRoad(scene,asphalt,normal){
 const ribbon=(from,to,h,m,repeat=1,start=0,count=N)=>{
  const rows=Array.from({length:count+1},(_,i)=>[from,to].map(x=>point(start+i,typeof x==='function'?x(i):x,h).toArray()))
  const road=strip(scene,rows,m),uv=[]
  for(let i=0;i<=count;i++)uv.push(0,i/count*repeat,1,i/count*repeat)
  road.geometry.setAttribute('uv',new T.Float32BufferAttribute(uv,2));road.receiveShadow=true;return road
 }
 const roadMat=mat(0x999aa3,.04,.69,{map:asphalt,normalMap:normal,normalScale:new T.Vector2(.36,.36)})
 normal.repeat.x=asphalt.repeat.x=3
 ribbon(-8.95,8.95,0,roadMat,Math.round(N*ds/6))
 const yellow=mat(0xffb631,0,.73),white=mat(0xf7f4e9,0,.79),shoulder=mat(0x665d50,0,1,{map:asphalt})
 const steel=mat(0x999799,.48,.37),rubber=mat(0x272327,0,1,{transparent:true,opacity:.24,depthWrite:false})
 const posts=[],markers=[],signs=[],poles=[],wires=[]
 for(const side of [-1,1]){
  ribbon(side*.08,side*.204,.009,yellow)
  ribbon(side*6.49,side*6.655,.012,white)
  ribbon(side*7.16,side*10.45,-.019,shoulder,Math.round(N/2))
  const row=[]
  for(let i=0;i<=N;i++){
    const p=track[wrap(i)],yaw=-p.yaw
    row.push([[-.03,.395],[-.13,.438],[-.135,.487],[-.03,.548],[-.132,.616],[-.127,.681],[-.03,.717],[.06,.717]].map(([o,y])=>point(i,(8.59+o)*side,y).toArray()))
    if(i%2===0){
     posts.push([...point(i,8.65*side,.325).toArray(),0,yaw,0,.125,.84,.16])
     if(i%6===0)markers.push([...point(i,8.52*side,.743).toArray(),0,yaw,0,.125,.092,.055])
    }
    const turn=track[wrap(i+4)].yaw-track[wrap(i-4)].yaw
    if(i%7===0&&Math.sin(turn)*side<-.255){
     posts.push([...point(i,8.8*side,.83).toArray(),0,yaw,0,.092,1.82,.095])
     signs.push([...point(i,8.8*side,1.72).toArray(),0,yaw-side*.35,0,-side*1.06,1.29,1])
    }
    if(side<0&&i%24===10){
     const loc=point(i,-9.37)
     poles.push([loc.x,loc.y+4,loc.z,0,yaw,0,.18,9,.18],[loc.x,loc.y+7.85,loc.z,0,yaw,0,2.98,.135,.138])
     for(let j=0;j<3;j++){
      const a=point(i,-10.55+1.15*j,7.94),b=point(wrap(i+24)<10?10:i+24,-10.55+1.15*j,7.94)
      for(let k=0;k<10;k++)for(let t of [k/10,(k+1)/10])wires.push(...a.clone().lerp(b,t).add(V(0,-4*t*(1-t)*1.19,0)).toArray())
     }
    }
  }
  const rail=strip(scene,row,steel);rail.castShadow=rail.receiveShadow=true
  for(let j=0;j<28;j++){
   const start=Math.floor(rand()*N),count=14+Math.floor(rand()*26),shift=rand()*2,phase=rand()*5
   for(const t of [-.82,.82]){
    const x=i=>side*(1.9+shift+1.84*Math.sin(phase+i*.087))+t
    ribbon(x,i=>x(i)+.198,.017,rubber,1,start,count)
   }
  }
 }
 const cube=new T.BoxGeometry()
 instances(scene,cube,steel,posts)
 instances(scene,cube,new T.MeshBasicMaterial({color:0xff7c21}),markers,false)
 instances(scene,cube,mat(0x594331,0,.88),poles)
 let wg=new T.BufferGeometry();wg.setAttribute('position',new T.Float32BufferAttribute(wires,3))
 scene.add(new T.LineSegments(wg,new T.LineBasicMaterial({color:0x26232a,transparent:true,opacity:.78})))
 const chevron=canvas(256,320,g=>{
  g.fillStyle='#ffb91b';g.fillRect(0,0,256,320);g.fillStyle='#121116'
  g.beginPath();g.moveTo(12,6);g.lineTo(130,6);g.lineTo(246,160);g.lineTo(130,314);g.lineTo(12,314);g.lineTo(125,160);g.fill()
 })
 // Avoid negative scales on batched geometry.
 for(const p of signs)if(p[6]<0){p[6]*=-1;p[4]+=Math.PI}
 instances(scene,new T.PlaneGeometry(),mat(0xffffff,0,.68,{map:chevron}),signs)
}
export const sun=V(.495,.119,-.86).normalize()
export function world(scene,[sky,asphalt,normal,rock,ground],soft){
 for(const t of [asphalt,normal,rock,ground]){
  t.wrapS=t.wrapT=T.RepeatWrapping;t.anisotropy=4
  if(t!==normal)t.colorSpace=T.SRGBColorSpace
 }
 scene.fog=new T.FogExp2(0xffd7ba,.00134)
 sky.mapping=T.EquirectangularReflectionMapping
 // Downsample the sky for specular IBL and add a dark land horizon.
 const data=new Float32Array(512*256*4),pixels=sky.image.data
 for(let y=0;y<256;y++)for(let x=0;x<512;x++){
  let idx=(y*512+x)*4,src=4*(4*y*2048+4*x)
  let h=128-noise(x*.064,1)*13-noise(x*.4,4)*6
  if(x>195&&x<356)h=129+rand()*2
  for(let i=0;i<3;i++){
   let c=T.DataUtils.fromHalfFloat(pixels[src+i])
   if(y>=h)c=(y>141?(.062+rand()*.017):.009+rand()*.018)
   if(y>135&&y<139)c=.42
   data[idx+i]=c
  }
  data[idx+3]=1
 }
 const env=new T.DataTexture(data,512,256,T.RGBAFormat,T.FloatType)
 env.mapping=T.EquirectangularReflectionMapping;env.flipY=true;env.needsUpdate=true
 scene.environment=env;scene.environmentIntensity=.71
 const skyMaterial=new T.ShaderMaterial({side:T.BackSide,depthWrite:false,uniforms:{sky:{value:sky},sun:{value:sun}},vertexShader:`
 varying vec3 d;
 void main(){d=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`,fragmentShader:`
 uniform sampler2D sky;uniform vec3 sun;varying vec3 d;
 void main(){
 vec3 v=normalize(d);float theta=atan(v.x,-v.z);
 vec2 uv=vec2(fract(.613+(theta-.523)/6.283),.526+(asin(v.y)-.12)*.315);
 vec3 s=texture2D(sky,uv).rgb;
 float glow=max(0.,dot(v,sun));
 s*=mix(vec3(.79,.45,.32),vec3(.14,.26,.42),smoothstep(.08,.37,v.y));s+=vec3(1.35,.52,.12)*pow(glow,27.)+vec3(6.,1.7,.42)*pow(glow,375.)+vec3(25.)*smoothstep(.99978,.99987,glow);
 gl_FragColor=vec4(mix(vec3(1.65,1.1,.82),s,smoothstep(-.075,.039,v.y)),1.);
 #include <tonemapping_fragment>
 #include <colorspace_fragment>
 }`})
 const dome=mesh(scene,new T.SphereGeometry(2800,48,32),skyMaterial)
 const sea=mesh(scene,new T.PlaneGeometry(6200,6200),new T.ShaderMaterial({uniforms:{time:{value:0},sun:{value:sun}},vertexShader:`
 varying vec3 p;void main(){ p=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);}`,fragmentShader:`
 varying vec3 p;uniform float time;uniform vec3 sun;
 float hash(vec2 a){return fract(sin(dot(a,vec2(35.75,47.9)))*7951.29);}
 void main(){
 vec3 v=normalize(p-cameraPosition);vec2 q=p.xz*vec2(.42,2.9);
 float n=hash(floor(q+time*.34))*.6+hash(floor(q*.27-time*.15))*.4;
 float t=dot(reflect(v,normalize(vec3(.12*(n-.5),1.,.42*(n-.5)))),sun);
 vec3 c=mix(vec3(.035,.17,.21),vec3(.54,.54,.56),pow(1.+v.y,4.))+n*.059;
 c=mix(c,vec3(1.61,1.08,.83),smoothstep(180.,1470.,length(p-cameraPosition)));
 c+=vec3(1.,.65,.29)*pow(max(0.,t),110.)*(.68+pow(n,4.)*10.);
 gl_FragColor=vec4(c,1.);
 #include <tonemapping_fragment>
 #include <colorspace_fragment>
 }`}))
 sea.rotation.x=-Math.PI/2
 scene.add(new T.HemisphereLight(0xfff7fa,0x9e8279,1.03))
 const key=new T.DirectionalLight(0xffd29a,3.25)
 key.castShadow=true;key.shadow.mapSize.set(2048,2048)
 Object.assign(key.shadow.camera,{left:-25,right:25,top:25,bottom:-25,near:1,far:156})
 key.shadow.bias=-.00025;key.shadow.normalBias=.018;key.shadow.radius=2
 scene.add(key,key.target)
 coastalRoad(scene,asphalt,normal)
 landscape(scene,rock,ground,soft)
 return (p,time)=>{
  for(const obj of scene.userData.patches){
   const sphere=obj.boundingSphere
   obj.visible=sphere.center.distanceTo(p)-sphere.radius<(soft?235:500)
  }
  key.target.position.copy(p);key.position.copy(p).addScaledVector(sun,79);dome.position.copy(p);sea.material.uniforms.time.value=time}
}
