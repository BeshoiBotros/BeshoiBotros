import * as T from 'three'
import {Reflector} from 'three/addons/objects/Reflector.js'
import {V,mesh,canvas} from './car.js'
import {blocks,GRID,HALF_ROAD,LIMIT,pads} from './maps.js'

const basic=(color,map=null)=>new T.MeshBasicMaterial({color,map})
const PI=Math.PI
function randomStream(seed){
 return ()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296)
}

// Each collection of repeated objects uses one draw call per material.
function kit(scene){
 const buckets=new Map(),box=new T.BoxGeometry(),plane=new T.PlaneGeometry()
 const solids=basic(0xffffff)
 function add(geo,material,x,y,z,w,h,d,yaw,color=0xffffff){
  if(!buckets.has(material))buckets.set(material,{geo,list:[]})
  buckets.get(material).list.push([x,y,z,w,h,d,yaw,color])
 }
 const block=(color,x,y,z,w,h,d,a=0)=>add(box,solids,x,y,z,w,h,d,a,color)
 const tower=(material,x,y,z,w,h,d,a=0)=>add(box,material,x,y,z,w,h,d,a)
 const sign=(material,x,y,z,w,h,a=0)=>add(plane,material,x,y,z,w,h,1,a)
 function finish(){
  const o=new T.Object3D()
  for(const [m,{geo,list}] of buckets){
   const group=new T.InstancedMesh(geo,m,list.length)
   list.forEach(([x,y,z,w,h,d,a,col],i)=>{
    o.position.set(x,y,z);o.scale.set(w,h,d);o.rotation.set(0,a,0);o.updateMatrix()
    group.setMatrixAt(i,o.matrix)
    if(m===solids)group.setColorAt(i,new T.Color(col))
   })
   scene.add(group)
  }
 }
 return {block,tower,sign,finish}
}

function facade(rng,style){
 const tex=canvas(512,1024,(g,w,h)=>{
  g.fillStyle=['#202b42','#1f2336','#21344a','#272538'][style];g.fillRect(0,0,w,h)
  const sx=[32,24,42,32][style],sy=[38,53,45,56][style]
  for(let y=0;y<h;y+=sy){
   const lit=rng()>.67
   g.fillStyle='#0a1221';g.fillRect(0,y,w,sy*.83)
   for(let x=0;x<w;x+=sx){
    const on=rng()<(lit?.77:.27)
    const c=on?['#ffdea2','#b3e7f9','#a8ceff','#ffe9bf'][(style+Math.floor(rng()*2))%4]:'#5082b8'
    const size=sy*(.48+.28*rng())
    g.globalAlpha=on?.32+.65*rng():.04+.22*rng()
    g.fillStyle=c;g.fillRect(x+2,y+4,sx-4,size)
    g.fillStyle='#10111f'
    if(rng()>.35)g.fillRect(x+2,y+4+size*rng(),sx-4,2)
    if(rng()>.3)g.fillRect(x+sx*.62,y+4,1.5,size)
    g.fillRect(x+6,y+size*.81,sx*.35,size*.19)
    g.globalAlpha=1
   }
   g.fillStyle='#485165';g.fillRect(0,y+sy-2,w,1)
  }
  for(let j=0;j<w;j+=sx*4){g.fillStyle='#0b1222';g.fillRect(j,0,5,h)}
  const tint=g.createLinearGradient(0,0,0,h)
  tint.addColorStop(0,'#61899b15');tint.addColorStop(.62,'#1413263a');tint.addColorStop(1,'#050e1aaa')
  g.fillStyle=tint;g.fillRect(0,0,w,h)
 })
 return basic(0xffffff,tex)
}
function storefront(rng,label,accent){
 const tex=canvas(1024,320,(g,w,h)=>{
  g.fillStyle='#0d111f';g.fillRect(0,0,w,h)
  const shade=g.createLinearGradient(0,0,0,h);shade.addColorStop(0,'#070918');shade.addColorStop(.42,accent);shade.addColorStop(.57,'#d1deed');shade.addColorStop(1,'#262338')
  for(let x=12;x<1015;x+=123){
   g.fillStyle=shade;g.globalAlpha=.6+rng()*.4;g.fillRect(x,108,116,205)
   g.fillStyle='#151532';g.fillRect(x+4,148,102,7)
   g.fillStyle='#131c2c99';g.fillRect(x+3,155,113,149)
   for(let j=0;j<4;j++){
    g.fillStyle='#181622';g.fillRect(x+8,185+26*j,98,5)
    for(let k=0;k<10;k++){
     g.fillStyle=k%3?'#ffe5b992':accent;g.fillRect(x+8+k*10,174+j*26,6,11)
    }
   }
   for(let i=0;i<7;i++){
    const a=12+rng()*56;g.fillStyle=rng()<.4?'#241a30cd':'#121426a0'
    g.fillRect(x+rng()*87,304-a,9+rng()*21,a)
   }
   g.fillStyle='#dddfee68';g.fillRect(x+7,108,3,201)
   g.fillStyle='#fdf1c4';g.fillRect(x+21,122,59,5)
  }
  g.globalAlpha=1;g.fillStyle=accent;g.shadowBlur=24;g.shadowColor=accent
  g.fillRect(0,88,w,7);g.fillRect(0,3,w,4)
  g.font='bold 58px sans-serif';g.textAlign='center';g.fillText(label,512,67)
 })
 return basic(0xffffff,tex)
}
function marquee(label,accent){
 return basic(0xffffff,canvas(128,768,(g,w,h)=>{
  g.fillStyle='#0d1121';g.fillRect(0,0,w,h);g.strokeStyle=accent;g.lineWidth=6
  g.shadowBlur=17;g.shadowColor=accent;g.strokeRect(5,5,w-10,h-10)
  g.fillStyle=accent;g.textAlign='center';g.textBaseline='middle';g.font='bold 86px sans-serif'
  for(let j=0;j<label.length;j++)g.fillText(label[j],64,78+j*612/(label.length-1))
 }))
}
function skyline(scene,rng){
 const tex=canvas(1024,512,(g,w,h)=>{
  const grad=g.createLinearGradient(0,0,0,h)
  ;['#537dce','#75a9fe','#464b8e','#131935','#080921'].forEach((c,i)=>grad.addColorStop(i/4,c))
  g.fillStyle=grad;g.fillRect(0,0,w,h)
  for(let x=0;x<w;x+=22){
   let y=55+rng()*143
   g.fillStyle='#101829';g.fillRect(x,y,21,300-y)
   g.fillStyle=['#1be8ff','#a09dff','#ff389e','#ffdc92'][Math.floor(x/22)%4]
   g.fillRect(x,y,2,269-y)
   for(let j=y+3;j<260;j+=7)for(let i=3;i<20;i+=5){
    if(rng()<.3)g.fillRect(x+i,j,3,3)
   }
   g.fillStyle=rng()>.5?'#ff48ac':'#50eaff';g.fillRect(x,220+rng()*22,19,7)
  }
 })
 tex.mapping=T.EquirectangularReflectionMapping
 scene.environment=tex;scene.environmentIntensity=2.1
 scene.background=new T.Color(0x30426c);scene.fog=new T.FogExp2(0x30426c,.0052)
 scene.add(new T.HemisphereLight(0xcddfff,0x594d77,1.5))
 const fill=new T.DirectionalLight(0xe1eaff,1.98),pink=new T.DirectionalLight(0xff377d,2.1),blue=new T.DirectionalLight(0x00bfff,2.12)
 fill.position.set(1,4,-2);pink.position.set(2,.4,1);blue.position.set(-3,.84,-.3)
 scene.add(fill,pink,blue)
}
function wetRoad(scene,asphalt,normal,soft){
 // Project a second view into a rough wet surface. Sample neighbouring depths
 // along the vertical axis for long, broken streaks beneath street lights.
 const shader=Reflector.ReflectorShader
 const mirror=new Reflector(new T.PlaneGeometry(720,720),{
  textureWidth:soft?384:800,textureHeight:soft?216:450,multisample:0,
  shader:{...shader,uniforms:{...shader.uniforms,road:{value:null},normalTex:{value:null},car:{value:new T.Vector4()}},
   vertexShader:'varying vec2 coord;\n'+shader.vertexShader.replace('vUv =','coord=position.xy; vUv ='),
   fragmentShader:`
    uniform sampler2D road,normalTex,tDiffuse;
    uniform vec4 car;
    varying vec4 vUv;
    varying vec2 coord;
    void main(){
     vec3 base=texture2D(road,coord*.153).rgb;
     vec2 n=texture2D(normalTex,coord*.196).rg-.5;
     float stain=texture2D(road,coord*.038).r;
     vec2 uv=vUv.xy/vUv.w+n*vec2(.045,.175);
     vec3 c=texture2D(tDiffuse,uv).rgb*.36;
     for(int j=1;j<4;j++){
      vec2 d=vec2(0.,.007*float(j));
      c+=(texture2D(tDiffuse,uv+d).rgb+texture2D(tDiffuse,uv-d).rgb)*.105;
     }
     float wet=clamp(.32+.85*stain-.95*base.r,.12,.54);
     vec3 color=base*vec3(.32,.38,.55)+c*wet;
     vec2 local=vec2(coord.x,-coord.y)-car.xy;
     float across=dot(local,vec2(-car.w,car.z));
     float along=dot(local,car.zw);
     float beam=1.-smoothstep(.3,1.,abs(abs(across)-.67)/(1.+max(0.,along)*.19));
     color+=vec3(.64,.83,1.)*(base.r+.031)*beam*smoothstep(2.,5.,along)*(1.-smoothstep(6.,26.,along));
     float rearLight=exp(-2.2*abs(abs(across)-.65)-.7*abs(along+2.8));
     color+=vec3(.56,.008,.016)*rearLight;
     gl_FragColor=vec4(color,1.);
     #include <tonemapping_fragment>
     #include <colorspace_fragment>
    }`}})
  // Reuse the wet-road reflection for the mirror passes.
  const reflect=mirror.onBeforeRender
  mirror.onBeforeRender=function(renderer,scene,camera,...rest){
   if(!camera.userData.mirror)reflect.call(this,renderer,scene,camera,...rest)
  }
  mirror.rotation.x=-PI/2;mirror.material.uniforms.road.value=asphalt
  mirror.material.uniforms.normalTex.value=normal
  scene.add(mirror)
  return mirror.material.uniforms.car.value
}
function boundary(block,radius,night){
 for(const s of [-1,1])for(const axis of [0,1]){
  const wall=(d,y,h,col)=>block(col,axis?0:s*d,y,axis?s*d:0,axis?2*radius:.5,h,axis?.5:2*radius)
  wall(radius+.25,.52,1.08,night?0x22293e:0x666667)
  wall(radius+.23,.84,.14,night?0xff4759:0xff991c)
 }
}
function lampTexture(){
 return canvas(128,128,(g,w,h)=>{
  const f=g.createRadialGradient(64,64,0,64,64,63)
  f.addColorStop(0,'#fff');f.addColorStop(.1,'#ffffffaa');f.addColorStop(.36,'#ffffff36');f.addColorStop(1,'#fff0')
  g.fillStyle=f;g.fillRect(0,0,w,h)
 })
}
function city(scene,asphalt,normal,soft){
 const rng=randomStream(5411),{block,tower,sign,finish}=kit(scene)
 skyline(scene,rng)
 const lamps=wetRoad(scene,asphalt,normal,soft)
 const facades=[0,1,2,3].map(i=>facade(rng,i))
 const lights=['#52ecff','#ff4989','#ffc675','#948bff','#e4fc76','#fd714c']
 const shops=['P U L S E','N O V A','CAFE   24','V E C T O R','A P E X','S T A T I O N'].map((t,i)=>storefront(rng,t,lights[i]))
 const boards=['HOTEL','NOVA','CAFE','METRO','APEX','ARCADE'].map((t,i)=>marquee(t,lights[i]))
 const lamp=lampTexture(),glows=lights.map(color=>new T.SpriteMaterial({map:lamp,color,blending:T.AdditiveBlending,transparent:true,depthWrite:false,opacity:.66}))
 const glowList=[]
 function glow(x,y,z,size,k){
  const sprite=new T.Sprite(glows[k]);sprite.position.set(x,y,z);sprite.scale.setScalar(size);scene.add(sprite);glowList.push(sprite)
 }
 const amber=0xedaf50
 const streetNames=['AURORA','LAKE','CENTRAL','NOVA','MARKET','METRO','HARBOR']
 const streetSigns=streetNames.map(name=>basic(0xffffff,canvas(512,112,g=>{
  g.fillStyle='#115553';g.fillRect(0,0,512,112)
  g.strokeStyle='#b3ffea';g.lineWidth=6;g.strokeRect(4,4,504,104)
  g.fillStyle='#efffff';g.font='bold 61px sans-serif';g.textAlign='center';g.fillText(name+' ST',256,77)
 })))
 for(const [bx,bz] of blocks){
  block(0x48536c,bx,.078,bz,GRID-2*HALF_ROAD,.16,GRID-2*HALF_ROAD)
  block(0x23293b,bx,.16,bz,75,.055,75)
  for(const sx of [-1,1])for(const sz of [-1,1]){
   const x=bx+sx*16.5,z=bz+sz*16.5,k=Math.floor(rng()*6)
   const h=17+Math.floor(rng()**1.55*91),w=26+5*rng(),d=25+6*rng()
   const material=facades[Math.floor(rng()*4)]
   block(0x191c31,x,3.57,z,32.8,7,32.8)
   tower(material,x,h/2+7,z,w,h,d)
   block(0x191e2b,x,h+7.45,z,w+.24,.85,d+.24)
   block(0x24283c,x,h+9,z,w*.76,3,d*.66)
   if(h>55){
    block(0x2b3048,x,h+14,z,.31,13,.31)
    block(0xff382d,x,h+20.61,z,.56,.54,.56)
   }
   block(lights[k],x,h+7,z,w+.44,.23,d+.44)
   if(rng()>.35)block(lights[k],x+sx*w*.5,h/2+7,z+sz*d*.5,.26,h,.26)
   sign(shops[k],x,3.55,z+sz*16.46,32,6.7,sz===1?0:PI)
   sign(shops[(k+1)%6],x+sx*16.46,3.55,z,32,6.7,sx*PI/2)
   const ax=x+sx*17.45,az=z+sz*12
   block(0x101526,ax,13.2,az,2.52,14,.53)
   for(const a of [0,PI])sign(boards[k],ax,13.2,az+Math.cos(a)*.29,2.49,13.94,a)
   // Cast metal street furniture and a pair of traffic signals.
   const px=bx+sx*37,pz=bz+sz*22
   block(0x313953,px,4.1,pz,.2,8,.2)
   block(0x65738a,px+sx*1.8,8.13,pz,3.81,.13,.2)
   block(0xffebbd,px+sx*3.51,8.02,pz,1.54,.16,.54)
   glow(px+sx*3.5,7.93,pz,4.65,2)
   glow(ax+sx*.25,10.6,az+sz*.5,7,k)
   const tx=bx+sx*36,tz=bz+sz*36
   if(sx===1){
    const name=streetSigns[Math.round(tz/GRID)+3]
    block(0x172736,tx+2,4.45,tz,4,.89,.1)
    sign(name,tx+2,4.45,tz+.065,3.95,.86)
    sign(name,tx+2,4.45,tz-.065,3.95,.86,PI)
   }
   block(0x303344,tx,2.65,tz,.225,5.3,.225)
   block(0x10111b,tx,4.92,tz,.7,1.84,.7)
   for(const dir of [-1,1]){
    block(0x42ffad,tx,4.38,tz+dir*.37,.39,.36,.09)
    block(0xff3b36,tx+dir*.37,5.47,tz,.09,.38,.38)
   }
  }
 }
 // Islands are separated by a continuous network of open intersections.
 for(let i=-3;i<=3;i++)for(let j=-3;j<3;j++)for(const horizontal of [false,true]){
  function paint(x,z,w,d,color=0xc6c7d1){
   const u=i*GRID+x,v=(j+.5)*GRID+z
   block(color,horizontal?v:u,.009,horizontal?u:v,horizontal?d:w,.013,horizontal?w:d)
  }
  for(const s of [-1,1]){
   paint(s*.15,0,.126,68,amber);paint(s*13.42,0,.17,75)
   for(let k=-4;k<=4;k++)paint(s*6.86,k*7.75,.16,3.46)
   for(let k=-9;k<=9;k++)paint(k*1.42,s*36,.72,3.31,0xa3a6b7)
   paint(s*6.9,s*33.4,13,.34)
  }
 }
 // Distant skyline beyond the outer avenues.
 for(let i=0;i<92;i++){
  const a=i/92*PI*2,r=425+75*rng(),h=60+rng()*162
  tower(facades[i%4],Math.sin(a)*r,h/2,Math.cos(a)*r,44,h,46)
 }
 boundary(block,LIMIT,true);finish()
 const head=new T.SpotLight(0xf1f7ff,255,44,.52,.68,1.35)
 const tail=new T.PointLight(0xff1233,3.9,4)
 scene.add(head,head.target,tail)
 return (p,time,c)=>{
  for(const sprite of glowList)sprite.visible=sprite.position.distanceToSquared(p)<10000
  const x=Math.sin(c.yaw),z=-Math.cos(c.yaw)
  lamps.set(p.x,p.z,x,z)
  head.position.set(p.x+x*2.2,.72,p.z+z*2.2);head.target.position.set(p.x+x*13,0,p.z+z*13)
  tail.position.set(p.x-x*2.88,.48,p.z-z*2.88)
  scene.environmentRotation.y=p.x*.012+p.z*.006
 }
}

// A continuous ring of ridged terrain behind the driver training facility.
function mountains(scene,rock){
 const count=520,rows=47,points=[],tints=[],uv=[],indices=[]
 const mix=(a,b,u)=>a+(b-a)*u
 function hash(x,z){
  const q=Math.sin(x*173.1+z*93.7)*37187
  return q-Math.floor(q)
 }
 function ridge(x,z){
  let a=Math.floor(x),b=Math.floor(z),u=x-a,v=z-b
  u=u*u*(3-2*u);v=v*v*(3-2*v)
  return 1-Math.abs(2*mix(mix(hash(a,b),hash(a+1,b),u),mix(hash(a,b+1),hash(a+1,b+1),u),v)-1)
 }
 for(let i=0;i<=count;i++)for(let j=0;j<=rows;j++){
  const a=i*2*PI/count,r=261+j*18
  const x=Math.sin(a)*r,z=Math.cos(a)*r
  const base=ridge(x*.0032,z*.0032)
  let relief=base*111+ridge(x*.0065,z*.0065)*53+ridge(x*.017,z*.017)*26+ridge(x*.053,z*.053)*12
  const y=-14+Math.min(1,j/18)*relief*(.62+.014*j)
  points.push(x,y,z)
  uv.push(i/count*84,j*.63)
  const high=Math.min(1,Math.max(0,(y+ridge(x*.045,z*.045)*18-108)/26))
  const light=.7+base*.44
  tints.push(light*(.17+high*.75),light*(.24+high*.71),light*(.33+high*.7))
  let k=i*(rows+1)+j
  if(i&&j)indices.push(k-rows-2,k-1,k,k,k-rows-1,k-rows-2)
 }
 const geo=new T.BufferGeometry()
 geo.setAttribute('position',new T.Float32BufferAttribute(points,3))
 geo.setAttribute('color',new T.Float32BufferAttribute(tints,3))
 geo.setAttribute('uv',new T.Float32BufferAttribute(uv,2));geo.setIndex(indices);geo.computeVertexNormals()
 const texture=rock.clone()
 texture.colorSpace=T.SRGBColorSpace;texture.wrapS=texture.wrapT=T.RepeatWrapping;texture.repeat.set(1,1)
 mesh(scene,geo,new T.MeshLambertMaterial({side:T.DoubleSide,vertexColors:true,map:texture}))
}
function yard(scene,sky,asphalt,normal,rock){
 const {block,sign,finish}=kit(scene),rng=randomStream(1618)
 scene.background=sky;scene.backgroundIntensity=.57
 scene.environment=sky;scene.environmentIntensity=.57
 scene.fog=new T.FogExp2(0xc5d9ee,.00165)
 const sun=new T.DirectionalLight(0xffebc6,3.5)
 sun.castShadow=true;sun.shadow.mapSize.set(2048,2048)
 Object.assign(sun.shadow.camera,{left:-36,right:36,top:36,bottom:-36,near:1,far:220})
 sun.shadow.normalBias=.014;sun.shadow.bias=-.00026
 scene.add(sun,sun.target,new T.HemisphereLight(0xe4efff,0xb59576,1.54))
 const road=asphalt.clone(),n=normal.clone()
 n.repeat.set(64,64);road.repeat.copy(n.repeat)
 const floor=mesh(scene,new T.PlaneGeometry(390,390),new T.MeshStandardMaterial({map:road,normalMap:n,normalScale:new T.Vector2(.4,.4),roughness:.77}))
 floor.rotation.x=-PI/2;floor.receiveShadow=true
 const lines=canvas(2048,2048,(g,w,h)=>{
  g.translate(w/2,h/2);g.scale(w/368,w/368)
  function circle(x,z,r,color,width){
   g.beginPath();g.arc(x,z,r,0,PI*2);g.strokeStyle=color;g.lineWidth=width;g.stroke()
  }
  for(const [x,z] of pads){
   for(let j=0;j<57;j++){
    const r=18+rng()*18,a=rng()*2.5,b=rng()*5
    for(const side of [-1,1]){
     g.beginPath();g.arc(x+a,z+b-2,r+side*.89,b,b+rng()*4)
     g.strokeStyle='#10101c47';g.lineWidth=.28;g.stroke()
    }
   }
   circle(x,z,14,'#ffc546',.42);circle(x,z,40,'#f3f4ef',.35)
   g.setLineDash([4,4]);circle(x,z,27,'#f4f4ef',.25);g.setLineDash([])
   g.fillStyle='#ffb922';g.font='italic bold 5px sans-serif';g.textAlign='center'
   g.fillText('0'+(pads.findIndex(p=>p[0]===x)+1),x,z+1.8)
  }
  for(const side of [-1,1]){
   g.fillStyle='#fdc448';g.fillRect(112*side,-147,.4,294)
   g.fillStyle='white';g.fillRect(147*side,-147,.5,294)
   for(let i=-140;i<141;i+=11)g.fillRect(129*side,i,.27,5)
  }
  for(let j=0;j<2;j++)for(let k=0;k<20;k++){
   g.fillStyle=(j+k)%2?'#12141c':'#efefee';g.fillRect(k-10,50+j,1,1)
  }
 })
 const markings=mesh(scene,new T.PlaneGeometry(368,368),new T.MeshBasicMaterial({map:lines,transparent:true,depthWrite:false}),0,.012,0)
 markings.rotation.x=-PI/2
 mountains(scene,rock)
 const banner=storefront(rng,'D R I F T   P A R K','#ffaa26')
 for(let i=-3;i<=3;i++){
  block(0x8a939d,i*55,6,-196,51,12,22)
  block(0x293244,i*55,5,-184.85,47,10,.35)
  block(0xff791c,i*55,11,-184.7,51,.88,.41)
  block(0x414c5e,i*55,12.4,-194.5,52,1.04,22)
  for(let j=-2;j<=2;j++){
   block(0x9ba5b3,i*55+j*11.3,5.33,-184.55,.6,10.57,.55)
   block(0x1c2e43,i*55+j*11.3,9,-184.4,.85,1.4,.31)
  }
  sign(banner,i*55,6,-184.3,31,9)
  for(const side of [-1,1]){
   block(0xb6b9bc,side*192,3,i*54,14,6,51)
   block(0x283849,side*186,6,i*54,8,.25,52)
   for(let j=-2;j<=2;j++)block(0xff6c18,side*184.7,3.1,i*54+j*9,.48,5.9,.48)
  }
 }
 for(const side of [-1,1])for(let j=-3;j<=3;j++){
  block(0x6b747d,j*55,11.5,side*185,.36,23,.36)
  block(0x29303f,j*55,23,side*185,7,2,.7)
  for(let k=-3;k<=3;k++)block(0xfff3ce,j*55+k,23,side*184.6,.83,1.3,.17)
 }
 const cones=[]
 for(const [x,z] of pads)for(let i=0;i<18;i++){
  const a=i*PI/9,px=x+Math.sin(a)*13.75,pz=z+Math.cos(a)*13.75
  cones.push([px,pz]);block(0x282a2c,px,.04,pz,.5,.08,.5)
 }
 for(const side of [-1,1])for(let z=-132;z<=132;z+=24)cones.push([129*side,z])
 for(const [geo,mat,y] of [[new T.CylinderGeometry(.038,.221,.7,12),new T.MeshLambertMaterial({color:0xff5307}),.38],[new T.CylinderGeometry(.098,.128,.108,12),basic(0xfffaf0),.474]]){
  const group=new T.InstancedMesh(geo,mat,cones.length)
  cones.forEach(([x,z],i)=>group.setMatrixAt(i,new T.Matrix4().makeTranslation(x,y,z)))
  group.castShadow=true;scene.add(group)
 }
 boundary(block,184,false);finish()
 return p=>{sun.target.position.copy(p);sun.position.copy(p).add(V(58,74,21))}
}
export function district(scene,id,[sky,asphalt,normal,rock],soft){
 sky.mapping=T.EquirectangularReflectionMapping
 asphalt.colorSpace=T.SRGBColorSpace
 for(const t of [asphalt,normal]){
  t.wrapS=t.wrapT=T.RepeatWrapping;t.anisotropy=4
 }
 return id==='city'?city(scene,asphalt,normal,soft):yard(scene,sky,asphalt,normal,rock)
}
