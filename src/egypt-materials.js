import * as T from 'three'
import {canvas} from './geometry.js'

export async function egyptAssets(loader,file){
 const names={facades:'egypt-blocks.jpg',trees:'egypt-trees.webp',city:'egypt-horizon.webp',
  sand:'sandy_gravel.jpg',tiles:'concrete_pavement_02.jpg',grass:'grass_ground.jpg',stone:'large_sandstone_blocks.jpg'}
 const result={}
 await Promise.all(Object.entries(names).map(async ([key,url])=>{
  const texture=await loader.loadAsync(file(url))
  texture.colorSpace=T.SRGBColorSpace;texture.anisotropy=8
  texture.wrapS=texture.wrapT=T.RepeatWrapping
  result[key]=texture
 }))
 return result
}

// The same photographic stone material works on the round towers, parapets
// and stair steps. Sample in world metres so a long wall never stretches it.
export function masonry(map){
 const mat=new T.MeshStandardMaterial({map,color:0xffe6bd,roughness:.86})
 mat.onBeforeCompile=shader=>{
  shader.vertexShader=shader.vertexShader.replace('#include <uv_vertex>',`
   #include <uv_vertex>
   vec3 w=(modelMatrix*vec4(position,1.)).xyz;
   vec3 n=normalize(mat3(modelMatrix)*normal);
   vec3 a=abs(n);
   vMapUv=(a.y>.72?w.xz:a.x>a.z?w.zy:w.xy)*.25;
  `)
  shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',`
   #include <map_fragment>
   diffuseColor.rgb=pow(diffuseColor.rgb,vec3(.73))*vec3(1.33,1.24,1.08);
  `)
 }
 return mat
}

function normalTexture(){
 // Sum periodic wave trains in a small normal map. The shader advects three
 // different scales, including a short diagonal capillary wave.
 const n=256,b=new Uint8Array(n*n*4)
 for(let y=0;y<n;y++)for(let x=0;x<n;x++){
  let dx=0,dy=0
  for(let k=1;k<=18;k++){
   const a=(k*7%13)-6,c=(k*k*3%23)+1
   const d=Math.sin(2*Math.PI*(x*a+y*c)/n+k)*.046/Math.sqrt(k)
   dx+=a*d;dy+=c*d
  }
  const i=(n*y+x)*4
  b[i]=128+Math.tanh(dx)*122;b[i+1]=128+Math.tanh(dy)*122;b[i+2]=255;b[i+3]=255
 }
 const tex=new T.DataTexture(b,n,n)
 tex.wrapS=tex.wrapT=T.RepeatWrapping;tex.magFilter=T.LinearFilter
 tex.minFilter=T.LinearMipmapLinearFilter;tex.generateMipmaps=true;tex.needsUpdate=true
 return tex
}
export function sea(sky){
 return new T.ShaderMaterial({side:T.DoubleSide,uniforms:{time:{value:0},waves:{value:normalTexture()},hdr:{value:sky}},
 vertexShader:`varying vec3 pos; varying float depth;
 void main(){
  pos=position+(modelMatrix[3].xyz-cameraPosition);
  vec4 viewPos=modelViewMatrix*vec4(position,1.);
  depth=-viewPos.z;gl_Position=projectionMatrix*viewPos;
 }`,
 fragmentShader:`varying vec3 pos; varying float depth;
 uniform sampler2D waves;
 uniform sampler2D hdr;
 uniform float time;
 vec2 ripple(vec2 p){return texture2D(waves,p).rg-.5;}
 void main(){
  vec2 p=pos.xz+mod(cameraPosition.xz,4096.);
  vec3 v=normalize(-pos);float d=length(pos);
  float t=time;
  vec2 slopes=ripple(p/32.+t*vec2(.008,.011))*.66;
  slopes+=ripple(p.yx*vec2(.125,.0625)+t*vec2(.017,-.03)).yx*.4;
  slopes+=ripple(p*vec2(.25,.5)+t*vec2(-.052,.06))*.19;
  vec3 n=normalize(vec3(slopes.x,1.,slopes.y));
  vec3 r=reflect(-v,n);
  float fresnel=pow(1.-clamp(dot(v,n),0.,1.),4.);
  vec2 uv=vec2(fract((atan(r.z,r.x)+2.34)*.15915494+.5),.501+asin(abs(r.y))*.3183099);
  vec3 refl=min(texture2D(hdr,uv).rgb,vec3(4.))*.53;
  vec3 water=mix(vec3(.006,.064,.088),vec3(.013,.224,.243),clamp(.54+slopes.y-v.y*.7,0.,1.));
  vec3 sun=normalize(vec3(-.057,.101,-1.));
  float spec=max(0.,dot(sun,r));
  vec3 c=mix(water,refl*vec3(.52,.78,1.),.11+.49*fresnel);
  c+=vec3(1.,.78,.47)*(pow(spec,2600.)*12.+pow(spec,125.)*.52);
  c+=smoothstep(.365,.46,slopes.y)*.44;
  float air=smoothstep(25.,285.,cameraPosition.y);
  float fog=1.-exp(-pow(max(0.,depth)*.00134,2.));
  gl_FragColor=vec4(mix(c,vec3(.60,.65,.72),smoothstep(220.,590.,d)*(1.-air)),1.);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  gl_FragColor.rgb=mix(gl_FragColor.rgb,vec3(.855,.812,.765),air*fog);
 }`})
}

// The distant backdrop follows the camera, outside the playable blocks.
// Alexandria leaves the north side open to the Mediterranean.
export function horizon(scene,assets){
 const group=new T.Group();scene.add(group)
 const panels=[]
 const m=new T.MeshBasicMaterial({map:assets.city,alphaTest:.42,side:T.DoubleSide,fog:false})
 m.onBeforeCompile=s=>{
  s.fragmentShader=s.fragmentShader.replace('#include <map_fragment>',`
   #include <map_fragment>
   diffuseColor.rgb=mix(diffuseColor.rgb,vec3(.61,.62,.65),.54);
  `)
 }
 for(let i=0;i<12;i++){
  const a=i*Math.PI/6,g=new T.PlaneGeometry(518,176)
  const uv=g.attributes.uv
  for(let k=0;k<4;k++)uv.setX(k,.015+(i%2?1-uv.getX(k):uv.getX(k))*.791)
  const panel=new T.Mesh(g,m)
  panel.position.set(Math.sin(a)*928,60+Math.sin(i*5)*18,Math.cos(a)*928)
  panel.rotation.y=a;group.add(panel);panels.push(panel)
 }
 const hills=new T.PlaneGeometry(2400,2400,128,128).rotateX(-Math.PI/2)
 const v=hills.attributes.position
 for(let i=0;i<v.count;i++){
  const x=v.getX(i),z=v.getZ(i),r=Math.hypot(x,z)
  const h=24+14*Math.cos(x*.019+Math.sin(z*.012))+11*Math.sin(z*.023)+4*Math.sin(x*.057+z*.064)+3*Math.sin(z*.165)
  v.setY(i,-6+Math.min(1,Math.max(0,(r-325)/290))*h)
 }
 hills.computeVertexNormals()
 const map=assets.sand.clone();map.repeat.set(90,90)
 const ridge=new T.Mesh(hills,new T.MeshLambertMaterial({map,color:0xe5b881}))
 group.add(ridge)
 return (p,desert)=>{
  group.visible=p.y<120
  group.position.set(p.x,0,p.z);ridge.visible=desert
  for(const panel of panels)panel.visible=!desert&&(p.z> -119000||panel.position.z>130)
 }
}
export function treeMaterial(map,shadow=false){
 // Each instance carries a species in its blue channel and has its own
 // height. Turn about the trunk towards the eye, including in mirrors.
 const mat=new T.MeshBasicMaterial({map,alphaTest:shadow?.035:.45,side:T.DoubleSide,
  color:shadow?0x131824:0xd7d6d3,transparent:shadow,opacity:shadow?.34:1,depthWrite:!shadow})
 mat.customProgramCacheKey=()=>shadow?'tree-shadow':'tree'
 mat.onBeforeCompile=s=>{
  s.vertexShader=s.vertexShader.replace('#include <uv_vertex>',`
   #include <uv_vertex>
   float k=instanceColor.b;
   vec2 range=k<.25?vec2(.007,.291):k<.75?vec2(.291,.731):vec2(.731,.994);
   vMapUv.x=mix(range.x,range.y,uv.x);
  `).replace('#include <color_vertex>',`
   #include <color_vertex>
   vColor.rgb=vec3(instanceColor.r);
  `)
  if(!shadow)s.vertexShader=s.vertexShader.replace('#include <project_vertex>',`
   vec4 center=modelViewMatrix*instanceMatrix[3];
   vec4 mvPosition=center+vec4(position.x*instanceMatrix[0].x,position.y*instanceMatrix[1].y,0.,0.);
   gl_Position=projectionMatrix*mvPosition;
  `)
 }
 return mat
}
export function contactMaterial(){
 const map=canvas(64,64,g=>{
  const shade=g.createRadialGradient(32,32,1,32,32,32)
  shade.addColorStop(0,'#100e0bcd');shade.addColorStop(.45,'#17130f67');shade.addColorStop(1,'#19151100')
  g.fillStyle=shade;g.fillRect(0,0,64,64)
 })
 return new T.MeshBasicMaterial({map,transparent:true,depthWrite:false})
}
