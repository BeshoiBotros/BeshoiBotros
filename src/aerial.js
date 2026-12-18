import * as T from 'three'
import {canvas} from './geometry.js'

// A far-ground layer for direct flights beyond the narrow road extract.
// The cultivated plots, lanes and canals are illustrative. Actual atlas
// roads and water stay above this layer wherever coverage is available.
export function fields(){
 let seed=2026
 const random=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296)
 const map=canvas(1536,1536,(g,w,h)=>{
  g.fillStyle='#ac9362';g.fillRect(0,0,w,h)
  const tones=['#967949','#828947','#818351','#535f35','#9f874e','#6c733b','#878644','#b39568','#59673a','#a09a59','#6c7041','#4d6334']
  for(let y=0;y<h;y+=192)for(let x=0;x<w;x+=192){
   g.save();g.translate(x+96,y+96);g.rotate(random()<.5?0:Math.PI/2)
   for(let i=-96;i<94;){
    const width=Math.min(96-i,9+random()*36)
    for(let j=-96;j<95;){
     const height=Math.min(96-j,44+random()*83)
     g.fillStyle=tones[Math.floor(random()*tones.length)]
     g.fillRect(i,j,width-.6,height-.8)
     g.fillStyle='#141b101c'
     for(let u=i+1;u<i+width-1;u+=2.15)g.fillRect(u,j,.8,height-1)
     j+=height
    }
    i+=width
   }
   g.fillStyle='#453d2b';g.fillRect(-96,-96,192,2)
   for(let i=0;i<50;i++){
    const u=random()*192-96,v=-94+random()*3
    g.fillStyle='#27371e';g.fillRect(u,v,1+random()*3,2)
   }
   if(random()<.33){
    for(let k=0;k<85;k++){
     const x=random()*56-94,y=random()*39-85
     g.fillStyle='#30251e';g.fillRect(x+2,y+2,6,8)
     g.fillStyle=k%2?'#af987c':'#d1b597';g.fillRect(x,y,6,7)
    }
   }
   g.restore()
  }
  for(const [size,color] of [[22,'#bba079'],[15,'#525340'],[10,'#244e50']]){
   g.lineWidth=size;g.strokeStyle=color;g.beginPath()
   g.moveTo(860,0);g.bezierCurveTo(840,460,110,720,860,h);g.stroke()
  }
  const data=g.getImageData(0,0,w,h),px=data.data
  for(let i=0;i<px.length;i+=4){
   const shade=random()*29-14
   for(let k=0;k<3;k++)px[i+k]+=shade
  }
  g.putImageData(data,0,0)
 })
 map.wrapS=map.wrapT=T.RepeatWrapping
 map.repeat.set(1,1);map.anisotropy=4
 return map
}

// Hide the edge of the finite terrain in the same haze as the ground.
// Fade only the upper part so the HDR sky and sun stay visible above it.
export function haze(scene){
 const shell=new T.Mesh(new T.CylinderGeometry(2250,2250,1080,64,1,true),
  new T.ShaderMaterial({
   uniforms:{fogTint:{value:scene.fog.color}},side:T.BackSide,transparent:true,depthWrite:false,
   vertexShader:`varying float high;
    void main(){
     high=uv.y;
     vec4 eye=modelViewMatrix*vec4(position,1.);
     gl_Position=projectionMatrix*eye;
    }`,
   fragmentShader:`varying float high;
    uniform vec3 fogTint;
    void main(){
     gl_FragColor=vec4(fogTint,1.-smoothstep(.49,.84,high));
     #include <colorspace_fragment>
    }`
  }))
 scene.add(shell)
 return (p,active)=>{
  shell.visible=active
  if(active)shell.position.copy(p)
 }
}
