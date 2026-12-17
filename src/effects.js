import * as T from 'three'
import {V,canvas,mesh} from './car.js'
import {locate} from './road.js'
export class AudioBus{
 enabled=true
 play(){
  if(!this.enabled||!window.AudioContext)return
  if(this.ctx){this.ctx.resume();return}
  const a=this.ctx=new AudioContext()
  this.master=a.createGain();this.master.connect(a.destination)
  const gain=()=>{const g=a.createGain();g.gain.value=0;g.connect(this.master);return g}
  this.engine=gain();this.squeal=gain();this.air=gain();this.road=gain()
  this.blower=gain()
  this.rotor=a.createOscillator();this.rotor.connect(this.blower);this.rotor.start()
  this.horn=gain()
  for(const frequency of [405,510]){
   const tone=a.createOscillator()
   tone.frequency.value=frequency;tone.type='triangle';tone.connect(this.horn);tone.start()
  }
  // One waveform spans two crank revolutions. The cylinder count sets
  // the main firing order, with additional bank pulses on the V8.
  this.intake=a.createBiquadFilter()
  this.intake.type='lowpass';this.intake.Q.value=.6;this.intake.connect(this.engine)
  this.voices=[6,8].map(cylinders=>{
   const wave=new Float32Array(65),v8=cylinders===8
   wave[1]=.035;wave[2]=v8?.39:.09;wave[3]=v8?.14:.23;wave[4]=v8?.48:.08
   for(let i=1;i*cylinders<wave.length;i++){
    const amp=Math.pow(i,-1.32)
    wave[i*cylinders]=amp
    wave[i*cylinders-1]=amp*.13
    wave[i*cylinders+1]=amp*.09
   }
   const osc=a.createOscillator(),level=a.createGain()
   osc.setPeriodicWave(a.createPeriodicWave(new Float32Array(wave.length),wave))
   level.gain.value=0;osc.connect(level);level.connect(this.intake);osc.start()
   return {osc,level,cylinders}
  })
  let b=a.createBuffer(1,a.sampleRate*2,a.sampleRate),d=b.getChannelData(0)
  for(let i=0;i<d.length;i++)d[i]=Math.random()*2-1
  const n=a.createBufferSource();n.buffer=b;n.loop=true;n.start()
  const filter=(f,q,g)=>{const t=a.createBiquadFilter();t.type='bandpass';t.frequency.value=f;t.Q.value=q;n.connect(t);t.connect(g);return t}
  this.tyre=filter(1050,8,this.squeal);filter(520,.78,this.air);this.pavement=filter(138,1.7,this.road)
 }
 update(c,gas,driving,inside=false){
  if(!this.ctx)return
  let t=this.ctx.currentTime
  const set=(param,value)=>param.setTargetAtTime(value,t,.038)
  set(this.master.gain,this.enabled&&driving?.55:0)
  set(this.rotor.frequency,c.rpm*.158)
  set(this.blower.gain,c.spec.model==='SRT'?gas*.054*Math.min(1,c.rpm/4200):0)
  set(this.horn.gain,c.traffic?.horn>0?.37:0)
  const revs=c.rpm/c.spec.redline
  const load=gas*(1-.58*Math.sin(Math.PI*c.shift/.108))
  for(const {osc,level,cylinders} of this.voices){
   set(osc.frequency,c.rpm/120)
   set(level.gain,cylinders===c.spec.cylinders?1:0)
  }
  set(this.intake.frequency,(inside?.62:1)*(410+revs*810+load*1340))
  set(this.engine.gain,.12+.15*revs+load*.39)
  set(this.pavement.frequency,96+Math.min(290,c.speed*4.2))
  set(this.road.gain,Math.min(1,c.speed/30)*(c.map==='city'?.23:.16))
  set(this.tyre.frequency,860+Math.sin(t*27)*36+Math.abs(c.slip)*230)
  const scrub=Math.max(...c.tyres.map(t=>Math.abs(t.slip)))
  set(this.squeal.gain,c.speed>5?Math.min(.48,Math.max(0,scrub-.048)*1.23+c.slide*.14):0)
  set(this.air.gain,(inside?.000047:.000077)*c.speed**2+c.crash*.52)
 }
}
export function skidEffects(scene){
 const smokeMap=canvas(96,96,g=>{
  let r=g.createRadialGradient(48,48,0,48,48,47)
  r.addColorStop(0,'#eeeaeaee');r.addColorStop(.44,'#edeef581');r.addColorStop(1,'#efefef00')
  g.fillStyle=r;g.fillRect(0,0,96,96)
 })
 const particles=Array.from({length:56},()=>{
  const s=new T.Sprite(new T.SpriteMaterial({map:smokeMap,transparent:true,depthWrite:false}))
  s.visible=false;scene.add(s);return s
 })
 const buf=new Float32Array(18*1250),geo=new T.BufferGeometry()
 geo.setAttribute('position',new T.BufferAttribute(buf,3).setUsage(T.DynamicDrawUsage))
 const marks=mesh(scene,geo,new T.MeshBasicMaterial({color:0x14121b,side:T.DoubleSide,transparent:true,opacity:.57,depthWrite:false}))
 marks.frustumCulled=false
 let head=0,index=0,last=null
 return (c,dt,clear=false)=>{
  if(clear){
   particles.forEach(s=>s.visible=false);buf.fill(0);geo.attributes.position.needsUpdate=true;last=null;return
  }
  particles.forEach(s=>{
   if(!s.visible)return
   s.material.opacity-=dt*.37;s.position.y+=dt*.82;s.position.x+=dt*.66;s.scale.addScalar(dt*2.23)
   if(s.material.opacity<=0)s.visible=false
  })
  if(c.speed<4||c.slide<.18){last=null;return}
  const sin=Math.sin(c.yaw),cos=Math.cos(c.yaw)
  const wheel=t=>{
   const x=c.x+cos*t-sin*c.spec.wheelbase*.5,z=c.z+sin*t+cos*c.spec.wheelbase*.5
   return V(x,(c.map==='coast'?locate(x,z,c.index).y:0)+.03,z)
  }
  const half=c.spec.track[1]/2
  const curr=[-half-.12,-half+.12,half-.12,half+.12].map(wheel)
  if(last&&last[0].distanceTo(curr[0])<.22)return
  for(let j of [0,2]){
   if(last){
    const pts=[last[j],last[j+1],curr[j],curr[j],last[j+1],curr[j+1]]
    pts.forEach((p,i)=>p.toArray(buf,head*18+i*3));head=(head+1)%1250;geo.attributes.position.needsUpdate=true
   }
   const s=particles[index++%particles.length];s.visible=true;s.position.copy(curr[j]);s.position.y+=.21
   s.material.opacity=(c.map==='city'?.32:.46)*c.slide+.07;s.scale.setScalar(.85+Math.random()*.75)
  }
  last=curr
 }
}
