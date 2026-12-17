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
  this.noise=b
  const n=a.createBufferSource();n.buffer=b;n.loop=true;n.start()
  const filter=(f,q,g)=>{const t=a.createBiquadFilter();t.type='bandpass';t.frequency.value=f;t.Q.value=q;n.connect(t);t.connect(g);return t}
  this.tyre=filter(1050,8,this.squeal);filter(520,.78,this.air);this.pavement=filter(138,1.7,this.road)
 }
 update(c,gas,driving,inside=false){
  if(!this.ctx)return
  const a=this.ctx,t=a.currentTime
  if(driving&&c.damage.last&&this.lastHit!==c.damage.last){
   this.lastHit=c.damage.last
   const strength=Math.min(1,c.damage.last.change/20)
   // A low thump and shorter, brighter tearing noise from the same impact.
   for(const [hz,decay,volume] of [[135,.26,2.1],[1700,.16,.62]]){
    const noise=a.createBufferSource(),filter=a.createBiquadFilter(),gain=a.createGain()
    noise.buffer=this.noise;filter.type='bandpass';filter.frequency.value=hz
    gain.gain.setValueAtTime(volume*strength,t)
    gain.gain.exponentialRampToValueAtTime(.001,t+decay)
    noise.connect(filter);filter.connect(gain);gain.connect(this.master)
    noise.start(t);noise.stop(t+decay)
   }
  }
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
  set(this.engine.gain,c.damage.disabled?0:.12+.15*revs+load*.39)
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
 // A small pool of glass, plastic and hot metal chips. Their launch
 // velocity carries part of the pre-impact velocity into the debris.
 const chips=new T.InstancedMesh(new T.BoxGeometry(),new T.MeshBasicMaterial(),48)
 chips.frustumCulled=false;chips.count=0;scene.add(chips)
 const chip=new T.Object3D(),pieces=Array.from({length:48},()=>({p:V(),v:V(),life:0}))
 let head=0,index=0,last=null,previous=null
 function debris(c,dt){
  const hit=c.damage.last
  if(hit&&hit!==previous){
   previous=hit
   for(let i=0;i<Math.min(48,hit.change*2);i++){
    const f=pieces[i],hot=i%3===0
    f.life=.29+Math.random()*.58
    f.p.set(hit.x,c.y+.56,hit.z)
    f.v.set(c.vx*.31-hit.nx*3+Math.random()*9-4.5,Math.random()*5,c.vz*.31-hit.nz*3+Math.random()*9-4.5)
    f.color=hot?0xffb235:i%2?0x343945:0xc2d4e1
   }
  }
  chips.count=0
  for(const f of pieces){
   if(f.life<=0)continue
   f.life-=dt;f.v.y-=9.81*dt;f.p.addScaledVector(f.v,dt)
   if(f.p.y<c.y){f.life=0;continue}
   chip.position.copy(f.p);chip.scale.set(.023,.014,.095)
   chip.rotation.set(f.life*21,f.v.x,f.life*7);chip.updateMatrix()
   chips.setColorAt(chips.count,new T.Color(f.color))
   chips.setMatrixAt(chips.count++,chip.matrix)
  }
  if(chips.count){chips.instanceMatrix.needsUpdate=true;chips.instanceColor.needsUpdate=true}
 }
 return (c,dt,clear=false)=>{
  if(clear){
   chips.count=0;pieces.forEach(f=>f.life=0);previous=null
   particles.forEach(s=>s.visible=false);buf.fill(0);geo.attributes.position.needsUpdate=true;last=null;return
  }
  debris(c,dt)
  particles.forEach(s=>{
   if(!s.visible)return
   s.material.opacity-=dt*.37;s.position.y+=dt*.82;s.position.x+=dt*.66;s.scale.addScalar(dt*2.23)
   if(s.material.opacity<=0)s.visible=false
  })
  const sin=Math.sin(c.yaw),cos=Math.cos(c.yaw)
  if(c.damage.disabled&&c.damage.front[1]>.56){
   const s=particles[index++%particles.length]
   s.visible=true;s.position.set(c.x+sin*1.48,c.y+.88,c.z-cos*1.48)
   s.scale.setScalar(.47);s.material.opacity=.19
  }
  if(c.speed<4||c.slide<.18){last=null;return}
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
