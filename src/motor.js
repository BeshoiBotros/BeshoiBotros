// Each WAV contains six equally long, crossfaded RPM loops. The two nearest
// anchors follow the actual shaft speed, retaining the exhaust formants.
const bands=[900,1500,2400,3600,5000,6600]
export function weights(rpm){
 const values=bands.map(()=>0)
 const i=bands.findIndex(n=>n>=rpm)
 if(i<=0)values[i===0?0:bands.length-1]=1
 else{
  const theta=Math.log(rpm/bands[i-1])/Math.log(bands[i]/bands[i-1])*Math.PI/2
  values[i-1]=Math.cos(theta);values[i]=Math.sin(theta)
 }
 return values
}
export function motor(a,destination,noise){
 const output=a.createBiquadFilter(),bass=a.createBiquadFilter()
 output.type='lowpass';output.Q.value=.48
 bass.type='lowshelf';bass.frequency.value=155
 output.connect(bass);bass.connect(destination)
 const layer=(source,into=output)=>{
  const g=a.createGain()
  g.gain.value=0;source.connect(g);g.connect(into);source.start()
  return g.gain
 }
 const air=a.createBufferSource(),vent=a.createBiquadFilter()
 air.buffer=noise;air.loop=true;vent.type='bandpass';vent.Q.value=1.75
 vent.connect(output)
 const hiss=layer(air,vent)
 const whine=[1,2.003,.5].map(ratio=>{
  const osc=a.createOscillator()
  return {ratio,osc,volume:layer(osc)}
 })
 const cache=new Map()
 let active,playing=[],lastGas=0,lastGear,boost=0,previous=0
 async function loadBank(key){
  if(!cache.has(key)){
   const file=key+'.wav'
   cache.set(key,fetch(window.apexFiles?.[file]??import.meta.env.BASE_URL+file)
    .then(r=>r.arrayBuffer()).then(bytes=>a.decodeAudioData(bytes)))
  }
  const buffer=await cache.get(key)
  if(active!==key)return
  playing=bands.map((rpm,i)=>{
   const source=a.createBufferSource(),level=a.createGain()
   source.buffer=buffer;source.loop=true
   source.loopStart=buffer.duration*i/bands.length
   source.loopEnd=buffer.duration*(i+1)/bands.length
   level.gain.value=0;source.connect(level);level.connect(output)
   source.start(0,source.loopStart)
   return {source,level,rpm}
  })
 }
 function transient(hz,seconds,amount){
  const source=a.createBufferSource(),filter=a.createBiquadFilter(),level=a.createGain()
  const t=a.currentTime
  source.buffer=noise;filter.type='bandpass';filter.Q.value=1.25
  filter.frequency.value=hz;filter.frequency.exponentialRampToValueAtTime(hz*.4,t+seconds)
  level.gain.value=amount;level.gain.exponentialRampToValueAtTime(.0001,t+seconds)
  source.connect(filter);filter.connect(level);level.connect(output)
  source.start(t);source.stop(t+seconds)
 }
 return (c,gas,inside,driving)=>{
  const key=c.spec.model??(c.spec.cylinders===8?'F90':'G82')
  const t=a.currentTime,dt=Math.min(.1,t-previous)
  const set=(p,v,tau=.026)=>p.setTargetAtTime(v,t,tau)
  previous=t
  if(key!==active){
   for(const {source} of playing)source.stop()
   playing=[];active=key;lastGear=c.gear;lastGas=boost=0
   if(key!=='X1')loadBank(key).catch(e=>{console.warn('Engine sample',e);cache.delete(key)})
  }
  const rpm=Math.max(620,c.rpm),mix=weights(rpm)
  const v8=key==='F90',supercharged=key==='SRT'
  const enabled=driving&&!c.damage.disabled
  const load=enabled?gas*(1-.74*Math.sin(Math.PI*Math.min(1,c.shift/.108))):0
  const rev=rpm/c.spec.redline
  boost+=(load*rev-boost)*(1-Math.exp(-dt/(supercharged?.048:.21)))
  const level=enabled?(.41+rev*.39+load*.86)*(inside?.8:1):0
  for(let i=0;i<playing.length;i++){
   const {source,level:gain,rpm:anchor}=playing[i]
   set(source.playbackRate,Math.max(.48,Math.min(2,rpm/anchor)),.016)
   set(gain.gain,level*mix[i])
  }
  set(output.frequency,(inside?.42:1)*(930+2300*rev+4900*load))
  set(bass.gain,(inside?4:1)+(supercharged?2:v8?1.4:0))
  set(vent.frequency,1350+boost*3500)
  set(hiss,enabled&&c.spec.aero?.073+.22*boost:enabled?boost*(supercharged?.042:.111):0)
  for(const {ratio,osc,volume} of whine){
   set(osc.frequency,rpm*(c.spec.aero?.079:supercharged?.157:.29)*ratio,.018)
   set(volume,enabled?(c.spec.aero?.026+boost*.045:supercharged?.099*boost**.8:.012*boost)*(ratio===1?1:ratio<1?.28:.33):0)
  }
  if(enabled&&rev>.38){
   if(lastGas>.42&&gas<=.42){
    if(!supercharged)transient(3350,.36,.24*boost)
    transient(185,.24,1.08*rev)
   }
   if(lastGear!==c.gear)transient(supercharged?115:175,.137,1.55*rev)
  }
  lastGas=gas;lastGear=c.gear
 }
}
