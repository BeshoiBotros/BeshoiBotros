import test from 'node:test'
import assert from 'node:assert/strict'
import {reset,specs,step} from '../src/physics.js'
import {dragInput,driverPad} from '../src/driver.js'

const dt=1/120
function run(c,n,u){
 for(let i=0;i<n;i++)step(c,u,dt)
}

test('a drag can hold partial steering independently of throttle and brake',()=>{
 const straight=dragInput(4,-70,100)
 assert.equal(straight.steer,0)
 assert.ok(straight.gas>.5&&straight.gas<.8)
 const right=dragInput(45,-70,100)
 assert.ok(right.steer>.3&&right.steer<.5)
 assert.equal(right.gas,straight.gas)
 assert.equal(right.brake,0)
 assert.deepEqual(dragInput(-120,150,100),{steer:-1,gas:0,brake:1})
 assert.equal(dragInput(-30,12,100).brake,0)
})
test('lighter traffic leaves staggered openings and keeps cars in all three mirrors',()=>{
 const cars=reset({},specs[3],0,'highway').traffic.vehicles
 assert.equal(cars.length,33)
 assert.equal(new Set(cars.map(c=>c.id)).size,cars.length)
 for(const lane of [0,1,2])assert.ok(cars.some(c=>c.lane===lane&&c.z>0&&c.z<45))
 const ahead=cars.filter(c=>c.z<0&&c.z>=-80)
 assert.equal(ahead.length,3)
 assert.ok(ahead.some(d=>d.lane===1))
})
for(const s of specs.slice(3)){
 test(s.model+' develops tyre forces progressively and settles after steering release',()=>{
  const c=reset({},s,0,'yard')
  c.vz=-20
  run(c,1,{steer:.65})
  const tyre=c.tyres[0]
  assert.ok(tyre.deflection>0&&tyre.deflection<Math.tan(tyre.slip))
  const first=c.roll
  run(c,88,{steer:.65})
  assert.ok(c.roll>first&&c.roll>.02&&c.roll<.06)
  run(c,1,{})
  assert.ok(c.roll>.02)
  run(c,210,{})
  assert.ok(Math.abs(c.roll)<.0001&&Math.abs(c.rollRate)<.001)
 })
 test(s.model+' quarter stick at 200 km/h allows a progressive motorway correction',()=>{
  const c=reset({},s,0,'highway')
  c.traffic.vehicles=[]
  c.vz=-200/3.6
  run(c,130,{steer:.25})
  assert.ok(c.lat/9.81>.24&&c.lat/9.81<.43)
  assert.ok(c.x>1&&c.x<1.45)
  assert.ok(!c.esc&&Math.abs(c.slip)<.055)
 })
 test(s.model+' light pedal pressure is progressive, with brake dive and recovery',()=>{
  const runs=[.17,.35,.5,1].map(brake=>{
   const c=reset({},s,0,'yard')
   c.vz=-100/3.6
   run(c,72,{brake})
   return c
  })
  for(let i=1;i<runs.length;i++){
   assert.ok(runs[i].pitch<runs[i-1].pitch)
   assert.ok(runs[i].speed<runs[i-1].speed)
  }
  assert.ok(!runs[0].abs&&runs[3].abs)
  assert.ok(-runs[0].load<2.6&&-runs[3].load>10)
  // Compare the damped recovery at the same time after the stop,
  // regardless of the different braking distances.
  const hard=runs[3]
  for(let i=0;i<300&&hard.speed;i++)step(hard,{brake:1},dt)
  assert.equal(hard.speed,0)
  assert.ok(hard.pitch<-.02)
  run(hard,120,{brake:1})
  assert.ok(Math.abs(hard.pitch)<.0001&&Math.abs(hard.pitchRate)<.001)
  reset(runs[0],s,0,'yard')
  assert.equal(runs[0].pitchRate,0)
  assert.ok(runs[0].tyres.every(t=>t.deflection===0))
 })
}

test('a single drag releases on cancel, blur reset or lost pointer capture',()=>{
 const canvas=new EventTarget(),pad={style:{setProperty(){}}}
 let enabled=false
 canvas.setPointerCapture=id=>assert.equal(id,1)
 const controls=driverPad(canvas,pad,()=>enabled)
 function input(type,pointerId=1,clientX=150,clientY=150){
  canvas.dispatchEvent(Object.assign(new Event(type),{button:0,pointerId,clientX,clientY}))
 }
 input('pointerdown')
 assert.equal(controls.read(),null)
 enabled=true
 globalThis.innerWidth=800;globalThis.innerHeight=500
 try{
  for(const end of ['pointercancel','lostpointercapture','pointerup','pause']){
   input('pointerdown')
   input('pointermove',1,178,81)
   input('pointermove',2,32,170)
   input('pointerup',2)
   assert.ok(!pad.hidden&&controls.read().steer>0&&controls.read().gas>.5)
   if(end==='pause')controls.clear()
   else input(end)
   assert.equal(controls.read(),null)
   assert.ok(pad.hidden)
  }
 }finally{
  delete globalThis.innerWidth;delete globalThis.innerHeight
 }
})
