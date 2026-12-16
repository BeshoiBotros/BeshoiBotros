import test from 'node:test'
import assert from 'node:assert/strict'
import {reset,specs,step} from '../src/physics.js'
import {shiftGear} from '../src/vehicles.js'

const dt=1/120
function rolling(spec,speed,gear=3){
 const c=reset({mode:'off'},spec,0,'yard')
 c.gear=gear
 c.vz=-speed/3.6
 step(c,{},dt)
 return c
}

for(const s of specs){
 test(s.name+' direct selection raises revs and adds engine braking with both pedals released',()=>{
  const a=rolling(s,75),b=rolling(s,75)
  shiftGear(a,2)
  for(let i=0;i<240;i++){
   step(a,{},dt);step(b,{},dt)
   assert.ok(a.manual&&a.gear===2)
   assert.equal(a.brake+a.hand,0)
   assert.ok(!a.abs&&!a.esc&&!a.tc)
  }
  assert.ok(a.rpm>b.rpm*1.35)
  assert.ok(a.speed<b.speed-.25)
 })
 test(s.name+' manual mode holds second through the limiter until automatic is restored',()=>{
  const c=rolling(s,75)
  shiftGear(c,2)
  for(let i=0;i<360;i++){
   step(c,{gas:1},dt)
   assert.equal(c.gear,2)
   assert.ok(c.rpm<c.spec.redline+81)
  }
  assert.ok(c.rpm>s.redline*.95)
  shiftGear(c,'toggle')
  for(let i=0;i<80;i++)step(c,{gas:1},dt)
  assert.ok(!c.manual&&c.gear>=3)
 })
 test(s.name+' a refused downshift is not queued for later',()=>{
  const c=rolling(s,110)
  shiftGear(c,'toggle')
  shiftGear(c,'down')
  step(c,{},dt)
  assert.ok(c.gearWarning>0&&c.gearLimit>80&&c.gearLimit<105)
  assert.equal(c.gear,3)
  for(let i=0;i<130;i++)step(c,{brake:1},dt)
  assert.equal(c.gear,3)
  assert.ok(c.speed*3.6<c.gearLimit)
  shiftGear(c,'down')
  step(c,{},dt)
  assert.equal(c.gear,2)
  assert.equal(c.gearWarning,0)
 })
}
for(const [model,speed,steering,power,counter] of [['G82',65,80,72,60],['F90',60,90,120,0]]){
 test(model+' completes a second-gear power drift with no aids, brake or handbrake',()=>{
  const c=rolling(specs.find(s=>s.model===model),speed)
  shiftGear(c,2)
  let peak=0
  for(let i=0;i<600;i++){
   const turn=i-40
   const steer=turn<0?0:turn<steering?1:turn<steering+counter?-1:0
   step(c,{gas:i>=90&&i<90+power,steer},dt)
   peak=Math.max(peak,Math.abs(c.slip))
   assert.ok(c.gear===2&&c.mode==='off'&&!c.brake&&!c.hand&&!c.crash)
  }
  assert.ok(peak>.25&&peak<.6)
  assert.ok(c.points>100&&Math.abs(c.slip)<.04)
  assert.ok(Math.abs(c.yaw-Math.PI/2)<.3)
 })
}
test('sequential input survives a shift in progress, respects bounds and clears on reset',()=>{
 const c=reset({},specs[3],0,'yard')
 shiftGear(c,'up')
 step(c,{},dt)
 shiftGear(c,'up')
 for(let i=0;i<20;i++)step(c,{},dt)
 assert.equal(c.gear,3)
 shiftGear(c,8)
 for(let i=0;i<30;i++)step(c,{},dt)
 shiftGear(c,'up')
 step(c,{},dt)
 assert.equal(c.gear,8)
 shiftGear(c,2)
 reset(c,c.spec,0,'yard')
 step(c,{},dt)
 assert.ok(c.gear===1&&c.manual)
 shiftGear(c,'down')
 step(c,{},dt)
 assert.equal(c.gear,1)
 step(c,{brake:1},dt)
 shiftGear(c,2)
 step(c,{brake:1},dt)
 assert.equal(c.gear,-1)
 assert.equal(c.requestedGear,0)
})
test('a spinning rear axle can prevent a shift even below the road speed limit',()=>{
 const c=rolling(specs[3],65)
 for(const t of c.tyres)if(!t.front)t.spin*=1.6
 shiftGear(c,2)
 step(c,{},dt)
 assert.ok(c.gearWarning>0&&c.gearLimit===0)
 assert.equal(c.gear,3)
 assert.ok(!c.manual)
})
test('selecting the current gear directly holds it even when the automatic would shift',()=>{
 const c=rolling(specs[3],65,2)
 shiftGear(c,2)
 step(c,{},dt)
 assert.ok(c.manual&&c.gear===2&&c.shift===0)
 for(let i=0;i<300;i++)step(c,{gas:1},dt)
 assert.equal(c.gear,2)
})
