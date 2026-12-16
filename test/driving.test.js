import test from 'node:test'
import assert from 'node:assert/strict'
import {reset,step,specs,angle} from '../src/physics.js'
import {track,wrap} from '../src/road.js'

const dt=1/120
for(const spec of specs){
 test(spec.name+' completes a closed lap using steering and pedals',()=>{
  const c=reset({},spec)
  for(let i=0;i<240/dt&&!c.laps;i++){
   const target=track[wrap(c.index+7)]
   const error=angle(Math.atan2(target.x-c.x,c.z-target.z)-c.yaw)
   const steer=Math.max(-1,Math.min(1,2.2*error-.12*c.omega))
   step(c,{steer,gas:c.speed<15,brake:c.speed>17},dt)
   assert.ok(Math.abs(c.dist)<1)
   assert.equal(c.crash,0)
  }
  assert.equal(c.laps,1)
  assert.ok(c.lastLap>170&&c.lastLap<200)
 })
}
test('handbrake initiates oversteer, multiplier increases and points bank after grip recovers',()=>{
 const c=reset()
 let slip=0,mult=0
 for(let i=0;i<810;i++){
  const p=track[c.index+12]
  const follow=2.1*angle(Math.atan2(p.x-c.x,c.z-p.z)-c.yaw)-.12*c.omega
  const steer=i>500?Math.max(-1,Math.min(1,follow)):i>=400&&i<440?1:0
  step(c,{gas:i<520,steer,hand:i>=405&&i<455},dt)
  slip=Math.max(slip,Math.abs(c.slip));mult=Math.max(mult,c.mult)
  assert.ok(Math.abs(c.dist)<2)
 }
 assert.ok(slip>.25)
 assert.ok(mult>=2)
 assert.ok(c.points>160)
 assert.equal(c.chain,0)
 assert.ok(Math.abs(c.slip)<.02)
})
test('reverse through the start does not award a lap',()=>{
 const c=reset()
 for(let i=0;i<200;i++)step(c,{steer:0,brake:true},dt)
 assert.equal(c.gear,-1);assert.equal(c.laps,0);assert.ok(c.distance<0)
})
test('a barrier impact ends an active chain and preserves banked points',()=>{
 const c=reset()
 const p=track[0]
 Object.assign(c,{x:p.x+7.48*p.rx,z:p.z+7.48*p.rz,vx:p.rx*18,vz:p.rz*18,points:15,chain:35,grace:1})
 step(c,{steer:0},dt)
 assert.ok(c.crash>0);assert.equal(c.chain,0);assert.equal(c.points,15)
})

for(const spec of specs){
 test(spec.name+' brakes straight from 80 km/h without engaging reverse',()=>{
  const c=reset({},spec,0,'yard')
  c.vz=-80/3.6
  const start=c.z
  for(let i=0;i<360;i++)step(c,{brake:true},dt)
  assert.equal(c.speed,0)
  assert.ok(start-c.z>14&&start-c.z<18)
  assert.equal(c.gear,1)
  step(c,{},dt)
  for(let i=0;i<70;i++)step(c,{brake:true},dt)
  assert.equal(c.gear,-1)
 })
 test(spec.name+' stabilizes a slide with both brakes pressed',()=>{
  const c=reset({},spec,0,'yard')
  Object.assign(c,{yaw:Math.PI/10,vz:-80/3.6,omega:.3,slide:.8,driftDir:1})
  for(let i=0;i<300;i++){
   step(c,{brake:true,hand:i<60,gas:i<45},dt)
   if(i>32)assert.ok(Math.abs(c.slip)<Math.PI/60)
   assert.notEqual(c.gear,-1)
  }
  assert.equal(c.speed,0)
  assert.ok(Math.abs(c.x)<1.5)
 })
}
test('city roads permit free turns through the intersection and keep cars outside blocks',()=>{
 const c=reset({},specs[3],0,'city')
 Object.assign(c,{z:0,yaw:Math.PI/2})
 for(let i=0;i<600;i++)step(c,{gas:true},dt)
 assert.ok(c.x>90&&Math.abs(c.z)<.01)
 assert.equal(c.crash,0)
 Object.assign(c,{x:40,z:0,vx:0,vz:-24,yaw:0})
 let hit=false
 for(let i=0;i<120;i++){
  step(c,{gas:true},dt)
  hit||=c.crash>0
  assert.ok(c.z>=-11.7)
 }
 assert.ok(hit);assert.equal(c.laps,0)
})
test('S4 drifts around a corner, settles on release and retains grip under power',()=>{
 const c=reset({},specs[3],0,'yard')
 c.vz=-17
 let peak=0
 for(let i=0;i<360;i++){
  step(c,{gas:true,steer:i<210?1:0,hand:i<120},dt)
  peak=Math.max(peak,Math.abs(c.slip))
 }
 assert.ok(peak>.23&&peak<.4)
 assert.ok(c.yaw>1.4&&c.yaw<2)
 assert.ok(Math.abs(c.slip)<.01)
 assert.equal(c.slide,0)
})
test('braking with steering held does not restart the slide or reverse after stopping',()=>{
 for(const spec of specs){
  const c=reset({},spec,0,'yard')
  c.vz=-22
  for(let i=0;i<360;i++){
   step(c,{gas:true,steer:1,hand:true,brake:i>=85},dt)
   if(i===83)assert.ok(Math.abs(c.slip)>.21)
   if(i>115)assert.ok(Math.abs(c.slip)<.05)
  }
  assert.equal(c.speed,0)
  assert.equal(c.gear,1)
 }
})
test('Bavaria can drift through the first right turn on Nova Street',()=>{
 const c=reset({},specs[3],0,'city')
 let peak=0
 for(let i=0;i<700;i++){
  step(c,{gas:true,steer:i>=282&&i<484?1:0,hand:i>=282&&i<422},dt)
  peak=Math.max(peak,Math.abs(c.slip))
  assert.equal(c.crash,0)
 }
 assert.ok(peak>.28&&peak<.35)
 assert.ok(c.points>220)
 assert.ok(c.x>54&&Math.abs(c.z)<2)
 assert.ok(Math.abs(c.yaw-Math.PI/2)<.08)
})
