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
   const steer=Math.max(-1,Math.min(1,4.4*error-.32*c.omega))
   step(c,{steer,gas:Math.max(0,Math.min(1,(15.3-c.speed)*.77)),brake:c.speed>17},dt)
   assert.ok(Math.abs(c.dist)<1)
   assert.equal(c.crash,0)
  }
  assert.equal(c.laps,1)
  assert.ok(c.lastLap>170&&c.lastLap<200)
 })
}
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
  const meanDecel=(80/3.6)**2/(2*(start-c.z))
  assert.ok(meanDecel>9&&meanDecel<11.6)
  assert.equal(c.gear,1)
  step(c,{},dt)
  for(let i=0;i<70;i++)step(c,{brake:true},dt)
  assert.equal(c.gear,-1)
  assert.ok(c.vz>0)
 })
 test(spec.name+' brakes out of a slide progressively, with pedal priority over throttle and handbrake',()=>{
  const c=reset({},spec,0,'yard')
  Object.assign(c,{yaw:Math.PI/10,vz:-80/3.6,omega:.3})
  for(let i=0;i<360;i++){
   step(c,{brake:true,hand:i<60,gas:i<45},dt)
   if(i===28)assert.ok(Math.abs(c.slip)>.12)
   if(i>160)assert.ok(Math.abs(c.slip)<.12)
   assert.ok(Math.abs(c.yaw)<.55)
   assert.notEqual(c.gear,-1)
  }
  assert.equal(c.speed,0)
  assert.ok(Math.abs(c.x)<5)
 })
 test(spec.name+' stops with all pedals and full steering held',()=>{
  const c=reset({},spec,0,'yard')
  c.vz=-22.2
  for(let i=0;i<480;i++){
   step(c,{gas:true,steer:1,hand:true,brake:i>=85},dt)
   if(i===83)assert.ok(Math.abs(c.slip)>.12)
   assert.ok(Math.abs(c.slip)<.36)
   if(i>155&&c.speed>8)assert.ok(Math.abs(c.slip)<.12)
  }
  assert.equal(c.speed,0)
  assert.equal(c.gear,1)
 })
}
test('city roads allow free movement through junctions and block entry into buildings',()=>{
 const c=reset({},specs[3],0,'city')
 Object.assign(c,{z:0,yaw:Math.PI/2})
 for(let i=0;i<800;i++)step(c,{gas:true},dt)
 assert.ok(c.x>104&&Math.abs(c.z)<.01)
 assert.equal(c.crash,0)
 reset(c,c.spec,0,'city')
 Object.assign(c,{x:40,z:0,vz:-24})
 let hit=false
 for(let i=0;i<120;i++){
  step(c,{gas:true},dt)
  hit||=c.crash>0
  assert.ok(c.z>=-14+1.04+c.spec.wheelbase/2-1e-6)
 }
 assert.ok(hit);assert.equal(c.laps,0)
})
for(const [model,turn,duration,gas] of [['G82',305,270,.46],['F90',224,318,.43]]){
 test(model+' drifts around the first right in Nova City, recovers and banks a combo',()=>{
  const c=reset({mode:'sport'},specs.find(s=>s.model===model),0,'city')
  let peak=0,mult=0
  for(let i=0;i<1020;i++){
   const steering=i>=turn&&i<turn+duration
   step(c,{gas:i<turn||i>turn+duration?1:gas,steer:steering?1:0,hand:steering&&i<turn+54},dt)
   peak=Math.max(peak,Math.abs(c.slip))
   mult=Math.max(mult,c.mult)
   assert.equal(c.crash,0)
  }
  assert.ok(peak>.2&&peak<.38)
  assert.ok(mult>=2&&c.points>180)
  assert.equal(c.chain,0)
  assert.ok(c.x>45&&Math.abs(c.z)<3)
  assert.ok(Math.abs(c.yaw-Math.PI/2)<.1)
  assert.ok(Math.abs(c.slip)<.02)
 })
}
