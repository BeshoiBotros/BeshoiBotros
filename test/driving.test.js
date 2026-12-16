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
  step(c,{gas:i<520,steer:i>=400&&i<440?1:0,hand:i>=405&&i<455},dt)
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
