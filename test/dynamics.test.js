import test from 'node:test'
import assert from 'node:assert/strict'
import {reset,specs,step} from '../src/physics.js'
import {acceleration,braking} from '../scripts/benchmark.mjs'

const dt=1/120
for(const [model,target] of [['G82',3.9],['F90',3.3]]){
 const spec=specs.find(s=>s.model===model)
 const create=(mode='road')=>reset({mode},spec,0,'yard')
 test(model+' dry acceleration tracks published performance',()=>{
  const [t1,t2]=acceleration(spec)
  assert.ok(Math.abs(t1-target)<.12)
  if(model==='F90')assert.ok(Math.abs(t2-10.8)<.45)
  assert.ok(t2>t1*2.5)
 })
 test(model+' straight braking is grip limited and sensitive to surface',()=>{
  const dry=braking(spec,'yard'),damp=braking(spec,'city')
  assert.ok(dry>32&&dry<40)
  assert.ok(damp>dry*1.08&&damp<dry*1.25)
 })
 test(model+' transfers load under power, in a turn and under braking',()=>{
  const c=create()
  const weight=spec.mass*9.81
  const front=()=>c.tyres[0].load+c.tyres[1].load
  const left=()=>c.tyres[0].load+c.tyres[2].load
  let abs=false
  for(let i=0;i<420;i++){
   step(c,{gas:i<230,steer:i>=230&&i<305?.68:0,brake:i>=305},dt)
   const sum=c.tyres.reduce((a,t)=>a+t.load,0)
   assert.ok(Math.abs(sum-weight)<1e-5)
   assert.ok(c.tyres.every(t=>t.load>0&&t.usage<=1+1e-8))
   if(i===105){
    assert.ok(front()<weight*(spec.front-.05))
    if(model==='G82')assert.equal(c.split,0)
    else assert.ok(c.split>.2&&c.split<.5)
   }
   if(i===300)assert.ok(left()>weight*.55)
   abs||=c.abs
  }
  assert.ok(abs)
  assert.ok(front()>weight*(spec.front+.08))
 })
 test(model+' full lock has a tighter inner wheel and matches the low-speed turning circle',()=>{
  const c=create()
  for(let i=0;i<600;i++)step(c,{steer:1,gas:Math.max(0,(2.5-c.speed)*.15)},dt)
  assert.ok(c.tyres[1].angle>c.tyres[0].angle&&c.tyres[0].angle>0)
  const v=c.vx*Math.sin(c.yaw)-c.vz*Math.cos(c.yaw)
  const diameter=2*(Math.hypot(v/c.omega+spec.track[0]/2,spec.wheelbase)+.135)
  assert.ok(Math.abs(diameter-spec.turning)<.4)
 })
 test(model+' driver aids change slides without forcing a heading',()=>{
  const peaks=['road','sport','off'].map(mode=>{
   const c=create(mode)
   c.vz=-18
   let peak=0
   for(let i=0;i<550;i++){
    step(c,{gas:i<180,steer:i<138?1:0,hand:i<60},dt)
    peak=Math.max(peak,Math.abs(c.slip))
    if(mode==='off')assert.ok(!c.tc&&!c.esc)
   }
   if(mode!=='off')assert.ok(Math.abs(c.slip)<.025)
   return peak
  })
  assert.ok(peaks[0]<peaks[1]&&peaks[1]<peaks[2])
  assert.ok(peaks[1]>.2&&peaks[2]>.6)
 })
 test(model+' steering left and right gives mirrored trajectories',()=>{
  const a=create(),b=create()
  for(let i=0;i<430;i++){
   const gas=i<220?1:.43,steer=i>=220?.65:0
   step(a,{gas,steer},dt);step(b,{gas,steer:-steer},dt)
   assert.ok(Math.abs(a.x+b.x)+Math.abs(a.z-b.z)+Math.abs(a.yaw+b.yaw)<1e-7)
  }
  assert.ok(Math.abs(a.x)>2)
 })
}
