import test from 'node:test'
import assert from 'node:assert/strict'
import {reset,specs,step} from '../src/physics.js'
import {honk,indicate,lanes,edges,advanceTraffic} from '../src/traffic.js'
const dt=1/120
function setup(speed,...vehicles){
 const c=reset({},specs[3],0,'highway')
 c.vz=-speed
 c.traffic.vehicles=vehicles.map(([lane,ahead,v],id)=>({
  ...c.traffic.vehicles[id],lane,target:lane,x:lanes[lane],z:-ahead,v,bias:0
 }))
 return c
}
function run(c,ticks){
 for(let i=0;i<ticks;i++)step(c,{},dt)
}
test('a horn prompts an early signalled lane change, even without closing fast',()=>{
 const a=setup(28,[1,42,26]),b=setup(28,[1,42,26])
 honk(a)
 run(a,12)
 const d=a.traffic.vehicles[0]
 assert.equal(d.signal,1)
 assert.equal(d.x,0)
 assert.ok(a.traffic.horn>0)
 run(a,300);run(b,312)
 assert.equal(d.lane,2)
 assert.equal(d.signal,0)
 assert.equal(b.traffic.vehicles[0].lane,1)
 assert.equal(a.traffic.horn,0)
})
test('horn waits when boxed in and acts when a safe gap becomes available',()=>{
 const c=setup(29,[1,38,27],[0,36,28],[2,39,27])
 honk(c)
 run(c,60)
 const d=c.traffic.vehicles[0]
 assert.equal(d.target,1)
 assert.equal(c.traffic.reply,'الحارة مشغولة')
 c.traffic.vehicles.pop()
 run(c,300)
 assert.equal(d.lane,2)
})
test('a fast rear driver prevents a merge and a change of plan cancels a pending manoeuvre',()=>{
 const c=setup(28,[1,40,23],[2,16,34])
 honk(c);run(c,2)
 assert.equal(c.traffic.vehicles[0].target,0)
 indicate(c,-1);run(c,2)
 assert.equal(c.traffic.vehicles[0].target,1)
})
for(const side of [-1,1]){
 test('signal '+side+' reserves the intended lane and slows the adjacent follower',()=>{
  const c=setup(24,[1,50,24],[1+side,-4,27])
  indicate(c,side);honk(c);run(c,12)
  const [leader,follower]=c.traffic.vehicles
  assert.equal(leader.target,1-side)
  assert.ok(follower.braking&&follower.v<27)
  assert.ok(c.traffic.blink&&c.traffic.blocked)
  run(c,48)
  assert.equal(c.traffic.blink,false)
  c.x=side*4
  run(c,1)
  assert.equal(c.traffic.signal,0)
 })
}
test('signal can be cancelled manually and times out on its own',()=>{
 const c=setup(0)
 indicate(c,1);indicate(c,1)
 assert.equal(c.traffic.signal,0)
 indicate(c,-1);run(c,850)
 assert.equal(c.traffic.signal,0)
 assert.equal(c.traffic.blink,false)
})
test('cars brake behind a stopped player, then continue when the player clears',()=>{
 const c=setup(0,[0,-45,20])
 c.x=lanes[0]
 const d=c.traffic.vehicles[0]
 run(c,600)
 assert.ok(d.v<1&&d.z>4.5&&d.braking)
 assert.equal(c.crash,0)
 c.x=0
 run(c,180)
 assert.ok(d.v>2)
})
test('impact with a slower car costs speed and resets the active drift chain',()=>{
 const c=setup(35,[1,4.9,17])
 c.chain=30;c.grace=1
 run(c,8)
 const d=c.traffic.vehicles[0]
 const velocity=(35*c.spec.mass+17*d.spec.mass)/(c.spec.mass+d.spec.mass)
 assert.ok(c.crash>0&&Math.abs(c.speed-velocity)<1)
 assert.ok(Math.abs(d.v-velocity)<1&&d.v>c.speed)
 assert.equal(c.damage.side,'front')
 assert.equal(d.damage.side,'rear')
 assert.equal(c.chain,0)
})
test('both highway edges are solid and there is no longitudinal barrier',()=>{
 for(const side of [-1,1]){
  const c=setup(30)
  c.z=-8000;c.x=side<0?edges[0]+1.04:edges[1]-1.04;c.vx=side*5
  run(c,6)
  assert.ok(c.z< -8001&&c.x>edges[0]+1&&c.x<edges[1]-1)
  assert.ok(c.crash>0)
 }
})
test('traffic keeps moving across multiple kilometres without overlapping other drivers',()=>{
 const c=reset({},specs[4],0,'highway')
 const t=c.traffic
 for(let i=0;i<120*80;i++){
  if(i%240===0)honk(c)
  step(c,{gas:Math.max(0,Math.min(1,36-c.speed))},dt)
  if(i%12)continue
  for(const a of t.vehicles){
   assert.ok(Math.abs(a.z-c.z)<542)
   assert.ok(a.x>=-4&&a.x<=8&&a.v>=0&&a.v<=36)
   for(const b of t.vehicles)if(a.id<b.id)assert.ok(Math.abs(a.x-b.x)>=1.84||Math.abs(a.z-b.z)>=4.56)
  }
 }
 assert.ok(-c.z>2400&&t.passes>15)
 assert.equal(c.laps,0)
 reset(c,specs[4],0,'yard')
 assert.equal(c.traffic,null)
})
for(const spec of specs.slice(3)){
 test(spec.model+' requests a pass from the 80 km/h highway start and clears the lead car',()=>{
  const c=reset({},spec,0,'highway')
  c.gear=4;c.speed=80/3.6;c.vz=-c.speed
  const front=c.traffic.vehicles.find(d=>d.lane===1&&d.z<0&&d.z> -90)
  let requested=false
  for(let i=0;i<120*12;i++){
   if(!requested&&c.z-front.z<55){
    indicate(c,1);honk(c);requested=true
   }
   step(c,{gas:Math.min(1,Math.max(0,36-c.speed))},dt)
   assert.equal(c.crash,0)
   assert.ok(Math.abs(c.x)<.01)
  }
  assert.ok(requested&&front.passed&&front.z-c.z>10)
  assert.equal(front.lane,0)
  assert.ok(c.traffic.passes>=1)
 })
}

test('closing at 180 km/h does not ask a slower driver to move',()=>{
 const c=setup(50,[1,52,23])
 run(c,80)
 const [d]=c.traffic.vehicles
 assert.equal(d.target,1)
 assert.equal(d.signal,0)
 assert.equal(d.x,lanes[1])
 assert.equal(c.traffic.reply,'')
})
test('indicator alone leaves the traffic pattern and follower speeds unchanged',()=>{
 const scenario=()=>setup(27,[1,45,24],[2,-7,27])
 const normal=scenario(),signal=scenario()
 indicate(signal,1)
 run(normal,120);run(signal,120)
 assert.deepEqual(signal.traffic.vehicles,normal.traffic.vehicles)
})
test('one honk addresses only the nearest leader, even after it moves over',()=>{
 const c=setup(36,[1,32,26],[1,70,27])
 honk(c)
 run(c,360)
 const [first,next]=c.traffic.vehicles
 assert.equal(first.lane,2)
 assert.equal(next.lane,1)
 assert.equal(next.target,1)
 assert.equal(next.signal,0)
})

test('the widebody needs more side clearance than the coupe',()=>{
 function touches(spec){
  const c=setup(27,[1,0,27])
  c.spec=spec
  c.x=1.89
  let touched=false
  advanceTraffic(c,dt,()=>{touched=true})
  return touched
 }
 assert.equal(touches(specs[3]),false)
 assert.equal(touches(specs[5]),true)
})
