import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {Atlas,stops,locateTrip} from '../src/atlas.js'
import {reset,step,specs} from '../src/physics.js'
import {weights} from '../src/motor.js'

const data=gunzipSync(readFileSync('public/egypt.bin'))
const atlas=new Atlas(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength))
test('the full Tahrir to Qaitbay route includes 26 July, the desert road and Corniche',()=>{
 assert.ok(atlas.length>223000&&atlas.length<224000)
 assert.equal(atlas.points.length,1632)
 assert.ok(atlas.directions.some(d=>d.name.includes('26 يوليو')))
 assert.ok(atlas.directions.some(d=>d.name.endsWith('الصحراوي')))
 assert.ok(atlas.directions.some(d=>d.name==='طريق الجيش'))
 assert.equal(atlas.at(0).x,0)
 const end=atlas.at(atlas.length)
 assert.ok(Math.abs(end.x+126649)<2&&Math.abs(end.z+132376)<2)
 assert.ok(atlas.nearby(end.x,end.z,70).some(f=>f.kind===3))
})
test('the route has no lost segments across tile boundaries',()=>{
 for(let s=0;s<atlas.length;s+=43){
  const p=atlas.at(s)
  const q=atlas.nearest(p.x,p.z)
  assert.ok(q.d<1e-5&&Math.abs(q.s-s)<.5)
 }
})
test('all neighbourhood selections land on drivable ground with finite steering and speed',()=>{
 for(let id=0;id<stops.length;id++){
  const c=reset({},specs[3],0,'egypt')
  locateTrip(c,atlas,atlas.spawn(id))
  assert.ok(c.trip.surface,stops[id][0])
  for(let i=0;i<100;i++)step(c,{gas:.53},1/120)
  assert.ok(c.speed>0&&!c.damage.peak,stops[id][0])
  assert.ok(c.trip.near.length>0)
  reset(c,c.spec,0,'city')
  assert.equal(c.trip,null)
 }
})
test('engine crossfades maintain constant power without discontinuities',()=>{
 let last
 for(let rpm=500;rpm<8000;rpm+=10){
  const w=weights(rpm)
  assert.ok(Math.abs(1-w.reduce((v,g)=>v+g*g,0))<1e-6)
  if(last)assert.ok(w.every((gain,i)=>Math.abs(gain-last[i])<.05))
  last=w
 }
})
test('each audio bank has six unique loops with headroom and smooth seams',()=>{
 const fingerprints=new Set()
 for(const key of ['G82','F90','SRT']){
  const buf=readFileSync('public/'+key+'.wav')
  assert.equal(buf.readUInt32LE(24),24000)
  assert.equal(buf.length,44+6*28800*2)
  for(let n=0;n<6;n++){
   const offset=44+57600*n
   const values=new Int16Array(buf.buffer,buf.byteOffset+offset,28800)
   assert.ok(Math.abs(values[0]-values.at(-1))<6500)
   assert.ok(Math.max(...values)<31500&&Math.min(...values)>-31500)
   fingerprints.add(values.slice(0,12).join())
  }
 }
 assert.equal(fingerprints.size,18)
})

test('desert road traffic follows the itinerary and honours the horn',async()=>{
 const {honk}=await import('../src/traffic.js')
 const c=reset({},specs[4],0,'egypt')
 locateTrip(c,atlas,atlas.at(112000))
 step(c,{},1/120)
 const driver=c.trip.driver
 assert.equal(driver.traffic.vehicles.length,33)
 honk(c)
 assert.ok(driver.traffic.recipient)
 assert.ok(driver.traffic.horn>0)
 for(let n=0;n<150;n++)step(c,{},1/120)
 assert.ok(Math.abs(c.x-driver.traffic.vehicles[0].x)>1000)
 assert.ok(!c.damage.peak)
 locateTrip(c,atlas,atlas.spawn(7))
 step(c,{},1/120)
 assert.equal(c.trip.driver,null)
})

test('parked cars stay clear of the route, unload on the highway and respawn consistently',async()=>{
 const T=await import('three')
 const {roadside}=await import('../src/roadside.js')
 const root=new T.Group(),materials={assets:{grass:null},box:new T.BoxGeometry(),
  floor:new T.PlaneGeometry(),ao:new T.MeshBasicMaterial(),steel:new T.MeshBasicMaterial()}
 const update=roadside(root,atlas,materials,()=>{},()=>{})
 function visit(i){
  const p=atlas.spawn(i)
  const t={guide:atlas.nearest(p.x,p.z)}
  update(p,t,i===4)
  return t.parked
 }
 const start=visit(0)
 assert.ok(start.length>0)
 assert.deepEqual(visit(4),[])
 for(const f of [...start,...visit(6),...visit(10)]){
  const x=f.left+3,z=f.top+3
  const road=atlas.road(x,z,atlas.nearby(x,z,24))
  assert.ok(road.d>road.width/2+1.39)
  assert.ok(atlas.nearest(x,z).d>6)
 }
 assert.deepEqual(visit(0),start)
})

test('parked car contacts are registered even with no buildings in the area',async()=>{
 const {travel}=await import('../src/atlas.js')
 const c=reset({},specs[3],0,'egypt')
 locateTrip(c,atlas,atlas.spawn(0))
 Object.assign(c.trip,{guide:{d:12,s:0},blocks:[],parked:[
  {kind:2,pts:[[.7,-2.22],[2.46,-2.22],[2.46,2.22],[.7,2.22]],left:.7,right:2.46,top:-2.22,bottom:2.22}
 ]})
 c.yaw=0
 const hits=[]
 travel(c,(_,x,z,d)=>hits.push({x,z,d}),1/120)
 assert.equal(hits.length,2)
 assert.ok(hits.every(h=>h.x>.99&&Math.abs(h.z)<1e-6&&h.d>0))
})
