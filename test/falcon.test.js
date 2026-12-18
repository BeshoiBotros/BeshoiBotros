import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {specs,reset,step} from '../src/physics.js'
import {Atlas,stops,locateTrip} from '../src/atlas.js'
import {roadsideSpace,verge,deckRadius} from '../src/clearance.js'
import {planFlight,flightState,advanceFlight,SONIC} from '../src/flight.js'

const data=gunzipSync(readFileSync('public/egypt.bin'))
const atlas=new Atlas(data.buffer.slice(data.byteOffset,data.byteOffset+data.byteLength))
const falcon=specs.find(s=>s.aero)
test('X1 reaches and holds 1,000 km/h on a clear highway, then brakes to a standstill',()=>{
 const c=reset({},falcon,0,'highway')
 c.traffic.vehicles=[]
 for(let i=1;i<=24*120;i++){
  step(c,{gas:1},1/120)
  assert.ok(c.speed<=1000/3.6+.0001)
  if(i>18*120)assert.equal(Math.round(c.speed*3.6),1000)
 }
 assert.ok(-c.z>3000)
 for(let i=0;i<22*120;i++)step(c,{brake:1},1/120)
 assert.equal(c.speed,0)
 assert.equal(c.damage.peak,0)
})

test('Mach 1 is maintained across the long cruise with no instant position change',()=>{
 const start=atlas.spawn(0),end=atlas.spawn(7)
 const f=planFlight(start,end,'Qaitbay'),c=reset({},falcon,0,'egypt')
 c.flight=f
 assert.equal(f.peak,343)
 assert.equal(flightState(f,0).y,0)
 advanceFlight(c,6)
 assert.equal(c.x,start.x)
 assert.equal(c.y,310)
 advanceFlight(c,20)
 const x=c.x,z=c.z
 advanceFlight(c,1)
 assert.ok(Math.abs(Math.hypot(x-c.x,z-c.z)-SONIC)<1e-6)
 assert.equal(c.speed,SONIC)
 assert.ok(advanceFlight(c,1000))
 assert.equal(c.y,0)
 assert.equal(c.speed,0)
 assert.equal(f.pose.deploy,0)
 assert.ok(Math.hypot(end.x-c.x,end.z-c.z)<1e-5)
 locateTrip(c,atlas,end)
 step(c,{gas:1},1/120)
 assert.ok(c.trip.surface&&!c.damage.peak)
})
test('short VTOL routes decelerate before landing, invalid or duplicate pins are rejected',()=>{
 const start=atlas.spawn(0)
 assert.equal(planFlight(start,start),null)
 assert.equal(planFlight(start,{x:Infinity,z:0,yaw:0}),null)
 const short=planFlight(start,{x:120,z:55,yaw:1})
 assert.ok(short.peak<SONIC)
 for(const [id] of stops.entries()){
  const end=atlas.spawn(id)
  const f=planFlight(atlas.spawn(id?0:7),end)
  let previous=0
  for(let i=0;i<=400;i++){
   const pose=flightState(f,f.duration*i/400)
   assert.ok(pose.dist>=previous-1e-6&&pose.dist<=f.length+1e-6)
   assert.ok(pose.speed<=SONIC&&pose.y<=310)
   if(pose.dist>1&&pose.dist<f.length-1)assert.equal(pose.deploy,1)
   previous=pose.dist
  }
 }
})

test('the GPS deck and side streets exclude lamp posts and trees including adjacent tiles',()=>{
 const fake={points:[[0,0],[0,500]],metres:[24000,24500],nearby:()=>[
  {kind:1,attr:40,pts:[[-70,128],[65,128]]}
 ]}
 assert.equal(roadsideSpace(fake,7,11),false)
 assert.equal(roadsideSpace(fake,12,126),false)
 assert.equal(roadsideSpace(fake,12,140),true)
 assert.deepEqual(verge(fake,0,128,0,1,14),[])
 assert.equal(deckRadius(112000),8.1)
})
test('audit actual lamp/tree candidates in every starting area and across the desert route',t=>{
 let accepted=0,blocked=0
 const check=(x,z,r,roads)=>{
  const guide=atlas.nearest(x,z)
  assert.ok(guide.d>=deckRadius(guide.s)+r-.001)
  for(const f of roads){
   if(f.left>x+12||f.right<x-12||f.top>z+12||f.bottom<z-12)continue
   assert.ok(atlas.road(x,z,[f]).d>=f.attr/8+r-.001)
  }
 }
 for(const [id] of stops.entries()){
  const p=atlas.spawn(id),roads=atlas.nearby(p.x,p.z,550).filter(f=>f.kind===1)
  for(const {pts,attr} of roads){
   const width=attr/4
   if(width<9)continue
   for(let i=1;i<pts.length;i++){
    const [x,z]=pts[i-1],[a,b]=pts[i],d=Math.hypot(x-a,z-b)
    const dx=(a-x)/d,dz=(b-z)/d
    for(let l=12;l<d;l+=44){
     const props=verge(atlas,x+dx*l,z+dz*l,dx,dz,width)
     blocked+=2-props.length
     for(const prop of props){
      accepted++
      check(prop.x,prop.z,prop.type==='tree'?2.24:1.14,roads)
     }
    }
   }
  }
 }
 for(let s=24000;s<197000;s+=96){
  const p=atlas.at(s),x=p.x-17*Math.cos(p.yaw),z=p.z-17*Math.sin(p.yaw)
  if(roadsideSpace(atlas,x,z,2.25))check(x,z,2.25,atlas.nearby(x,z,32).filter(f=>f.kind===1))
 }
 t.diagnostic(accepted+' valid verge positions, '+blocked+' rejected')
 assert.ok(accepted>100&&blocked>100)
})
