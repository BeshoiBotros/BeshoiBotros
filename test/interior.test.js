import {test} from 'node:test'
import assert from 'node:assert/strict'
import {PerspectiveCamera,Vector3} from 'three'
import {mirrorView,inBlindSpot} from '../src/mirrors.js'
import {reset,step,specs} from '../src/physics.js'
import {honk} from '../src/traffic.js'

function project(side,x,z){
 const aspect=side?247/136:405/107
 const m=mirrorView(side,aspect)
 const eye=new PerspectiveCamera(m.fov,aspect,.08,4200)
 eye.position.set(m.x,m.y,m.z)
 eye.lookAt(m.x+Math.sin(m.angle),m.y-m.pitch,m.z+Math.cos(m.angle))
 eye.updateMatrixWorld()
 const p=new Vector3(x,1,z).project(eye)
 p.x*=-1 // the horizontal texture flip on the glass
 return p
}
const visible=p=>Math.max(Math.abs(p.x),Math.abs(p.y),Math.abs(p.z))<1

test('rear glass preserves driver left and right in the reflected image',()=>{
 const a=project(0,-4,17),b=project(0,4,17)
 assert.ok(visible(a)&&visible(b)&&a.x<0&&b.x>0)
 assert.ok(visible(project(0,0,6)))
 assert.ok(!visible(project(0,0,-10)))
})
for(const side of [-1,1]){
 test('side '+side+' covers traffic approaching from behind and drawing alongside',()=>{
  for(const z of [45,20,10,4,1,0]){
   assert.ok(visible(project(side,side*4,z)))
  }
  assert.ok(!visible(project(side,-side*4,1)))
 })
}
const dt=1/120
for(const spec of specs.slice(3)){
 test(spec.model+' highway steering responds early and changes direction quickly',()=>{
  for(const kph of [80,130,200]){
   const c=reset({},spec,0,'highway')
   c.vz=-kph/3.6;c.traffic.vehicles=[]
   for(let i=1;i<=130;i++){
    step(c,{steer:1},dt)
    if(i===16)assert.ok(c.steer>.95)
    if(i===73)assert.ok(c.x>1)
   }
   assert.ok(c.x>4&&Math.abs(c.slip)<.18)
   for(let i=0;i<14;i++)step(c,{steer:-1},dt)
   assert.ok(c.steer<0)
  }
 })
}
test('a clear highway lane is vacated within 1.75 seconds of a horn',()=>{
 const c=reset({},specs[3],0,'highway')
 const d=c.traffic.vehicles.find(o=>o.lane===1)
 c.traffic.vehicles=[d];c.vz=-28;d.z=-32;d.v=26
 honk(c)
 for(let i=0;i<210;i++)step(c,{},dt)
 assert.equal(d.lane,2)
 assert.equal(d.vx,0)
})
test('blind spot warnings follow the orientation of the cabin',()=>{
 const car={x:12,z:-124,yaw:Math.PI/2}
 assert.equal(inBlindSpot(car,1,{x:8,z:-120}),true)
 assert.equal(inBlindSpot(car,-1,{x:8,z:-120}),false)
 assert.equal(inBlindSpot(car,-1,{x:12,z:-128}),true)
 assert.equal(inBlindSpot(car,1,{x:22,z:-120}),false)
})
