import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {reset,specs,step} from '../src/physics.js'
import {damageState,impact} from '../src/collision.js'
import {deform,crushPoint} from '../src/crush.js'
import {skidEffects} from '../src/effects.js'
import {fleet} from '../src/fleet.js'
import {shell} from '../src/commuter-body.js'

const car=()=>reset({},specs[3],0,'highway')
const dt=1/120

test('high road speed alone does not cause major crush along a barrier',()=>{
 const c=car()
 c.vz=-62;c.vx=1.2
 impact(c,1,0,.01)
 assert.equal(c.damage.peak,0)
 assert.ok(c.vz<-61)
 c.vx=9
 impact(c,1,0,.01)
 const first=c.damage.peak
 assert.ok(first>.2&&!c.damage.disabled)
 assert.equal(c.damage.side,'right')
 assert.equal(c.damage.left[1],0)
 assert.equal(c.damage.front[1],0)
 c.vx=9
 impact(c,1,0,.01)
 assert.ok(c.damage.peak>first)
})

test('an offset hit creates yaw, loses kinetic energy and dents the struck end',()=>{
 for(const end of [-1,1]){
  const c=car()
  c.vx=-15;c.vz=-21
  const energy=()=>c.spec.mass*(c.vx**2+c.vz**2)+c.spec.inertia*c.omega**2
  const initial=energy()
  impact(c,-1,0,.01,end*1.4)
  assert.ok(c.omega*end>0)
  assert.ok(energy()<initial)
  assert.ok(c.damage.left[1-end]>c.damage.left[1+end])
 }
})

test('only closing velocity transfers momentum and dents the two facing panels',()=>{
 const c=car(),d=c.traffic.vehicles[0]
 d.v=24;c.vz=-23
 impact(c,0,-1,.03,undefined,d)
 assert.equal(c.damage.peak,0)
 assert.equal(d.v,24)
 c.vz=-63
 const momentum=()=>-c.vz*c.spec.mass+d.v*d.spec.mass
 const before=momentum()
 impact(c,0,-1,.02,undefined,d)
 assert.ok(Math.abs(momentum()-before)<1e-8)
 assert.ok(c.damage.front[1]>d.damage.rear[1]&&d.damage.rear[1]>.5)
 assert.ok(d.v>24&&d.v>-c.vz)
 assert.equal(d.damage.front[1],0)
 assert.equal(c.damage.rear[1],0)
})

test('a struck minibus can push a second car forward',()=>{
 const c=car(),[a,b]=c.traffic.vehicles
 c.traffic.vehicles=[a,b]
 for(const d of [a,b])Object.assign(d,{x:0,lane:1,target:1,v:16})
 a.z=-4.9;b.z=-10.1;c.vz=-68
 for(let i=0;i<5;i++)step(c,{},dt)
 assert.ok(a.damage.rear[1]>.5&&a.damage.front[1]>.1)
 assert.ok(b.damage.rear[1]>.15&&b.v>20&&b.recovery>0)
 assert.ok(c.damage.disabled)
})

for(const spec of specs)test(spec.name+' suffers disabling frontal damage, stops and can reset',()=>{
 const c=reset({},spec,0,'yard')
 c.z=-181.48;c.vz=-43
 step(c,{gas:1},dt)
 assert.ok(c.damage.disabled&&c.damage.front[1]>.95)
 assert.equal(c.damage.rear[1],0)
 for(let i=0;i<240;i++)step(c,{gas:1},dt)
 assert.equal(c.speed,0)
 assert.equal(c.throttle,0)
 assert.equal(c.reverse,false)
 reset(c,spec,0,'yard')
 assert.deepEqual(c.damage,damageState())
})

test('rear deformation is local and a repair restores vertices, normals and colours',()=>{
 const c=car()
 c.vz=25
 impact(c,0,1,.01)
 const front=new T.Vector3(.12,.7,-2)
 crushPoint(front,c.damage,2,.9)
 assert.deepEqual(front.toArray(),[.12,.7,-2])
 const geo=new T.BoxGeometry(1.8,1,4,4,4,8).translate(0,.7,0)
 deform(geo,damageState(),2,.9)
 const vertices=geo.attributes.position.array.slice()
 const normals=geo.attributes.normal.array.slice()
 deform(geo,c.damage,2,.9,null,true)
 const dent=geo.attributes.position.array.slice()
 assert.notDeepEqual(vertices,dent)
 deform(geo,c.damage,2,.9,null,true)
 assert.deepEqual(geo.attributes.position.array,dent)
 deform(geo,damageState(),2,.9,null,true)
 assert.deepEqual(geo.attributes.position.array,vertices)
 assert.deepEqual(geo.attributes.normal.array,normals)
 assert.ok(geo.attributes.color.array.every(x=>x===1))
})

test('traffic models retain finite geometry after a heavy impact',()=>{
 assert.equal(new Set(fleet.map(s=>s.type)).size,6)
 assert.ok(fleet.some(s=>s.taxi))
 const c=car()
 c.vz=-36
 impact(c,0,-1,.01)
 for(const s of fleet){
  const geo=shell(s)
  deform(geo,c.damage,s.length/2,s.width/2)
  for(const attr of Object.values(geo.attributes))assert.ok(attr.array.every(Number.isFinite))
  assert.ok(geo.boundingSphere.radius>1)
  geo.dispose()
 }
})

test('a destroyed front emits smoke and debris and reset clears them',t=>{
 const original=globalThis.document
 t.after(()=>{if(original)globalThis.document=original;else delete globalThis.document})
 const ctx={createRadialGradient:()=>({addColorStop(){}}),fillRect(){}}
 globalThis.document={createElement:()=>({getContext:()=>ctx})}
 const scene=new T.Scene(),render=skidEffects(scene),c=car()
 c.vz=-42
 impact(c,0,-1,.01)
 render(c,.016)
 const debris=scene.children.find(o=>o.isInstancedMesh)
 const smoke=()=>scene.children.some(o=>o.isSprite&&o.visible)
 assert.ok(smoke()&&debris.count>0)
 render(c,0,true)
 assert.ok(!smoke()&&debris.count===0)
})
