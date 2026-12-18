import {planner,airHud} from './planner.js'
import {advanceFlight} from './flight.js'
import {Atlas,stops,locateTrip} from './atlas.js'
import {egyptAssets} from './egypt-materials.js'
import {egypt} from './egypt.js'
import {updateBody} from './crush.js'
import {inspectionBay,damageLabel} from './inspection.js'
import {driverPad} from './driver.js'
import {createCockpit} from './cockpit.js'
import {highway} from './highway.js'
import {indicate,honk} from './traffic.js'
import * as T from 'three'
import {RGBELoader} from 'three/addons/loaders/RGBELoader.js'
import {district} from './district.js'
import {maps as venues,respawn,junction,LIMIT,HALF_ROAD} from './maps.js'
import {world} from './world.js'
import {carModel,V} from './car.js'
import {shiftGear,powerLabel} from './vehicles.js'
import {reset,specs,step,angle} from './physics.js'
import {track,ds,wrap} from './road.js'
import {AudioBus,skidEffects} from './effects.js'
import {$,icon,hud} from './ui.js'
import './style.css'

async function setup(){
 const renderer=new T.WebGLRenderer({canvas:$('game'),antialias:true,powerPreference:'high-performance'})
 renderer.toneMapping=T.ACESFilmicToneMapping
 renderer.toneMappingExposure=1.05
 renderer.shadowMap.enabled=true
 renderer.shadowMap.type=T.PCFSoftShadowMap
 const gl=renderer.getContext(),debug=gl.getExtension('WEBGL_debug_renderer_info')
 const soft=debug&&/swiftshader|llvmpipe/i.test(gl.getParameter(debug.UNMASKED_RENDERER_WEBGL))
 const camera=new T.PerspectiveCamera(36,innerWidth/innerHeight,.07,4200)
 const textures=new T.TextureLoader(),base=import.meta.env.BASE_URL
 const file=name=>window.apexFiles?.[name]??base+name
 const maps=await Promise.all([new RGBELoader().loadAsync(file('sky.hdr')),...['asphalt_02','normal','cliff_side','coast_land_rocks_01'].map(name=>textures.loadAsync(file(name+'.jpg')))].map(async p=>{
  const t=await p;$('progress').value++;return t
 }))
 let scene,place,effects,venue=0
 const worlds=[],audio=new AudioBus()
 let atlas,egyptMaps,loading=false,viewing=false,look=0
 const origin=$('origin')
 for(const [id,[label]] of stops.entries())origin.add(new Option(label,id))
 let saved=0
 try{saved=Number(localStorage.getItem('apex.egypt.km'))||0}catch{}
 if(saved>0)origin.add(new Option('كمّل من كم '+Math.round(saved/1000),'resume'))
 origin.onchange=()=>{select(selected);origin.blur()}
 function arrival(pos){
  locateTrip(c,atlas,pos);yaw=c.yaw;dirty=true
 }
 async function setMap(n){
  if(loading)return
  if(venues[n]?.id==='egypt'&&!atlas){
   loading=true;$('load').hidden=false;$('progress').removeAttribute('value')
   $('status').textContent='جارٍ تحميل القاهرة والإسكندرية'
   try{
    const readAtlas=async()=>{
     const r=await fetch(file('egypt.bin'))
     if(!r.ok)throw Error(r.statusText)
     const stream=r.body.pipeThrough(new DecompressionStream('gzip'))
     return new Atlas(await new Response(stream).arrayBuffer())
    }
    ;[atlas,egyptMaps]=await Promise.all([readAtlas(),egyptAssets(textures,file)])
   }catch(error){
    console.error(error);alert('تعذّر تحميل الخريطة. جرّب متصفح حديث أو نسخة التحميل.');return
   }finally{loading=false;$('load').hidden=true}
  }
  venue=(n+venues.length)%venues.length
  const {id,title}=venues[venue]
  document.body.dataset.map=id
  $('mapName').textContent=title
  document.querySelectorAll('[data-mapid]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.mapid===id))
  if(car)scene.remove(car.root)
  if(!worlds[venue]){
   const stage=new T.Scene()
   const update=id==='egypt'?egypt(stage,maps,atlas,egyptMaps):id==='highway'?highway(stage,maps,soft):id==='coast'?world(stage,maps,soft):district(stage,id,maps,soft)
   if(soft||innerWidth<800)stage.traverse(o=>{
    if(o.isDirectionalLight)o.shadow.mapSize.set(1024,1024)
    if(o.isInstancedMesh&&o.material.alphaTest)o.castShadow=false
   })
   worlds[venue]={scene:stage,place:update,effects:skidEffects(stage)}
  }
  ;({scene,place,effects}=worlds[venue])
  select(selected)
 }
 const models=[],c=reset(),pressed=new Set(),touch=new Map()
 let selected=3,car,playing=false,paused=false,mode=0,yaw=0,dirty=true,last=0,clock=0,acc=0,quality=1,frames=0,frameSum=0
 let emptyLane=true,flightCamera=0,padShifts=0,cockpit,bay,inspecting=false
 const stick=driverPad($('game'),$('driverPad'),()=>playing&&!paused&&!inspecting&&!c.flight)
 const keys=key=>pressed.has(key)||Array.from(touch.values()).includes(key)
 function resize(){
  const cap=soft&&playing?870:2100*quality
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.5,cap/innerWidth,cap*.77/innerHeight))
  renderer.setSize(innerWidth,innerHeight);camera.aspect=innerWidth/innerHeight
  dirty=true
 }
 function select(n){
  selected=(n+specs.length)%specs.length
  c.flight=null;document.body.classList.remove('airborne')
  document.body.classList.toggle('x1',!!specs[selected].aero)
  $('falcon').lastElementChild.textContent=specs[selected].aero&&venue===4?'وجهة الطيران':'FALCON X1'
  if(car)scene.remove(car.root)
  car=models[selected]??=carModel(selected)
  scene.add(car.root);reset(c,specs[selected],0,venues[venue].id);yaw=c.yaw
  if(c.map==='egypt')arrival(origin.value==='resume'?atlas.at(saved):atlas.spawn(+origin.value))
  $('model').textContent=c.spec.name
  if(c.spec.aero&&c.traffic&&emptyLane)c.traffic.vehicles=[]
  $('spec').textContent=c.spec.aero?'AWD  ·  1000 KM/H  ·  MACH 1':(c.spec.hp?'CHALLENGER  ·  ':c.spec.model?c.spec.model+'  ·  ':'')+c.spec.drive+'  ·  '+powerLabel(c.spec)+'  ·  '+c.spec.torque+' NM'
  $('pips').innerHTML=specs.map((_,i)=>'<b class="'+(selected===i?'active':'')+'"></b>').join('')
  dirty=true
 }
 function clearInput(){
  pressed.clear();touch.clear();stick.clear()
  document.querySelectorAll('.down').forEach(b=>b.classList.remove('down'))
 }
 function rollingStart(){
  if(c.traffic){
   if(c.spec.aero&&emptyLane){c.traffic.vehicles=[];return}
   c.gear=4
   c.speed=80/3.6
   c.vz=-c.speed
  }
 }
 function start(){
  if(loading)return
  rollingStart()
  playing=true;paused=false;document.body.dataset.state='drive'
  setCamera(mode)
  clearInput();resize();audio.play();last=performance.now();acc=0
 }
 function panel(){
  clearInput();paused=true
  $('heading').textContent=playing?'توقّف مؤقت':'طريقة التحكم'
  $('resume').textContent=playing?'استئناف':'حسنًا'
  $('panel').showModal();audio.update(c,false,false)
 }
 function close(){
  $('panel').close();paused=false;last=performance.now();clearInput()
 }
 const inspection=$('inspection')
 function inspect(active){
  inspecting=active
  clearInput();last=performance.now();dirty=true
  inspection.hidden=!active
  document.body.classList.toggle('inspecting',active)
  if(active){
   bay??=inspectionBay()
   bay.start(c.damage)
   $('damageTitle').textContent=damageLabel(c.damage)
   audio.update(c,false,false)
  }
 }
 let dragStart
 inspection.onpointerdown=e=>{
  if(e.target.closest('button'))return
  inspection.setPointerCapture(e.pointerId);dragStart=e.clientX
 }
 inspection.onpointermove=e=>{
  if(!inspection.hasPointerCapture(e.pointerId))return
  bay.turn((e.clientX-dragStart)*2*Math.PI/innerWidth)
  dragStart=e.clientX;dirty=true
 }
 $('damage').onclick=()=>inspect(true)
 $('returnDrive').onclick=()=>inspect(false)
 $('fix').onclick=()=>{inspect(false);recover()}
 function recover(route=false){
  const {index,points,distance,elapsed,laps,lastLap}=c
  const passes=c.traffic?.passes
  const trip=c.trip
  const pos=trip||c.map==='coast'?{}:respawn(c)
  reset(c,c.spec,index,c.map);Object.assign(c,{points,distance,elapsed,laps,lastLap},pos);yaw=c.yaw
  if(trip){
   const road=trip.road
   arrival(route||trip.guide.d<15||!isFinite(road.d)?trip.guide:road)
  }
  if(c.traffic){
   for(const d of c.traffic.vehicles)d.z+=c.z
   c.traffic.passes=passes
   rollingStart()
  }
  effects(c,0,true)
 }
 function switchAudio(){
  audio.enabled=!audio.enabled;icon($('sound').firstChild,audio.enabled?'sound':'mute')
  if(playing&&audio.enabled)audio.play()
  audio.update(c,false,playing&&!paused)
 }
 async function fullscreen(){
  try{
   if(document.fullscreenElement)await document.exitFullscreen()
   else await document.documentElement.requestFullscreen()
  }catch{$('full').hidden=true;$('full').style.display='none'}
 }
 if(!document.fullscreenEnabled)$('full').style.display='none'
 document.querySelectorAll('[data-mapid]').forEach((el,i)=>el.onclick=()=>setMap(i))
 const modes=['road','sport','off']
 const modeNames={road:'ثبات كامل',sport:'رياضي',off:'بدون مساعدة'}
 function setMode(mode){
  c.mode=mode
  for(const el of document.querySelectorAll('[data-mode]'))el.setAttribute('aria-pressed',el.dataset.mode===mode)
  $('stability').textContent=modeNames[mode]
  $('stability').title='مساعدة القيادة (V)'
 }
 function cycleMode(){setMode(modes[(modes.indexOf(c.mode)+1)%modes.length])}
 for(const el of document.querySelectorAll('[data-mode]'))el.onclick=()=>setMode(el.dataset.mode)
 $('stability').onclick=cycleMode
 $('leftSignal').onclick=()=>indicate(c,-1)
 $('rightSignal').onclick=()=>indicate(c,1)
 $('horn').onclick=()=>honk(c)
 for(const button of document.querySelectorAll('[data-shift]')){
  const command=button.dataset.shift
  button.onclick=()=>shiftGear(c,Number(command)||command)
 }
 setMode('road')
 $('start').onclick=start;$('next').onclick=()=>select(selected+1);$('prev').onclick=()=>select(selected-1)
 $('help').onclick=$('pause').onclick=panel
 $('resume').onclick=close
 $('exit').onclick=()=>{
  close();playing=false;document.body.dataset.state='menu'
  document.body.dataset.camera='outside'
  effects(c,0,true);select(selected);resize()
 }
 const plan=planner(f=>{
  if(!playing)start()
  paused=false;clearInput();acc=0
  reset(c,c.spec,0,'egypt')
  arrival(f.start)
  c.flight=f;f.rate=1;advanceFlight(c,0)
  effects(c,0,true)
  flightCamera=mode;setCamera(0)
  document.body.classList.add('airborne')
  airHud(c);last=performance.now()
 },()=>{paused=false;clearInput();last=performance.now()})
 async function chooseFlight(){
  if(loading||c.flight||paused||viewing||inspecting)return
  if(!c.spec.aero||!c.trip){
   if(playing)return
   if(!c.trip)await setMap(4)
   if(c.trip)select(specs.findIndex(s=>s.aero))
   return
  }
  clearInput();paused=true;audio.update(c,false,false);plan(atlas,c)
 }
 function land(abort=false){
  const f=c.flight
  if(!f)return
  const elapsed=c.elapsed
  c.flight=null
  document.body.classList.remove('airborne')
  reset(c,c.spec,0,'egypt')
  arrival(abort?f.start:f.end)
  c.elapsed=elapsed
  c.trip.landing={name:abort?'رجعت لنقطة الإقلاع':'وصلت إلى '+f.name,until:elapsed+5}
  clearInput();acc=0;setCamera(flightCamera)
  effects(c,0,true);hud(c)
 }
 $('falcon').onclick=chooseFlight
 $('abort').onclick=()=>land(true)
 $('fast').onclick=()=>{c.flight.rate=c.flight.rate===1?5:c.flight.rate===5?15:1}
 $('emptyLane').onclick=()=>{
  emptyLane=!emptyLane
  $('emptyLane').setAttribute('aria-pressed',String(emptyLane))
  $('emptyLane').textContent=emptyLane?'طريق فاضي ✓':'مع المرور'
  select(selected)
 }
 $('sound').onclick=switchAudio;$('full').onclick=fullscreen
 function setCamera(n){
  mode=n
  document.body.dataset.camera=mode===3?'inside':'outside'
  yaw=c.yaw
  if(mode===3)cockpit??=createCockpit(renderer,soft)
 }
 // Orbit the parked model without changing the spawn direction.
 let orbit=0,drag
 const menu=$('menu')
 menu.onpointerdown=e=>{
  if(e.target.closest('button,select,label,a')||e.button!==0)return
  drag={id:e.pointerId,x:e.clientX,angle:orbit}
  menu.setPointerCapture(e.pointerId)
 }
 menu.onpointermove=e=>{
  if(drag?.id!==e.pointerId)return
  orbit=drag.angle+(e.clientX-drag.x)*Math.PI*2/innerWidth
  dirty=true
 }
 menu.onlostpointercapture=()=>{drag=null}
 $('rotate').onclick=()=>{orbit+=Math.PI;dirty=true}
 $('reset').onclick=()=>recover()
 const panorama=$('panorama')
 function freeLook(active){
  viewing=active;panorama.hidden=!active
  document.body.classList.toggle('viewing',active)
  clearInput();last=performance.now()
  if(active){
   look=c.trip.guide.s>223510&&c.trip.guide.d<65?.30:c.trip.guide.s>220000&&c.trip.guide.d<65?c.yaw+Math.PI/2:c.yaw
   audio.update(c,false,false)
  }
 }
 $('view').onclick=()=>freeLook(true)
 $('backView').onclick=()=>freeLook(false)
 let startX
 panorama.onpointerdown=e=>{
  if(e.target.closest('button'))return
  startX=e.clientX;panorama.setPointerCapture(e.pointerId)
 }
 panorama.onpointermove=e=>{
  if(!panorama.hasPointerCapture(e.pointerId))return
  look+=(startX-e.clientX)*Math.PI*2/innerWidth;startX=e.clientX
 }
 $('cam').onclick=()=>setCamera([3,2,0,1][mode])
 window.addEventListener('keydown',e=>{
  const k=e.code
  if($('planner').open)return
  if(viewing){
   if(k==='ArrowRight'||k==='ArrowLeft')look+=k==='ArrowRight'?.09:-.09
   if(!e.repeat&&(k==='KeyL'||k==='Escape'))freeLook(false)
   return
  }
  if(e.repeat||loading||e.target===origin)return
  if(inspecting){
   if(k==='Escape'||k==='KeyB')inspect(false)
   if(k==='KeyR')$('fix').click()
   if(k==='ArrowLeft'||k==='ArrowRight'){bay.turn(k==='ArrowLeft'?-.36:.36);dirty=true}
   return
  }
  if(paused){
   if(k==='Escape'){e.preventDefault();close()}
   return
  }
  if(k==='KeyM')switchAudio()
  if(k==='KeyV'&&!c.flight)cycleMode()
  if(k==='KeyF')fullscreen()
  if(k==='Escape'){e.preventDefault();panel();return}
  if(c.flight)return
  if(k==='KeyP'){chooseFlight();return}
  if(!playing){
   if(k==='KeyG')$('rotate').click()
   if(['Digit1','Digit2','Digit3','Digit4','Digit5'].includes(k))setMap(+k.slice(-1)-1)
   if(k==='ArrowRight'||k==='KeyD')select(selected+1)
   if(k==='ArrowLeft'||k==='KeyA')select(selected-1)
   if(k==='Enter'&&(!document.activeElement.matches('button:focus-visible')||document.activeElement.matches('#next,#prev'))||k==='KeyW'||k==='ArrowUp'){e.preventDefault();start()}
  }else{
   if(k==='Space')e.preventDefault()
   if(k==='KeyB'&&c.damage.peak){inspect(true);return}
   if(k==='KeyR')recover()
   if(c.trip&&k==='KeyL'){freeLook(true);return}
   if(c.trip&&k==='KeyN')recover(true)
   if(k==='KeyZ')indicate(c,-1)
   if(k==='KeyX')indicate(c,1)
   if(k==='KeyH')honk(c)
   if(k==='KeyQ')shiftGear(c,'down')
   if(k==='KeyE')shiftGear(c,'up')
   if(k==='KeyT')shiftGear(c,'toggle')
   if(/^(Digit|Numpad)[1-8]$/.test(k))shiftGear(c,Number(k.at(-1)))
   if(k==='KeyI')setCamera(mode===3?0:3)
   if(k==='KeyC')$('cam').click()
  }
  pressed.add(k)
 })
 window.addEventListener('keyup',e=>pressed.delete(e.code))
 window.addEventListener('blur',()=>{if(playing&&!paused&&!inspecting&&!viewing)panel();clearInput()})
 $('panel').oncancel=e=>{e.preventDefault();close()}
 document.querySelectorAll('[data-key]').forEach(b=>{
  b.onpointerdown=e=>{e.preventDefault();b.setPointerCapture(e.pointerId);touch.set(e.pointerId,b.dataset.key);b.classList.add('down')}
  b.onlostpointercapture=b.onpointerup=b.onpointercancel=e=>{touch.delete(e.pointerId);b.classList.remove('down')}
 })
 function draw(dt,u){
  const p=V(c.x,c.y,c.z),road=track[c.index]
  const grade=c.map!=='coast'?0:(track[wrap(c.index+1)].y-track[wrap(c.index-1)].y)/(2*ds)
  if(car.state!==c.damage||car.revision!==c.damage.revision){
   updateBody(car,c)
   $('damage').hidden=!c.damage.peak
   $('damage').dataset.severe=c.damage.peak>.57
   $('damage').textContent=c.damage.peak?damageLabel(c.damage)+'  ·  فحص B  /  إصلاح R':''
  }
  place(p,clock,c)
  car.transform?.(c,clock,car.wheels)
  car.root.position.copy(p)
  car.root.quaternion.setFromUnitVectors(V(0,1,0),V(-road.rz*grade,1,road.rx*grade).normalize())
  car.root.rotateY(-c.yaw)
  // Roll about a point inside the chassis rather than the road surface.
  car.body.position.set(c.roll*.31,0,-c.pitch*.32)
  car.body.rotation.set(c.pitch,0,c.roll)
  for(const {hub,rim,index} of car.wheels){
   const wheel=c.tyres[index]
   hub.rotation.y=-wheel.angle
   rim.rotation.x=-wheel.rotation
  }
  const flow=c.traffic??c.trip?.driver?.traffic
  for(const lamp of car.indicators)lamp.visible=!!flow?.blink&&flow.signal===lamp.userData.side
  car.flare.opacity=c.brake>.05||c.hand>.1?.99:c.map==='city'?.78:.46
  const aspect=camera.aspect,portrait=aspect<1
  if(!playing){
   const dist=Math.max(1,(portrait?1.18:1.59)/aspect)
   const eye=V(-4.65,1.49,6.61).multiplyScalar(dist)
   const target=portrait?V(0,.95,0):V(-.86,.986,-.65)
   camera.position.copy(p).add(eye.applyAxisAngle(V(0,1,0),orbit))
   camera.lookAt(p.clone().add(target.applyAxisAngle(V(0,1,0),orbit)))
   camera.fov=36
  }else if(c.flight){
   const k=c.flight.pose.deploy,d=portrait?1.36:1
   const forward=V(Math.sin(c.yaw),0,-Math.cos(c.yaw))
   camera.position.copy(p).addScaledVector(forward,-(6.55+3.4*k)*d)
   camera.position.y+=(2.45+4.25*k)*d
   const target=p.clone().addScaledVector(forward,2.5+k*3)
   target.y+=.73-1.6*k
   camera.lookAt(target)
   camera.fov=(portrait?76:55)+10*c.speed/343
  }else if(viewing){
   const point=c.trip.guide.s>223510&&c.trip.guide.d<65
   const x=point?-126701:c.x,z=point?-132433:c.z
   camera.position.set(x,point?6.8:5.5,z)
   camera.lookAt(x+Math.sin(look)*30,point?2.4:1.7,z-Math.cos(look)*30)
   camera.fov=portrait?86:66
  }else if(mode===3){
   const q=car.root.quaternion
   const forward=V(0,0,-1).applyQuaternion(q)
   const right=V(1,0,0).applyQuaternion(q)
   const up=V(0,1,0).applyQuaternion(q)
   // Seated driver inertia: brake dive brings the eye forward, lateral
   // acceleration pushes it outwards. Keep the horizon largely stable.
   const lean=T.MathUtils.clamp(-c.lat*.0032,-.043,.043)
   const surge=T.MathUtils.clamp(-c.load*.004,-.043,.052)
   camera.position.copy(p).addScaledVector(right,-.367-c.roll*.68+lean).addScaledVector(forward,.06+surge)
    .addScaledVector(up,1.19-.367*c.roll+c.crash*.021*Math.sin(clock*65))
   camera.up.copy(up)
   camera.lookAt(camera.position.clone().add(forward).addScaledVector(right,T.MathUtils.clamp(c.omega*.07,-.075,.075)).addScaledVector(up,-.082+c.pitch*.61))
   camera.rotateZ(c.roll*.55)
   camera.up.set(0,1,0)
   camera.fov=portrait?84:61
  }else{
   // Follow the path of travel through a drift. The hood view follows the body.
   const chaseTarget=c.yaw+Math.max(-.56,Math.min(.56,c.slip*.62))
   yaw=mode===2?c.yaw:angle(yaw+angle(chaseTarget-yaw)*(1-Math.exp(-dt*11)))
   const forward=V(Math.sin(yaw),0,-Math.cos(yaw)),back=mode===0?(portrait?7.6:6.44):mode===1?9.03:-.77
   const dy=grade*Math.cos(road.yaw-yaw)
   const shake=c.crash*(Math.random()-.5)*.22
   camera.position.copy(p).addScaledVector(forward,-back)
   camera.position.y+=(mode===0?2.21:mode===1?3.66:1.24)-back*dy+shake
   const target=p.clone().addScaledVector(forward,mode===2?13:5.3)
   target.y+=(mode===0?(portrait?.13:.78):mode===1?.46:.88)+dy*(mode===2?13:5.3)
   if(mode===2){
    camera.position.y+=c.pitch*.77
    target.y+=c.pitch*13
   }else{
    const surge=T.MathUtils.clamp(c.load*.018,-.22,.2)
    camera.position.addScaledVector(forward,-surge)
    target.y+=c.pitch*2
   }
   if(c.map==='city'&&mode!==2){
    // Keep chase camera on the street side of the buildings.
    for(let k=0;k<12;k++){
     const x=camera.position.x,z=camera.position.z
     if(Math.max(Math.abs(x),Math.abs(z))<LIMIT-1&&Math.min(Math.abs(x-junction(x)),Math.abs(z-junction(z)))<HALF_ROAD)break
     camera.position.x+=(p.x-x)*.19;camera.position.z+=(p.z-z)*.19;camera.position.y+=.34
    }
   }
   camera.lookAt(target)
   camera.rotateZ(c.roll*(mode===2?.84:.17))
   camera.fov=(mode===0?56:mode===1?58:69)+Math.min(5,c.speed*.12)+(portrait?16:0)
  }
  camera.near=c.flight?1.2:.07
  camera.updateProjectionMatrix()
  if(playing&&!viewing&&mode===3)cockpit(scene,camera,car,c,clock)
  else renderer.render(scene,camera)
 }
 function input(){
  const steer=Number(keys('KeyD')||keys('ArrowRight'))-Number(keys('KeyA')||keys('ArrowLeft'))
  const partial=keys('ShiftLeft')||keys('ShiftRight')
  const gas=keys('KeyW')||keys('ArrowUp'),brake=keys('KeyS')||keys('ArrowDown')
  let pad
  try{pad=Array.from(navigator.getGamepads?.()||[]).find(p=>p?.mapping==='standard')}catch{}
  const buttons=pad?.buttons
  const shifts=(buttons?.[4]?.pressed?1:0)|(buttons?.[5]?.pressed?2:0)|(buttons?.[3]?.pressed?4:0)
  const signals=(buttons?.[14]?.pressed?8:0)|(buttons?.[15]?.pressed?16:0)|(buttons?.[1]?.pressed?32:0)
  const current=shifts|signals|(buttons?.[2]?.pressed?64:0)
  const tapped=current&~padShifts
  padShifts=current
  if(playing&&(tapped&64))$('cam').click()
  if(playing&&(tapped&8))indicate(c,-1)
  if(playing&&(tapped&16))indicate(c,1)
  if(playing&&(tapped&32))honk(c)
  if(playing&&(tapped&7))shiftGear(c,tapped&4?'toggle':tapped&1?'down':'up')
  const axes=stick.read()
  const axis=pad?.axes[0]||0
  const analog=Math.sign(axis)*Math.max(0,Math.abs(axis)-.08)/.92
  return {
   steer:steer*(partial?.56:1)||axes?.steer||analog,
   gas:gas?(partial?.43:1):axes?.gas||pad?.buttons[7]?.value||0,
   brake:brake?(partial?.42:1):axes?.brake||pad?.buttons[6]?.value||0,
   hand:keys('Space')||pad?.buttons[0]?.pressed
  }
 }
 function loop(time){
  requestAnimationFrame(loop)
  const frameTime=(time-last)/1000,dt=Math.min(.1,Math.max(0,frameTime));last=time
  if(viewing){clock+=dt;draw(dt,{});return}
  if(inspecting){
   if(dirty)bay.render(renderer,car,scene)
   dirty=false;return
  }
  if(loading||paused||!playing&&!dirty)return

  if(c.flight){
   // The aircraft follows an analytic trajectory. A slow renderer must not
   // stretch the flight the way it would a clamped ground physics step.
   const h=Math.min(.8,Math.max(0,frameTime))*c.flight.rate
   clock+=h
   if(advanceFlight(c,h))land()
   else airHud(c)
   audio.update(c,c.throttle,true)
   draw(dt,{});return
  }
  const u=input()
  if(playing){
   acc+=dt;clock+=dt
   while(acc>=1/120){step(c,u,1/120);acc-=1/120}
   if(c.trip&&c.trip.guide.d<16&&Math.abs(saved-c.trip.guide.s)>350&&c.trip.guide.s>350){
    saved=c.trip.guide.s
    try{localStorage.setItem('apex.egypt.km',saved)}catch{}
    if(!origin.querySelector('[value=resume]'))origin.add(new Option('','resume'))
    origin.querySelector('[value=resume]').textContent='كمّل من كم '+Math.round(saved/1000)
   }
   effects(c,dt);audio.update(c,c.throttle,true,mode===3);hud(c)
   frameSum+=dt
   if(++frames===90){
    if(frameSum>3.1&&quality>.62){quality-=.15;resize()}
    frames=frameSum=0
   }
  }
  draw(dt,u);dirty=false
  $('progress').value=6;$('load').hidden=true
 }
 window.addEventListener('resize',resize);resize();setMap(0);requestAnimationFrame(loop)
}
setup().catch(e=>{
 console.error(e);$('status').textContent='تعذّر التشغيل. تأكد من دعم WebGL 2 واتصال الشبكة، ثم أعد تحميل الصفحة.'
})
