import {GRID,LIMIT,pads,maps} from './maps.js'
import {track} from './road.js'
export const $=id=>document.getElementById(id)
const paths={
 plane:'M10.5 4a1.5 1.5 0 0 1 3 0l.5 5 8 5v2l-8-2-.5 5 2.5 2v1l-4-1-4 1v-1l2.5-2-.5-5-8 2v-2l8-5Z',
 arrow:'M2 12h20m-8-8 8 8-8 8',
 horn:'M3 9h5l7-5v16l-7-5H3Zm5 6 2 6H6l-2-6M18 9q3 3 0 6M21 6q4 6 0 12',
 pin:'M12 22S4 14 4 9a8 8 0 0 1 16 0c0 5-8 13-8 13ZM15 9a3 3 0 1 0-6 0 3 3 0 0 0 6 0',
 rush:'M20 5l-7 7 7 7M11 5l-7 7 7 7',
 left:'M15 5l-7 7 7 7',right:'M9 5l7 7-7 7',
 pad:'M8 6h8q4 0 5 5l1 6q0 5-6-1H8q-6 6-6 1l1-6q1-5 5-5M6 11h4M8 9v4M15 12v-.1M18 10v-.1',
 sound:'M3 9h4l5-4v14l-5-4H3ZM16 9q3 3 0 6M19 5q6 7 0 14',
 mute:'M3 9h4l5-4v14l-5-4H3ZM16 9l6 6M22 9l-6 6',
 full:'M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5',
 pause:'M9 5v14M15 5v14',reset:'M3 4v6h6M3 10a9 9 0 1 1 2 8',
 cam:'M2 7h5l2-3h6l2 3h5v13H2ZM16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0',
 brake:'M4 5h16v14H4ZM8 9v6m4-6v6m4-6v6',
 gas:'M7 2h10v20H7ZM10 6v12m4-12v12'
}
export function icon(i,name){
 i.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+paths[name]+'"/></svg>'
}
document.querySelectorAll('i').forEach(i=>icon(i,i.dataset.icon))
export const fmt=t=>Math.floor(t/60)+':'+(t%60).toFixed(2).padStart(5,'0')
const g=$('map').getContext('2d')
const path=new Path2D()
track.forEach(({x,z})=>path.lineTo(x,z));path.closePath()
const cityPath=new Path2D()
for(let i=-3;i<=3;i++){
 const d=GRID*i
 cityPath.moveTo(d,-LIMIT);cityPath.lineTo(d,LIMIT)
 cityPath.moveTo(-LIMIT,d);cityPath.lineTo(LIMIT,d)
}
function drawMap(c){
 g.clearRect(0,0,390,390);g.save();g.translate(195,216);g.rotate(-c.yaw);g.scale(1.52,1.52);g.translate(-c.x,-c.z)
 if(c.trip){
  g.fillStyle='#222c3c';g.fillRect(c.x-190,c.z-190,380,380)
  for(const kind of [3,2,1]){
   for(const f of c.trip.near)if(f.kind===kind){
    g.beginPath()
    for(const [x,z] of f.pts)g.lineTo(x,z)
    if(kind===1){g.strokeStyle='#98a5b8';g.lineWidth=Math.max(2,f.attr/4);g.stroke()}
    else{g.fillStyle=kind===3?'#2287af':'#414c59';g.fill()}
   }
  }
  g.beginPath()
  const {atlas,guide}=c.trip
  for(let i=Math.max(0,guide.index-60);i<Math.min(atlas.points.length,guide.index+60);i++){
   g.lineTo(...atlas.points[i])
  }
  g.lineWidth=5;g.strokeStyle='#ceff36';g.stroke()
 }else if(c.traffic){
  g.translate(c.x,c.z);g.scale(6,1.25);g.translate(-c.x,-c.z)
  g.fillStyle='#242e3e';g.fillRect(-7.4,c.z-210,20,420)
  g.fillStyle='#ffca44'
  for(const x of [-6.3,10.5])g.fillRect(x,c.z-210,.19,420)
  g.fillStyle='#ffffff99'
  for(const x of [-2,2,6])for(let z=Math.floor(c.z/16)*16-208;z<c.z+210;z+=16)g.fillRect(x,z,.15,9)
  for(const d of c.traffic.vehicles){
   g.fillStyle=d.signal?'#ffb328':d.braking?'#ff513d':'#c0d5e1'
   g.fillRect(d.x-.93,d.z-5,1.86,10)
  }
 }else if(c.map==='coast'){
  g.lineWidth=16;g.strokeStyle='#1a1923';g.stroke(path);g.lineWidth=10;g.strokeStyle='#ffffffdf';g.stroke(path)
  g.fillStyle='#ceff36';g.fillRect(-10,-2,20,4)
 }else{
  const r=maps.find(m=>m.id===c.map).radius
  g.fillStyle='#101325c4';g.fillRect(-r,-r,r*2,r*2)
  if(c.map==='city'){
   g.lineWidth=28;g.strokeStyle='#c3d6faab';g.stroke(cityPath)
   g.lineWidth=1.5;g.strokeStyle='white';g.stroke(cityPath)
  }else{
   for(const [x,z] of pads){
    g.beginPath();g.arc(x,z,27,0,2*Math.PI);g.strokeStyle='#fff9';g.lineWidth=24;g.stroke()
    g.beginPath();g.arc(x,z,14,0,2*Math.PI);g.strokeStyle='#ffb743';g.lineWidth=2;g.stroke()
   }
   for(const x of [129,-129]){g.fillStyle='#ffd764';g.fillRect(x,-145,3,290)}
  }
  g.lineWidth=4;g.strokeStyle='#ff704a';g.strokeRect(-r,-r,r*2,r*2)
 }
 g.restore()
 g.fillStyle='#ceff36';g.strokeStyle='#191925';g.lineWidth=4
 g.beginPath();g.moveTo(195,186);g.lineTo(215,234);g.lineTo(195,225);g.lineTo(175,234);g.closePath();g.fill();g.stroke()
}
const scores={}
export function hud(c){
 const key=c.map==='coast'?'apex.best':'apex.best.'+c.map
 if(scores[key]===undefined){
  scores[key]=0
  try{scores[key]=Number(localStorage.getItem(key))||0}catch{}
 }
 let best=scores[key]
 if(c.points>best){
  best=scores[key]=c.points
  try{localStorage.setItem(key,best)}catch{}
 }
 $('points').textContent=c.points.toLocaleString('en-US')
 $('best').textContent='BEST  '+best.toLocaleString('en-US')
 $('timer').textContent=(c.map==='coast'?'LAP '+(c.laps+1):c.map==='city'?'CITY':'PARK')+'  /  '+fmt(c.elapsed)
 if(c.trip){
  const {guide,atlas}=c.trip
  const remain=atlas.length-guide.s,away=guide.d>32,arrived=remain<24&&!away
  const remaining=(remain/1000).toFixed(1)
  $('score').firstElementChild.textContent=away?'FREE DRIVE':arrived?'ALEXANDRIA':'TO QAITBAY'
  $('points').textContent=away?'EGYPT':remaining+' KM'
  $('best').textContent=arrived?'MEDITERRANEAN SEA':'CAIRO / ALEX'
  $('timer').textContent=fmt(c.elapsed)
  const next=atlas.directions.find(t=>t.s>guide.s+4)
  const current=atlas.directions.filter(t=>t.name&&t.s<=guide.s+4).at(-1)
  const dist=away?guide.d:next?next.s-guide.s:remain
  const dir=away?Math.atan2(guide.x-c.x,c.z-guide.z)-c.yaw:guide.yaw-c.yaw
  const wrong=Math.cos(dir)<-.25
  const symbol=away?['↑','↗','→','↘','↓','↙','←','↖'][(Math.round(dir*4/Math.PI)+16)%8]:
   wrong?'↩':next&&dist<350?({'left':'←','right':'→','uturn':'↩','slight right':'↗','slight left':'↖'}[next.turn]||'↑'):'↑'
  $('direction').textContent=arrived?'✓':symbol+' '+(dist>999?(dist/1000).toFixed(1)+' km':Math.ceil(dist)+' m')
  $('street').textContent=arrived?'وصلت لقلعة قايتباي':away?'للمسار · N':wrong?'ارجع لاتجاه الرحلة':
   (dist<350&&next?.name||current?.name||'الإسكندرية').replace('طريق القاهرة, الاسكندرية الصحراوي','الصحراوي')
  if(c.trip.landing?.until>c.elapsed){
   $('direction').textContent='✓'
   $('street').textContent=c.trip.landing.name
  }
 }else if(c.traffic){
  const t=c.traffic
  $('timer').textContent=(Math.max(0,-c.z)/1000).toFixed(2)+' KM'
  $('score').firstElementChild.textContent='OVERTAKES'
  $('points').textContent=t.passes
  $('best').textContent='SUNRISE  /  '+(c.spec.aero?'X1':c.spec.model||c.spec.drive)
  if(!t.vehicles.length&&c.spec.aero){
   $('score').firstElementChild.textContent='FALCON X1'
   $('points').textContent='1000'
   $('best').textContent='KM/H  /  TARGET'
  }
 }else $('score').firstElementChild.textContent='DRIFT SCORE'
 const flow=c.traffic??c.trip?.driver?.traffic
 document.body.classList.toggle('inTraffic',!!flow?.vehicles.length)
 if(flow){
  const t=flow
  $('leftSignal').setAttribute('aria-pressed',String(t.signal===-1))
  $('rightSignal').setAttribute('aria-pressed',String(t.signal===1))
  $('horn').setAttribute('aria-pressed',String(t.horn>0))
  $('response').classList.toggle('blocked',t.blocked)
  $('response').textContent=t.blocked?'الحارة مشغولة':t.replyUntil>t.time?t.reply:t.signal?(t.signal===1?'إشارة يمين':'إشارة شمال'):t.request>0?'طلب مرور':''
 }
 $('speed').textContent=Math.round(c.speed*3.6).toString().padStart(3,'0')
 $('gear').textContent=c.gear<0?'R':(c.manual?'M':'D')+c.gear
 $('gearMode').textContent=c.manual?'يدوي':'أوتوماتيك'
 $('gearMode').setAttribute('aria-pressed',String(c.manual))
 const warning=c.gearWarning?(c.gearLimit?'خفّف لأقل من '+c.gearLimit+' كم/س وأعد المحاولة':'خفّف البنزين وأعد المحاولة'):''
 if($('shiftAlert').textContent!==warning)$('shiftAlert').textContent=warning
 $('rev').firstChild.style.width=Math.min(100,c.rpm/c.spec.redline*100)+'%'
 $('readings').textContent=Math.round(c.rpm/10)*10+' RPM   /   '+(Math.abs(c.lat)/9.81).toFixed(2)+' G'
 $('aids').textContent=c.abs?'ABS':c.esc?'DSC':c.tc?'TC':''
 $('combo').innerHTML=c.chain>0?'+'+Math.floor(c.chain)+'  ×'+c.mult+'<small>DRIFT  /  '+Math.round(Math.abs(c.slip)*57.296)+'°</small>':''
 $('notice').textContent=c.crash>.25?'IMPACT':c.lastLap&&c.elapsed<4?'LAP   '+fmt(c.lastLap):''
 drawMap(c)
}
