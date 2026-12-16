import {track} from './road.js'
export const $=id=>document.getElementById(id)
const paths={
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
function drawMap(c){
 g.clearRect(0,0,390,390);g.save();g.translate(195,216);g.rotate(-c.yaw);g.scale(1.52,1.52);g.translate(-c.x,-c.z)
 g.lineWidth=16;g.strokeStyle='#1a1923';g.stroke(path);g.lineWidth=10;g.strokeStyle='#ffffffdf';g.stroke(path)
 g.fillStyle='#ceff36';g.fillRect(-10,-2,20,4);g.restore()
 g.fillStyle='#ceff36';g.strokeStyle='#191925';g.lineWidth=4
 g.beginPath();g.moveTo(195,186);g.lineTo(215,234);g.lineTo(195,225);g.lineTo(175,234);g.closePath();g.fill();g.stroke()
}
let best=0
try{best=Number(localStorage.getItem('apex.best'))||0}catch{}
export function hud(c){
 if(c.points>best){
  best=c.points
  try{localStorage.setItem('apex.best',best)}catch{}
 }
 $('points').textContent=c.points.toLocaleString('en-US')
 $('best').textContent='BEST  '+best.toLocaleString('en-US')
 $('timer').textContent='LAP '+(c.laps+1)+'  /  '+fmt(c.elapsed)
 $('speed').textContent=Math.round(c.speed*3.6).toString().padStart(3,'0')
 $('gear').textContent=c.gear<0?'R':c.gear
 $('rev').firstChild.style.width=(c.rpm/8000*100)+'%'
 $('combo').innerHTML=c.chain>0?'+'+Math.floor(c.chain)+'  ×'+c.mult+'<small>DRIFT  /  '+Math.round(Math.abs(c.slip)*57.296)+'°</small>':''
 $('notice').textContent=c.crash>.25?'IMPACT':c.lastLap&&c.elapsed<4?'LAP   '+fmt(c.lastLap):''
 drawMap(c)
}
