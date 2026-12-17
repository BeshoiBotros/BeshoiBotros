import * as T from 'three'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'

// Bake the coloured panels once per variant. Close models include cut-out
// arches, door seams, wheel spokes, trims and model-specific light clusters.
export function shell(s,far=false){
 const parts=[],dark=0x14161c,glass=0x233441,chrome=0xb7c3d0,red=0xb00b16
 const {type,paint,taxi,belt,light,axle}=s,H=s.height,W=s.width/2,L=s.length/2
 const suv=type==='tucson',van=type==='hiace',truck=type==='dababa'
 const verna=type==='verna',sunny=type==='sunny',modern=type==='corolla'||suv
 const R=suv?.36:truck||van?.341:.306
 function add(geo,col,x=0,y=0,z=0){
  const g=geo.index?geo.toNonIndexed():geo
  g.deleteAttribute('uv');g.translate(x,y,z)
  const colors=new Float32Array(g.attributes.position.count*3)
  const color=new T.Color(col)
  for(let i=0;i<colors.length;i+=3)color.toArray(colors,i)
  g.setAttribute('color',new T.BufferAttribute(colors,3));parts.push(g)
 }
 function box(c,x,y,z,w,h,d,r=0){
  add(r&&!far?new RoundedBoxGeometry(w,h,d,1,r):new T.BoxGeometry(w,h,d),c,x,y,z)
 }
 function panel(col,rows){
  const p=[],ix=[],n=rows[0].length
  rows.forEach((row,i)=>row.forEach((v,j)=>{
   const k=i*n+j;p.push(...v)
   if(i*j)ix.push(k-n-1,k-n,k,k-n-1,k,k-1)
  }))
  const g=new T.BufferGeometry()
  g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setIndex(ix);g.computeVertexNormals()
  add(g,col)
 }
 function bar(color,a,b,w,h=w){
  const start=new T.Vector3(...a),stop=new T.Vector3(...b),mid=start.clone().lerp(stop,.5)
  const geo=new T.BoxGeometry(w,h,start.distanceTo(stop)+.006)
  geo.applyQuaternion(new T.Quaternion().setFromUnitVectors(new T.Vector3(0,0,1),stop.sub(start).normalize()))
  add(geo,color,mid.x,mid.y,mid.z)
 }
 const front=van?-L+.16:truck?-1.17:-1.11
 const rear=van?L-.064:truck?.49:suv?L-.15:verna?1.39:1.58
 const roofA=van?-L+.625:truck?-.654:suv?-.55:-.369
 const roofB=van?L-.126:truck?.416:suv?1.436:verna?.737:sunny?.801:.715
 const topW=W-(van?.088:truck?.101:suv?.153:.181)
 const cap=truck?.42:L
 const deck=z=>belt+(truck||van?0:.022*z)-(van?.015:truck?.17:.119)*Math.max(0,(-z-1)/(L-1))**1.4
 const width=z=>W-(van?.02:.064)*Math.max(0,(Math.abs(z)-L+.456)/.456)**2
 const roof=van?0xf1f0ea:paint
 if(far){
  box(paint,0,(belt+.21)/2,0,2*W,belt-.21,2*L)
  box(dark,0,.19,0,2*W-.08,.16,axle+.35)
  for(const sign of [-1,1])for(const side of [-1,1]){
   add(new T.CylinderGeometry(R,R,.18,10).rotateZ(Math.PI/2),dark,side*(W-.068),R,sign*axle/2)
   add(new T.CylinderGeometry(R*.62,R*.62,.04,8).rotateZ(Math.PI/2),chrome,side*(W+.015),R,sign*axle/2)
  }
 }else{
  box(dark,0,.28,0,2*W-.38,.258,2*L-.05)
  for(const sign of [-1,1]){
   const h=deck(sign*L)
   box(paint,0,(h+.188)/2,sign*(L-.161),2*width(L),h-.188,.324,.078)
   box(suv||truck?dark:paint,0,.298,sign*(L-.046),2*width(L),.21,.137,.049)
   box(dark,0,.222,sign*(L-.021),2*width(L)-.08,.065,.12,.02)
  }
 }
 for(const side of [-1,1]){
  if(!far){
   const rows=[]
   for(let i=0;i<=110;i++){
    const z=L*(i/55-1),a=Math.abs(Math.abs(z)-axle/2)
    const base=a<R+.034?R+Math.sqrt((R+.034)**2-a*a):.19
    const h=deck(z),w=width(z)
    const p=(x,y)=>[side*x,Math.max(base,y),z]
    const inner=truck&&z>cap?W-.1:0
    rows.push([p(inner,h+.012),p(w-.129,h+.012),p(w-.034,h-.02),p(w-.008,h-.09),
     p(w,h-.128),p(w-.006,.54),p(w-.028,.247),p(w-.027,base),p(w-.139,base)])
   }
   panel(paint,rows)
   for(const z of [-axle/2,axle/2]){
    const wheel=(r,w,x,col)=>add(new T.CylinderGeometry(r,r,w,24).rotateZ(Math.PI/2),col,x*side,R,z)
    wheel(R+.03,.17,W-.184,0x09090b)
    wheel(R,.192,W-.081,dark);wheel(R*.68,.021,W+.013,chrome);wheel(R*.591,.012,W+.025,0x393e44)
    for(let j=0;j<6;j++){
     const a=j*Math.PI/3
     add(new T.BoxGeometry(.018,R*.59,.038).rotateX(a),chrome,(W+.035)*side,R+Math.cos(a)*R*.29,z+Math.sin(a)*R*.29)
    }
    wheel(.069,.023,W+.041,chrome)
   }
   box(dark,side*(W-.028),.217,0,.064,.076,axle-2*R-.05)
   const mirror=van?-1.89:truck?-.89:-.785
   box(dark,side*(W+.052),belt+.086,mirror,.194,.102,.156,.032)
   box(paint,side*(W+.065),belt+.112,mirror-.022,.194,.057,.133,.025)
   for(const z of truck?[.27]:van?[-.72,.966]:[.145,1.013]){
    box(chrome,side*(W+.002),belt-.146,z-.115,.028,.035,.153,.01)
    bar(dark,[side*(W-.015),.423,z-.049],[side*W,belt-.12,z],.006)
   }
   if(taxi){
    box(0x111116,side*W,.702,-.03,.019,.127,2.87)
    for(let i=0;i<21;i++)box(0xefefeb,side*(W+.011),.669+i%2*.064,-1.38+i*.134,.011,.062,.067)
   }
   if(van)for(const [y,col] of [[.822,0x194576],[.906,0x39a4ba],[.97,0x194576]]){
    box(col,side*W,y,0,.015,.046,4.37)
   }
   if(truck)for(let i=0;i<4;i++)box(chrome,side*(W-.022),belt+.076+i*.09,1.44,.035,.026,2.05)
  }
  // Side glazing, windscreen, roof crown and rear screen share stations.
  const stations=[[front,deck(front),W-.074],[roofA,H-.071,topW],
   [(roofA+roofB)*.5,H-.032,topW],[roofB,H-.064,topW],[rear,deck(rear),W-.073]]
  const top=[],windows=[]
  for(const [z,h,w] of stations){
   const p=(x,y)=>[side*x,y,z]
   top.push([p(0,h+.032),p(w*.8,h+.021),p(w,h)])
   windows.push([p(w,h),p(W-.032,deck(z)-.024)])
  }
  panel(glass,top.slice(0,2));panel(roof,top.slice(1,4));panel(glass,top.slice(3))
  panel(glass,windows)
  if(!far){
   for(let i=0;i<4;i++)bar(paint,top[i][2],top[i+1][2],i===3?.121:.058,.054)
   for(const z of van?[-.76,.136,1.061]:truck?[.32]:suv?[.17,1.188]:[.13]){
    bar(dark,[side*(W-.028),deck(z),z],[side*topW,H-.045,z+.037],.059,.093)
   }
   bar(modern?chrome:dark,windows[0][1],windows[4][1],.036,.028)
   if(suv)box(dark,side*.636,H+.015,.44,.045,.047,1.91)
  }
  // Different lamp shapes and bumper reflectors for each family.
  const x=side*(width(L)-.197)
  if(van||truck){
   box(dark,side*(W-.118),light,L,.19,.485,.055,.025)
   for(const [dy,col] of [[-.155,red],[0,0xf1e5d2],[.156,red]])
    box(col,side*(W-.118),light+dy,L+.029,.16,.139,.032,.015)
  }else if(modern){
   const u=side*(W-.081)
   bar(dark,[u,light+.028,L],[side*.309,light-.029,L+.02],.102,.123)
   bar(red,[u,light+.052,L+.043],[side*.317,light+.005,L+.06],.055,.054)
   bar(red,[u,light+.041,L+.046],[side*(W-.236),light-.076,L+.064],.058,.067)
   if(suv)bar(red,[side*.535,light+.018,L+.055],[0,light+.018,L+.055],.031)
  }else{
   box(0x62090f,x,light,L,.398,.192,.06,.041)
   box(red,x,light+.019,L+.024,.371,.122,.045,.025)
   box(0xe4e5df,x,light-.041,L+.047,.216,.036,.02)
  }
  box(0xf1f3eb,x,belt-.271,-L,.408,.159,.096,.046)
  if(!far){
   box(red,x,.336,L+.026,.185,.029,.017)
   box(chrome,x,belt-.3,-L-.043,.31,.032,.02)
   if(modern)box(dark,x,.38,-L-.025,.275,.12,.05,.023)
  }
 }
 if(truck){
  box(paint,0,.692,1.426,1.64,.064,1.94)
  box(paint,0,.706,.425,1.71,.709,.074)
  for(let i=0;i<4;i++)box(chrome,0,belt+.076+i*.09,L-.038,1.7,.03,.03)
  for(const x of [-.844,0,.844])box(dark,x,belt+.187,L-.057,.036,.43,.038)
  box(dark,0,.922,L+.009,1.339,.112,.029)
 }
 if(taxi){
  box(dark,0,H+.037,.06,.459,.086,.234,.019)
  box(0xffda50,0,H+.095,.06,.403,.088,.211,.022)

 }
 if(!far){
  if(van){
   box(0x202934,0,1.197,L-.047,1.69,.051,.055)
   box(red,0,H-.105,L-.072,.382,.032,.04)
   for(let k=1;k<9;k++)box(0x374854,0,1.225+k*.084,L-.057-k*.006,1.58,.004,.018)
   bar(dark,[-.068,1.228,L-.012],[.42,1.328,L-.012],.02,.023)
   box(dark,.282,.994,L+.01,.197,.05,.031,.009)
   box(chrome,0,.888,L+.003,1.578,.025,.017)
  }else if(!truck){
   box(red,0,belt+.042,rear-.009,.339,.029,.026)
   box(chrome,0,.697,L+.018,.739,.027,.028)
   box(0x444852,0,.326,L+.03,1.319,.026,.022)
   for(const side of [-1,1])box(chrome,side*.499,.596,L+.008,.184,.027,.013)
  }
  box(dark,0,.534,-L-.024,modern?.83:.678,modern?.351:.26,.072,.051)
  for(let j=0;j<4;j++)box(chrome,0,.469+j*.048,-L-.065,.646,.012,.022)
  box(dark,0,.577,L+.025,.546,.184,.045,.015)
  box(chrome,0,.713,L+.026,.536,.023,.036)
  box(chrome,0,belt-.114,L+.035,.097,.061,.024,.019)
  box(0x2c3136,0,.56,-L-.073,.499,.153,.015)
 }
 return mergeGeometries(parts)
}
