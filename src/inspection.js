import * as T from 'three'

const names={front:'الأمام',rear:'الخلف',left:'الشمال',right:'اليمين'}
const faceAngle={front:-2.54,rear:-.65,left:-1.69,right:1.69}
export function damageLabel(d){
 return (d.disabled?'العربية متعطّلة':d.peak>.57?'تلف شديد':d.peak>.24?'تلف متوسط':'تلف بسيط')+' · '+names[d.side]
}

// Isolated inspection bay keeps a wall or the other vehicle from blocking
// the damaged side. Show the actual mesh without advancing the simulation.
export function inspectionBay(){
 const scene=new T.Scene(),camera=new T.PerspectiveCamera(35,1,.05,60)
 scene.background=new T.Color(0x111623)
 scene.fog=new T.Fog(0x111623,5,15)
 scene.add(new T.HemisphereLight(0xeef4ff,0x95857b,1.7))
 for(const [x,z,col] of [[4,-5,0xffe5cd],[-5,3,0xb5d8ff]]){
  const light=new T.DirectionalLight(col,2.2)
  light.position.set(x,4,z);scene.add(light)
 }
 const floor=new T.Mesh(new T.CircleGeometry(28,80),new T.MeshStandardMaterial({color:0x202636,roughness:.68}))
 floor.rotation.x=-Math.PI/2;floor.position.y=-.005;scene.add(floor)
 scene.add(new T.GridHelper(24,24,0x353f50,0x353f50))
 const ring=new T.Mesh(new T.RingGeometry(3.09,3.102,120),new T.MeshBasicMaterial({color:0x6f8640}))
 ring.rotation.x=-Math.PI/2;ring.position.y=.004;scene.add(ring)
 let angle
 return {
  start(d){angle=faceAngle[d.side]??-.68},
  turn(delta){angle+=delta},
  render(renderer,car,world){
   scene.environment=world.environment;scene.environmentIntensity=.72
   const aspect=innerWidth/innerHeight
   const distance=Math.max(6.65,9.85/aspect)
   scene.fog.near=distance-1.2;scene.fog.far=distance+9
   camera.aspect=aspect;camera.updateProjectionMatrix()
   camera.position.set(Math.sin(angle)*distance,.76+distance*.31,Math.cos(angle)*distance)
   camera.lookAt(0,.74,0)
   scene.add(car.root)
   car.root.position.set(0,0,0);car.root.quaternion.identity()
   car.body.rotation.set(0,0,0);car.body.position.set(0,0,0)
   renderer.render(scene,camera)
   world.add(car.root)
  }
 }
}
