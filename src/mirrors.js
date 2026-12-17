// Optical axes in vehicle coordinates. The rear camera looks up the +Z axis.
// Side glass includes the outer edge of the car and the adjacent lane.
export function mirrorView(side,aspect){
 const span=side?94:54
 return {
  x:side*1.065,y:side?1.113:1.27,z:side?-.84:-.3,
  angle:side*40*Math.PI/180,pitch:side?.156:.044,
  fov:360/Math.PI*Math.atan(Math.tan(span*Math.PI/360)/aspect)
 }
}

// Rotate the blind-spot zone with the car, including during a slide.
export function inBlindSpot(c,side,d){
 const sin=Math.sin(c.yaw),cos=Math.cos(c.yaw),dx=d.x-c.x,dz=d.z-c.z
 const across=(dx*cos+dz*sin)*side
 const behind=dz*cos-dx*sin
 return across>1.5&&across<6&&behind> -2.4&&behind<10
}
