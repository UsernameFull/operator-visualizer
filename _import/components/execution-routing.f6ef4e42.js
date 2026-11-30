/** Whole-card routing for execution views; positions never depend on playback. */
import {routeEdge} from "./flow-routing.a57a09ee.js";

const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
function rect(value) {
  if (!value || !['x','y','w','h'].every(key => Number.isFinite(value[key])) || value.w <= 0 || value.h <= 0) {
    throw new Error('Expected a finite positive routing rectangle.');
  }
  return {...value, right:value.x+value.w, bottom:value.y+value.h};
}
function fraction(y, box) {
  return Number.isFinite(y) ? clamp((y-box.y)/box.h,.08,.92) : .5;
}

/** Routes along empty gutters, with memory cards as obstacles, rather than
 * drawing a direct curve across unrelated tensor storage. sourceY/targetY
 * select side ports at a visible slot; top/bottom ports use a stable channel. */
export function routeExecutionTransfer({from:inputFrom,to:inputTo,sourceY,targetY,channel=0}, obstacles=[]) {
  const from=rect(inputFrom),to=rect(inputTo);
  const lane=clamp(Number.isFinite(channel)?Math.floor(channel):0,0,2);
  const blocks=obstacles.filter(item=>item!==inputFrom&&item!==inputTo).map(rect);
  const edge={routing:'elbow',channel:lane};
  if (from.bottom<=to.y || to.bottom<=from.y) {
    const downward=from.bottom<=to.y;
    edge.fromPort=downward?'bottom':'top';
    edge.toPort=downward?'top':'bottom';
    edge.fromAt=edge.toAt=.44+lane*.06;
  } else {
    const rightward=(to.x+to.w/2)>=(from.x+from.w/2);
    edge.fromPort=rightward?'right':'left';
    edge.toPort=rightward?'left':'right';
    edge.fromAt=fraction(sourceY,from);
    edge.toAt=fraction(targetY,to);
  }
  return routeEdge(edge,from,to,null,blocks);
}

/** One display packet moves at constant speed along the chosen polyline. */
export function pointOnPolyline(points,progress) {
  if (!Array.isArray(points) || !points.length || points.some(point=>!Array.isArray(point)||point.length!==2||!point.every(Number.isFinite))) {
    throw new Error('Expected at least one finite [x,y] point.');
  }
  const p=clamp(Number.isFinite(progress)?progress:0,0,1);
  const lengths=points.slice(1).map((point,index)=>Math.hypot(point[0]-points[index][0],point[1]-points[index][1]));
  let distance=lengths.reduce((sum,length)=>sum+length,0)*p;
  for(let i=0;i<lengths.length;i++){
    if(distance<=lengths[i]&&lengths[i]>0){const ratio=distance/lengths[i];return [points[i][0]+ratio*(points[i+1][0]-points[i][0]),points[i][1]+ratio*(points[i+1][1]-points[i][1])];}
    distance-=lengths[i];
  }
  return [...points.at(-1)];
}
