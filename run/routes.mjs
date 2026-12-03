// Resolve representative AIV paths against this chip's directed catalog.
export function vectorRoutes(stage, hardware) {
  const links=hardware.views.cv.links;
  const paths={};
  for (const side of [0,1]) {
    const ub='ub'+side, vector='aiv'+side, rf='simd-rf'+side;
    const registers=links.some(l=>l.from===ub && l.to===rf);
    const compute=registers?[ub,rf,vector,rf,ub]:[ub,vector,ub];
    const points={load:['gm',ub],store:[ub,'gm'],vadd:compute,vbrc:compute}[stage] || [];
    paths['AIV'+side]=points.slice(1).map((to,i)=>{
      const from=points[i],link=links.find(l=>l.from===from && l.to===to);
      if(!link)throw Error('missing catalog route '+hardware.id+' '+from+' -> '+to);
      return {from,to,resource:link.resource};
    });
  }
  return paths;
}

