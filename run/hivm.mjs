// Consume the verified generic operation printer of bishengir-opt 2.0.
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

export const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const match = (s, re) => s.match(re)?.[1];
function generic(source, path, opt) {
  if (opt) {
    const proc = spawnSync(opt, [path,'--mlir-print-op-generic','--mlir-print-debuginfo'], {encoding:'utf8'});
    if (proc.status !== 0) throw Error(proc.error?.message || proc.stderr);
    return proc.stdout;
  }
  for (const [name, digest] of Object.entries({
    'fixture-tail':'997f4a8c36665e5a5339673da3244696ef3753b55000d26623f488131e434562',
    tilelang:'982a8b5d9abd3124a8a2aca7d1ef1d172f78215db7bbce01c2683229a9f27442',
    triton:'945c6a51e7f1d7211736a72c8bd2dbe0d0aa5f1945d0e801fb175cf7be3e2124'
  })) {
    if (sha(source) === digest) return readFileSync(fileURLToPath(new URL('./evidence/'+name+'/parsed.mlir',import.meta.url)),'utf8');
  }
  throw Error(path+':1:1: supply --opt /path/to/bishengir-opt for this source digest');
}
function parse(text,entry) {
  const locations = new Map([...text.matchAll(/(#loc\d*) = loc\("[^"]+":(\d+):(\d+)\)/g)].map(m=>[m[1],[+m[2],+m[3]]]));
  const maps = new Map([...text.matchAll(/(#map\d*) = affine_map<\(\)\[.*?\] -> \(([^)]+)\)>/g)].map(m=>[m[1],m[2]]));
  const stack=[], roots=[];
  for (const line of text.split(/\r?\n/)) {
    const loc = locations.get(match(line,/loc\((#loc\d*)\)\s*$/));
    if (line.trimStart().startsWith('})')) { const node=stack.pop(); node.loc=loc; continue; }
    if (line.trim()==='}, {') { stack.at(-1).alternate=[]; continue; }
    if (line.trimStart().startsWith('^bb')) {
      stack.at(-1).args=[...line.matchAll(/(%\w+): (.*?)(?: loc\(|, %|\):)/g)].map(m=>[m[1],m[2]]);
      continue;
    }
    const m=line.match(/^\s*(?:(%\w+) = )?"([\w.]+)"\(([^)]*)\)(.*)$/);
    if (!m) {if(line.trim() && !line.startsWith('#')) throw Error('Unsupported generic syntax: '+line); continue;}
    const node={result:m[1],op:m[2],inputs:m[3].match(/%\w+/g)||[],attrs:m[4],loc,children:[]};
    const parent=stack.at(-1);
    (parent?.alternate || parent?.children || roots).push(node);
    if(line.endsWith('({')) stack.push(node);
  }
  const funcs=roots[0]?.children.filter(n=>n.op==='func.func' && n.args && (!entry || genericSymbol(n)===entry));
  if(stack.length || roots.length!==1 || funcs?.length!==1) throw Error('Expected one defined entry function');
  return {func:funcs[0],maps};
}
function genericSymbol(func){
  const raw=match(func.attrs,/sym_name = "((?:\\.|[^"\\])*)"/);
  return raw?.replace(/\\([a-fA-F0-9]{2}|.)/g,(_,c)=>c.length===2 ? String.fromCharCode(parseInt(c,16)) : c);
}
function affine(expr, values) {
  const parts=expr.trim().split(' ');
  const val=t=>/^s\d+$/.test(t)?values[+t.slice(1)]:/^\d+$/.test(t)?Number(t):NaN;
  if(parts.length===1) return val(parts[0]);
  if(parts.length===3 && ['+','-'].includes(parts[1])) return val(parts[0])+(parts[1]==='+'?1:-1)*val(parts[2]);
  return NaN;
}
export function hivm({bytes,path,options}) {
  const {func,maps}=parse(generic(bytes,path,options.opt),options.entry);
  const source=bytes.toString('utf8'), nodes=[], grid=options.grid;
  const fail=(n,msg)=>{throw Error(path+':'+(n.loc||[1,1]).join(':')+': '+msg)};
  if(!Array.isArray(grid)||grid.length!==3||grid.some(x=>!Number.isSafeInteger(x)||x<1)) fail(func,'three positive logical grid dimensions required');
  const blocks=options.blocks;
  if(!Number.isSafeInteger(blocks)||blocks<1||blocks>65536||grid.reduce((a,b)=>a*b)>65536) fail(func,'bounded physical block count and logical grid required');
  const env=new Map(), flags=new Map(), written=new Map(), pipes=new Map();
  const allocations=[],allocationIds=new Map();
  let block,iteration,tile,fence;
  function allocated(range){
    const {space,base,start,size}=range;
    const key=JSON.stringify([block,space,base,start,size]);
    if(!allocationIds.has(key)){
      allocationIds.set(key,allocations.length);
      allocations.push({block,space,base,start,size});
    }
    return {...range,allocation:allocationIds.get(key)};
  }
  function visit(n) {
    const {op,attrs}=n, a=n.inputs.map(id=>{if(!env.has(id)) fail(n,'unresolved '+id);return env.get(id)});
    let value;
    const field=(re)=>{const s=match(attrs,re); if(s===undefined) fail(n,'unsupported attributes '+attrs); return s};
    const scalar=(i)=>{if(!Number.isFinite(a[i])) fail(n,'unknown scalar operand '+i);return a[i]};
    function event(stage,reads=[],writes=[],additional={}) {
      for(const r of [...reads,...writes]) if(!r||!Number.isSafeInteger(r.start)||!Number.isSafeInteger(r.size)||r.size<0||r.start<allocations[r.allocation].start||r.start+r.size>r.limit)
        fail(n,'range exceeds bound at n'+nodes.length+' block '+block+' '+r?.space+'/'+r?.base+' ['+r?.start+', '+(r?.start+r?.size)+')');
      const pipe=additional.pipe||({load:'PIPE_MTE2',store:'PIPE_MTE3',vadd:'PIPE_V',vbrc:'PIPE_V'})[stage];
      const pred=new Set(),id='n'+nodes.length;
      if(fence)pred.add(fence);
      if(pipe && pipes.has(pipe)) pred.add(pipes.get(pipe));
      for(const r of reads) if(r.size){
        const producers=(written.get(r.base)||[]).filter(x=>x.start<r.start+r.size && r.start<x.end);
        let pos=r.start;
        for(const p of producers.sort((a,b)=>a.start-b.start)){if(r.space==='ub' && p.start>pos) fail(n,'UB read before definition');pos=Math.max(pos,p.end);pred.add(p.id)}
        if(r.space==='ub' && pos<r.start+r.size) fail(n,'UB read before definition');
      }
      for(const w of writes) if(w.size){
        const old=written.get(w.base)||[], next=[],end=w.start+w.size;
        for(const p of old){if(p.start>=end||p.end<=w.start){next.push(p);continue}
          pred.add(p.id);if(p.start<w.start)next.push({...p,end:w.start});if(p.end>end)next.push({...p,start:end});
        }
        written.set(w.base,[...next,{start:w.start,end,id}]);
      }
      const kind = {load:'transfer',store:'transfer',vadd:'compute',vbrc:'compute'}[stage] || 'sync';
      const node={id,stage,kind,coreType:'vector',block,tile,line:n.loc[0],column:n.loc[1],pipe,reads,writes,after:[...pred],...additional};
      if(writes.length){
        const roles={'%arg3':'A','%arg4':'B','%arg5':'C'};
        node.value=stage==='load'?roles[reads[0].base]||reads[0].base:stage==='vadd'?'C':stage==='store'?roles[writes[0].base]||writes[0].base:'padding';
      }
      nodes.push(node); if(pipe && pipe!=='PIPE_ALL')pipes.set(pipe,id); return node;
    }
    if(op==='arith.constant') value=Number(field(/value = ([-+.\deE]+)/));
    else if(op==='arith.muli') value=scalar(0)*scalar(1);
    else if(['arith.trunci','arith.index_cast'].includes(op)) value=attrs.includes('-> i1 ')?scalar(0)%2:scalar(0);
    else if(['arith.remsi','arith.remui'].includes(op)) value=scalar(0)%scalar(1);
    else if(op==='arith.select') value=scalar(0)?a[1]:a[2];
    else if(op==='arith.cmpi' && attrs.includes('predicate = 2 ')) value=+(scalar(0)<scalar(1));
    else if(op.startsWith('affine.')){
      const expr=maps.get(field(/map = (#map\d*)/)); if(!expr) fail(n,'missing affine map');
      const vals=expr.split(',').map(e=>affine(e,a));
      if(op==='affine.max')value=Math.max(...vals);else if(op==='affine.min')value=Math.min(...vals);else if(op==='affine.apply' && vals.length===1)value=vals[0];else fail(n,op);
    } else if(op==='scf.for'){
      if(scalar(2)<=0 || n.args?.length!==1)fail(n,'unsupported loop');
      for(let i=scalar(0),k=0;i<scalar(1);i+=a[2],k++){
        tile=i; iteration=k;env.set(n.args[0][0],i);n.children.forEach(visit);
      }tile=null;
    } else if(op==='scf.if') (scalar(0)?n.children:(n.alternate||[])).forEach(visit);
    else if(op==='hivm.hir.get_block_idx') value=block;
    else if(op==='hivm.hir.multi_buffer_counter') {if(iteration===null)fail(n,'counter requires loop');value=iteration;}
    else if(op==='hivm.hir.pointer_cast'){
      const elems=Number(field(/-> memref<(\d+)xf32, #hivm.address_space<ub>>/));
      if(a.length>1 && iteration===null) fail(n,'multi-buffer selector unresolved');
      const start=scalar((iteration||0)%a.length);
      value=allocated({space:'ub',base:'UB/block'+block,start,size:elems*4,limit:start+elems*4,bankOffsets:a});
    } else if(op==='memref.subview'||op==='memref.reinterpret_cast'){
      let cursor=1; const dim=key=>{const s=field(new RegExp('static_'+key+' = array<i64: (-?\\d+)>'));return s==='-9223372036854775808'?scalar(cursor++):+s};
      const offset=dim('offsets'),size=dim('sizes'),stride=dim('strides');
      if(stride!==1||!a[0]?.space||offset<0||size<0) fail(n,'unsupported 1D view');
      const start=(op==='memref.subview'?a[0].start:0)+4*offset;
      if(op==='memref.subview' && offset+size>a[0].size/4)fail(n,'subview exceeds parent view');
      value={...a[0],start,size:4*size};
    } else if(['hivm.hir.load','hivm.hir.store'].includes(op)){
      if(!a[0]?.space || !a[1]?.space || a[0].size!==a[1].size) fail(n,'unresolved transfer');
      event(op.split('.').pop(),[a[0]],[a[1]]);
    } else if(op==='hivm.hir.vadd') {
      if(a.length!==3 || a.some(r=>r.space!=='ub'||r.size!==a[2].size))fail(n,'unsupported vadd');
      event('vadd',a.slice(0,2),[a[2]],{fp32Adds:a[2].size/4});
    } else if(op==='hivm.hir.vbrc') event('vbrc',[],[a[1]]);
    else if(op==='hivm.hir.set_flag'||op==='hivm.hir.wait_flag'){
      const from=field(/set_pipe = #hivm.pipe<(\w+)>/),to=field(/wait_pipe = #hivm.pipe<(\w+)>/);
      const num=a.length?scalar(0):+field(/static_event_id = #hivm.event<EVENT_ID(\d+)>/);
      const key=[from,to,num].join('/'),set=op.endsWith('set_flag');
      const e=event(set?'set_flag':'wait_flag',[],[],{pipe:set?from:to,flag:key});
      if(set){if(flags.has(key))fail(n,'flag set twice '+key);flags.set(key,e.id)}
      else {if(!flags.has(key))fail(n,'missing set '+key);e.after=[...new Set([...e.after,flags.get(key)])];flags.delete(key)}
    } else if(op==='hivm.hir.pipe_barrier'){
      const pipe=field(/pipe = #hivm.pipe<(\w+)>/), prior=[...pipes.values()];
      const e=event('barrier',[],[],{pipe});
      if(pipe==='PIPE_ALL'){e.after=[...new Set([...e.after,...prior])];fence=e.id}
    } else if(!['func.return','scf.yield','hivm.hir.set_mask_norm','hivm.hir.set_ffts_base_addr','annotation.mark'].includes(op)) fail(n,'unsupported '+op);
    if(n.result){if(value===undefined||typeof value==='number'&&!Number.isFinite(value))fail(n,'unresolved '+op);env.set(n.result,value)}
  }
  for(block=0;block<blocks;block++){
    iteration=null;tile=block;fence=null;flags.clear();pipes.clear();written.clear();env.clear();
    for(const [arg,type] of func.args){
      const idx=Number(arg.slice(4));
      if(type.includes('xf32')){
        const len=options.elements;
        if(!Number.isSafeInteger(len)||len<1)fail(func,'GM allocation length --elements required');
        env.set(arg,allocated({base:arg,space:'gm',start:0,size:4*len,limit:4*len}));
      }else env.set(arg,idx>=6?grid[idx-6]:null);
    }
    func.children.forEach(visit);
    if(flags.size)fail(func,'unconsumed flags');
  }
  return {name:genericSymbol(func),source,nodes,allocations,
    capabilities:{physicalRanges:true,representativeRoutes:true}};
}

